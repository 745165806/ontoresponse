"""Fixed-update, cached-evidence whole-source follow-up."""

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

from ontoresponse.common import Blocked, atomic_json, read_jsonl, write_jsonl
from scripts.artifact_relational.experiment import benchmark_groups, restore
from scripts.artifact_relational.fusion import (
    Data,
    Residual,
    atomic_torch,
    count_parameters,
    fit_stats,
    flat_evidence,
    residual_loss,
    residual_scores,
    set_seed,
)
from scripts.artifact_relational.parallel_evidence import (
    COUNTS,
    DIRECTIONS,
    FORMAL,
    SEEDS,
    counts,
    exclude_recordings,
    ranking_metrics,
    read_json,
    speaker_links,
    union_keys,
)
from scripts.artifact_relational.residual_regularization import (
    BENCHMARKS,
    load_split,
    save_predictions,
)

PREVIOUS = Path("reports/artifact-relational-asv19/parallel-evidence-20261123")
EXPECTED_HISTORICAL = 251192
UPDATES, WIDTH, BATCH, BOUND, STRENGTH = 1500, 57, 512, .25, .1
HISTORY_LIMIT_BYTES = 2_000_000_000
HISTORY_LIMIT_VIEWS = 502384
HISTORY_WORKERS = 6


def check_budget(out, deadline):
    if time.time() >= deadline:
        raise Blocked("Fixed wall-clock budget reached")
    if sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) >= HISTORY_LIMIT_BYTES:
        raise Blocked("2 GB result budget reached")


def prepare(out):
    start = time.time()
    out.mkdir(parents=True, exist_ok=False)
    shared = out / "shared"
    shared.mkdir()
    df = read_jsonl(FORMAL / "manifests/df_selection.jsonl")
    asv = read_jsonl(FORMAL / "manifests/train.jsonl")
    prior = read_json(PREVIOUS / "shared/roles.json")
    stats = read_json(FORMAL / "normalization.json")
    frozen = read_json(FORMAL / "final-config.json")
    reference = next(r for r in frozen["models"]["F1_match"] if r["seed"] == 17)
    if stats != frozen["stats"] or (reference["width"], reference["parameters"], reference["bound"]) != (
        WIDTH, 4105, BOUND
    ):
        raise ValueError("The prior fixed F1_match or score scaling differs")
    if counts(asv) != prior["asv2019_train"]["before"]:
        raise ValueError("ASV2019 training manifest composition differs")
    directions = {}
    for direction, (source, target) in DIRECTIONS.items():
        fit_pool = [r for r in df if r["source"] == source]
        evaluation = [r for r in df if r["source"] == target]
        fit, excluded = exclude_recordings(fit_pool, evaluation)
        asv_fit, asv_excluded = exclude_recordings(asv, evaluation)
        assert not {r["id"] for r in fit} & {r["id"] for r in evaluation}
        assert (counts(fit_pool)["bonafide"], counts(fit_pool)["spoof"]) == COUNTS[source]
        assert (counts(evaluation)["bonafide"], counts(evaluation)["spoof"]) == COUNTS[target]
        original_group = {r["source_group"] for r in fit_pool}
        if len(original_group) != 1 or not counts(fit)["bonafide"] or not counts(fit)["spoof"]:
            raise ValueError(f"{direction}: unexpected study group or missing training class")
        directions[direction] = dict(
            training_source=source, evaluation_source=target, fit=counts(fit), evaluation=counts(evaluation),
            asv_fit=counts(asv_fit), df_excluded=excluded, asv_excluded=asv_excluded,
            fit_ids=[r["id"] for r in fit], eval_ids=[r["id"] for r in evaluation],
            registered_groups=sorted(original_group),
            previous_exclusions=prior["directions"][direction]["known_link_exclusions"],
            shared_registered_speakers=sorted(union_keys(fit, speaker_links) & union_keys(evaluation, speaker_links)),
        )
        excluded_ids = {r["id"] for r in excluded}
        write_jsonl(shared / f"{direction}.jsonl", [
            *[dict(r, study_role="fit") for r in fit],
            *[dict(r, study_role="evaluation") for r in evaluation],
            *[dict(r, study_role="excluded_known_link") for r in fit_pool if r["id"] in excluded_ids],
        ])
    excluded_sets = [{r["id"] for r in role["asv_excluded"]} for role in directions.values()]
    dedup = excluded_sets[0] == excluded_sets[1]
    for n, role in directions.items():
        role["d0"] = "D0" if dedup else f"D0-{n}"
    atomic_json(shared / "roles.json", dict(
        directions=directions, d0_deduplicated=dedup,
        d0_reason=("identical ordered ASV2019 rows, normalization, masks, hyperparameters and per-seed batch RNG"
                   if dedup else "direction-specific registered ASV2019 exclusions"),
        previous_roles=str(PREVIOUS / "shared/roles.json"),
        asv_manifest=str(FORMAL / "manifests/train.jsonl"),
        df_manifest=str(FORMAL / "manifests/df_selection.jsonl"), inner_val=False,
    ))
    atomic_json(out / "config.json", dict(
        state="locked", stats=stats, seeds=SEEDS, directions=list(DIRECTIONS),
        head=dict(family="F1", width=WIDTH, parameters=4105, updates=UPDATES, C=BOUND, strength=STRENGTH,
                  adamw_lr=.001, weight_decay=.001, batch=BATCH, selection="final_update_only",
                  batch_rng="paired initialization; CPU per-domain Generator seed and seed+10000",
                  sampling="permutation cycles; full batches cross a permutation boundary when needed"),
        domains={"D0": ["ASV2019:512"], "Dmix": ["ASV2019:256", "VCC-fit:256"], "B": ["VCC-fit:512"]},
        controls=dict(positive_slope_min=1e-6, affine_penalty=1e-4, evidence_penalty=1e-3,
                      maxiter=500, solver="L-BFGS-B", gtol=1e-9, ftol=1e-14),
        gates=dict(improvement_pp=.20, paired_seeds_per_direction=2, operation_auroc_min_delta=-.01),
        past_oversmoothing_scores=str(PREVIOUS / "selectivity/df-operation-scores.npz"),
        history_baseline=str(PREVIOUS / "final"),
        budget=dict(natural_fits=29 if dedup else 34, cumulative_fits=35 if dedup else 40,
                    fitting_workers_max=4, natural_deadline_epoch=start+2700, natural_start_epoch=start,
                    natural_new_audio=0, natural_expert_forwards=0, gpu_tasks=0,
                    gated_history_cpus=HISTORY_WORKERS, gated_history_views=HISTORY_LIMIT_VIEWS,
                    gated_history_wall_minutes=180, result_bytes=HISTORY_LIMIT_BYTES),
    ))
    (out / "PLAN.txt").write_text(
        "两个固定 VCC 来源分别整体作为 fit 与反向 evaluation。只用第 1500 次更新的权重。"
        "A 训练 D0、Dmix 与相应控制，B 直接读取六套 S0 过平滑分数并只用本方向的 VCC fit。"
        "全部拟合和统计落盘后才跨来源评价，随后锁定历史候选。"
        "A 始终使用历史缓存；B 按预定门槛决定是否追加历史声学计算。"
        "本轮不设 inner-val、自然阈值或新数据搜索。\n"
    )
    print("Whole-source roles locked", {d: (r["fit"], r["evaluation"]) for d, r in directions.items()},
          f"D0 deduplicated={dedup}", flush=True)


def restrict(data, mask):
    return Data(*(getattr(data, k)[mask] for k in ("y", "ssl", "q", "valid", "source")))


def index_ids(rows, ids):
    lookup = {r["id"]: i for i, r in enumerate(rows)}
    return np.array([lookup[i] for i in ids])


def read_oversmoothing(path, rows):
    with np.load(path, allow_pickle=False) as pack:
        if pack["conditions"].tolist() != ["original", "mp3_64"]:
            raise ValueError("Frozen oversmoothing view order differs")
        ids = pack["ids"].tolist()
        lookup = {ident: i for i, ident in enumerate(ids)}
        if len(lookup) != len(rows) or len(ids) != len(rows) or set(lookup) != {r["id"] for r in rows}:
            raise ValueError("Frozen oversmoothing IDs differ from DF")
        ix = [lookup[r["id"]] for r in rows]
        tags = pack["tags"].tolist()
        scores = pack["scores"][:, ix]
        valid = pack["valid"][ix]
        if len(tags) != 6 or set(tags) != {f"{m}-seed{s}" for m in ("M0", "M1") for s in SEEDS}:
            raise ValueError("Expected exactly six frozen specialists")
        if not np.array_equal(np.isfinite(scores), np.broadcast_to(valid, scores.shape)):
            raise ValueError("Frozen oversmoothing validity differs from scores")
        return {tag: (score, valid) for tag, score in zip(tags, scores, strict=True)}


def over_data(data, observations):
    score, valid = observations
    q = data.q.copy()
    mask = data.valid.copy()
    q[:, 0], mask[:, 0] = score, valid
    return replace(data, q=q, valid=mask)


def training_data(data, stats):
    u, z, valid = data.arrays(stats)
    y = data.y
    class_weights = len(y) / (2 * np.bincount(y))
    return (u, z, valid, y, class_weights[y])


def cycle_batches(n, size, seed):
    rng = torch.Generator().manual_seed(seed)
    order = torch.randperm(n, generator=rng)
    start = 0
    while True:
        remaining = n - start
        if remaining < size:
            tail = order[start:]
            order = torch.randperm(n, generator=rng)
            start = size - remaining
            yield torch.cat((tail, order[:start]))
        else:
            stop = start + size
            yield order[start:stop]
            start = stop


def fit_head(folder, spec, domains, stats, deadline):
    started = time.monotonic()
    set_seed(spec["seed"])
    net = Residual("F1", WIDTH, BOUND)
    assert count_parameters(net) == 4105
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.001)
    batch = BATCH // len(domains)
    training = []
    for i, (u, z, v, y, w) in enumerate(domains):
        training.append((torch.as_tensor(u, dtype=torch.float32), z, v,
                         torch.as_tensor(y, dtype=torch.float32), torch.as_tensor(w, dtype=torch.float32),
                         cycle_batches(len(y), batch, spec["seed"] + 10000*i)))
    trace = []
    for step in range(1, UPDATES + 1):
        if step % 100 == 1 and time.time() >= deadline:
            raise Blocked("Natural fitting wall limit reached")
        opt.zero_grad(set_to_none=True)
        losses = []
        for u, z, valid, y, w, batches in training:
            i = next(batches)
            delta = net(z[i], valid[i])
            losses.append(residual_loss(u[i], delta, y[i], w[i], BOUND, STRENGTH))
        loss = sum(losses) / len(losses)
        loss.backward()
        opt.step()
        if step in (1, 500, 1000, UPDATES):
            trace.append({"update": step, "train_batch_loss": float(loss.detach())})
    if not all(torch.isfinite(p).all() for p in net.parameters()):
        raise ValueError(f"{spec['tag']}: nonfinite final head")
    path = folder / (spec["tag"] + ".pt")
    atomic_torch(path, dict(state=net.state_dict(), stats=stats,
                            spec=dict(**spec, family="F1", width=WIDTH, bound=BOUND, update=UPDATES)))
    result = dict(**spec, type="neural", checkpoint=str(path), updates=UPDATES, stats=stats,
                  train_trace=trace, elapsed_s=time.monotonic()-started)
    atomic_json(folder / (spec["tag"] + ".json"), result)
    print(spec["tag"], "saved final update", UPDATES, flush=True)
    return result


def design(arrays, evidence):
    u, z, valid = arrays[:3]
    cols = [u, np.ones_like(u)]
    if evidence:
        cols.extend(flat_evidence(z, valid).numpy().T)
    return np.column_stack(cols).astype(np.float64, copy=False)


def fit_control(folder, spec, domains, evidence):
    started = time.monotonic()
    matrices = [design(d, evidence) for d in domains]
    x = np.concatenate(matrices)
    y = np.concatenate([d[3] for d in domains])
    row_weights = np.concatenate([d[4] / (len(d[3]) * len(domains)) for d in domains])
    initial = np.zeros(x.shape[1])
    initial[0] = 1
    penalty = 1e-3 if evidence else 1e-4

    def objective(params):
        score = x @ params
        diff = params - initial
        loss = row_weights @ (np.logaddexp(0, score)-y*score) + penalty*(diff @ diff)
        grad = x.T @ (row_weights * (expit(score)-y)) + 2*penalty*diff
        return loss, grad

    result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                      bounds=[(1e-6, None), *[(None, None)]*(len(initial)-1)],
                      options={"maxiter": 500, "gtol": 1e-9, "ftol": 1e-14})
    if not np.isfinite(result.x).all() or result.x[0] < 1e-6:
        raise ValueError("Invalid positive-slope optimizer result")
    row = dict(**spec, type="linear" if evidence else "affine", parameters=result.x.tolist(),
               success=bool(result.success), iterations=int(result.nit), status=int(result.status),
               optimizer_message=str(result.message), objective=float(result.fun),
               elapsed_s=time.monotonic()-started)
    atomic_json(folder / (spec["tag"] + ".json"), row)
    print(spec["tag"], f"finished iterations={result.nit} converged={result.success}", flush=True)
    return row


def fit_branch(out, branch):
    config = read_json(out / "config.json")
    deadline = config["budget"]["natural_deadline_epoch"]
    stats = config["stats"]
    roles = read_json(out / "shared/roles.json")["directions"]
    folder = out / branch
    folder.mkdir(exist_ok=False)
    fits = folder / "fits"
    df_rows, df = load_split(FORMAL, "df_selection")
    if branch == "coverage":
        train_rows, train = load_split(FORMAL, "train")
    else:
        over = read_oversmoothing(Path(config["past_oversmoothing_scores"]), df_rows)
    records = []
    d0_done = set()
    for direction in DIRECTIONS:
        role = roles[direction]
        fit_ix = index_ids(df_rows, role["fit_ids"])
        if branch == "coverage":
            vcc_fit = training_data(restrict(df, fit_ix), stats)
            excluded = {r["id"] for r in role["asv_excluded"]}
            asv_ix = np.array([r["id"] not in excluded for r in train_rows])
            asv_fit = training_data(restrict(train, asv_ix), stats)
            d0 = role["d0"]
            for mode, ds in ((d0, (asv_fit,)), (f"Dmix-{direction}", (asv_fit, vcc_fit))):
                if mode in d0_done:
                    continue
                d0_done.add(mode)
                for seed in SEEDS:
                    spec = dict(tag=f"{mode}-seed{seed}", mode=mode, seed=seed)
                    records.append(fit_head(fits, spec, ds, stats, deadline))
                for control, evidence in (("affine", False), ("linear", True)):
                    spec = dict(tag=f"{control}-{mode}", mode=mode, stats=stats)
                    records.append(fit_control(fits, spec, ds, evidence))
        else:
            affine_fit = training_data(restrict(df, fit_ix), stats)
            records.append(fit_control(fits, dict(tag=f"affine-B-{direction}", mode="B",
                                                  direction=direction, stats=stats), (affine_fit,), False))
            for mode in ("M0", "M1"):
                for seed in SEEDS:
                    specialist = f"{mode}-seed{seed}"
                    fit_data = restrict(over_data(df, over[specialist]), fit_ix)
                    local = fit_stats(fit_data)
                    local.update(ssl_mean=stats["ssl_mean"], ssl_scale=stats["ssl_scale"])
                    ds = (training_data(fit_data, local),)
                    spec = dict(tag=f"{mode}-{direction}-seed{seed}", mode=mode, direction=direction,
                                seed=seed, specialist=specialist)
                    records.append(fit_head(fits, spec, ds, local, deadline))
        check_budget(out, deadline)
    atomic_json(folder / "lock.json", dict(state="locked", models=records, count=len(records),
                                          fit_roles=str(out / "shared/roles.json")))
    print(branch, "locked", len(records), flush=True)


def score_model(spec, data):
    arrays = data.arrays(spec["stats"])
    if spec["type"] == "neural":
        model = restore(spec["checkpoint"], "cpu", spec["stats"])
        values, delta = residual_scores(model, arrays, "cpu")
        missing = ~arrays[2].numpy().any((1, 2))
        if np.max(np.abs(delta)) > BOUND or np.any(delta[missing] != 0):
            raise ValueError(f"{spec['tag']}: residual bound or fallback violated")
        return values
    return design(arrays, spec["type"] == "linear") @ spec["parameters"]


def matched_coverage(spec, direction, roles):
    return spec["mode"] in (roles[direction]["d0"], f"Dmix-{direction}")


def evaluate_set(dest, rows, data, specs, stats, over=None, historical_split=None):
    dest.mkdir(exist_ok=False)
    u = data.arrays(stats)[0]
    predictions = {}
    if historical_split is None:
        predictions["S"] = u
    if historical_split:
        groups = benchmark_groups(historical_split, rows, data.y)
    else:
        groups = {}
        for field in ("attack_id", "vocoder"):
            values = np.array([r[field] for r in rows])
            groups[field] = {g: np.flatnonzero(values == g) for g in np.unique(values)}
    for spec in specs:
        source = over_data(data, over[spec["specialist"]]) if "specialist" in spec else data
        score = score_model(spec, source)
        if not np.isfinite(score).all():
            raise ValueError(f"{spec['tag']}: nonfinite final scores")
        if spec["type"] == "affine":
            a, b = spec["parameters"]
            if a <= 0 or not np.array_equal(np.argsort(score, kind="stable"), np.argsort(u, kind="stable")):
                raise ValueError(f"{spec['tag']}: positive affine control changed ordering")
            base, m = ranking_metrics(data.y, u), ranking_metrics(data.y, score)
            assert abs(m["eer_percent"] - base["eer_percent"]) < 1e-10
            assert abs(m["roc_auc"] - base["roc_auc"]) < 1e-12
        predictions[spec["tag"]] = score
    metrics = {}
    for tag, s in predictions.items():
        metrics[tag] = ranking_metrics(data.y, s)
        metrics[tag]["valid"] = len(s)
        metrics[tag]["bce_space"] = (
            "uncalibrated fixed SSL" if tag == "S" else "training-fitted score; no independent calibration"
        )
    save_predictions(dest / "predictions.npz",
                     dict(ids=np.array([r["id"] for r in rows]), labels=data.y, ssl_normalized=u,
                          tags=np.array(list(predictions)), scores=np.stack(list(predictions.values()))))
    groups_metrics = {
        tag: {field: {g: ranking_metrics(data.y[ix], s[ix]) for g, ix in members.items()}
              for field, members in groups.items()}
        for tag, s in predictions.items()
    }
    atomic_json(dest / "summary.json", dict(models=metrics, groups=groups_metrics,
                                            full_coverage=True, requested=len(rows),
                                            stage="historical_retest" if historical_split else "development_transfer"))
    return metrics


def gate(table, roles, branch, operation):
    results = {}
    for d, m in table.items():
        other = [f"{roles[d]['d0']}-seed{s}" if branch == "A" else f"M0-{d}-seed{s}" for s in SEEDS]
        cand = [f"Dmix-{d}-seed{s}" if branch == "A" else f"M1-{d}-seed{s}" for s in SEEDS]
        s = m["S"]["eer_percent"]
        vals, comp = ([m[k]["eer_percent"] for k in tags] for tags in (cand, other))
        eligible = [x < s and x <= y for x, y in zip(vals, comp, strict=True)]
        results[d] = dict(ssl_eer=s, candidate_eer=vals, control_eer=comp, paired_seeds=sum(eligible),
                          mean_better_than_both=float(np.mean(vals)) < min(s, float(np.mean(comp))),
                          improvement_vs_ssl_pp=s-float(np.mean(vals)))
    macro = float(np.mean([r["improvement_vs_ssl_pp"] for r in results.values()]))
    passed = all(r["mean_better_than_both"] and r["paired_seeds"] >= 2 for r in results.values())
    return dict(directions=results, improvement_macro_pp=macro, operation_guard=operation,
                passed=bool(passed and macro >= .20 and operation))


def development(out):
    cfg = read_json(out / "config.json")
    roles = read_json(out / "shared/roles.json")["directions"]
    a = read_json(out / "coverage/lock.json")
    b = read_json(out / "selectivity/lock.json")
    assert a["state"] == b["state"] == "locked"
    assert a["count"] + b["count"] == cfg["budget"]["natural_fits"]
    check_budget(out, cfg["budget"]["natural_deadline_epoch"])
    rows, df = load_split(FORMAL, "df_selection")
    cached = read_oversmoothing(Path(cfg["past_oversmoothing_scores"]), rows)
    tables = {"A": {}, "B": {}}
    for direction in DIRECTIONS:
        ix = index_ids(rows, roles[direction]["eval_ids"])
        chosen_rows = [rows[i] for i in ix]
        data = restrict(df, ix)
        for branch, folder, specs in (
            ("A", "coverage", [r for r in a["models"] if matched_coverage(r, direction, roles)]),
            ("B", "selectivity", [r for r in b["models"] if r["direction"] == direction]),
        ):
            over = {tag: (s[ix], v[ix]) for tag, (s,v) in cached.items()} if branch == "B" else None
            tables[branch][direction] = evaluate_set(out / folder / direction, chosen_rows,
                                                      data, specs, cfg["stats"], over)
    old = read_json(PREVIOUS / "selectivity/decision.json")
    operation = all(x >= -.01 for x in old["operation_auroc_delta_M1_minus_M0"].values())
    decisions = dict(A=gate(tables["A"], roles, "A", True), B=gate(tables["B"], roles, "B", operation))
    for branch, folder in (("A", "coverage"), ("B", "selectivity")):
        atomic_json(out / folder / "decision.json", decisions[branch])
    final = out / "final"
    final.mkdir(exist_ok=False)
    atomic_json(final / "candidates.json", dict(
        state="locked", decisions=decisions, A=a["models"], B=b["models"] if decisions["B"]["passed"] else [],
        baseline_reference=cfg["history_baseline"], selection="fixed update and prespecified whole-source gates",
        no_natural_threshold=True,
    ))
    check_budget(out, cfg["budget"]["natural_deadline_epoch"])
    print("Historical candidates locked", decisions, flush=True)


def extract_historical(out, split, rows, deadline):
    from scripts.artifact_relational.parallel_selectivity import extract, read_head, score_cache

    areas = out / "final/oversmoothing"
    if sum(len(r) for r in (rows,)) * 2 > HISTORY_LIMIT_VIEWS:
        raise ValueError("Historical extraction split exceeds the view budget")
    q, v, resource = extract(rows, areas / split, ("original", "mp3_64"), False,
                             HISTORY_WORKERS, deadline)
    checkpoints = read_json(PREVIOUS / "selectivity/df-operation-score-metadata.json")["weights"]
    observations = {}
    for tag, path in checkpoints.items():
        model, stats = read_head(path)
        observations[tag] = (score_cache(q, v, model, stats)[:, :, 0], v[:, :, 0])
    save_predictions(areas / split / "scores.npz", dict(
        ids=np.array([r["id"] for r in rows]), tags=np.array(list(observations)),
        scores=np.stack([s for s,_ in observations.values()]), valid=v[:,:,0],
    ))
    return observations, resource


def history(out):
    cfg = read_json(out / "config.json")
    final = out / "final"
    locked = read_json(final / "candidates.json")
    assert locked["state"] == "locked"
    completed = {}
    for split in BENCHMARKS:
        rows, data = load_split(FORMAL, split)
        evaluate_set(final / split, rows, data, locked["A"], cfg["stats"], historical_split=split)
        completed[split] = len(rows)
    assert sum(completed.values()) == EXPECTED_HISTORICAL
    resource = dict(A=completed, B={}, historical_new_views=0, ssl_phase_forward=0, gpu_tasks=0,
                    B_gate=locked["decisions"]["B"]["passed"])
    atomic_json(final / "resources.json", resource)
    if not locked["B"]:
        return
    deadline = time.time() + 180*60
    b_out = final / "B"
    b_out.mkdir(exist_ok=False)
    try:
        for split in BENCHMARKS:
            check_budget(out, deadline)
            rows, data = load_split(FORMAL, split)
            obs, extract_counts = extract_historical(out, split, rows, deadline)
            resource["B"][split] = extract_counts
            resource["historical_new_views"] += extract_counts["lsf_trajectory_attempts"]
            assert resource["historical_new_views"] <= HISTORY_LIMIT_VIEWS
            evaluate_set(b_out / split, rows, data, locked["B"], cfg["stats"], obs, split)
            atomic_json(final / "resources.json", resource)
    except Blocked as exc:
        partial = {}
        for area in (final / "oversmoothing").glob("*"):
            for part in area.glob("[0-9]*.npz"):
                with np.load(part, allow_pickle=False) as batch:
                    partial[area.name] = partial.get(area.name, 0) + int(batch["lsf_attempts"].sum())
        resource.update(B_partial_lsf_attempts=partial, B_stop_reason=str(exc))
        atomic_json(final / "resources.json", resource)
        print("Historical B stopped at recorded budget", partial, flush=True)


def operation_margin(out):
    with np.load(PREVIOUS / "selectivity/operation-predictions.npz", allow_pickle=False) as pack:
        assert pack["conditions"].tolist()[:2] == ["original", "mp3_64"]
        assert pack["actions"].tolist() == ["flow_control", "operation_target"]
        margins = {}
        for tag, pair in zip(pack["tags"], pack["scores"], strict=True):
            ctrl, target = pair[:, :2, 0], pair[:, :2, 1]
            margins[tag] = dict(pooled_margin=float(target.min()-ctrl.max()),
                                min_target=float(target.min()), max_control=float(ctrl.max()))
    atomic_json(out / "operation-margin.json", margins)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "coverage", "selectivity", "development", "history", "operation-margin"))
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.stage in ("coverage", "selectivity"):
        fit_branch(args.output, args.stage)
    elif args.stage == "operation-margin":
        operation_margin(args.output)
    else:
        globals()[args.stage](args.output)


if __name__ == "__main__":
    main()
