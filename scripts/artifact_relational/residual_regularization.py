"""Compare frozen-evidence fusion heads under a common low-FPR objective."""

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_curve

from ontoresponse.common import atomic_json, read_jsonl
from scripts.artifact_relational.experiment import (
    EXPECTED,
    benchmark_groups,
    choose_workpoint,
    classify_masks,
    endpoints,
    restore,
)
from scripts.artifact_relational.fusion import (
    Data,
    atomic_torch,
    auc_free_eer,
    balanced_bce,
    count_parameters,
    residual_loss,
    Residual,
    residual_scores,
    set_seed,
)

ARCHITECTURES = {"F1_match": ("F1", 57, 4105), "R1": ("R1", 16, 4081)}
SEEDS = (17, 29, 43)
STRENGTHS = (0.0, 0.1, 1.0)
BOUND = 0.25
EPOCHS = 30
CHECKS = (5, 10, 15, 20, 25, 30)
BATCH = 512
LR = 0.001
WEIGHT_DECAY = 0.001
DEV_MARGIN_PP = 0.10
DF_COUNTS = {"vcc2018": (420, 2048), "vcc2020": (350, 2048)}
LOW_FPR = (0.005, 0.01, 0.02, 0.05)
BENCHMARKS = ("asv2019_eval", "asv2021_la", "inthewild")
MISSING = "missing_saved_evidence"
CRITERIA = ("j", "worst_source_fnr", "df_macro_eer_percent", "df_mean_abs_delta", "epoch")


def load_json(path):
    return json.loads(path.read_text())


def source_paths(run, split):
    return run / "manifests" / f"{split}.jsonl", run / "observations" / split / "records.jsonl"


def load_split(run, split):
    manifest, observations = source_paths(run, split)
    rows = read_jsonl(manifest)
    data = Data.read(rows, read_jsonl(observations))
    expected = 4866 if split == "df_selection" else EXPECTED[split]
    if len(data.y) != expected or not np.isfinite(data.ssl).all():
        raise ValueError(f"{split}: cached coverage does not match the formal run")
    if split == "asv2021_la" and {r["official_phase"] for r in rows} != {"eval"}:
        raise ValueError("The cached 2021 LA manifest must use official eval only")
    return rows, data


def specifications(frozen):
    for architecture, (family, width, parameters) in ARCHITECTURES.items():
        by_seed = {r["seed"]: r for r in frozen["models"][architecture]}
        for strength in STRENGTHS:
            for seed in SEEDS:
                previous = by_seed[seed]
                if (previous["family"], previous["width"], previous["parameters"], previous["bound"]) != (
                    family, width, parameters, BOUND
                ):
                    raise ValueError(f"{architecture} differs from the frozen architecture")
                yield dict(architecture=architecture, family=family, width=width,
                           parameters=parameters, bound=BOUND, strength=strength, seed=seed,
                           tag=f"{architecture}-lambda{strength:g}-seed{seed}")


def abs_residual_by_class(y, residual, bound):
    result = {}
    for label, name in ((0, "bonafide"), (1, "spoof")):
        a = np.abs(residual[y == label].astype(np.float64))
        result[name] = dict(n=len(a), median=float(np.median(a)),
                            p95=float(np.quantile(a, .95)),
                            near_bound_fraction=float(np.mean(a >= .95 * bound)) if bound else None)
    return result


def develop_metrics(dev, dev_scores, df, df_scores, delta, ssl_dev, bound):
    threshold = choose_workpoint(df.y, df_scores)
    tau = threshold["value"]
    by_source = {}
    for source in DF_COUNTS:
        mask = df.source == source
        y, score = df.y[mask], df_scores[mask]
        by_source[source] = dict(**endpoints(y, score, tau), balanced_bce=balanced_bce(y, score))
    source_fnr = [r["fixed_fnr"] for r in by_source.values()]
    dev_eer = auc_free_eer(dev.y, dev_scores)
    return dict(
        eligible=dev_eer <= ssl_dev + DEV_MARGIN_PP + 1e-10,
        dev_eer_percent=dev_eer, dev_delta_pp=dev_eer - ssl_dev,
        threshold=threshold, df_pooled=endpoints(df.y, df_scores, tau), df_by_source=by_source,
        j=float(np.mean(source_fnr)), worst_source_fnr=max(source_fnr),
        df_macro_eer_percent=float(np.mean([r["eer_percent"] for r in by_source.values()])),
        df_balanced_bce=balanced_bce(df.y, df_scores),
        df_mean_abs_delta=float(np.abs(delta).mean(dtype=np.float64)),
        df_abs_residual=abs_residual_by_class(df.y, delta, bound),
    )


def checkpoint_key(row):
    # Ineligible checkpoints remain explicit fallback controls for lambda=0.
    prefix = (False, 0.0) if row["eligible"] else (True, row["dev_eer_percent"])
    return (*prefix, *(row[k] for k in CRITERIA))


def lambda_summary(fits, baseline):
    by_seed = {row["seed"]: row for row in fits}
    if len(fits) != len(SEEDS) or set(by_seed) != set(SEEDS):
        raise ValueError("A common lambda needs exactly the three prespecified seeds")
    means = {k: float(np.mean([r[k] for r in fits])) for k in CRITERIA}
    means["dev_eer_percent"] = float(np.mean([r["dev_eer_percent"] for r in fits]))
    eligible = all(r["eligible"] for r in fits)
    return dict(strength=fits[0]["strength"], eligible=eligible, mean=means,
                better_than_ssl_j=eligible and means["j"] < baseline["j"],
                seeds=[by_seed[seed] for seed in SEEDS])


def select(fits, baseline):
    summary, chosen = {}, {}
    for architecture in ARCHITECTURES:
        candidates = [
            lambda_summary([r for r in fits if r["architecture"] == architecture
                            and r["strength"] == strength], baseline)
            for strength in STRENGTHS
        ]
        eligible = [c for c in candidates if c["eligible"]]
        summary[architecture] = candidates
        chosen[architecture] = min(eligible, key=lambda c: tuple(c["mean"][k] for k in CRITERIA)) if eligible else None
    return summary, chosen


def fit(out, spec, train, train_arrays, dev, dev_arrays, df, df_arrays, stats, ssl_dev):
    stage = out / "fits" / spec["tag"]
    stage.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    atomic_json(stage / "status.json", dict(state="running", **spec))
    set_seed(spec["seed"])
    net = Residual(spec["family"], spec["width"], spec["bound"])
    if count_parameters(net) != spec["parameters"]:
        raise ValueError("Frozen architecture parameter count changed")
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    u, z, valid = train_arrays
    u = torch.as_tensor(u, dtype=torch.float32)
    labels = torch.as_tensor(train.y, dtype=torch.float32)
    weights = torch.as_tensor((len(labels) / (2 * np.bincount(train.y)))[train.y], dtype=torch.float32)
    history, best = [], None
    for epoch in range(1, EPOCHS + 1):
        net.train()
        train_loss = 0.0
        for idx in torch.randperm(len(labels)).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            delta = net(z[idx], valid[idx])
            loss = residual_loss(u[idx], delta, labels[idx], weights[idx], spec["bound"], spec["strength"])
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(idx)
        if epoch in CHECKS:
            dev_scores, _ = residual_scores(net, dev_arrays, "cpu")
            df_scores, delta = residual_scores(net, df_arrays, "cpu")
            if not (np.isfinite(df_scores).all() and np.isfinite(dev_scores).all()):
                raise ValueError(f"{spec['tag']}: nonfinite development scores")
            measured = dict(
                epoch=epoch, train_loss=train_loss / len(labels),
                **develop_metrics(dev, dev_scores, df, df_scores, delta, ssl_dev, spec["bound"]),
            )
            history.append(measured)
            if best is None or checkpoint_key(measured) < checkpoint_key(best):
                best = measured
                atomic_torch(stage / "model.pt", dict(spec=spec, state=net.state_dict(), stats=stats))
            atomic_json(stage / "development.json", history)
            print(f"{spec['tag']} epoch={epoch} J={measured['j']:.6f} "
                  f"dev_EER={measured['dev_eer_percent']:.6f} eligible={measured['eligible']}", flush=True)
    result = {**spec, **best, "state": "completed", "epochs_completed": EPOCHS,
              "checks": len(history), "checkpoint": str(stage / "model.pt"),
              "development_log": str(stage / "development.json"), "elapsed_s": time.monotonic() - start}
    atomic_json(stage / "status.json", result)
    return result


def develop(run, out):
    frozen = load_json(run / "final-config.json")
    stats = load_json(run / "normalization.json")
    if frozen["stats"] != stats or frozen["view"] != ["original", "mp3_64"]:
        raise ValueError("Saved view or training standardization differs")
    specs = list(specifications(frozen))
    atomic_json(out / "config.json", dict(
        saved_run=str(run), freeze={"ssl": frozen["ssl_identity"], "specialists": frozen["specialist_checkpoints"]},
        stats=stats, view=frozen["view"], specifications=specs,
        epochs=EPOCHS, checks=CHECKS, batch_size=BATCH, optimizer="AdamW", lr=LR,
        weight_decay=WEIGHT_DECAY, dev_margin_pp=DEV_MARGIN_PP, df_counts=DF_COUNTS,
        target_fpr=LOW_FPR, selection_order=CRITERIA, torch_cpu_threads=torch.get_num_threads(),
        threshold="common DF genuine nextafter(+inf), predict spoof with >= at 1% pooled ceiling",
        loss="mean(weight * BCEWithLogits) + lambda * mean(weight * (delta/C)^2)",
    ))
    for split in ("train", "dev", "df_selection"):
        print(f"Development cache: {split}", flush=True)
    missing = [str(p) for split in ("train", "dev", "df_selection") for p in source_paths(run, split)
               if not p.is_file()]
    if missing:
        atomic_json(out / "development-status.json", dict(state=MISSING, missing=missing))
        raise FileNotFoundError(f"Missing development inputs: {missing}")
    train, dev, df = (load_split(run, split)[1] for split in ("train", "dev", "df_selection"))
    for name, counts in DF_COUNTS.items():
        if tuple(np.bincount(df.y[df.source == name], minlength=2)) != counts:
            raise ValueError("The fixed DF source composition differs")
    a, b, c = (d.arrays(stats) for d in (train, dev, df))
    ssl_dev = auc_free_eer(dev.y, b[0])
    base = develop_metrics(dev, b[0], df, c[0], np.zeros_like(c[0]), ssl_dev, 0)
    if base["threshold"] != frozen["baseline"]:
        raise ValueError("Reused SSL data differ at the saved DF threshold")
    results = []
    for spec in specs:
        results.append(fit(out, spec, train, a, dev, b, df, c, stats, ssl_dev))
        atomic_json(out / "development-status.json", dict(state="running", completed_fits=results))
    candidates, chosen = select(results, base)
    requested = {r["tag"]: r for r in results if r["strength"] == 0}
    for winner in chosen.values():
        if winner:
            requested.update({r["tag"]: r for r in winner["seeds"]})
    atomic_json(out / "selection.json", dict(
        state="locked", baseline=base, candidates=candidates, selected=chosen,
        ordered_benchmark_heads=list(requested.values()), n_fits=len(results), criteria=CRITERIA,
        decision={name: name if c and c["better_than_ssl_j"] else "S" for name, c in chosen.items()},
        stats=stats, saved_run=str(run),
    ))
    atomic_json(out / "development-status.json", dict(state="completed", completed_fits=results))
    print("Locked selection.json", flush=True)


def low_fpr_points(y, score):
    if len(np.unique(y)) < 2:
        return {f"{p:g}": None for p in LOW_FPR}
    fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
    return {f"{p:g}": 1.0 - float(np.interp(p, fpr, tpr)) for p in LOW_FPR}


def summarize(y, score, tau):
    return dict(**endpoints(y, score, tau), fnr_at_fpr=low_fpr_points(y, score))


def save_predictions(path, arrays):
    fd, temp = tempfile.mkstemp(dir=path.parent, suffix=".npz")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def evaluate_split(run, out, split, selected):
    dest = out / "benchmarks" / split
    dest.mkdir(parents=True, exist_ok=False)
    missing = [str(path) for path in source_paths(run, split) if not path.is_file()]
    if missing:
        atomic_json(dest / "summary.json", dict(state=MISSING, missing=missing, split=split))
        return False
    rows, data = load_split(run, split)
    stats = selected["stats"]
    arrays = data.arrays(stats)
    u = arrays[0]
    groups = benchmark_groups(split, rows, data.y)
    predictions = dict(ids=np.array([r["id"] for r in rows]), labels=data.y.astype(np.uint8),
                       ssl_raw=data.ssl, ssl_normalized=u, specialist_valid=arrays[2].numpy())
    baseline = dict(tag="S", architecture="S", strength=None, seed=None, bound=0,
                    epoch=None, threshold=selected["baseline"]["threshold"])
    model_summaries = {}
    for spec in (baseline, *selected["ordered_benchmark_heads"]):
        tag, tau = spec["tag"], spec["threshold"]["value"]
        if tag == "S":
            score, delta = u, np.zeros(len(data.y), dtype=np.float32)
            fallback = partial = np.zeros(len(data.y), dtype=bool)
        else:
            net = restore(spec["checkpoint"], "cpu", stats)
            score, delta = residual_scores(net, arrays, "cpu")
            fallback, partial = classify_masks(data, spec["family"], stats["active"])
        if not np.isfinite(score).all() or np.any(delta[fallback] != 0) or np.any(np.abs(delta) > spec["bound"]):
            raise ValueError(f"{split}/{tag}: inconsistent bounded or missing-evidence scores")
        predictions[f"score__{tag}"] = score
        predictions[f"delta__{tag}"] = delta
        predictions[f"decision__{tag}"] = score >= tau
        model_summaries[tag] = dict(
            **summarize(data.y, score, tau), threshold=spec["threshold"],
            architecture=spec["architecture"], strength=spec["strength"], seed=spec["seed"],
            epoch=spec["epoch"], bound=spec["bound"],
            specialist_fallback=int(fallback.sum()), specialist_partial_or_missing=int(partial.sum()),
            abs_residual=abs_residual_by_class(data.y, delta, spec["bound"]),
            groups={field: {group: summarize(data.y[idx], score[idx], tau)
                            for group, idx in levels.items()} for field, levels in groups.items()},
        )
        print(f"{split} {tag} n={len(score)} EER={model_summaries[tag]['eer_percent']:.6f}", flush=True)
    save_predictions(dest / "predictions.npz", predictions)
    atomic_json(dest / "summary.json", dict(
        state="completed", split=split, historical_retest=True, requested=len(rows), models=model_summaries,
        manifest=str(source_paths(run, split)[0]), predictions=str(dest / "predictions.npz"),
    ))
    return True


def benchmark(run, out):
    selected = load_json(out / "selection.json")
    if selected["state"] != "locked" or selected["saved_run"] != str(run):
        raise ValueError("Benchmark requires the matching locked selection")
    complete = [evaluate_split(run, out, split, selected) for split in BENCHMARKS]
    if not all(complete):
        raise FileNotFoundError("One or more saved benchmarks were unavailable; see split summaries")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("develop", "benchmark"))
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.stage == "develop":
        args.out.mkdir(parents=True, exist_ok=False)
        develop(args.run, args.out)
    else:
        benchmark(args.run, args.out)


if __name__ == "__main__":
    main()
