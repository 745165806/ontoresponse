"""Fixed development selection and locked historical benchmark comparison."""

import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

from ontoresponse.common import Blocked, atomic_json, read_jsonl, write_jsonl
from scripts.acoustic_exploration.df_vcc_original import prepare as prepare_df
from scripts.round1_batch import pool_from_config, test_rows

from .fusion import (
    Data,
    Residual,
    auc_free_eer,
    fit_criterion,
    fit_one,
    fit_stats,
    initial_specs,
    residual_scores,
)
from .observations import PREVIOUS_DF, export, ssl_for, ssl_identity

EXPECTED = {
    "train": 25380,
    "dev": 24844,
    "asv2019_eval": 71237,
    "inthewild": 31779,
    "asv2021_la": 148176,
}
HISTORICAL = Path("reports/rawnet2-three-domain-20261120")
SEEDS = (17, 29, 43)
CONTROL_KEYS = {
    "asv2019_eval": ("attack", "algorithm_exposure"),
    "asv2021_la": ("condition", "transmission", "attack"),
    "inthewild": ("source_group",),
}


def manifests(out, cfg, *, benchmark=None):
    target = out / "manifests"
    target.mkdir(exist_ok=True)
    if benchmark:
        m = test_rows(cfg, benchmark)
        if benchmark == "asv2019_eval":
            for r in m:
                a = r["attack"]
                r["algorithm_exposure"] = (
                    "bonafide"
                    if r["label"] == 0
                    else "known_A16_A19"
                    if a in {"A16", "A19"}
                    else "unseen"
                )
        if len(m) != EXPECTED[benchmark]:
            raise ValueError(f"Official full protocol size mismatch: {benchmark}")
        write_jsonl(target / f"{benchmark}.jsonl", m)
        return m
    r = pool_from_config(cfg)
    root = Path(cfg["data"]["asv2019"]) / "ASVspoof2019_LA_cm_protocols"
    for split, ext in (("train", "trn"), ("dev", "trl")):
        protocols = {
            parts[1]: parts
            for parts in (
                line.split()
                for line in (root / f"ASVspoof2019.LA.cm.{split}.{ext}.txt")
                .read_text()
                .splitlines()
            )
        }
        group = [
            dict(
                i,
                attack=protocols[i["id"]][3],
                role="fusion_train" if split == "train" else "development_check",
            )
            for i in r
            if i["official_split"] == split
        ]
        expected = (2580, 22800) if split == "train" else (2548, 22296)
        if (
            len(group) != EXPECTED[split]
            or tuple(sum(i["label"] == y for i in group) for y in (0, 1)) != expected
        ):
            raise ValueError("Official train/dev count differs")
        dest = target / f"{split}.jsonl"
        if dest.exists():
            if read_jsonl(dest) != group:
                raise ValueError(f"Existing {split} manifest drift")
        else:
            write_jsonl(dest, group)
    dest = target / "df"
    dest.mkdir(exist_ok=True)
    path = target / "df_selection.jsonl"
    if path.exists():
        return
    local = yaml.safe_load(Path("configs/local.yaml").read_text())
    prepare_df(
        dest,
        local["data"],
        cfg["batch"]["source_map"],
        retain_manifest=PREVIOUS_DF / "manifest.jsonl",
    )
    selected = read_jsonl(dest / "manifest.jsonl")
    if len(selected) > 8192:
        raise ValueError("DF selection size above budget")
    write_jsonl(path, [dict(r, role="development_selection") for r in selected])
    print(
        "DF retained/expanded",
        1024,
        len(selected),
        dict(Counter((r["source"], r["label"]) for r in selected)),
        flush=True,
    )


def budget(out):
    # Absolute cutoff shared by both GPU phases, with an optional earlier caller limit.
    deadline = float(os.environ.get("ARTIFACT_DEADLINE_EPOCH", "inf"))
    if time.time() >= deadline:
        raise Blocked(
            "Hard wall/GPU deadline reached, keep completed atomic parts and checkpoints"
        )
    if sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) >= 10_000_000_000:
        raise Blocked("10 GB experiment output limit reached")


def by_role(out, cfg, workers, device):
    full_ssl = {}
    for split in ("train", "dev"):
        rows = read_jsonl(out / "manifests" / f"{split}.jsonl")
        full_ssl[split] = ssl_for(rows, split, cfg, device)
        scores, errors = full_ssl[split]
        if len(scores) != len(rows):
            atomic_json(
                out / f"ssl-{split}-missing.json",
                {
                    r["id"]: errors.get(r["id"], "missing original score")
                    for r in rows
                    if r["id"] not in scores
                },
            )
            raise Blocked(f"Full official {split} original SSL scores unavailable")
        atomic_json(
            out / f"ssl-{split}-original.json",
            dict(
                n=len(rows),
                eer_percent=auc_free_eer(
                    np.array([r["label"] for r in rows]),
                    np.array([scores[r["id"]][0] for r in rows]),
                ),
                provenance=dict(Counter(source for _, source in scores.values())),
            ),
        )
    for split in ("train", "dev", "df_selection"):
        rows = read_jsonl(out / "manifests" / f"{split}.jsonl")
        yield Data.read(
            rows,
            export(
                out,
                split,
                rows,
                cfg,
                workers,
                device,
                lambda: budget(out),
                ssl_prepared=full_ssl.get(split),
            ),
        )


def choose_workpoint(y, s):
    valid = np.isfinite(s)
    if not valid.all():
        raise ValueError("Cannot use incomplete DF as the threshold reference")
    real = np.sort(s[y == 0])
    allow = len(real) // 100
    value = float(np.nextafter(real[-allow - 1], np.inf))
    return dict(
        value=value,
        space="raw_residual_logit",
        n_bonafide=len(real),
        fpr=float((real >= value).mean()),
        target_fpr=0.01,
    )


def with_seed(spec, seed):
    return dict(spec, seed=seed, tag=spec["tag"].rsplit("-seed", 1)[0] + f"-seed{seed}")


def develop(out, cfg, workers, device):
    if not (out / "controlled-summary.json").is_file():
        raise Blocked(
            "Specialist operation training and held-out controls are required"
        )
    train, dev, df = by_role(out, cfg, workers, device)
    stats = fit_stats(train)
    atomic_json(out / "normalization.json", stats)
    base = {}
    for name, d in (("train", train), ("dev", dev), ("df_selection", df)):
        base[name] = dict(
            n=len(d.y),
            valid=int(np.isfinite(d.ssl).sum()),
            raw_margin_eer_percent=auc_free_eer(d.y, d.ssl),
        )
    base["df_by_source"] = {
        s: auc_free_eer(df.y[df.source == s], df.ssl[df.source == s])
        for s in ("vcc2018", "vcc2020")
    }
    atomic_json(out / "ssl-original-development.json", base)
    print("Full development SSL baseline", base, flush=True)

    # The low-dimensional heads use CPU, leaving the single GPU for acoustic evidence.
    fit_device = "cpu"

    def fit(spec):
        return fit_one(
            out, spec, train, dev, df, stats, fit_device, lambda: budget(out)
        )

    declared = initial_specs()
    atomic_json(
        out / "search-design.json",
        dict(
            initial=declared,
            selection=[
                "full2019dev_eer_delta_pp<=0.10",
                "df_macro_eer",
                "df_worst_eer",
                "df_class_balanced_bce",
                "parameters",
                "bound",
            ],
            optimizer=dict(
                lr=0.001,
                weight_decay=0.001,
                dropout=0.1,
                batch_size=512,
                early_stop=5,
                max_epochs=30,
            ),
            tuning_seed=17,
            fit_limit=32,
        ),
    )
    search = [fit(s) for s in declared]
    selected = {
        k: min((r for r in search if r["family"] == k), key=fit_criterion)
        for k in ("F0", "F1", "R1")
    }
    # Optional configurations are omitted to prioritize complete benchmark coverage.
    match = min(
        (
            r
            for r in search
            if r["family"] == "F1" and r["reference_width"] == selected["R1"]["width"]
        ),
        key=fit_criterion,
    )
    if match["tag"] != selected["F1"]["tag"]:
        selected["F1_match"] = match
    spec_by_tag = {s["tag"]: s for s in declared}
    tied = dict(
        spec_by_tag[selected["R1"]["tag"]],
        family="R1_tied",
        tag=selected["R1"]["tag"].replace("R1-", "R1_tied-", 1),
    )
    models = {}
    fit_tags = set(r["tag"] for r in search)
    for k, best in selected.items():
        spec = spec_by_tag[best["tag"]]
        models[k] = [best]
        for seed in (29, 43):
            next_spec = with_seed(spec, seed)
            models[k].append(fit(next_spec))
            fit_tags.add(next_spec["tag"])
    models["R1_tied"] = [fit(with_seed(tied, seed)) for seed in SEEDS]
    fit_tags.update(x["tag"] for x in models["R1_tied"])
    if len(fit_tags) > 32:
        raise ValueError("Too many completed fusion fits")
    arrays = df.arrays(stats)
    locked = dict(
        stats=stats,
        view=["original", "mp3_64"],
        ssl_identity=ssl_identity(),
        selection="development_only",
        baseline=choose_workpoint(df.y, arrays[0]),
        n_fits=len(fit_tags),
        models={},
        specialist_checkpoints=[str(out / f"{k}.pt") for k in ("oversmooth", "phase")],
    )
    for family, selected_runs in models.items():
        locked["models"][family] = []
        for r in selected_runs:
            path = out / "fits" / r["tag"] / "model.pt"
            model = restore(path, "cpu", stats)
            score, _ = residual_scores(model, arrays, "cpu")
            locked["models"][family].append(
                dict(**r, checkpoint=str(path), threshold=choose_workpoint(df.y, score))
            )
    atomic_json(
        out / "selection-results.json",
        dict(
            initial=search,
            finalists=models,
            additional_search=[],
            reason="preserve complete benchmark budget",
        ),
    )
    atomic_json(out / "final-config.json", locked)


def restore(path, device, stats):
    cp = torch.load(path, map_location=device, weights_only=True)
    if cp["stats"] != stats:
        raise ValueError("Checkpoint normalization differs from final config")
    spec = cp["spec"]
    model = Residual(spec["family"], spec["width"], spec["bound"]).to(device)
    model.load_state_dict(cp["state"])
    return model.eval()


def endpoints(y, s, t):
    ok = np.isfinite(s)
    genuine = y[ok] == 0
    spoof = y[ok] == 1
    score = s[ok]
    fp = int((score[genuine] >= t).sum())
    fn = int((score[spoof] < t).sum())
    return dict(
        requested=len(y),
        valid=int(ok.sum()),
        complete=bool(ok.all()),
        n_bonafide=int(genuine.sum()),
        n_spoof=int(spoof.sum()),
        eer_percent=auc_free_eer(y, s),
        fixed_fpr=fp / int(genuine.sum()) if genuine.any() else None,
        fixed_fnr=fn / int(spoof.sum()) if spoof.any() else None,
        fp=fp,
        fn=fn,
    )


def classify_masks(batch, family, active):
    valid = batch.valid & np.array(active)[None, :, None]
    if family == "F0":
        view = valid[:, :, 0]
    else:
        view = valid.reshape(-1, 4)
    return view.sum(1) == 0, ~view.all(1)


def benchmark_groups(split, rows, y):
    grouped = {}
    for key in CONTROL_KEYS[split]:
        by = defaultdict(list)
        for j, r in enumerate(rows):
            value = r.get(key, "unknown")
            by[value].append(j)
        grouped[key] = by
    if split == "asv2019_eval":
        # Known/unseen algorithm EER needs the common bonafide population.
        by = grouped["algorithm_exposure"]
        bona = by.pop("bonafide")
        for name in by:
            by[name] = bona + by[name]
    if "attack" in grouped:
        # For each spoof system, give EER against the benchmark's common bona fide population.
        bona = np.flatnonzero(y == 0).tolist()
        by = grouped["attack"]
        for name, indices in list(by.items()):
            spoof = [i for i in indices if y[i] == 1]
            if spoof:
                by[name] = bona + spoof
    return grouped


def benchmark(out, split, cfg, workers, device):
    frozen = out / "final-config.json"
    if not frozen.is_file():
        raise Blocked("Final comparison requires completed development selection")
    lock = json.loads(frozen.read_text())
    if lock["ssl_identity"] != ssl_identity():
        raise ValueError("Fixed SSL identity drift")
    dest = out / "benchmarks" / split
    dest.mkdir(parents=True, exist_ok=True)
    rows = manifests(out, cfg, benchmark=split)
    obs = export(out, split, rows, cfg, workers, device, lambda: budget(out))
    data = Data.read(rows, obs)
    stats = lock["stats"]
    arrays = data.arrays(stats)
    u = arrays[0]
    runs = [("S", None, None, u, None, lock["baseline"]["value"])]
    for family, specs in lock["models"].items():
        for e in specs:
            model = restore(e["checkpoint"], "cpu", stats)
            z, residual = residual_scores(model, arrays, "cpu")
            runs.append((family, e["seed"], e, z, residual, e["threshold"]["value"]))
    grouped = benchmark_groups(split, rows, data.y)
    summary = {}
    for family, seed, spec, scores, residual, cutoff in runs:
        tag = family if seed is None else f"{family}-seed{seed}"
        aa = endpoints(data.y, scores, cutoff)
        aa["threshold"] = cutoff
        aa["threshold_space"] = "raw_residual_logit"
        fallback, partial = classify_masks(data, family, stats["active"])
        if residual is None:
            fallback = np.zeros(len(rows), bool)
            partial = np.zeros(len(rows), bool)
            residual = np.zeros(len(rows))
        if np.any(residual[fallback] != 0):
            raise ValueError(f"{tag} failed exact SSL fallback")
        aa.update(
            specialist_fallback=int(fallback.sum()),
            specialist_partial_or_missing=int(partial.sum()),
            fallback_fraction=float(fallback.mean()),
            parameters=spec["parameters"] if spec else 0,
        )
        aa["groups"] = {
            k: {
                name: endpoints(data.y[i], scores[i], cutoff)
                for name, i in groups.items()
            }
            for k, groups in grouped.items()
        }
        summary[tag] = aa
        path = dest / f"{tag}.jsonl"

        def prediction_rows():
            for i, (r, o) in enumerate(zip(rows, obs, strict=True)):
                good = np.isfinite(scores[i])
                yield dict(
                    id=r["id"],
                    label=r["label"],
                    source_group=r["source_group"],
                    model=family,
                    seed=seed,
                    ssl_raw=o["ssl_raw"],
                    ssl_normalized=float(u[i]) if np.isfinite(u[i]) else None,
                    residual=float(residual[i]) if good else None,
                    score=float(scores[i]) if good else None,
                    status="scored" if good else "missing_ssl",
                    specialist_valid=o["valid"],
                    ssl_fallback=bool(fallback[i]),
                    threshold=cutoff,
                    threshold_space="raw_residual_logit",
                    predicted_label=int(scores[i] >= cutoff) if good else None,
                )

        if not path.is_file():
            write_jsonl(path, prediction_rows())
        print(split, tag, aa["valid"], aa["eer_percent"], flush=True)
    historical = HISTORICAL / split / "predictions.jsonl"
    ref = read_jsonl(historical)
    lookup = {r["id"]: r for r in ref}
    if len(ref) == len(lookup) == len(rows) and all(
        r["id"] in lookup and lookup[r["id"]]["label"] == r["label"] for r in rows
    ):
        ex = {}
        for field in ref[0]:
            if field in ("aasist_margin", "rawnet2_margin") or field.startswith(
                ("response_mlp_seed", "typed_response_seed")
            ):
                s = np.array([lookup[r["id"]][field] for r in rows], dtype=float)
                ex[field] = dict(
                    coverage=int(np.isfinite(s).sum()),
                    eer_percent=auc_free_eer(data.y, s),
                )
        atomic_json(
            dest / "historical-reference.json", dict(source=str(historical), results=ex)
        )
    by_family = {}
    for k in lock["models"]:
        vals = [summary[f"{k}-seed{seed}"]["eer_percent"] for seed in SEEDS]
        if all(v is not None for v in vals):
            by_family[k] = dict(
                seeds=list(SEEDS),
                eer_percent=vals,
                mean=float(np.mean(vals)),
                sample_sd=float(np.std(vals, ddof=1)),
            )
    atomic_json(
        dest / "summary.json",
        dict(
            dataset=split,
            requested=len(rows),
            full_coverage=all(a["complete"] for a in summary.values()),
            historical_retest=True,
            models=summary,
            by_family=by_family,
        ),
    )


def execute(args, cfg):
    out = args.output
    if args.stage == "manifests":
        manifests(out, cfg)
    elif args.stage == "develop":
        develop(out, cfg, args.workers, args.device)
    elif args.stage == "benchmark":
        benchmark(out, args.dataset, cfg, args.workers, args.device)
