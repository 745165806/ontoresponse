"""Summarize the prespecified linear screen from its saved development observations."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import roc_curve

from ontoresponse.common import atomic_json, read_jsonl, write_jsonl
from ontoresponse.data.prepare import validate_splits
from ontoresponse.evaluation.metrics import metrics

from .acoustic_features import plot_audio
from .prepare import ROOT
from .screen_features import aligned


def write_table(name, records):
    with (ROOT / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def distribution(values, prefix):
    if not len(values):
        return {prefix + k: None for k in ("_q25", "_median", "_q75", "_iqr")}
    a, b, c = np.percentile(values, [25, 50, 75])
    return dict(
        zip((prefix + k for k in ("_q25", "_median", "_q75", "_iqr")), [a, b, c, c - a])
    )


def diagnostics(rows, scores, valid, experts, probes):
    table = []
    for group in ["all_unique", *sorted({r["source_group"] for r in rows})]:
        for label in (0, 1):
            select = np.array(
                [
                    r["label"] == label and group in ("all_unique", r["source_group"])
                    for r in rows
                ]
            )
            for e, name in enumerate(experts):
                for p, probe in enumerate(probes[1:], 1):
                    ok = select & valid[:, e, 0] & valid[:, e, p]
                    s0, sk = scores[ok, e, 0], scores[ok, e, p]
                    table.append(
                        dict(
                            source_group=group,
                            label=label,
                            expert=name,
                            probe=probe,
                            requested=int(select.sum()),
                            valid_pairs=int(ok.sum()),
                            **distribution(s0, "original"),
                            **distribution(sk - s0, "delta"),
                        )
                    )
    write_table("responses.csv", table)


def figures(rows, br, acoustic, ai, scores, experts):
    train = [r for r in br if r["role"] == "fusion_train"]
    fpr, tpr, threshold = roc_curve(
        [r["label"] for r in train],
        [r["logit"] for r in train],
        drop_intermediate=False,
    )
    op = float(threshold[np.argmin(np.abs(fpr + tpr - 1))])
    val = {r["id"]: r for r in br if r["role"] == "fusion_val"}
    selected = {}
    rng = np.random.default_rng(17)
    real = sorted(r["id"] for r in rows if r["id"] in val and not r["label"])
    for ident in rng.choice(real, min(3, len(real)), replace=False):
        selected[str(ident)] = ["fixed"]
    attacks = sorted({r["attack_id"] for r in rows if r["id"] in val and r["label"]})
    for attack in rng.choice(attacks, min(3, len(attacks)), replace=False):
        ids = sorted(
            r["id"]
            for r in rows
            if r["id"] in val and r["attack_id"] == attack and r["label"]
        )
        selected[str(rng.choice(ids))] = ["fixed"]
    errors = {}
    for y, name in ((0, "false_positive"), (1, "false_negative")):
        ids = sorted(
            i
            for i, r in val.items()
            if r["label"] == y and (r["logit"] >= op) != bool(y)
        )
        errors[name] = len(ids)
        for ident in ids[:3]:
            selected.setdefault(ident, []).append(name)
    known = yaml.safe_load(Path("configs/probes.yaml").read_text())["probes"]
    cases = []
    for i, r in enumerate(rows):
        ident = r["id"]
        if ident not in selected:
            continue
        path = ROOT / "figures" / f"{ident}.png"
        plot_audio(r["audio"], path)
        features = {
            str(k): float(v) if ok else None
            for k, v, ok, g in zip(
                acoustic["names"],
                acoustic["values"][ai[i]],
                acoustic["valid"][ai[i]],
                acoustic["groups"],
            )
            if g in ("spectral", "temporal")
        }
        cases.append(
            dict(
                id=ident,
                reasons=selected[ident],
                role=r["role"],
                label=r["label"],
                attack_id=r["attack_id"],
                image=str(path.relative_to(ROOT)),
                direct_measurement=features,
                model_prediction=dict(
                    B_R_logit=val[ident]["logit"],
                    B_R_case_threshold=op,
                    predicted_label=int(val[ident]["logit"] >= op),
                    expert_raw_margin=dict(zip(experts, scores[i, :, 0].tolist())),
                ),
                known_operation=dict(
                    plotted_view="original",
                    paired_probe_delta_scores={
                        name: dict(
                            zip(
                                [p["id"] for p in known],
                                (scores[i, e, 1:] - scores[i, e, 0]).tolist(),
                            )
                        )
                        for e, name in enumerate(experts)
                    },
                ),
                candidate_explanation="频带能量和分数变化也可能受说话人、原始带宽或编码影响。单条观测无法区分这些来源。",
            )
        )
    atomic_json(
        ROOT / "figures/index.json",
        dict(
            seed=17,
            fixed_rule="fold0 val; exactly 3 random bona fide; 3 randomly drawn distinct attack IDs, one random spoof each; sorted candidates",
            case_rule="first 3 FP and FN by ID; training ROC threshold minimizing abs(FPR-FNR), first tie, >= spoof; development illustrations only",
            known_probes=known,
            train_threshold=op,
            validation_errors=errors,
            cases=cases,
        ),
    )
    return len(cases), errors


def main():
    folds = [read_jsonl(ROOT / f"fold{f}.jsonl") for f in (0, 1)]
    rows = folds[0]
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)) == len({r["origin_id"] for r in rows}) <= 1024
    for a, b in zip(*folds, strict=True):
        assert a["role"] != b["role"] and dict(a, role=b["role"]) == b
    evidence, ei = aligned(ROOT / "evidence_raw.npz", ids)
    acoustic, ai = aligned(ROOT / "acoustic.npz", ids)
    experts, probes = evidence["expert_ids"].tolist(), evidence["probe_ids"].tolist()
    scores, valid = evidence["scores"][ei].astype(float), evidence["valid"][ei]
    selected = np.isin(acoustic["groups"], ["spectral", "temporal"])
    av = acoustic["valid"][ai][:, selected]
    assert selected.sum() == 16
    recs = {r["id"]: r for r in json.loads(str(acoustic["metadata"]))["records"]}
    for r in recs.values():
        if r["status"] == "valid":
            d = r["audio_decode"]
            assert d["project_reader_reused"] and d["samplerate"] == 16000
            assert r["crop_start"] == 0 and r["crop_stop"] == min(d["frames"], 64600)
    diagnostics(rows, scores, valid, experts, probes)
    fixed = []
    estimates = []
    report = {}
    for f, manifest in enumerate(folds):
        folder = ROOT / f"screen_fold{f}"
        summary = json.loads((folder / "summary.json").read_text())
        preds = read_jsonl(folder / "predictions.jsonl")
        assert len(preds) == 4 * len(ids)
        train = np.array([r["role"] == "fusion_train" for r in manifest])
        roles = validate_splits(manifest)
        for role, group in roles.items():
            ix = np.array([r["role"] == role for r in manifest])
            relevant = [r for r in manifest if r["role"] == role]
            group.update(
                source_group=relevant[0]["source_group"],
                attacks=dict(Counter(r["attack_id"] for r in relevant)),
                splits=dict(Counter(r["official_split"] for r in relevant)),
                acoustic_missing_cells=int((~av[ix]).sum()),
                expert_missing_views=int((~valid[ix]).sum()),
                acoustic_missing_by_dimension=dict(
                    zip(acoustic["names"][selected].tolist(), (~av[ix]).sum(0).tolist())
                ),
            )
        with np.load(folder / "linear_models.npz") as state:
            assert set(state["train_ids"]) == set(np.array(ids)[train])
            val_ids = set(state["val_ids"])
            assert val_ids == set(np.array(ids)[~train])
            for e, name in enumerate(experts):
                ix = ~train & valid[:, e, 0]
                for i in np.flatnonzero(~train):
                    fixed.append(
                        dict(
                            fold=f,
                            id=ids[i],
                            label=manifest[i]["label"],
                            expert=name,
                            raw_margin=float(scores[i, e, 0])
                            if valid[i, e, 0]
                            else None,
                            status="scored" if valid[i, e, 0] else "missing",
                        )
                    )
                y = [manifest[i]["label"] for i in np.flatnonzero(ix)]
                eer = 100 * metrics(y, scores[ix, e, 0])["eer"]
                assert np.isclose(eer, summary["frozen_experts"][name]["eer_percent"])
                estimates.append(
                    dict(
                        fold=f,
                        model=name,
                        eer_percent=eer,
                        bce=None,
                        requested=len(val_ids),
                        observed=len(y),
                        iterations=0,
                        parameters_fitted=0,
                        stop_reason="frozen",
                    )
                )
            for name, result in summary["arms"].items():
                validation = [
                    r for r in preds if r["model"] == name and r["role"] == "fusion_val"
                ]
                assert (
                    len(validation) == len(val_ids)
                    and {r["id"] for r in validation} == val_ids
                )
                y = np.array([r["label"] for r in validation])
                z = np.array([r["logit"] for r in validation])
                bce = float(np.mean(np.logaddexp(0, z) - y * z))
                eer = 100 * metrics(y, z)["eer"]
                assert np.isclose(eer, result["val"]["eer_percent"]) and np.isclose(
                    bce, result["val"]["nll_uncalibrated"]
                )
                assert result["converged"]
                estimates.append(
                    dict(
                        fold=f,
                        model=name,
                        eer_percent=eer,
                        bce=bce,
                        requested=len(val_ids),
                        observed=len(z),
                        iterations=result["iterations"],
                        parameters_fitted=state[name + "_coef"].size + 1,
                        stop_reason="converged",
                    )
                )
        report[f"fold{f}"] = dict(
            roles=roles,
            delta_eer_pp={
                a + "-" + b: summary["arms"][a]["val"]["eer_percent"]
                - summary["arms"][b]["val"]["eer_percent"]
                for a, b in (("B_A", "B"), ("B_R_A", "B_R"))
            },
        )
        if f == 0:
            br = [r for r in preds if r["model"] == "B_R"]
    write_table("results.csv", estimates)
    write_jsonl(ROOT / "frozen_predictions.jsonl", fixed)
    n, errors = figures(rows, br, acoustic, ai, scores, experts)
    atomic_json(
        ROOT / "summary.json",
        dict(
            **report,
            figures=n,
            case_errors=errors,
            acoustic_shorter_than_crop=sum(
                r.get("original_samples", 64600) < 64600 for r in recs.values()
            ),
            missing_acoustic_ids=[ids[i] for i in np.flatnonzero(~av.all(1))],
            decoder_counts=dict(
                Counter(
                    r.get("audio_decode", {}).get("reader", "failed")
                    for r in recs.values()
                )
            ),
            results=estimates,
        ),
    )
    print(
        "Verified both folds,",
        len(estimates),
        "validation estimates,",
        n,
        "figures",
        errors,
    )


if __name__ == "__main__":
    main()
