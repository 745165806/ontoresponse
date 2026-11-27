"""Describe fixed SSL errors and select CPU-only plots without re-scoring any trial."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ontoresponse.common import atomic_json, read_jsonl

from .acoustic_features import plot_audio


def read_fixed_scores(source):
    prior = json.loads((source / "summary.json").read_text())
    inputs = prior["inputs"]
    manifest = {row["id"]: row for row in read_jsonl(inputs["manifest"])}
    records = {}
    for i, fold in enumerate(prior["folds"]):
        val = {
            row["id"]: row for row in read_jsonl(inputs[f"fold{i}"]) if row["role"] == "fusion_val"
        }
        saved = fold["results"]["S"]
        outcomes = Counter()
        for pred in read_jsonl(source / fold["predictions"]):
            if pred["model"] != "S":
                continue
            ident = pred["id"]
            row = manifest[ident]
            if (
                ident in records
                or val.pop(ident) != dict(row, role="fusion_val")
                or row["source"] != fold["val_source"]
                or pred["role"] != "fusion_val"
                or pred["label"] != row["label"]
                or pred["status"] != "scored"
                or pred["score_space"] != "raw_margin"
                or pred["threshold"] != saved["threshold"]
                or pred["threshold_space"] != saved["threshold_space"]
                or pred["predicted_label"] not in (0, 1)
                or not np.isfinite(pred["score"])
            ):
                raise ValueError(f"Saved fixed SSL result does not align for {ident}")
            outcomes[row["label"], pred["predicted_label"]] += 1
            records[ident] = {
                **row,
                "fold": i,
                "score": pred["score"],
                "threshold": pred["threshold"],
                "predicted_label": pred["predicted_label"],
                "threshold_space": pred["threshold_space"],
            }
        if (
            val
            or outcomes[0, 1] != saved["fp"]
            or outcomes[1, 0] != saved["fn"]
            or sum(outcomes.values()) != saved["n"]
        ):
            raise ValueError(f"Incomplete fixed SSL predictions in fold {i}")
    if len(records) != 1024 or records.keys() != manifest.keys():
        raise ValueError("Expected exactly 1,024 unique validation trials")
    return sorted(records.values(), key=lambda row: row["id"])


def summarize(part):
    for label in (0, 1):
        peers = np.sort([row["score"] for row in part if row["label"] != label])
        for row in part:
            if row["label"] != label:
                continue
            lo, hi = (
                peers.searchsorted(row["score"], side="left"),
                peers.searchsorted(row["score"], side="right"),
            )
            strict = lo if label == 0 else len(peers) - hi
            row["opposite_count"] = len(peers)
            row["strict_inversions"] = int(strict)
            row["cross_label_ties"] = int(hi - lo)
            row["r"] = (int(strict) + 0.5 * int(hi - lo)) / len(peers)
            row["error"] = ("FP" if label == 0 else "FN") if row["predicted_label"] != label else ""
    summary = {}
    for label, name in enumerate(("bonafide", "spoof")):
        group = [row for row in part if row["label"] == label]
        errors = [row for row in group if row["error"]]
        values = np.asarray([row["r"] for row in group])
        summary[name] = dict(
            n=len(group),
            errors=len(errors),
            errors_r0=sum(row["r"] == 0 for row in errors),
            errors_r_positive=sum(row["r"] > 0 for row in errors),
            n_r_positive=int(np.count_nonzero(values)),
            correct_r_positive=sum(row["r"] > 0 and not row["error"] for row in group),
            r_mean=float(values.mean()),
            r_quantiles=dict(
                zip(
                    ("min", "q25", "median", "q75", "p95", "p99", "max"),
                    np.quantile(values, [0, 0.25, 0.5, 0.75, 0.95, 0.99, 1]).tolist(),
                )
            ),
        )
    if summary["bonafide"]["r_mean"] != summary["spoof"]["r_mean"]:
        if not np.isclose(summary["bonafide"]["r_mean"], summary["spoof"]["r_mean"]):
            raise ValueError("The two ends of the rank pairs do not agree")
    return summary


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select_cases(part, rng):
    tops = [
        min((r for r in part if r["label"] == label), key=lambda r: (-r["r"], r["id"]))
        for label in (0, 1)
    ]
    chosen = [(row, "highest_r", None, "not_applicable") for row in tops]
    used = {r["id"] for r in tops}
    for label, top in enumerate(tops):
        field = "speaker_id" if label == 0 else "attack_id"
        eligible = [
            r for r in part if r["label"] == label and not r["error"] and r["id"] not in used
        ]
        key = top.get(field)
        matched = [
            r for r in eligible if key not in (None, "", "-", "unknown") and r.get(field) == key
        ]
        pool = matched or eligible
        if pool:
            row = sorted(pool, key=lambda r: r["id"])[rng.integers(len(pool))]
            chosen.append(
                (
                    row,
                    "correct_reference",
                    top["id"],
                    f"matched_{field}"
                    if matched
                    else f"fallback_same_source_label_no_{field}_match",
                )
            )
            used.add(row["id"])
    return chosen


def run(source, out):
    records = read_fixed_scores(source)
    out.mkdir(parents=True, exist_ok=False)
    summary, groups, cases = {}, defaultdict(Counter), []
    rng = np.random.default_rng(17)
    labels = ("bonafide", "spoof")
    for name in sorted({r["source"] for r in records}):
        part = [r for r in records if r["source"] == name]
        summary[name] = summarize(part)
        cases += select_cases(part, rng)
        for row in part:
            fields = ("speaker_id",) if row["label"] == 0 else ("attack_id", "vocoder")
            for key in fields:
                value = row.get(key)
                if value in (None, "", "-"):
                    value = "unknown"
                counts = groups[name, labels[row["label"]], key, value]
                counts["n"] += 1
                counts["errors"] += bool(row["error"])
    fields = (
        "id",
        "fold",
        "source",
        "source_group",
        "origin_id",
        "base_recording_id",
        "speaker_id",
        "attack_id",
        "vocoder",
        "label",
        "score",
        "threshold",
        "threshold_space",
        "predicted_label",
        "error",
        "opposite_count",
        "strict_inversions",
        "cross_label_ties",
        "r",
    )
    write_csv(out / "diagnostics.csv", [{key: row.get(key) for key in fields} for row in records])
    write_csv(
        out / "group_stats.csv",
        [
            dict(
                source=src,
                label=label,
                field=field,
                group=value,
                denominator=c["n"],
                errors=c["errors"],
                error_type="FP" if label == "bonafide" else "FN",
                error_rate=c["errors"] / c["n"],
            )
            for (src, label, field, value), c in sorted(groups.items())
        ],
    )
    atomic_json(
        out / "summary.json",
        {
            "input": str(source),
            "project_role": "development_exploration",
            "new_training": 0,
            "new_expert_inferences": 0,
            "new_gpu_tasks": 0,
            "by_source": summary,
        },
    )
    index = []
    for row, reason, related, match in cases:
        image = Path("figures") / f"{row['id']}.png"
        details = plot_audio(row["audio"], out / image, absolute_scale=True)
        index.append(
            dict(
                **row,
                selection=reason,
                related_highest_r_id=related,
                matching=match,
                image=str(image),
                audio_interval=details,
            )
        )
    atomic_json(out / "cases.json", dict(seed=17, cases=index))
    print(f"{len(records)} saved validation decisions analyzed, {len(index)} audio plots")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.output)
