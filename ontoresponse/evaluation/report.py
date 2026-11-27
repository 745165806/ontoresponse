from collections import Counter, defaultdict
from math import isfinite

import numpy as np

from ..common import unique
from .metrics import metrics, paired_bootstrap, paired_macro_bootstrap


def _at_or_above_threshold(row):
    space = row.get("threshold_space", "calibrated_probability")
    if space in ("calibrated_probability", "calibrated_probability_float32"):
        score_key = "p"
    elif space == "calibrated_logit_float64":
        score_key = "calibrated_logit"
    elif space == "raw_logit":
        score_key = "logit"
    else:
        raise ValueError(f"Unknown threshold_space {space!r} for row {row['id']!r}")

    for key in (score_key, "threshold"):
        value = row.get(key)
        if value is None:
            raise ValueError(f"Missing {key} for row {row['id']!r}")
        try:
            finite = isfinite(value)
        except (TypeError, OverflowError):
            finite = False
        if not finite:
            raise ValueError(f"Nonfinite or invalid {key} for row {row['id']!r}")
    return row[score_key] >= row["threshold"]


def summarize(rows):
    unique(rows)
    statuses = Counter(r["status"] for r in rows)
    scored = [r for r in rows if r["status"] == "scored"]
    decisions = {r["id"]: _at_or_above_threshold(r) for r in scored}
    result = {
        "N_requested": len(rows),
        "N_scored": len(scored),
        "N_failed": len(rows) - len(scored),
        "statuses": dict(statuses),
        "effective_subset_only": len(scored) != len(rows),
    }
    groups = defaultdict(list)
    for r in rows:
        groups[r["condition"]].append(r)
    conditions = {}
    for cond, requested in groups.items():
        part = [r for r in requested if r["status"] == "scored"]
        try:
            conditions[cond] = metrics(
                [r["label"] for r in part],
                [r["logit"] for r in part],
                [r["p"] for r in part],
                threshold=None,
            )
            pred = np.array([decisions[r["id"]] for r in part])
            y = np.array([r["label"] for r in part])
            conditions[cond].update(
                actual_fpr=float(pred[y == 0].mean()),
                actual_tpr=float(pred[y == 1].mean()),
            )
        except ValueError as e:
            conditions[cond] = {"status": "undefined", "error": str(e), "n": len(part)}
        conditions[cond].update(
            N_requested=len(requested), N_failed=len(requested) - len(part)
        )
    result["conditions"] = conditions
    unseen = [v.get("eer") for k, v in conditions.items() if k != "no_new_processing"]
    result["unseen_macro_eer"] = (
        float(np.mean(unseen)) if unseen and None not in unseen else None
    )
    result["no_new_processing"] = conditions.get("no_new_processing")
    # Conservative fixed-policy bounds count every failed request, by class.
    bounds = {}
    for y, name in ((0, "fpr"), (1, "tpr")):
        all_y = [r for r in rows if r.get("label") == y]
        valid = [r for r in scored if r.get("label") == y]
        positive = sum(decisions[r["id"]] for r in valid)
        missing = len(all_y) - len(valid)
        bounds[name] = (
            [positive / len(all_y), (positive + missing) / len(all_y)]
            if all_y
            else None
        )
    result["failure_policy_bounds"] = bounds
    return result


def paired_report(rows_a, rows_b, replicates=2000):
    unique(rows_a)
    unique(rows_b)
    a = {r["id"]: r for r in rows_a}
    b = {r["id"]: r for r in rows_b}
    if set(a) != set(b):
        raise ValueError("Requested ID sets differ")
    shared = []
    for ident, r in a.items():
        other = b[ident]
        if (r["label"], r["source_group"], r["condition"]) != (
            other["label"],
            other["source_group"],
            other["condition"],
        ):
            raise ValueError("Paired audit mismatch")
        if r["status"] == other["status"] == "scored":
            shared.append(ident)
    unseen = sorted({r["condition"] for r in rows_a} - {"no_new_processing"})
    per_condition = {}
    for condition in unseen or ["no_new_processing"]:
        ids = [i for i in shared if a[i]["condition"] == condition]
        labels = [a[i]["label"] for i in ids]
        if set(labels) != {0, 1}:
            per_condition[condition] = {
                "status": "undefined",
                "ci95": None,
                "N_common_scored": len(ids),
            }
            continue
        per_condition[condition] = paired_bootstrap(
            labels,
            [a[i]["logit"] for i in ids],
            [b[i]["logit"] for i in ids],
            [a[i]["source_group"] for i in ids],
            replicates=replicates,
        )
    macro = None
    if unseen and all(per_condition[c].get("status") != "undefined" for c in unseen):
        macro = paired_macro_bootstrap(
            [a[i]["label"] for i in shared],
            [a[i]["logit"] for i in shared],
            [b[i]["logit"] for i in shared],
            [a[i]["source_group"] for i in shared],
            [a[i]["condition"] for i in shared],
            replicates=replicates,
        )
    return {
        "N_common_scored": len(shared),
        "N_requested": len(a),
        "condition_bootstrap": per_condition,
        "primary_macro": macro,
    }
