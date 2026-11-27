"""Paired benchmark uncertainty from saved predictions with speaker resampling."""

import argparse
import json
from pathlib import Path

import numpy as np

from ontoresponse.common import atomic_json, read_jsonl
from ontoresponse.evaluation.metrics import _eer


class ScoreOrder:
    def __init__(self, y, score, groups):
        order = np.argsort(-score, kind="stable")
        self.y = y[order]
        self.group = groups[order]
        self.end = np.r_[np.flatnonzero(np.diff(score[order])), len(y) - 1]

    def eer(self, multiplicities):
        weight = multiplicities[self.group]
        fp = np.r_[0, np.cumsum(weight * (1 - self.y))[self.end]]
        tp = np.r_[0, np.cumsum(weight * self.y)[self.end]]
        if not fp[-1] or not tp[-1]:
            return np.nan
        fpr = fp / fp[-1]
        diff = fpr - (1 - tp / tp[-1])
        j = np.searchsorted(diff, 0)
        f = -diff[j - 1] / (diff[j] - diff[j - 1])
        return fpr[j - 1] + f * (fpr[j] - fpr[j - 1])


def compute(run, replicates):
    pairs = (
        ("F0", "S"),
        ("F1", "S"),
        ("R1", "S"),
        ("R1_tied", "S"),
        ("R1", "F1_match"),
    )
    for dest in sorted((run / "benchmarks").iterdir()):
        if (dest / "bootstrap.json").exists():
            continue
        summary = json.loads((dest / "summary.json").read_text())
        if not summary["full_coverage"]:
            continue
        manifest = read_jsonl(run / "manifests" / f"{dest.name}.jsonl")
        names = ["S", *summary["by_family"]]
        orders = {}
        y = np.array([r["label"] for r in manifest])
        speakers, groups = np.unique(
            [r["speaker_id"] for r in manifest], return_inverse=True
        )
        for family in names:
            path = dest / ("S.jsonl" if family == "S" else f"{family}-seed17.jsonl")
            pred = read_jsonl(path)
            if [r["id"] for r in pred] != [r["id"] for r in manifest]:
                raise ValueError("Bootstrap predictions are not paired")
            values = np.array([r["score"] for r in pred])
            order = ScoreOrder(y, values, groups)
            if not np.isclose(
                order.eer(np.ones(len(speakers), int)), _eer(y, values), atol=1e-12
            ):
                raise ValueError(
                    "Weighted rank implementation differs from repo metric"
                )
            orders[family] = order
        rng = np.random.default_rng(17)
        # One resampled speaker population is shared across all model scores.
        draws = rng.multinomial(
            len(speakers), np.full(len(speakers), 1 / len(speakers)), size=replicates
        )
        results = {
            k: 100 * np.array([order.eer(draw) for draw in draws])
            for k, order in orders.items()
        }
        estimates = {}
        for a, b in pairs:
            b = "F1" if b == "F1_match" and b not in orders else b
            if a not in orders:
                continue
            sample = results[a] - results[b]
            sample = sample[np.isfinite(sample)]
            estimates[f"{a}-{b}"] = dict(
                valid_replicates=len(sample),
                ci95_pp=np.quantile(sample, [0.025, 0.975]).tolist()
                if len(sample)
                else None,
            )
        atomic_json(
            dest / "bootstrap.json",
            dict(
                seed=17,
                replicates=replicates,
                cluster="official manifest speaker_id",
                groups=len(speakers),
                models="frozen specialists and seed 17 heads",
                estimates=estimates,
            ),
        )
        print(dest.name, len(speakers), estimates, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--replicates", type=int, default=500)
    a = p.parse_args()
    compute(a.run, a.replicates)
