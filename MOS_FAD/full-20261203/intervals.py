"""Paired speaker intervals without expanding a 1000 by number-of-recordings matrix."""

import argparse
import csv
import json

import numpy as np
from numba import njit
from common_full import DOMAIN, OUT, PARENT
from metrics_s import NAMES
from replay import roc
from train_s import write_csv


@njit
def ranking_draws(draws, group, labels, tie_end, counts):
    result = np.empty((len(draws), 2))
    for b in range(len(draws)):
        nr, nf = counts[b, :2]
        fp, tp, dr, df = 0, 0, 0, 0
        eer, fn1 = -1.0, -1.0
        for i in range(len(group)):
            w = draws[b, group[i]]
            if labels[i] == 0:
                dr += w
            else:
                df += w
            if not tie_end[i] or dr + df == 0:
                continue
            fp_new, tp_new = fp + dr, tp + df
            if eer < 0 and fp_new * nf + tp_new * nr >= nr * nf:
                mix = (nr * nf - fp * nf - tp * nr) / (dr * nf + df * nr)
                eer = (fp + mix * dr) / nr
            if fn1 < 0 and 100 * fp_new > nr:
                mix = (0.01 * nr - fp) / dr
                fn1 = 1 - (tp + mix * df) / nf
            if eer >= 0 and fn1 >= 0:
                break
            fp, tp, dr, df = fp_new, tp_new, 0, 0
        result[b, 0], result[b, 1] = 100 * eer, 100 * fn1
    return result


def model_draws(y, bona, group, draws, tau, base):
    real, fake, pred = y == 0, y == 1, -bona >= tau
    masks = [
        real,
        fake,
        real & pred,
        fake & ~pred,
        real & base & ~pred,
        real & ~base & pred,
        fake & ~base & pred,
        fake & base & ~pred,
    ]
    grouped = np.column_stack(
        [np.bincount(group[mask], minlength=draws.shape[1]) for mask in masks]
    )
    counts = draws @ grouped
    valid = (counts[:, 0] > 0) & (counts[:, 1] > 0)
    counts, draws = counts[valid], draws[valid]
    order = np.argsort(bona, kind="stable")
    end = np.r_[np.diff(bona[order]) != 0, True]
    ranking = ranking_draws(draws, group[order], y[order], end, counts)
    nr, nf, fp, fn, cfp, ifp, cfn, ifn = counts.T
    values = np.column_stack(
        [
            ranking,
            100 * fp / nr,
            100 * fn / nf,
            50 * (fp / nr + fn / nf),
            100 * cfp / nr,
            100 * ifp / nr,
            100 * cfn / nf,
            100 * ifn / nf,
        ]
    )
    sample = np.repeat(np.arange(len(y)), draws[0, group])
    np.testing.assert_allclose(
        values[0, :2], roc(y[sample], bona[sample]), atol=1e-10, rtol=0
    )
    return values


def main(domain):
    with np.load(OUT / f"{domain}-predictions.npz") as data:
        y, scores, speakers = data["label"], data["scores"], data["group"]
        tags = data["tags"].tolist()
    models = json.loads((PARENT / "S/locked.json").read_text())["models"]
    assert [r["tag"] for r in models] == tags
    with (OUT / f"{domain}-metrics.csv").open() as stream:
        points = {
            r["tag"]: np.array([float(r[m]) for m in NAMES])
            for r in csv.DictReader(stream)
        }
    names, group = np.unique(speakers, return_inverse=True)
    rng = np.random.default_rng(1717)
    samples = rng.integers(len(names), size=(1000, len(names)))
    draws = np.stack([np.bincount(s, minlength=len(names)) for s in samples])
    base = -scores[:, 0] >= models[0]["threshold_spoof"]
    stats = {}
    for idx, rec in enumerate(models):
        stats[rec["tag"]] = model_draws(
            y, scores[:, idx], group, draws, rec["threshold_spoof"], base
        )
    summary, paired = [], []
    for size in [1, 2]:
        arms = {}
        for arm in "ABCDE":
            keys = (
                ["A"] if arm == "A" else [f"{arm}-g{size}-s{s}" for s in [17, 29, 43]]
            )
            point = np.mean([points[k] for k in keys], axis=0)
            boot = np.mean([stats[k] for k in keys], axis=0)
            arms[arm] = point, boot
            append(summary, domain, size, arm, point, boot, len(y), len(names))
        for ref in "CEA":
            p, b = arms["D"]
            r, rb = arms[ref]
            append(paired, domain, size, "D-" + ref, p - r, b - rb, len(y), len(names))
    write_csv(OUT / f"{domain}-arms.csv", summary)
    write_csv(OUT / f"{domain}-paired.csv", paired)


def append(rows, domain, size, arm, point, boot, n, speakers):
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    for j, metric in enumerate(NAMES):
        rows.append(
            dict(
                domain=domain,
                size=size,
                arm=arm,
                metric=metric,
                value=point[j],
                lo=low[j],
                hi=high[j],
                n=n,
                speakers=speakers,
                draws=len(boot),
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=[d for d in DOMAIN if d != "df"])
    main(parser.parse_args().domain)
