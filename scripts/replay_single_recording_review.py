"""Rebuild review queues and their contrasts from the saved per-recording CSV."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def replay(folder):
    metrics = json.loads((folder / "metrics.json").read_text())
    lock = json.loads(Path("reports/ontology-dual-track/run-20261125-night/selected_models.json").read_text())
    taus = {r["tag"]: r["threshold"]["tau"] for r in lock["instances"]}
    checks = {}
    grouped = []
    for role, ref in metrics.items():
        with (folder / f"{role}.csv").open() as f:
            rows = list(csv.DictReader(f))
        n = ref["planned"]
        assert len(rows) == len({r["id"] for r in rows}) == n
        ids = [r["id"] for r in rows]
        score = np.array([float(r["ssl"]) for r in rows])
        other = np.array([float(r["C"]) for r in rows])
        y = np.array([int(r["label"]) for r in rows])
        side = score >= taus["S-native"]
        cside = other >= taus["C-17"]
        for tag, s, prediction in (("S-native", score, side), ("C-17", other, cside)):
            # Construct ROC directly from tied scores, independently of sklearn.
            _, bins = np.unique(-s, return_inverse=True)
            fp = np.r_[0, np.bincount(bins, weights=y == 0).cumsum()] / (y == 0).sum()
            tp = np.r_[0, np.bincount(bins, weights=y == 1).cumsum()] / (y == 1).sum()
            assert np.isclose(np.interp(0., fp + tp - 1, fp), ref["detectors"][tag]["eer"], rtol=0, atol=1e-12)
            assert np.isclose(1-np.interp(.01, fp, tp), ref["detectors"][tag]["fnr_at_fpr01"], rtol=0, atol=1e-12)
            assert int(sum(prediction & (y == 0))) == ref["detectors"][tag]["fp"]
            assert int(sum(~prediction & (y == 1))) == ref["detectors"][tag]["fn"]
        assert np.array_equal(side, [int(r["decision_ssl"]) for r in rows])
        assert np.array_equal(cside, [int(r["decision_C"]) for r in rows])
        groups, idx = np.unique([r["speaker"] for r in rows], return_inverse=True)
        wrong = y != side
        distance = abs(score - taus["S-native"])
        queues = {}
        for name in ("distance", "disagreement", "continuous_C"):
            ordered = []
            chosen = np.zeros(n, dtype=bool)
            for p in (0, 1):
                def key(i):
                    if name == "distance":
                        return distance[i], ids[i]
                    if name == "disagreement":
                        return side[i] == cside[i], distance[i], ids[i]
                    return (other[i] if p else -other[i]), ids[i]
                q = np.array(sorted(np.where(side == p)[0], key=key))
                ordered.append(q)
                chosen[q[:len(q)//10]] = True
            queues[name] = ordered
            assert np.array_equal(chosen, [int(r[name]) for r in rows])
            public = []
            for group in range(len(groups)):
                in_group = idx == group
                def count(mask):
                    return int((in_group & mask).sum())
                public.append(dict(role=role, group=group+1, policy=name, total=int(in_group.sum()),
                                   review=count(chosen), accepted=count(~chosen), errors_found=count(wrong & chosen),
                                   errors_accepted=count(wrong & ~chosen), fp_found=count(wrong & chosen & (y == 0)),
                                   fn_found=count(wrong & chosen & (y == 1)), real_accepted=count(~chosen & (y == 0)),
                                   real=count(y == 0), spoof_accepted=count(~chosen & (y == 1)), spoof=count(y == 1)))
            for k, value in ref["policies"][name].items():
                assert sum(r[k] for r in public) == value
            grouped.extend(public)
        # Expand the sampled speaker multiplicities into repeated recording indices;
        # repeated recordings occupy a slot per draw, including at the quota boundary.
        rng = np.random.default_rng(1717)
        contrasts = []
        for _ in range(2000):
            drawn = rng.choice(len(groups), len(groups), replace=True)
            mult = np.bincount(drawn, minlength=len(groups))[idx]
            found = {}
            for name, lists in queues.items():
                captured = 0
                for q in lists:
                    expanded = np.repeat(q, mult[q])
                    captured += wrong[expanded[:len(expanded)//10]].sum()
                found[name] = captured
            contrasts.append([(found["disagreement"]-found[k])*100/mult.sum() for k in ("distance","continuous_C")])
        ci = np.percentile(contrasts, [2.5,97.5], axis=0)
        assert np.allclose(ci.T, [ref["ci_per100"],ref["vs_continuous_ci"]], rtol=0, atol=1e-12)
        base = ref["policies"]["distance"]["errors_found"]
        delta = 100*(ref["policies"]["disagreement"]["errors_found"]-base)/n
        assert delta == ref["increment_per100"]
        # Permute the individual labels in identical blocks using a separate indexing implementation.
        blocks = [np.array_split(q,20) for q in queues["distance"]]
        rng = np.random.default_rng(1702)
        effects = []
        for _ in range(199):
            hits = 0
            for q, bins in zip(queues["distance"], blocks):
                shuffled = np.concatenate([(side[b] != cside[b])[rng.permutation(len(b))] for b in bins])
                ix = np.argsort(~shuffled, kind="stable")[:len(q)//10]
                hits += wrong[q[ix]].sum()
            effects.append(100*(hits-base)/n)
        assert np.isclose(np.mean(effects),ref["shuffle_mean"]) and np.percentile(effects,95) == ref["shuffle_p95"]
        checks[role] = dict(rows=n, speaker_groups=len(groups), queue_masks=3, bootstrap_draws=2000,
                            conditional_shuffles=199, detector_columns=2, passed=True)
    with (folder / "speaker-counts.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(grouped[0]))
        writer.writeheader()
        writer.writerows(grouped)
    (folder / "replay.json").write_text(json.dumps(checks,indent=2)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("reports/single-recording-review/run-20261202"))
    replay(parser.parse_args().out)
