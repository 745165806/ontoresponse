"""Evaluate frozen recording-level disagreement at a fixed review workload."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve

from ontoresponse.evaluation.metrics import _eer


BASE = Path("reports/ontology-dual-track/run-20261125-night")
DATA = Path("reports/acoustic-concept-full/run-20261125-094936/manifests")
DEST = Path("reports/single-recording-review/run-20261202")
ROLES = {"history_itw": 31779, "history19": 71237}
TAGS = ("S-native", "C-17")


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def read_rows(role):
    with (DATA / f"{role}.jsonl").open() as stream:
        return [json.loads(line) for line in stream]


def registry():
    items = json.loads((BASE / "selected_models.json").read_text())["instances"]
    chosen = [next(r for r in items if r["tag"] == tag) for tag in TAGS]
    for r in chosen:
        assert r["threshold"]["comparison"] == ">=" and r["threshold"]["threshold_space"] == "raw_logit"
        assert Path(r["checkpoint"]).is_file()
    return chosen


def fields(rows):
    return tuple(np.array([r[k] for r in rows]) for k in ("id", "label", "speaker_id"))


def orders(ids, score, other, tau, other_tau):
    side = score >= tau
    distance = abs(score - tau)
    dispute = side != (other >= other_tau)
    ranked = {"distance": [], "disagreement": [], "continuous_C": []}
    for predicted in (False, True):
        ix = np.flatnonzero(side == predicted)
        near = ix[np.lexsort((ids[ix], distance[ix]))]
        ranked["distance"].append(near)
        ranked["disagreement"].append(np.r_[near[dispute[near]], near[~dispute[near]]])
        opposition = other[ix] if predicted else -other[ix]
        ranked["continuous_C"].append(ix[np.lexsort((ids[ix], opposition))])
    return ranked, dispute, side


def review_mask(lists, n):
    review = np.zeros(n, dtype=bool)
    for ordered in lists:
        review[ordered[:len(ordered) // 10]] = True
    return review


def policy_counts(y, side, review):
    accepted = ~review
    wrong = side != y
    return dict(total=len(y), review=int(review.sum()), accepted=int(accepted.sum()),
                errors_found=int((wrong & review).sum()), errors_accepted=int((wrong & accepted).sum()),
                fp_found=int((review & wrong & (y == 0)).sum()), fn_found=int((review & wrong & (y == 1)).sum()),
                real_accepted=int((accepted & (y == 0)).sum()), real=int((y == 0).sum()),
                spoof_accepted=int((accepted & (y == 1)).sum()), spoof=int((y == 1).sum()))


def detector(y, score, tau):
    pred = score >= tau
    fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
    return dict(tau=tau, eer=_eer(y, score), fnr_at_fpr01=1 - np.interp(.01, fpr, tpr),
                fp=int((pred & (y == 0)).sum()), real=int((y == 0).sum()),
                fn=int((~pred & (y == 1)).sum()), spoof=int((y == 1).sum()))


def bootstrap(speakers, errors, ranks):
    groups, code = np.unique(speakers, return_inverse=True)
    rng = np.random.default_rng(1717)
    names = ("distance", "disagreement", "continuous_C")
    queues = {name: [(code[ix], errors[ix]) for ix in ranks[name]] for name in names}
    deltas = []
    for sample in rng.integers(len(groups), size=(2000, len(groups))):
        multiplicity = np.bincount(sample, minlength=len(groups))
        found = {}
        for name in names:
            total = count = 0
            for ordered_groups, wrong in queues[name]:
                weights = multiplicity[ordered_groups]
                cumulative = weights.cumsum()
                if not len(cumulative):
                    continue
                total += cumulative[-1]
                quota = cumulative[-1] // 10
                if quota:
                    boundary = np.searchsorted(cumulative, quota, side="left")
                    count += weights[:boundary] @ wrong[:boundary]
                    count += (quota - (cumulative[boundary] - weights[boundary])) * wrong[boundary]
            found[name] = count
        deltas.append([100 * (found["disagreement"] - found[k]) / total for k in ("distance", "continuous_C")])
    return np.asarray(deltas)


def shuffle_test(ordered, dispute, error, baseline):
    rng = np.random.default_rng(1702)
    blocks = [np.array_split(ix, 20) for ix in ordered]
    trials = []
    for _ in range(199):
        shuffled = dispute.copy()
        for side_blocks in blocks:
            for block in side_blocks:
                shuffled[block] = rng.permutation(dispute[block])
        found = 0
        for ix in ordered:
            queue = np.r_[ix[shuffled[ix]], ix[~shuffled[ix]]]
            found += error[queue[:len(ix) // 10]].sum()
        trials.append(100 * (found - baseline) / len(error))
    return np.array(trials)


def preflight(dest):
    rows = read_rows("dev19")
    ids, y, _ = fields(rows)
    excluded = set(json.loads((DATA / "overlap.json").read_text())["dev19"]["matched_ids"])
    clean = np.array([i not in excluded for i in ids])
    assert (len(rows), clean.sum(), ((y == 0) & clean).sum()) == (24844, 16483, 1505)
    sreg, creg = registry()
    with np.load(BASE / "native/dev19.npz") as native, np.load(Path(creg["checkpoint"]).with_name("dev.npz")) as other:
        assert np.array_equal(native["ids"], ids)
        a, b = native["margin"].astype(float), other["dev19"].astype(float)
    ix = np.concatenate([np.flatnonzero((y == k) & clean)[:32] for k in (0, 1)])
    taus = [r["threshold"]["tau"] for r in (sreg, creg)]
    for score, tau in zip((a, b), taus):
        assert int((score[clean & (y == 0)] >= tau).sum()) == 15
    assert np.isfinite([a[ix], b[ix]]).all()
    assert all(Path(rows[i]["audio"]).is_file() for i in ix)
    ranks, _, side = orders(ids[ix], a[ix], b[ix], *taus)
    out = {k: policy_counts(y[ix], side, review_mask(q, len(ix))) for k, q in ranks.items()}
    examples = [dict(id=ids[i], label=int(y[i]), ssl=float(a[i]), C=float(b[i])) for i in ix[[0, 1, 32, 33]]]
    save(dest / "preflight.json", dict(checked=64, matched_all_dev_ids=len(ids), clean=int(clean.sum()), locked_real_fp=[15,15],
                                       examples=examples, queues=out))


def run(dest):
    if not (dest / "preflight.json").is_file():
        raise ValueError("Run the real development preflight first")
    train_dev = [r for role in ("fit", "dev19", "dev_vcc") for r in read_rows(role)]
    keys = ("id", "audio", "speaker_id")
    previous = {key: {r[key] for r in train_dev} for key in keys}
    registry_rows = registry()
    taus = [r["threshold"]["tau"] for r in registry_rows]
    overlap = json.loads((DATA / "overlap.json").read_text())
    result = {}
    for role, planned in ROLES.items():
        start = time.perf_counter()
        rows = read_rows(role)
        ids, y, speaker = fields(rows)
        assert set(np.unique(y)) == {0, 1} and len(set(ids)) == planned == len(rows)
        assert len({r["audio"] for r in rows}) == planned and all(r["origin_id"] == r["id"] for r in rows)
        shared = {key: len(previous[key] & {r[key] for r in rows}) for key in keys}
        assert not shared["id"] and not shared["audio"] and not shared["speaker_id"]
        assert not overlap[role]["matched_ids"]
        with np.load(BASE / "predictions" / role / "scores.npz") as z:
            assert np.array_equal(z["ids"], ids) and np.array_equal(z["labels"], y)
            tags = list(z["tags"])
            assert all(tags.count(t) == 1 for t in TAGS)
            score, other = z["scores"][:, [tags.index(t) for t in TAGS]].T
        assert np.isfinite([score, other]).all()
        ranks, dispute, side = orders(ids, score, other, *taus)
        error = side != y
        masks = {k: review_mask(q, len(rows)) for k, q in ranks.items()}
        counts = {k: policy_counts(y, side, m) for k, m in masks.items()}
        baseline = counts["distance"]["errors_found"]
        increment = 100 * (counts["disagreement"]["errors_found"] - baseline) / planned
        sh = shuffle_test(ranks["distance"], dispute, error, baseline)
        draws = bootstrap(speaker, error.astype(np.int64), ranks)
        with (dest / f"{role}.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("id", "speaker", "label", "ssl", "C", "decision_ssl", "decision_C", *masks))
            writer.writerows(zip(ids, speaker, y, score, other, side.astype(int), (other >= taus[1]).astype(int),
                                 *(m.astype(int) for m in masks.values())))
        result[role] = dict(planned=planned, speakers=len(set(speaker)), shared_manifest_keys=shared,
                            known_source_mapping_available=overlap[role]["mapping_available"],
                            known_acoustic_source_rows=sum(bool(r.get("acoustic_source")) for r in rows),
                            disputed=int(dispute.sum()), policies=counts,
                            detectors={tag: detector(y, s, tau) for tag, s, tau in zip(TAGS, (score, other), taus)},
                            increment_per100=increment, ci_per100=np.percentile(draws[:,0], [2.5,97.5]).tolist(),
                            vs_continuous_per100=100*(counts["disagreement"]["errors_found"]-counts["continuous_C"]["errors_found"])/planned,
                            vs_continuous_ci=np.percentile(draws[:,1], [2.5,97.5]).tolist(),
                            shuffle_p95=float(np.percentile(sh, 95)), shuffle_mean=float(sh.mean()),
                            side_counts=[int((side == k).sum()) for k in (0, 1)],
                            seconds=time.perf_counter()-start)
    save(dest / "metrics.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "run"))
    parser.add_argument("--out", type=Path, default=DEST)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (preflight if args.command == "preflight" else run)(args.out)
