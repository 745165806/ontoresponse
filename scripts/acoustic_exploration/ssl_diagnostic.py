"""Read-only development diagnostics from frozen original scores and the pilot cache."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

from ontoresponse.common import atomic_json, read_jsonl, write_jsonl
from ontoresponse.evaluation.metrics import metrics
from ontoresponse.ontology.registry import OntologyRegistry
from scripts.round1_batch import pool_from_config

PILOT = Path("reports/acoustic-response-v2/pilot")
CFG = Path("configs/round1-batch.yaml")
SSL = "ssl_aasist"


def select(cfg):
    pool = pool_from_config(cfg)
    early = {r["id"]: r for r in read_jsonl(PILOT / "fold0.jsonl")}
    assert len(pool) == len({r["id"] for r in pool}) == 50224 and len(early) == 1024
    protocol = Path(cfg["data"]["asv2019"]) / "ASVspoof2019_LA_cm_protocols"
    attacks = {}
    for suffix in ("train.trn", "dev.trl"):
        for line in (
            (protocol / f"ASVspoof2019.LA.cm.{suffix}.txt").read_text().splitlines()
        ):
            _, i, _, a, _ = line.split()
            attacks[i] = a
    strata = defaultdict(list)
    for r in pool:
        a = attacks[r["id"]]
        if r["id"] in early:
            assert all(
                r[k] == early[r["id"]][k]
                for k in ("label", "source_group", "origin_id", "audio")
            )
            assert a == early[r["id"]]["attack_id"]
        strata[r["source_group"], r["label"], a].append(dict(r, attack_id=a))
    rng = np.random.default_rng(17)
    chosen = []
    for group, size in (("vctk-component:p229", 2048), ("vctk-component:p241", 1924)):
        for label in (0, 1):
            buckets = {
                a: v for (g, y, a), v in strata.items() if g == group and y == label
            }
            total = sum(map(len, buckets.values()))
            quota = {a: size * len(v) // total for a, v in buckets.items()}
            order = sorted(
                buckets, key=lambda a: (-(size * len(buckets[a]) % total), a)
            )
            for a in order[: size - sum(quota.values())]:
                quota[a] += 1
            for a in sorted(buckets):
                kept = [r for r in buckets[a] if r["id"] in early]
                rest = sorted(
                    (r for r in buckets[a] if r["id"] not in early),
                    key=lambda r: r["id"],
                )
                chosen += kept + [
                    rest[j]
                    for j in rng.choice(len(rest), quota[a] - len(kept), replace=False)
                ]
    assert len(chosen) == len({r["origin_id"] for r in chosen}) == 7944
    assert early.keys() <= {r["id"] for r in chosen}
    return sorted(chosen, key=lambda r: r["id"])


def cached_scores(rows, cfg):
    history = Path(cfg["output"]) / "development"
    archived = read_jsonl(history / "manifest.jsonl")
    wanted = {
        r["id"]: dict(
            id=r["id"],
            label=r["label"],
            source_group=r["source_group"],
            status="missing",
            reason="absent from development pack index",
            margin=None,
        )
        for r in rows
    }
    identity = json.loads((PILOT / "evidence-info.json").read_text())["experts"][SSL]
    axis = [e["id"] for e in cfg["experts"]].index(SSL)
    assert (
        identity["score_direction"] == "higher_is_spoof"
        and identity["crop"] == cfg["crop"]
    )
    count = cfg["batch"]["extract_part_size"]
    assert len({r["id"] for r in archived}) == len(archived)
    for start in range(0, len(archived), count):
        chunk = archived[start : start + count]
        offsets = [i for i, r in enumerate(chunk) if r["id"] in wanted]
        if not offsets:
            continue
        path = history / "parts" / f"{start // count:05d}" / "evidence.pt"
        if not path.exists():
            for i in offsets:
                wanted[chunk[i]["id"]]["reason"] = f"missing pack {path}"
            continue
        # Same mmap loader as round1_batch.extract_parts; touch only the original SSL column.
        pack = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        batch = pack["batch"]
        if (
            batch.audit != chunk
            or batch.ids != [r["id"] for r in chunk]
            or batch.identities[SSL] != identity
            or list(pack["probe_ids"]) != list(OntologyRegistry().probe_ids)
        ):
            raise ValueError(
                f"Packed rows, expert identity or view order differ: {path}"
            )
        for i in offsets:
            r = wanted[batch.ids[i]]
            assert (
                r["source_group"] == batch.groups[i]
                and r["label"] == batch.labels[i].item()
            )
            v = float(batch.scores[i, axis, 0])
            if batch.valid[i, axis, 0] and np.isfinite(v):
                r.update(margin=v, status="scored", reason=None)
            else:
                r["reason"] = "invalid original SSL observation"
    return list(wanted.values())


def describe(y, s):
    b = np.sort(s[y == 0])
    f = np.sort(s[y == 1])

    def quant(x):
        q1, med, q3 = np.percentile(x, [25, 50, 75])
        return dict(n=len(x), median=med, q25=q1, q75=q3, iqr=q3 - q1)

    return dict(
        valid=len(s),
        bonafide=quant(b),
        spoof=quant(f),
        eer_percent=100 * metrics(y, s)["eer"],
        max_bonafide=b[-1],
        min_spoof=f[0],
        inverted_pairs=int(np.searchsorted(f, b, side="left").sum()),
        tied_pairs=int(
            (
                np.searchsorted(f, b, side="right") - np.searchsorted(f, b, side="left")
            ).sum()
        ),
    )


def threshold(y, s):
    b = np.sort(s[y == 0])
    f = np.sort(s[y == 1])
    if b[-1] < f[0]:
        return (b[-1] + f[0]) / 2, "separated_midpoint"
    # Each distinct observed score is a finite empirical ROC threshold (>= spoof).
    ts = np.unique(s)
    fp = (len(b) - np.searchsorted(b, ts)) * len(f)
    fn = np.searchsorted(f, ts) * len(b)
    best = np.lexsort((-ts, fp + fn, np.abs(fp - fn)))[0]
    return ts[best], "min_abs_fpr_minus_fnr_then_mean_error_then_larger_threshold"


def run(out):
    cfg = yaml.safe_load(CFG.read_text())
    rows = select(cfg)
    out.mkdir(parents=True, exist_ok=False)
    write_jsonl(out / "manifest.jsonl", rows)
    scored = cached_scores(rows, cfg)
    write_jsonl(out / "ssl-original.jsonl", scored)
    groups = sorted({r["source_group"] for r in rows})
    data = {}
    summary = {}
    for g in [*groups, "pooled"]:
        requests = [r for r in scored if g in (r["source_group"], "pooled")]
        obs = [r for r in requests if r["status"] == "scored"]
        y = np.asarray([r["label"] for r in obs])
        s = np.asarray([r["margin"] for r in obs])
        data[g] = y, s
        summary[g] = dict(
            requested=len(requests),
            requested_bonafide=sum(r["label"] == 0 for r in requests),
            requested_spoof=sum(r["label"] == 1 for r in requests),
            valid=len(s),
        )
        if len(set(y)) == 2:
            summary[g].update(describe(y, s))
    transfers = []
    for train, val in (groups, groups[::-1]):
        y, s = data[val]
        if len(set(data[train][0])) != 2 or len(set(y)) != 2:
            transfers.append(dict(train=train, val=val, status="insufficient coverage"))
            continue
        t, rule = threshold(*data[train])
        fp = int(((y == 0) & (s >= t)).sum())
        fn = int(((y == 1) & (s < t)).sum())
        transfers.append(
            dict(
                train=train,
                val=val,
                threshold=t,
                rule=rule,
                fp=fp,
                fn=fn,
                fpr=fp / int((y == 0).sum()),
                fnr=fn / int((y == 1).sum()),
            )
        )
    atomic_json(out / "ssl-summary.json", dict(groups=summary, transfers=transfers))
    with np.load(PILOT / "evidence_raw.npz") as ev:
        lookup = {r["id"]: r["label"] for r in read_jsonl(PILOT / "fold0.jsonl")}
        y = np.array([lookup[i] for i in ev["ids"]])
        assert len(y) == len(set(ev["ids"])) == len(lookup) == 1024
        e = ev["expert_ids"].tolist().index("aasist")
        v = [ev["probe_ids"].tolist().index(k) for k in ("original", "noise_20db")]
        paired = ev["valid"][:, e, v].all(axis=1)
        noise = {
            k: describe(y[paired], ev["scores"][:, e, i][paired].astype(float))
            for k, i in zip(("original", "noise_20db"), v)
        }
        noise.update(requested=len(y), valid_pairs=int(paired.sum()))
    atomic_json(out / "aasist-noise.json", noise)
    print(json.dumps(summary["pooled"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args().output)
