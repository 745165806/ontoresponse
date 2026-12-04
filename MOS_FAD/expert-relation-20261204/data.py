"""Prepare full, source-isolated manifests and reuse registered native observations."""

import csv
import os
from pathlib import Path
import sys
from collections import Counter

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "full-20261203"
sys.path.insert(0, str(BASE))
from common_full import PARENT as PARENT, ROOT, load_rows, pack, put_json

PAIR = ROOT / "reports/paired-generation-relations/run-20261127-141042/manifests"
FM = Path(
    os.environ.get("FMFCC_ROOT", ROOT.parent.parent / "fakedata" / "FMFCC-Adataset")
)
COUNTS = dict(fit=27510, dev=13755, fmfcc=50000, df=533928)
HIST = ("inthewild", "asv2019_eval", "asv2021_la")
# Window starts conservatively at the beginning of the first minute of this run.
DEADLINE = 1796472600  # 2026-12-05 20:10:00 Asia/Shanghai
BLOCK = 256


def folder(kind, name):
    d = HERE / kind / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def store_block(
    name, key, ids, audios, labels, groups, seen, held, members, q=None, margins=None
):
    n = len(ids)
    pack(
        folder("inputs", name) / key,
        ids=ids,
        audio=audios,
        label=np.array(labels, np.int8),
        group=groups,
        seen=np.array(seen, bool),
        held=np.array(held, bool),
        member=members,
        q=np.full(n, np.nan) if q is None else q,
        margins=np.full((n, 3, 3), np.nan) if margins is None else margins,
    )


def store_rows(name, rows):
    ids = sorted(rows)
    assert len(ids) == COUNTS[name]
    for j in range(0, len(ids), BLOCK):
        part = ids[j : j + BLOCK]
        cols = list(zip(*(rows[i] for i in part)))
        store_block(name, f"{j // BLOCK:05}.npz", part, *cols)
    return len(ids)


def wave():
    fit, dev = {}, {}
    sources = set()
    for r in load_rows(PAIR / "fit-pairs.jsonl"):
        source = r["source_id"]
        sources.add(source)
        fit[r["real_id"]] = (r["real_path"], 0, source, False, False, "")
        assert r["fake_id"] not in fit
        fit[r["fake_id"]] = (r["fake_path"], 1, source, False, False, r["member"])
    for panel in ("dev_seen", "dev_held"):
        rows = load_rows(PAIR / (panel + ".jsonl"))
        assert len({r["id"] for r in rows}) == len(rows)
        for r in rows:
            i = r["id"]
            assert r["source_id"] not in sources and i not in fit
            seen = panel == "dev_seen"
            held = panel == "dev_held"
            if i in dev:
                assert dev[i][:3] == (r["audio"], r["label"], r["source_id"])
                assert r["label"] == 0
                seen, held = True, True
            dev[i] = (
                r["audio"],
                r["label"],
                r["source_id"],
                seen,
                held,
                r.get("member", ""),
            )
    assert (
        sum(v[3] for v in dev.values()) == 5895
        and sum(v[4] for v in dev.values()) == 9825
    )
    assert len(sources) == 9170 and sum(v[1] for v in fit.values()) == 18340
    return {"fit": store_rows("fit", fit), "dev": store_rows("dev", dev)}


def fmfcc():
    audios = {p.name: str(p) for p in (FM / "FMFCC-Adataset").glob("*.wav")}
    with (FM / "FMFCC-AdatasetLabel.txt").open() as fh:
        pairs = list(csv.reader(fh))
    assert {i for i, _ in pairs} == set(audios) and len(pairs) == len(audios)
    assert Counter(y for _, y in pairs) == {"0": 40000, "1": 10000}
    rows = {
        i: (audios[i], int(y == "0"), "unknown", False, False, "") for i, y in pairs
    }
    return store_rows("fmfcc", rows)


def df():
    from complete_df import TRIAL

    n = 0
    with np.load(BASE / "df-final/recovered-observations.npz") as rec:
        assert rec["ids"].tolist() == [TRIAL]
        recovered_q = rec["mos_raw"].item()
        recovered_margin = rec["margins"][0]
    for f in sorted((BASE / "inputs/df").glob("*.npz")):
        with np.load(f) as meta, np.load(BASE / "parts/df" / f.name) as old:
            np.testing.assert_array_equal(meta["ids"], old["ids"])
            keep = meta["subset"] == "eval"
            ids = meta["ids"][keep]
            if not len(ids):
                continue
            q, arr = old["q"][keep], old["margins"][keep]
            pos = np.flatnonzero(ids == TRIAL)
            if pos.size:
                q[pos] = recovered_q
                arr[pos, :, 0] = recovered_margin
            assert np.isfinite(q).all() and np.isfinite(arr[:, :, 0]).all()
            store_block(
                "df",
                f.name,
                ids,
                meta["audio"][keep],
                meta["label"][keep],
                meta["group"][keep],
                [False] * len(ids),
                [False] * len(ids),
                [""] * len(ids),
                q,
                arr,
            )
            n += len(ids)
    assert n == COUNTS["df"]
    return n


def blocks(name):
    if name in HIST:
        return sorted((BASE / "inputs" / name).glob("*.npz"))
    return sorted((HERE / "inputs" / name).glob("*.npz"))


def observations(name):
    from collections import defaultdict

    columns = defaultdict(list)
    old = name in HIST
    for p in blocks(name):
        path = (BASE if old else HERE) / "parts" / name / p.name
        with np.load(p) as meta, np.load(path) as out:
            np.testing.assert_array_equal(meta["ids"], out["ids"])
            for k in (
                ("ids", "group", "label")
                if old
                else ("ids", "group", "label", "seen", "held")
            ):
                columns[k].append(meta[k])
            for k in ("q", "margins"):
                columns[k].append(out[k])
    result = {k: np.concatenate(vals) for k, vals in columns.items()}
    assert len(set(result["ids"])) == len(result["ids"])
    return result


if __name__ == "__main__":
    counts = wave()
    counts["fmfcc"] = fmfcc()
    counts["df"] = df()
    assert counts == COUNTS
    put_json(HERE / "coverage.json", counts)
    print(counts, flush=True)
