"""Score only locked heads. Report and bootstrap the official DF nearest-DET EER."""

import argparse
import importlib.util
import json
import subprocess
import sys
import time

import numpy as np
from numba import njit
import torch

from data import (
    HERE,
    BASE,
    HIST,
    COUNTS,
    DEADLINE,
    blocks,
    folder,
    observations,
    pack,
    put_json,
)
from train import Correction, features, write_rows, roc
from evaluate_full import EVALUATOR, LA
from ontoresponse.evaluation.metrics import _eer

DOMAINS = ("df", "fmfcc", *HIST)
OLD_DF = BASE / "df-final/df-predictions.npz"


@njit
def cluster_det(y, group, draws, rb, fb, width):
    out = np.empty(len(draws))
    for t in range(len(draws)):
        w = draws[t]
        nr = rb[-1] @ w
        nf = fb[-1] @ w
        if nr == 0 or nf == 0:
            out[t] = np.nan
            continue
        # Last prefix strictly below crossing. All quantities are exact integers.
        lo, hi = 0, len(rb) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if (rb[mid] @ w) * nf + (fb[mid] @ w) * nr < nr * nf:
                lo = mid
            else:
                hi = mid
        r = rb[lo] @ w
        f = fb[lo] @ w
        for k in range(lo * width, min((lo + 1) * width, len(y))):
            count = w[group[k]]
            unit = nf if y[k] == 0 else nr
            gap = nr * nf - r * nf - f * nr
            if count * unit >= gap:
                lower = gap // unit
                step = lower + int(2 * (gap - lower * unit) > unit)
                if y[k] == 0:
                    r += step
                else:
                    f += step
                break
            if y[k] == 0:
                r += count
            else:
                f += count
        out[t] = 50 * (r / nr + 1 - f / nf)
    return out


def bootstrap(y, score, group, draws):
    # Official mergesort puts bonafide before spoof within a tied score.
    ix = np.lexsort((y, score))
    y, g = y[ix], group[ix]
    width = 512
    unit = np.arange(len(g)) // width

    def prefix(label):
        mask = y == label
        a = np.bincount(
            unit[mask] * draws.shape[1] + g[mask],
            minlength=(unit[-1] + 1) * draws.shape[1],
        ).reshape(-1, draws.shape[1])
        return np.vstack([np.zeros(draws.shape[1]), a.cumsum(0)]).astype(np.float64)

    # float64 exactly represents all integer products of these trial counts.
    return cluster_det(y, g, draws, prefix(0), prefix(1), width)


def official_module():
    spec = importlib.util.spec_from_file_location(
        "official_metrics", EVALUATOR.with_name("eval_metrics_DF.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def df_key(data):
    y = data["label"]
    idx = {i: j for j, i in enumerate(data["ids"])}
    target = folder("official", "CM") / "trial_metadata.txt"
    original = LA / "ASVspoof2021_DF_keys_full/DF/CM/trial_metadata.txt"
    seen = set()
    with target.open("w") as f, original.open() as src:
        for line in src:
            fields = line.split()
            if fields[7] != "eval" or fields[1] not in idx:
                continue
            uid = fields[1]
            i = idx[uid]
            assert (
                uid not in seen
                and y[i] == int(fields[5] == "spoof")
                and data["group"][i] == fields[0]
            )
            seen.add(uid)
            f.write(line)
    assert len(seen) == len(y)
    return target.parent.parent


def predict(domain, lock):
    data = observations(domain)
    planned = len(data["ids"])
    assert planned == (
        COUNTS.get(domain)
        or {"inthewild": 31779, "asv2019_eval": 71237, "asv2021_la": 148176}[domain]
    )
    ok = np.isfinite(data["q"]) & np.isfinite(data["margins"]).all(axis=(1, 2))
    errors = []
    if not ok.all():
        errors_by_id = {}
        for path in (HERE / "parts" / domain).glob("*.npz"):
            with np.load(path) as piece:
                errors_by_id.update(
                    {u: (t, s) for u, t, s in map(json.loads, piece["errors"])}
                )
        for uid in data["ids"][~ok]:
            t, s = errors_by_id[str(uid)]
            errors.append(dict(id=str(uid), reason=t, detail=s))
        write_rows(HERE / f"{domain}-failures.csv", errors)
    ft = features(data["margins"][ok], data["q"][ok], lock["stats"])
    tags = ["parent"]
    with torch.no_grad():
        pred = [Correction("mos")(ft).sigmoid().numpy()]
        for m in lock["models"]:
            head = Correction(m["arm"])
            head.restore(m["parameters"])
            pred.append(head(ft).sigmoid().numpy())
            tags.append(f"{m['arm']}-{m['seed']}")
    path = HERE / f"{domain}-predictions.npz"
    pack(
        path,
        ids=data["ids"][ok],
        group=data["group"][ok],
        label=data["label"][ok],
        scores=np.column_stack(pred),
        tags=tags,
        planned=planned,
    )
    if domain == "df":
        with np.load(OLD_DF) as old:
            sel = old["subset"] == "eval"
            ids = old["ids"][sel]
            order = np.argsort(ids)
            pos = order[np.searchsorted(ids[order], data["ids"][ok])]
            np.testing.assert_array_equal(ids[pos], data["ids"][ok])
            previous = old["scores"][sel, old["tags"].tolist().index("gate")][pos]
            np.testing.assert_allclose(pred[0], previous, atol=3e-15, rtol=0)
            put_json(
                HERE / "df-parent-parity.json",
                dict(n=len(previous), max_abs=float(abs(pred[0] - previous).max())),
            )
    return path


def metrics(domain, path, lock):
    with np.load(path) as f:
        d = dict(f)
    y = d["label"]
    tags = d["tags"].tolist()
    cuts = [lock["reference_threshold"], *[m["threshold"] for m in lock["models"]]]
    assert (
        len(tags) == len(cuts)
        and len(set(d["ids"])) == len(y)
        and np.isfinite(d["scores"]).all()
    )
    out, cli, draws, stats = [], [], None, {}
    if domain == "df":
        mod = official_module()
        key = df_key(d)
        names, groups = np.unique(d["group"], return_inverse=True)
        rng = np.random.default_rng(1717)
        samples = rng.integers(len(names), size=(1000, len(names)))
        draws = np.vstack(
            [
                np.ones(len(names)),
                *[np.bincount(ix, minlength=len(names)) for ix in samples],
            ]
        ).astype(float)
    for tag, cut, s in zip(tags, cuts, d["scores"].T, strict=True):
        eer, fnr1 = roc(y, s)
        np.testing.assert_allclose(eer, 100 * _eer(y, -s), rtol=0, atol=1e-10)
        pred = -s >= cut
        record = dict(
            domain=domain,
            tag=tag,
            planned=int(d["planned"]),
            actual=len(y),
            real=int((y == 0).sum()),
            spoof=int(y.sum()),
            roc_eer=eer,
            fnr1=fnr1,
            threshold=cut,
            fp=int(pred[y == 0].sum()),
            fn=int((~pred[y == 1]).sum()),
        )
        if draws is not None:
            official = 100 * mod.compute_eer(s[y == 0], s[y == 1])[0]
            scorepath = folder("official", "scores") / (tag + ".score")
            with scorepath.open("w") as f:
                for uid, value in zip(d["ids"], s):
                    f.write(f"{uid} {value:.17g}\n")
            cmd = [sys.executable, str(EVALUATOR), str(scorepath), str(key), "eval"]
            res = subprocess.run(cmd, capture_output=True, text=True)
            cli.append(
                dict(
                    tag=tag,
                    command=cmd,
                    exit=res.returncode,
                    stdout=res.stdout.strip(),
                    stderr=res.stderr.strip(),
                )
            )
            put_json(HERE / "df-official-cli.json", cli)
            assert res.returncode == 0 and f"eer: {official:.2f}" in res.stdout
            b = bootstrap(y, s, groups, draws)
            np.testing.assert_allclose(b[0], official, rtol=0, atol=1e-10)
            stats[tag] = b[1:]
            record["official_eer"] = official
        out.append(record)
    write_rows(HERE / f"{domain}-metrics.csv", out)
    contrasts = []
    arms = list(dict.fromkeys(r["arm"] for r in lock["models"]))
    for right in [a for a in arms if a.endswith("correct")]:
        prefix = right[: -len("correct")]
        refs = [
            "parent",
            "mos",
            prefix + "wrong_plus",
            prefix + "wrong_minus",
            "signed_free" if prefix == "signed_" else "free",
        ]
        for ref in refs:
            record = dict(domain=domain, arm=right, ref=ref)
            pairs = []
            for seed in (17, 29, 43):
                left = f"{right}-{seed}"
                other = "parent" if ref == "parent" else f"{ref}-{seed}"
                pairs.append((left, other))
            for name in (["official_eer"] if domain == "df" else []) + [
                "roc_eer",
                "fnr1",
                "fp",
                "fn",
            ]:
                by = {r["tag"]: r[name] for r in out}
                delta = [by[l] - by[r] for l, r in pairs]
                record[name] = float(np.mean(delta))
                if name == ("official_eer" if domain == "df" else "roc_eer"):
                    record.update({f"seed_{s}": v for s, v in zip((17, 29, 43), delta)})
            if stats:
                bs = np.mean([stats[l] - stats[r] for l, r in pairs], axis=0)
                lo, hi = np.nanpercentile(bs, [2.5, 97.5])
                record.update(
                    lo=float(lo),
                    hi=float(hi),
                    valid_draws=int(np.isfinite(bs).sum()),
                    clusters=len(names),
                )
            contrasts.append(record)
    write_rows(HERE / f"{domain}-paired.csv", contrasts)
    put_json(
        HERE / f"{domain}-replay.json",
        dict(
            planned=int(d["planned"]),
            actual=len(y),
            models=len(tags),
            official_cli_ok=len(cli),
            independent_roc=True,
        ),
    )
    print(domain, len(y), len(tags), "verified", flush=True)


def test_det():
    rng = np.random.default_rng(43)
    mod = official_module()
    for n in (17, 1523):
        y = rng.integers(0, 2, n)
        g = rng.integers(0, 6, n)
        score = np.round(rng.normal(size=n), 1)
        draws = rng.integers(1, 4, size=(22, 6)).astype(float)
        fast = bootstrap(y, score, g, draws)
        for w, e in zip(draws, fast):
            ss = np.repeat(score, w[g].astype(int))
            yy = np.repeat(y, w[g].astype(int))
            official = mod.compute_eer(ss[yy == 0], ss[yy == 1])[0] * 100
            np.testing.assert_allclose(e, official, atol=1e-10, rtol=0)
    print("official vs cluster-weighted EER including ties verified", flush=True)


def main():
    torch.set_num_threads(1)
    test_det()
    while not (HERE / "locked.json").exists():
        if time.time() >= DEADLINE - 900:
            raise TimeoutError("24h limit")
        time.sleep(15)
    lock = json.loads((HERE / "locked.json").read_text())
    targets = list(DOMAINS)
    while targets:
        for domain in targets.copy():
            if domain not in HIST and len(
                list(folder("parts", domain).glob("*.npz"))
            ) != len(blocks(domain)):
                continue
            if not (HERE / f"{domain}-replay.json").exists():
                path = predict(domain, lock)
                metrics(domain, path, lock)
            targets.remove(domain)
        if targets:
            if time.time() >= DEADLINE - 900:
                raise TimeoutError("24h limit")
            time.sleep(20)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--test-det", action="store_true")
    mode.add_argument("--from-scores", choices=DOMAINS)
    args = p.parse_args()
    if args.test_det:
        test_det()
    elif args.from_scores:
        domain = args.from_scores
        metrics(
            domain,
            HERE / f"{domain}-predictions.npz",
            json.loads((HERE / "locked.json").read_text()),
        )
    else:
        main()
