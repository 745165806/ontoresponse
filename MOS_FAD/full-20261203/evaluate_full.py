"""Apply locked heads to completed domain blocks, then replay metrics from disk."""

import os

import argparse
import csv
import importlib.util
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch

from common_full import DOMAIN, OUT, PARENT, pack, put_json
from metrics_s import point
from r_gate import hard
from r_transfer import Head
from replay import roc
from settings import LA
from train_s import predict, write_csv

EVALUATOR = Path(
    os.environ.get("ONTORESPONSE_DF_EVALUATOR", "../SSL_Anti-spoofing/evaluate_2021_DF.py")
)


def joined(domain):
    source = OUT / "inputs" / domain
    scored = OUT / "parts" / domain
    chunks = sorted(source.glob("*.npz"))
    if {p.name for p in chunks} != {p.name for p in scored.glob("*.npz")}:
        raise ValueError(f"{domain}: wait for all registered blocks to finish")
    columns = defaultdict(list)
    failures = []
    for path in chunks:
        with np.load(path) as given, np.load(scored / path.name) as measured:
            np.testing.assert_array_equal(given["ids"], measured["ids"])
            for k in ("ids", "label", "subset", "group"):
                columns[k].append(given[k])
            for k in ("q", "margins"):
                columns[k].append(measured[k])
            failures.extend(json.loads(s) for s in measured["errors"])
    data = {k: np.concatenate(v) for k, v in columns.items()}
    ids = data["ids"]
    assert len(ids) == len(set(ids)) == DOMAIN[domain]
    good = np.isfinite(data["q"])
    needed = data["margins"][:, :, 0] if domain == "df" else data["margins"]
    good &= np.isfinite(needed.reshape(len(ids), -1)).all(1)
    assert set(ids[~good]) == {r[0] for r in failures}
    with (OUT / f"{domain}-failures.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "exception", "message"])
        writer.writerows(failures)
    return {k: x[good] for k, x in data.items()}


def df_scores(margins, q):
    lock = json.loads((PARENT / "R/transfer-locked.json").read_text())
    tags = ["pure", "concat", "gate", "hard"]
    cols = []
    x, quality = torch.from_numpy(expit(-margins[:, :, 0])), torch.from_numpy(q)
    with torch.no_grad():
        for arm in tags[:3]:
            model = Head(arm)
            model.load_state_dict(
                {
                    k: torch.tensor(v, dtype=torch.float64)
                    for k, v in lock[arm]["parameters"].items()
                }
            )
            cols.append(model(x, quality).sigmoid().numpy())
    cols.append(hard(q, cols[-1]))
    return tags, cols


def save_predictions(domain):
    data = joined(domain)
    margins = data.pop("margins")
    q = data["q"]
    if domain == "df":
        tags, cols = df_scores(margins, q)
    else:
        lock = json.loads((PARENT / "S/locked.json").read_text())
        base = -margins.transpose(0, 2, 1).copy()
        base[:, 1:, :] -= base[:, :1, :]
        z = base.reshape(-1, 9)
        tags, cols = [], []
        for rec in lock["models"]:
            tags.append(rec["tag"])
            cols.append(predict(rec, z, q, lock["normalizers"].get(str(rec["size"]))))
    scores = np.column_stack(cols)
    if not np.isfinite(scores).all():
        raise ValueError(f"{domain}: nonfinite prediction")
    pack(OUT / f"{domain}-predictions.npz", **data, scores=scores, tags=tags)


def verify_overlap(domain, data):
    tags = data["tags"].tolist()
    old_path = (
        "R/transfer-predictions.csv" if domain == "df" else "S/test-predictions.csv"
    )
    index = {s: i for i, s in enumerate(data["ids"])}
    overlap, max_score, max_mos = 0, 0.0, 0.0
    with (PARENT / old_path).open() as stream:
        for row in csv.DictReader(stream):
            if row["id"] in index:
                i = index[row["id"]]
                assert int(row["label"]) == data["label"][i]
                overlap += 1
                max_mos = max(max_mos, abs(data["q"][i] - float(row["mos_raw"])))
                diff = abs(data["scores"][i] - [float(row[k]) for k in tags]).max()
                max_score = max(max_score, diff)
    return dict(
        common_ids=overlap, max_abs_mos=float(max_mos), max_abs_score=float(max_score)
    )


def replay_s(domain, data):
    models = json.loads((PARENT / "S/locked.json").read_text())["models"]
    y, scores = data["label"], data["scores"]
    assert data["tags"].tolist() == [r["tag"] for r in models]
    ref = -scores[:, 0] >= models[0]["threshold_spoof"]
    records = []
    for s, rec in zip(scores.T, models, strict=True):
        m = point(y, s, rec["threshold_spoof"], ref)
        e, f = roc(y, s)
        np.testing.assert_allclose(
            [e, f], [m["eer_pct"], m["roc_fnr1_pct"]], atol=1e-9, rtol=0
        )
        pred = -s >= rec["threshold_spoof"]
        assert m["fp"] == pred[y == 0].sum() and m["fn"] == (~pred[y == 1]).sum()
        records.append(
            dict(
                domain=domain,
                planned=DOMAIN[domain],
                tag=rec["tag"],
                threshold_spoof=rec["threshold_spoof"],
                **m,
            )
        )
    write_csv(OUT / f"{domain}-metrics.csv", records)


def replay_df(data, target=OUT):
    spec = importlib.util.spec_from_file_location(
        "official_df", EVALUATOR.with_name("eval_metrics_DF.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tags, scores = data["tags"].tolist(), data["scores"]
    y, q, subsets = data["label"], data["q"], data["subset"]
    np.testing.assert_array_equal(
        hard(q, scores[:, tags.index("gate")]), scores[:, tags.index("hard")]
    )
    inventory = json.loads((PARENT / "R/coverage.json").read_text())
    records, executions = [], []
    runs = len(y) == DOMAIN["df"]
    for tag, s in zip(tags, scores.T, strict=True):
        path = target / f"df-{tag}.score"
        if runs:
            with path.open("w") as stream:
                for uid, val in zip(data["ids"], s):
                    stream.write(f"{uid} {val:.17g}\n")
        for phase in ["eval", "progress", "hidden", "all"]:
            ix = (subsets == phase) if phase != "all" else np.ones(len(y), bool)
            yy, ss, qq = y[ix], s[ix], q[ix]
            planned = (
                DOMAIN["df"]
                if phase == "all"
                else sum(inventory["DF_" + phase].values())
            )
            official = 100 * module.compute_eer(ss[yy == 0], ss[yy == 1])[0]
            e, f = roc(yy, ss)
            # The downloaded keys use "hidden"; this CLI only accepts "hidden_track".
            # For hidden and all, use the same official compute_eer on the exact key mask.
            if runs and phase in ("progress", "eval"):
                command = [
                    sys.executable,
                    str(EVALUATOR),
                    str(path),
                    str(LA / "ASVspoof2021_DF_keys_full/DF"),
                    phase,
                ]
                result = subprocess.run(command, capture_output=True, text=True)
                executions.append(
                    dict(
                        command=command,
                        exit=result.returncode,
                        stdout=result.stdout,
                        stderr=result.stderr,
                    )
                )
                assert (
                    result.returncode == 0 and f"eer: {official:.2f}" in result.stdout
                )
            records.append(
                dict(
                    phase=phase,
                    arm=tag,
                    planned=planned,
                    actual=len(yy),
                    real=int((yy == 0).sum()),
                    spoof=int((yy == 1).sum()),
                    official_det_pct=official,
                    roc_eer_pct=e,
                    roc_fnr1_pct=f,
                    low_real=int(((qq < 2.5) & (yy == 0)).sum()),
                    low_spoof=int(((qq < 2.5) & (yy == 1)).sum()),
                    high_real=int(((qq > 4.0) & (yy == 0)).sum()),
                    high_spoof=int(((qq > 4.0) & (yy == 1)).sum()),
                    tied_zero=int((ss == 0).sum()),
                    tied_one=int((ss == 1).sum()),
                )
            )
    write_csv(target / "df-metrics.csv", records)
    put_json(target / "df-official-cli.json", executions)


def main(domain):
    torch.set_num_threads(1)
    save_predictions(domain)
    with np.load(OUT / f"{domain}-predictions.npz") as saved:
        data = dict(saved)
    overlap = verify_overlap(domain, data)
    if domain == "df":
        replay_df(data)
    else:
        replay_s(domain, data)
    put_json(
        OUT / f"{domain}-replay.json",
        dict(
            planned=DOMAIN[domain],
            actual=len(data["ids"]),
            models=len(data["tags"]),
            overlap=overlap,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=DOMAIN)
    main(parser.parse_args().domain)
