"""Run the frozen SSL and two-specialist ASVspoof2019 residual experiment."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml

from ontoresponse.common import atomic_json, write_jsonl
from scripts.round1_batch import pool_from_config

from .specialists import features_for, make_models, observe_batch, train_specialists


def profile(train, out, workers, device):
    rng = np.random.default_rng(17)
    rows = []
    for label in (0, 1):
        options = sorted(
            (r for r in train if r["label"] == label), key=lambda r: r["id"]
        )
        rows += [options[i] for i in rng.choice(len(options), 32, replace=False)]
    write_jsonl(out / "profile-64.jsonl", rows)
    warm = time.perf_counter()
    first = features_for(rows[0], mp3=True, controls=True)
    warm = time.perf_counter() - warm
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        rest = list(
            executor.map(partial(features_for, mp3=True), rows[1:], chunksize=2)
        )
    elapsed = time.perf_counter() - start
    rates = {}
    for name, model in make_models().items():
        model = model.to(device).eval()
        features = [
            x[name, v]
            for _, x, _, _ in [first] + rest
            for v in ("original", "mp3")
            if (name, v) in x
        ]
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        observe_batch(model, features, (0.0, 1.0), device)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        rates[name] = dict(views=len(features), seconds=time.perf_counter() - start)
    valid = [
        dict(id=i, valid=[list(k) for k in xs], failures=errors)
        for i, xs, meta, errors in [first] + rest
    ]
    write_jsonl(out / "profile-validity.jsonl", valid)
    report = dict(
        rows=len(rows),
        workers=workers,
        cold_start_seconds=warm,
        warm_cpu_seconds=elapsed,
        cuda_forward=rates,
        requests_per_second=63 / elapsed,
        projected_305k_cpu_hours=305000 * elapsed / (63 * 3600),
        device=str(device),
    )
    atomic_json(out / "profile.json", report)
    print(json.dumps(report), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=["profile", "specialists", "manifests", "develop", "benchmark"]
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--dataset")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path("configs/round1-batch.yaml").read_text())
    if args.stage in ("profile", "specialists"):
        train = [r for r in pool_from_config(cfg) if r["official_split"] == "train"]
        if args.stage == "profile":
            profile(train, out, args.workers, args.device)
        else:
            train_specialists(train, out, args.workers, args.device)
    else:
        from .experiment import execute

        execute(args, cfg)


if __name__ == "__main__":
    main()
