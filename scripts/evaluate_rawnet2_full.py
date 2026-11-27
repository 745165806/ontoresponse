"""Evaluate frozen RawNet2 replacement fusion over a complete test protocol."""

import argparse
import fcntl
import json
import math
import statistics
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import torch
import yaml

from ontoresponse.common import atomic_json, file_info, read_jsonl, write_jsonl
from ontoresponse.data.audio import read_audio
from ontoresponse.evaluation.metrics import metrics
from ontoresponse.evidence.cache import Cache
from ontoresponse.experts.base import AudioInput, FrozenExpert
from ontoresponse.resources import resource_path
from ontoresponse.train.fit import restore
from ontoresponse.train.pilot import predict_batches
from ontoresponse.transforms.probes import apply_probe
from scripts.expert_benchmark import official_eer
from scripts.report_round1_tests import EXPECTED
from scripts.round1_batch import test_rows

DATASET = "asv2019_eval"
EXPERT = "rawnet2_retrained"
PROBE_BATCH_SIZE = 32


def measurements(expert, inputs):
    outputs = [
        expert.predict_utterances(
            inputs[start : start + PROBE_BATCH_SIZE], batch_size=PROBE_BATCH_SIZE
        )
        for start in range(0, len(inputs), PROBE_BATCH_SIZE)
    ]
    if [ident for p in outputs for ident in p.ids] != [item.id for item in inputs]:
        raise ValueError("Expert changed the view order")
    return (
        torch.cat([p.embeddings for p in outputs]),
        torch.cat([p.spoof_margins for p in outputs]),
    )


def replace_expert(batch, expert, hidden, margins, n_views):
    if not batch.valid.all() or batch.scores.shape[2] != n_views:
        raise ValueError("Incomplete or incompatible historical evidence")
    hidden = hidden.reshape(len(batch.ids), n_views, batch.hidden[2].shape[-1])
    margins = margins.reshape(len(batch.ids), 1, n_views)
    identities = {k: v for k, v in batch.identities.items() if k != "rawnet2"}
    identities[EXPERT] = expert.identity
    return replace(
        batch,
        hidden=[*batch.hidden[:2], hidden],
        scores=torch.cat([batch.scores[:, :2], margins], dim=1),
        identities=identities,
    )


def verify_part(predictions, rows, fields):
    if len(predictions) != len(rows):
        raise ValueError("Wrong prediction count")
    for prediction, expected in zip(predictions, rows, strict=True):
        if any(prediction[k] != expected[k] for k in ("id", "label", "source_group")):
            raise ValueError("Prediction differs from protocol")
        if not all(math.isfinite(prediction[k]) for k in fields):
            raise ValueError("Nonfinite prediction")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", choices=EXPECTED, default=DATASET)
    parser.add_argument(
        "--fusion-models",
        nargs="+",
        default=["typed_response"],
        choices=["typed_response", "response_mlp", "relation_tied"],
    )
    parser.add_argument("--include-fixed-experts", action="store_true")
    parser.add_argument(
        "--pilot", type=Path, default=Path("reports/rawnet2-fusion-paired-20261120")
    )
    parser.add_argument(
        "--base-config", type=Path, default=Path("configs/round1-batch.yaml")
    )
    parser.add_argument("--devices", nargs="+", default=["cuda:0", "cuda:1"])
    parser.add_argument(
        "--audio-workers", type=int, default=12, help="Probe workers per device"
    )
    parser.add_argument("--official-metric", type=Path, required=True)
    args = parser.parse_args()
    dataset = args.dataset
    count = EXPECTED[dataset]
    if args.audio_workers < 1 or len(args.devices) != len(set(args.devices)):
        raise ValueError("Use positive worker counts and distinct devices")
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = yaml.safe_load(args.base_config.read_text())
    pilot = yaml.safe_load((args.pilot / "pilot-config.json").read_text())
    ready = yaml.safe_load((args.pilot / "models-ready.json").read_text())
    spec = next(e for e in pilot["rawnet2_extraction"]["experts"] if e["id"] == EXPERT)
    if [e["checkpoint"] for e in pilot["historical_experts"]] != [
        e["checkpoint"] for e in cfg["experts"][:2]
    ]:
        raise ValueError("Pilot and requested AASIST/SSL+AASIST checkpoints differ")
    checkpoints = {
        name: ready["retrained_rawnet2"][name] for name in args.fusion_models
    }
    model_paths = {
        f"{name}_seed{seed}": path
        for name, runs in checkpoints.items()
        for seed, path in runs.items()
    }
    fields = ["rawnet2_margin", *model_paths]
    if args.include_fixed_experts:
        fields.extend(["aasist_margin", "ssl_aasist_margin"])
    rows = test_rows(cfg, dataset)
    history = Path(cfg["output"]) / "test_evidence" / dataset
    if len(rows) != count or rows != read_jsonl(history / "manifest.jsonl"):
        raise ValueError(f"Expected the complete {dataset} evaluation protocol")
    probes = [{"id": "original", "family": "identity", "operation": "identity"}]
    probes += yaml.safe_load(resource_path("configs/probes.yaml").read_text())["probes"]
    ffmpeg = subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]
    size = cfg["batch"]["extract_part_size"]
    parts = [rows[start : start + size] for start in range(0, count, size)]
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "runner.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cache_keys = Cache(out / "keys")
    config_path = out / "evaluation-config.json"
    evaluation_config = {
        "dataset": dataset,
        "requested": count,
        "expert": spec,
        "fixed_experts": cfg["experts"][:2],
        "fusion_checkpoints": checkpoints["typed_response"]
        if list(checkpoints) == ["typed_response"]
        else checkpoints,
        "crop": cfg["crop"],
        "probe_specs": probes,
        "batch_size": PROBE_BATCH_SIZE,
        "precision": "FP32, TF32 disabled",
        "devices": args.devices,
        "audio_workers_per_device": args.audio_workers,
        "historical_evidence": str(history),
        "ffmpeg": ffmpeg,
        "official_metric": str(args.official_metric),
        "fusion_training": "frozen paired-pilot checkpoints trained on 256 development recordings",
    }
    if args.include_fixed_experts:
        evaluation_config["include_fixed_experts"] = True
    if config_path.exists():
        if json.loads(config_path.read_text()) != evaluation_config:
            raise ValueError("Evaluation settings differ. Use a new output path.")
    else:
        atomic_json(config_path, evaluation_config)
    if (out / "result.json").exists():
        print(f"Complete result already exists at {out / 'result.json'}")
        return
    progress_lock = threading.Lock()
    stopped = threading.Event()
    finished = set()
    for part, expected in enumerate(parts):
        scored_path = out / "parts" / f"{part:05d}.jsonl"
        if scored_path.exists():
            verify_part(read_jsonl(scored_path), expected, fields)
            finished.add(part)
    remaining = [i for i in range(len(parts)) if i not in finished]

    def make_views(ident, path, recorded):
        audio = file_info(path)
        x = read_audio(path)
        inputs = []
        for probe, view in zip(probes, recorded, strict=True):
            key = cache_keys.key(
                {
                    "stage": "audio",
                    "audio": audio,
                    "operation": probe,
                    "cache_revision": cfg["runtime"]["cache_revision"],
                    "ffmpeg_version": ffmpeg,
                    "seed_rule": "audio_hash_noise_shared_direction_v1",
                }
            )
            if (probe["id"], key, "valid") != (
                view["probe_id"],
                view["artifact_key"],
                view["status"],
            ):
                raise ValueError(
                    f"Historical probe differs for {ident} / {probe['id']}"
                )
            waveform, _ = apply_probe(x, probe)
            inputs.append(AudioInput(ident + "::" + probe["id"], waveform))
        return inputs

    def submit_part(executor, part):
        folder = history / "parts" / f"{part:05d}"
        recorded = read_jsonl(folder / "extraction-0-of-1.jsonl")
        requested = parts[part]
        if [r["id"] for r in recorded] != [r["id"] for r in requested]:
            raise ValueError(
                "Historical probe order differs from the official manifest"
            )
        futures = [
            executor.submit(make_views, row["id"], row["audio"], record["views"])
            for row, record in zip(requested, recorded, strict=True)
        ]
        return part, folder, futures

    def worker(device, indices):
        expert = FrozenExpert(spec, cfg["crop"], device)
        models = {field: restore(path, device) for field, path in model_paths.items()}
        try:
            for checkpoint, _, _, _ in models.values():
                if set(checkpoint["train_ids"]) & eval_ids:
                    raise ValueError("Test ID was used in fusion training")
                if checkpoint["expert_specs"] != [*cfg["experts"][:2], spec]:
                    raise ValueError("Fusion checkpoint used different expert specs")
            with ThreadPoolExecutor(max_workers=args.audio_workers) as executor:
                it = iter(indices)
                i = next(it, None)
                job = submit_part(executor, i) if i is not None else None
                while job is not None and not stopped.is_set():
                    part, folder, futures = job
                    inputs = [view for f in futures for view in f.result()]
                    i = next(it, None)
                    job = submit_part(executor, i) if i is not None else None
                    hidden, margins = measurements(expert, inputs)
                    batch = torch.load(
                        folder / "evidence.pt",
                        map_location="cpu",
                        mmap=True,
                        weights_only=False,
                    )["batch"]
                    expected = parts[part]
                    if batch.audit != expected or batch.ids != [
                        r["id"] for r in expected
                    ]:
                        raise ValueError(
                            "Historical evidence differs from official protocol"
                        )
                    branch = replace_expert(batch, expert, hidden, margins, len(probes))
                    for cp, _, _, _ in models.values():
                        if branch.identities != cp["expert_identities"]:
                            raise ValueError(
                                "Checkpoint and test expert identities differ"
                            )
                    predictions = [
                        dict(
                            id=r["id"],
                            label=r["label"],
                            source_group=r["source_group"],
                            rawnet2_margin=float(s),
                        )
                        for r, s in zip(expected, branch.scores[:, 2, 0], strict=True)
                    ]
                    if args.include_fixed_experts:
                        for row, scores in zip(
                            predictions, branch.scores[:, :2, 0], strict=True
                        ):
                            row["aasist_margin"], row["ssl_aasist_margin"] = (
                                scores.tolist()
                            )
                    for field, (_, model, stats, registry) in models.items():
                        prediction = predict_batches(
                            model, branch, stats, registry, 128
                        )
                        if not prediction.observed.all():
                            raise ValueError("Fusion did not score every request")
                        for row, logit in zip(
                            predictions, prediction.logits.tolist(), strict=True
                        ):
                            row[field] = logit
                    verify_part(predictions, expected, fields)
                    write_jsonl(out / "parts" / f"{part:05d}.jsonl", predictions)
                    with progress_lock:
                        finished.add(part)
                        atomic_json(
                            out / "progress.json",
                            {
                                "stage": "scoring",
                                "parts_done": len(finished),
                                "parts_total": len(parts),
                                "scored": sum(len(parts[j]) for j in finished),
                                "requested": count,
                            },
                        )
                        print(
                            f"{device} part {part:05d}, {len(finished)}/{len(parts)} complete",
                            flush=True,
                        )
        except Exception:
            stopped.set()
            raise
        finally:
            expert.close()

    eval_ids = {r["id"] for r in rows}
    if len(eval_ids) != count:
        raise ValueError("Duplicate official test IDs")
    with ThreadPoolExecutor(max_workers=len(args.devices)) as gpu:
        workers = [
            gpu.submit(worker, device, remaining[start :: len(args.devices)])
            for start, device in enumerate(args.devices)
        ]
        for task in workers:
            task.result()

    predictions = []
    for part, expected in enumerate(parts):
        saved = read_jsonl(out / "parts" / f"{part:05d}.jsonl")
        verify_part(saved, expected, fields)
        predictions.extend(saved)
    write_jsonl(out / "predictions.jsonl", predictions)
    y = [r["label"] for r in predictions]
    scored = {}
    for field in fields:
        scores = [r[field] for r in predictions]
        values = metrics(y, scores)
        values["official_eer_percent"] = official_eer(
            {"official_metric": args.official_metric}, y, [-s for s in scores]
        )["eer_percent"]
        scored[field] = values
    fusion_summary = {}
    for name, runs in checkpoints.items():
        eers = [scored[f"{name}_seed{seed}"]["eer"] * 100 for seed in runs]
        fusion_summary[name] = {
            "roc_eer_percent_mean": statistics.mean(eers),
            "roc_eer_percent_seed_sd": statistics.stdev(eers),
        }
    primary = fusion_summary.get("typed_response", {})
    atomic_json(
        out / "result.json",
        {
            "dataset": dataset,
            "requested": count,
            "scored": len(predictions),
            "failed": 0,
            "scores": scored,
            "fusion": fusion_summary,
            "fusion_roc_eer_percent_mean": primary.get("roc_eer_percent_mean"),
            "fusion_roc_eer_percent_seed_sd": primary.get("roc_eer_percent_seed_sd"),
        },
    )
    atomic_json(
        out / "progress.json",
        {"stage": "completed", "scored": count, "requested": count},
    )


if __name__ == "__main__":
    main()
