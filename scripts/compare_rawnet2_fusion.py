"""Bounded replacement pilot with identical RawNet2 inputs and paired fusion seeds."""

import argparse
import copy
import json
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import yaml

from ontoresponse.common import atomic_json, read_jsonl, write_jsonl
from ontoresponse.data.prepare import validate_splits
from ontoresponse.evaluation.metrics import metrics
from ontoresponse.evidence.cache import Cache
from ontoresponse.evidence.dataset import load_batch
from ontoresponse.evidence.extract import extract
from ontoresponse.experts.base import AudioInput, FrozenExpert
from ontoresponse.models.factory import build_model, matched_width, parameter_count
from ontoresponse.ontology.registry import OntologyRegistry, validate_evidence
from ontoresponse.train.development import require_role
from ontoresponse.train.fit import restore
from ontoresponse.train.pilot import predict_batches, subset
from scripts.round1_batch import refit

SIZE_PER_STAGE = 256
SAMPLE_SEED = 20261120
FUSION_SEEDS = (17, 29, 43)
NEW_EXPERT = {
    "id": "rawnet2_retrained",
    "kind": "rawnet2_author",
    "repository": "external/rawnet2_author",
    "module": "model.py",
    "config": "model_config_RawNet2.yaml",
    "checkpoint": "reports/rawnet2-single-20261117/best.pt",
    "state_key": "model_state",
    "spoof_index": 0,
    "bonafide_index": 1,
    "task_trained": True,
    "supervision": {
        "training": "ASVspoof2019_LA_official_train",
        "selection": "ASVspoof2019_LA_official_dev",
        "independent_holdout": False,
    },
}


def sample_stage(source, development):
    rows = read_jsonl(source / "manifest.jsonl")
    strata = {}
    for idx, row in enumerate(rows):
        key = (row["source_group"], row["label"]) if development else row["label"]
        strata.setdefault(key, []).append(idx)
    if len(strata) != (4 if development else 2):
        raise ValueError("Unexpected sampling strata")
    rng = random.Random(SAMPLE_SEED)
    count = SIZE_PER_STAGE // len(strata)
    indices = sorted(i for k in sorted(strata) for i in rng.sample(strata[k], count))
    return rows, indices


def historical_evidence(source, rows, indices, part_size):
    by_part = {}
    for index in indices:
        part, offset = divmod(index, part_size)
        by_part.setdefault(part, []).append(offset)
    batches, views = [], {}
    for part, offsets in by_part.items():
        folder = source / "parts" / f"{part:05d}"
        packed = torch.load(
            folder / "evidence.pt", map_location="cpu", weights_only=False, mmap=True
        )
        batch = subset(packed["batch"], torch.tensor(offsets, dtype=torch.long))
        expected = [rows[part * part_size + i] for i in offsets]
        if batch.audit != expected or batch.ids != [r["id"] for r in expected]:
            raise ValueError("Historical evidence does not match sampled requests")
        current_ids = set(batch.ids)
        with (folder / "extraction-0-of-1.jsonl").open() as stream:
            for line in stream:
                rec = json.loads(line)
                if rec["id"] in current_ids:
                    views[rec["id"]] = rec["views"]
                    current_ids.remove(rec["id"])
                    if not current_ids:
                        break
        if current_ids:
            raise ValueError("Missing historical probe artifact")
        batches.append(batch)
    first = batches[0]
    if any(batch.identities != first.identities for batch in batches):
        raise ValueError("Mixed historical expert identities")
    shared = replace(
        first,
        ids=sum((b.ids for b in batches), []),
        hidden=[
            torch.cat([b.hidden[i] for b in batches]) for i in range(len(first.hidden))
        ],
        scores=torch.cat([b.scores for b in batches]),
        valid=torch.cat([b.valid for b in batches]),
        quality=torch.cat([b.quality for b in batches]),
        labels=torch.cat([b.labels for b in batches]),
        groups=sum((b.groups for b in batches), []),
        origins=sum((b.origins for b in batches), []),
        audit=sum((b.audit for b in batches), []),
    )
    return shared, views


def fuse_evidence(historical, raw, which, role):
    if (
        historical.ids != raw.ids
        or not historical.valid.all()
        or not raw.valid[:, which].all()
    ):
        raise ValueError("Incomplete or unpaired expert observations")
    name = list(raw.identities)[which]
    identities = {k: v for k, v in historical.identities.items() if k != "rawnet2"}
    identities[name] = raw.identities[name]
    return replace(
        historical,
        hidden=[*historical.hidden[:2], raw.hidden[which]],
        scores=torch.cat(
            [historical.scores[:, :2], raw.scores[:, which : which + 1]], dim=1
        ),
        valid=torch.cat(
            [historical.valid[:, :2], raw.valid[:, which : which + 1]], dim=1
        ),
        audit=[dict(r, role=role) for r in historical.audit],
        identities=identities,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument(
        "--cache", type=Path, help="Reuse measurements from a previous run"
    )
    parser.add_argument(
        "--base-config", default=Path("configs/round1-batch.yaml"), type=Path
    )
    args = parser.parse_args()
    cfg = yaml.safe_load(args.base_config.read_text())
    original = Path(cfg["output"])
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    assert [e["id"] for e in cfg["experts"]] == ["aasist", "ssl_aasist", "rawnet2"]
    reg = OntologyRegistry()
    stages = {"development": original / "pilot"}
    stages.update(
        {d: original / "test_evidence" / d for d in cfg["batch"]["test_datasets"]}
    )
    if len(stages) * SIZE_PER_STAGE > 1024:
        raise ValueError("Pilot exceeds 1,024 source requests")

    sampled, audit = {}, {}
    for stage, source in stages.items():
        rows, indices = sample_stage(source, stage == "development")
        sampled[stage] = (rows, indices)
        audit[stage] = [rows[i] for i in indices]
    validate_splits([r for ledger in audit.values() for r in ledger])
    raw_specs = [cfg["experts"][-1], NEW_EXPERT]
    raw_cfg = dict(
        cfg,
        experts=raw_specs,
        runtime=dict(
            cfg["runtime"],
            device=args.device,
            budget="pilot",
            expert_inference={
                e["id"]: {"batch_size": 32, "cudnn_allow_tf32": False}
                for e in raw_specs
            },
        ),
        output=str(out / "extraction"),
        cache=str(args.cache or (out / "cache")),
    )
    widths = {"typed_response": 64, "relation_tied": 64}
    dims = [160, 160, 1024]
    target = parameter_count(build_model(dims, reg, "typed_response", 64))
    widths["response_mlp"] = matched_width(dims, reg, "response_mlp", target)
    epochs = 16
    optim = dict(learning_rate=0.001, weight_decay=0.0001, batch_size=32)
    atomic_json(
        out / "pilot-config.json",
        {
            "scope": "bounded integration pilot on previously evaluated domains",
            "sampling_seed": SAMPLE_SEED,
            "n_per_stage": SIZE_PER_STAGE,
            "development_sampling": "equal selected requests per source component and class from Round 1 pilot",
            "test_sampling": "equal requests per class within each saved protocol, fixed before fusion fitting",
            "historical_experts": cfg["experts"][:2],
            "rawnet2_extraction": raw_cfg,
            "fusion_widths": widths,
            "fusion_seeds": FUSION_SEEDS,
            "fusion_epochs": epochs,
            "fusion_optimizer": optim,
            "selection": "fixed epoch count and architecture from pilot design; no test-based selection",
        },
    )
    for stage, ledger in audit.items():
        write_jsonl(out / f"{stage}-audit.jsonl", ledger)
    fed = [r for ledger in audit.values() for r in ledger]
    manifest = out / "inference.jsonl"
    write_jsonl(
        manifest,
        [{k: r[k] for k in ("id", "audio", "origin_id", "source_group")} for r in fed],
    )

    # Confirm the real adapter and score orientation against the selected author checkpoint.
    from ontoresponse.data.audio import read_audio

    item = fed[0]
    smoke = FrozenExpert(NEW_EXPERT, cfg["crop"], args.device)
    check = smoke.check_upstream(AudioInput(item["id"], read_audio(item["audio"])))
    smoke.close()
    del smoke
    atomic_json(out / "adapter-check.json", check)
    print("Real new checkpoint adapter check passed", flush=True)

    result = extract(raw_cfg, manifest, max_origins=len(fed))
    records = read_jsonl(result["index"])
    cache = Cache(raw_cfg["cache"])
    validate_evidence(raw_cfg, records, cache)
    raw = load_batch(raw_cfg, result["index"], manifest, "inference")
    if (
        len(raw.ids) != len(fed)
        or not raw.valid.all()
        or [x.shape[-1] for x in raw.hidden] != [1024, 1024]
    ):
        raise ValueError(
            "Incomplete RawNet2 evidence or unexpected embedding dimension"
        )
    record_by_id = {r["id"]: r for r in records}
    offsets = {i: n for n, i in enumerate(raw.ids)}
    evidence = {}
    for stage, source in stages.items():
        rows, indices = sampled[stage]
        shared, views = historical_evidence(
            source, rows, indices, cfg["batch"]["extract_part_size"]
        )
        if any(record_by_id[i]["views"] != views[i] for i in shared.ids):
            raise ValueError(
                f"Regenerated probe artifacts differ from historical identifiers for {stage}"
            )
        raw_stage = subset(
            raw, torch.tensor([offsets[i] for i in shared.ids], dtype=torch.long)
        )
        print(
            f"{stage} aligned {len(shared.ids)} requests and all seven probe artifacts",
            flush=True,
        )
        role = "fusion_train" if stage == "development" else "test"
        evidence[stage] = [fuse_evidence(shared, raw_stage, i, role) for i in range(2)]
    atomic_json(
        out / "coverage.json",
        {
            stage: {"requests": len(audit[stage]), "probe_artifacts_match": True}
            for stage in stages
        },
    )

    training = {}
    for branch, i in (("old_rawnet2", 0), ("retrained_rawnet2", 1)):
        local = copy.deepcopy(cfg)
        local.update(
            output=str(out / branch),
            pilot=optim,
            runtime=dict(cfg["runtime"], device=args.device),
        )
        local["experts"] = [*cfg["experts"][:2], raw_specs[i]]
        train = evidence["development"][i]
        require_role(train, "fusion_train")
        training[branch] = {}
        for name, width in widths.items():
            training[branch][name] = {
                seed: refit(local, name, seed, train, width, epochs, reg)
                for seed in FUSION_SEEDS
            }
            print(f"{branch} {name} checkpoints complete", flush=True)
    atomic_json(out / "models-ready.json", training)

    summary = {}
    for stage in stages:
        if stage == "development":
            continue
        a, b = evidence[stage]
        predictions = [
            dict(
                id=r["id"],
                label=r["label"],
                source_group=r["source_group"],
                old_rawnet2=float(a.scores[j, 2, 0]),
                retrained_rawnet2=float(b.scores[j, 2, 0]),
            )
            for j, r in enumerate(a.audit)
        ]
        labels = [r["label"] for r in predictions]
        standalone = {
            branch: metrics(labels, [r[branch] for r in predictions])
            for branch in training
        }
        output = {}
        for name, width in widths.items():
            by_branch = {branch: {} for branch in training}
            for i, (branch, runs) in enumerate(training.items()):
                batch = evidence[stage][i]
                for seed, path in runs[name].items():
                    checkpoint, model, stats, registry = restore(path, args.device)
                    if set(batch.ids) & set(checkpoint["train_ids"]):
                        raise ValueError("Test ID seen in training")
                    prediction = predict_batches(model, batch, stats, registry, 128)
                    if not prediction.observed.all():
                        raise ValueError("Test coverage incomplete")
                    logits = prediction.logits.tolist()
                    by_branch[branch][seed] = metrics(labels, logits)
                    for row, logit in zip(predictions, logits, strict=True):
                        row[f"{name}/{branch}/seed{seed}"] = logit
            deltas = [
                by_branch["retrained_rawnet2"][s]["eer"]
                - by_branch["old_rawnet2"][s]["eer"]
                for s in FUSION_SEEDS
            ]
            output[name] = {
                "width": width,
                "parameters": parameter_count(build_model(dims, reg, name, width)),
                "metrics": by_branch,
                "eer_delta_new_minus_old_by_seed": dict(zip(FUSION_SEEDS, deltas)),
                "mean_eer_delta": float(np.mean(deltas)),
            }
        summary[stage] = {
            "requested": len(labels),
            "failed": 0,
            "single_expert": standalone,
            "fusion": output,
        }
        write_jsonl(out / f"{stage}-predictions.jsonl", predictions)
        print(f"{stage} paired evaluation saved", flush=True)
    atomic_json(out / "result.json", summary)


if __name__ == "__main__":
    main()
