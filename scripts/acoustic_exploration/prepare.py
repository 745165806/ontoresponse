"""Prepare the two development folds and join packed evidence to the current RawNet2."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml

from ontoresponse.common import atomic_json, file_info, read_jsonl, write_jsonl
from ontoresponse.data.prepare import validate_splits
from ontoresponse.evidence.dataset import load_batch
from ontoresponse.evidence.extract import extract
from ontoresponse.ontology.registry import OntologyRegistry
from ontoresponse.train.pilot import subset
from scripts.compare_rawnet2_fusion import NEW_EXPERT, historical_evidence
from scripts.round1_batch import pool_from_config

ROOT = Path("reports/acoustic-response-v2/pilot")
PAIRED = Path("reports/rawnet2-fusion-paired-20261120")
CFG = Path("configs/round1-batch.yaml")


def prepare(cfg):
    if any(
        (ROOT / name).exists() for name in ("fold0.jsonl", "fold1.jsonl", "pool.json")
    ):
        raise FileExistsError(
            "Use the existing development folds or a new output directory"
        )
    pool = pool_from_config(cfg)
    protocol = Path(cfg["data"]["asv2019"]) / "ASVspoof2019_LA_cm_protocols"
    attacks = {}
    for suffix in ("train.trn", "dev.trl"):
        for line in (
            (protocol / f"ASVspoof2019.LA.cm.{suffix}.txt").read_text().splitlines()
        ):
            _, ident, _, attack, _ = line.split()
            attacks[ident] = attack
    strata = defaultdict(list)
    for r in pool:
        strata[r["source_group"], r["label"]].append(
            dict(r, dataset="ASVspoof2019_LA", attack_id=attacks[r["id"]])
        )
    groups = sorted({r["source_group"] for r in pool})
    if len(groups) != 2:
        raise ValueError("The fixed design requires two source components")
    rng = np.random.default_rng(17)
    selected, counts = [], {}
    for g in groups:
        real, spoof = strata[g, 0], strata[g, 1]
        size = min(256, len(real), len(spoof))
        if not size:
            raise ValueError("No class coverage")
        counts[g] = dict(bonafide=len(real), spoof=len(spoof), selected_per_class=size)

        def draw(rows, count):
            rows = sorted(rows, key=lambda r: r["id"])
            return [rows[i] for i in rng.choice(len(rows), count, replace=False)]

        selected.extend(draw(real, size))
        by_attack = defaultdict(list)
        for r in spoof:
            by_attack[r["attack_id"]].append(r)
        # Proportional stratification with largest remainders, lexical tie break.
        quotas = {a: size * len(rows) // len(spoof) for a, rows in by_attack.items()}
        order = sorted(
            by_attack, key=lambda a: (-(size * len(by_attack[a]) % len(spoof)), a)
        )
        for a in order[: size - sum(quotas.values())]:
            quotas[a] += 1
        for a in sorted(quotas):
            selected.extend(draw(by_attack[a], quotas[a]))
    for fold, group in enumerate(groups):
        rows = [
            dict(r, role="fusion_train" if r["source_group"] == group else "fusion_val")
            for r in sorted(selected, key=lambda r: r["id"])
        ]
        validate_splits(rows)
        write_jsonl(ROOT / f"fold{fold}.jsonl", rows)
    shared = [
        {
            r["acoustic_source"]
            for r in pool
            if r["official_split"] == s and r["acoustic_source"]
        }
        for s in ("train", "dev")
    ]
    atomic_json(
        ROOT / "pool.json",
        dict(
            counts=counts,
            shared_acoustic_sources=len(set.intersection(*shared)),
            seed=17,
            selected=len(selected),
            sampling="proportional attack quotas; largest remainder",
            full_splits=dict(Counter(r["official_split"] for r in pool)),
        ),
    )
    print(counts, flush=True)


def raw_parts(rows, device):
    previous = json.loads((PAIRED / "pilot-config.json").read_text())[
        "rawnet2_extraction"
    ]
    development_ids = {r["id"] for r in read_jsonl(PAIRED / "development-audit.jsonl")}
    sources = {}
    keys = ["id", "origin_id", "source_group", "audio"]
    with TemporaryDirectory(prefix="ontoresponse-acoustic-raw-") as tmp:
        for cached in (True, False):
            fed = [
                {k: r[k] for k in keys}
                for r in rows
                if (r["id"] in development_ids) == cached
            ]
            if not fed:
                continue
            manifest = Path(tmp) / f"inference-{cached}.jsonl"
            write_jsonl(manifest, fed)
            local = dict(
                previous,
                experts=[NEW_EXPERT],
                runtime=dict(previous["runtime"], device=device),
            )
            if cached:
                wanted = {r["id"] for r in fed}
                idx = Path(tmp) / "existing.jsonl"
                records = []
                with (PAIRED / "extraction/extraction-0-of-1.jsonl").open() as fp:
                    for line in fp:
                        rec = json.loads(line)
                        if rec["id"] in wanted:
                            records.append(rec)
                            wanted.remove(rec["id"])
                        if not wanted:
                            break
                write_jsonl(idx, records)
            else:
                local.update(
                    cache=str(Path(tmp) / "cache"), output=str(Path(tmp) / "out")
                )
                idx = extract(local, manifest, max_origins=len(fed))["index"]
                records = read_jsonl(idx)
            batch = load_batch(local, idx, manifest, "inference")
            metadata = {r["id"]: r for r in records}
            for i, ident in enumerate(batch.ids):
                sources[ident] = (batch, i, metadata[ident]["views"])
            print("reused" if cached else "new", len(fed), flush=True)
    return sources, len(development_ids.intersection(sources))


def export(cfg, device):
    from .screen_features import save_evidence_batches

    if (ROOT / "evidence_raw.npz").exists():
        raise FileExistsError("Raw evidence already exported for this pilot")
    rows = read_jsonl(ROOT / "fold0.jsonl")
    history = Path(cfg["output"]) / "development"
    full = read_jsonl(history / "manifest.jsonl")
    requested = {r["id"]: r for r in rows}
    indices = [i for i, r in enumerate(full) if r["id"] in requested]
    if len(indices) != len(requested):
        raise ValueError("Selected IDs absent in development cache")
    historic, views = historical_evidence(
        history, full, indices, cfg["batch"]["extract_part_size"]
    )
    for r in historic.audit:
        if any(
            requested[r["id"]][k] != r[k]
            for k in (
                "audio",
                "origin_id",
                "speaker_id",
                "label",
                "source_group",
                "acoustic_source",
            )
        ):
            raise ValueError("Mapped request differs from packed evidence")
    raw, n_hit = raw_parts(rows, device)
    ids = historic.ids
    reg = OntologyRegistry()
    order = ["original", *reg.probe_ids]
    raw_id = NEW_EXPERT["id"]
    identity = raw[ids[0]][0].identities[raw_id]
    for ident in ids:
        b, i, v = raw[ident]
        if (
            v != views[ident]
            or [x["probe_id"] for x in v] != order
            or b.identities[raw_id] != identity
        ):
            raise ValueError("Incompatible probe or expert")
    names = [e["id"] for e in cfg["experts"][:2]] + [raw_id]
    identities = {k: historic.identities[k] for k in names[:2]}
    identities[raw_id] = identity
    for e in [*cfg["experts"][:2], NEW_EXPERT]:
        meta = identities[e["id"]]
        if (
            meta["crop"] != cfg["crop"]
            or meta["checkpoint"] != file_info(e["checkpoint"])
            or (meta["score_direction"], meta["spoof_index"], meta["bonafide_index"])
            != ("higher_is_spoof", 0, 1)
        ):
            raise ValueError("Cached identity/crop/direction mismatch")
    batch = replace(
        historic,
        hidden=[
            *historic.hidden[:2],
            torch.stack([raw[k][0].hidden[0][raw[k][1]] for k in ids]),
        ],
        scores=torch.cat(
            [
                historic.scores[:, :2],
                torch.stack([raw[k][0].scores[raw[k][1]] for k in ids]),
            ],
            1,
        ),
        valid=torch.cat(
            [
                historic.valid[:, :2],
                torch.stack([raw[k][0].valid[raw[k][1]] for k in ids]),
            ],
            1,
        ),
        identities=identities,
        audit=[requested[k] for k in ids],
    )
    batches = [
        subset(
            batch,
            torch.tensor(
                [i for i, k in enumerate(ids) if requested[k]["role"] == role]
            ),
        )
        for role in ("fusion_train", "fusion_val")
    ]
    save_evidence_batches(ROOT / "evidence_raw.npz", batches, names, order)
    atomic_json(
        ROOT / "evidence-info.json",
        dict(
            experts=identities,
            views=order,
            hidden=[h.shape[-1] for h in batch.hidden],
            quality=list(batch.quality.shape),
            scores=list(batch.scores.shape),
            missing=int((~batch.valid).sum()),
            rawnet2_cached_ids=n_hit,
            rawnet2_new_views=(len(rows) - n_hit) * len(order),
        ),
    )
    print("exported", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "export"])
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    torch.set_num_threads(4)
    config = yaml.safe_load(CFG.read_text())
    if args.action == "prepare":
        prepare(config)
    else:
        export(config, args.device)
