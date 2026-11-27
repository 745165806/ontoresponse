"""Join cached SSL margins to a single original/MP3 specialist observation per trial."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from ontoresponse.common import atomic_json, read_jsonl, write_jsonl
from ontoresponse.data.audio import read_audio
from ontoresponse.experts.base import AudioInput, FrozenExpert
from ontoresponse.ontology.registry import OntologyRegistry
from scripts.acoustic_exploration.df_vcc_original import cached_hidden
from scripts.acoustic_exploration.ssl_diagnostic import PILOT, SSL

VIEWS = ("original", "mp3")
MAX_PART = 256
PREVIOUS_DF = Path("reports/acoustic-response-v2/df-vcc-original-pilot-20261122")


def ssl_identity():
    return json.loads((PILOT / "evidence-info.json").read_text())["experts"][SSL]


def read_pack_scores(history, wanted, cfg):
    archive = read_jsonl(history / "manifest.jsonl")
    ids = {r["id"]: r for r in wanted}
    identity = ssl_identity()
    axis = [e["id"] for e in cfg["experts"]].index(SSL)
    size = cfg["batch"]["extract_part_size"]
    scores = {}
    expected_views = list(OntologyRegistry().probe_ids)
    for start in range(0, len(archive), size):
        chunk = archive[start : start + size]
        offsets = [i for i, r in enumerate(chunk) if r["id"] in ids]
        if not offsets:
            continue
        path = history / "parts" / f"{start // size:05d}" / "evidence.pt"
        if not path.is_file():
            continue
        pack = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        b = pack["batch"]
        if b.audit != chunk or b.ids != [r["id"] for r in chunk]:
            raise ValueError(f"Pack IDs differ: {path}")
        if b.identities[SSL] != identity or list(pack["probe_ids"]) != expected_views:
            raise ValueError(f"SSL expert or original view identity differs: {path}")
        for i in offsets:
            trial = chunk[i]["id"]
            expected = ids[trial]
            if any(expected[k] != chunk[i][k] for k in ("audio", "label", "id")):
                raise ValueError("Packed SSL score belongs to a different request")
            if b.valid[i, axis, 0] and np.isfinite(b.scores[i, axis, 0]):
                scores[trial] = float(b.scores[i, axis, 0])
    return {k: (v, "round1_original_pack") for k, v in scores.items()}


def df_ssl(rows, cfg):
    scores = {}
    wanted = {r["id"]: r for r in rows}
    old = {r["id"]: r for r in read_jsonl(PREVIOUS_DF / "manifest.jsonl")}
    with np.load(PREVIOUS_DF / "evidence_raw.npz", allow_pickle=False) as pack:
        identity = json.loads(str(pack["metadata"]))["expert_identities"][SSL]
        if identity != ssl_identity() or pack["probe_ids"].tolist() != ["original"]:
            raise ValueError("Earlier DF evidence SSL identity changed")
        for i, ident in enumerate(pack["ids"]):
            if ident in wanted and pack["valid"][i, 0, 0]:
                if (
                    wanted[ident]["audio"] != old[ident]["audio"]
                    or wanted[ident]["label"] != old[ident]["label"]
                ):
                    raise ValueError("DF archive request differs from expanded sample")
                scores[str(ident)] = float(pack["scores"][i, 0, 0]), "df_pilot_original"
    spec = next(e for e in cfg["experts"] if e["id"] == SSL)
    missing = [r for r in rows if r["id"] not in scores]
    hidden, w, b, cache = cached_hidden(missing, spec, cfg["crop"])
    for ident, h in hidden.items():
        logits = torch.nn.functional.linear(torch.as_tensor(h), w, b)
        scores[ident] = (
            float(logits[spec["spoof_index"]] - logits[spec["bonafide_index"]]),
            "verified_tta_original_head",
        )
    return scores


def ssl_for(rows, split, cfg, device):
    history = Path(cfg["output"])
    if split == "df_selection":
        scores = df_ssl(rows, cfg)
    else:
        history = (
            history / "development"
            if split in ("train", "dev")
            else history / "test_evidence" / split
        )
        scores = read_pack_scores(history, rows, cfg)
    missing = [r for r in rows if r["id"] not in scores]
    if not missing:
        return scores, {}
    print(f"{split} needs SSL original inference for {len(missing)} rows", flush=True)
    spec = next(e for e in cfg["experts"] if e["id"] == SSL)
    model = FrozenExpert(spec, cfg["crop"], device)
    if model.identity != ssl_identity():
        raise ValueError("Current SSL expert differs from reference")
    bsize = 16
    errors = {}
    try:
        for start in range(0, len(missing), bsize):
            inputs = []
            for r in missing[start : start + bsize]:
                try:
                    inputs.append(AudioInput(r["id"], read_audio(r["audio"])))
                except (ValueError, OSError, RuntimeError) as e:
                    errors[r["id"]] = str(e)
            if not inputs:
                continue
            pred = model.predict_utterances(inputs, batch_size=bsize)
            if pred.ids != [item.id for item in inputs]:
                raise ValueError("SSL inferred order drifted")
            for j, ident in enumerate(pred.ids):
                if pred.valid[j]:
                    scores[ident] = (
                        float(pred.spoof_margins[j]),
                        "frozen_original_forward",
                    )
                else:
                    errors[ident] = "Frozen expert returned invalid observation"
    finally:
        model.close()
        del model
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    return scores, errors


def observe_part(models, features, device):
    from .specialists import KIND, observe_batch

    vals = [
        dict(
            id=i,
            segment=segment,
            failures=issues,
            observation_scores=[[None, None], [None, None]],
            valid=[[False, False], [False, False]],
        )
        for i, _, segment, issues in features
    ]
    for k, name in enumerate(KIND):
        model, stats = models[name]
        for j, view in enumerate(VIEWS):
            ix = [i for i, (_, x, _, _) in enumerate(features) if (name, view) in x]
            s = observe_batch(
                model, [features[i][1][name, view] for i in ix], stats, device
            )
            for i, v in zip(ix, s, strict=True):
                if np.isfinite(v):
                    vals[i]["observation_scores"][k][j] = v
                    vals[i]["valid"][k][j] = True
                else:
                    vals[i]["failures"][f"{name}:{view}"] = (
                        "Nonfinite trained specialist score"
                    )
    return vals


def export(out, split, rows, cfg, workers, device, check_budget, ssl_prepared=None):
    from .specialists import features_for, load_models

    stage = out / "observations" / split
    stage.mkdir(parents=True, exist_ok=True)
    path = stage / "records.jsonl"
    if path.is_file():
        existing = read_jsonl(path)
        if [r["id"] for r in existing] != [r["id"] for r in rows]:
            raise ValueError(f"Observation coverage differs for {split}")
        return existing
    scores, errors = (
        ssl_prepared if ssl_prepared is not None else ssl_for(rows, split, cfg, device)
    )
    models = load_models(out, device)
    parts = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(rows), MAX_PART):
            check_budget()
            part = stage / f"{start // MAX_PART:05d}.jsonl"
            req = rows[start : start + MAX_PART]
            if part.is_file():
                batch = read_jsonl(part)
            else:
                # The audio worker receives IDs and audio paths only.
                files = [dict(id=r["id"], audio=r["audio"]) for r in req]
                features = list(
                    pool.map(partial(features_for, mp3=True), files, chunksize=4)
                )
                batch = observe_part(models, features, device)
                for record, r in zip(batch, req, strict=True):
                    ident = record["id"]
                    raw, where = scores.get(ident, (None, "missing"))
                    record.update(
                        ssl_raw=raw,
                        ssl_source=where,
                        ssl_error=errors.get(ident),
                        condition="original_plus_mp3_64",
                        origin_id=r["origin_id"],
                        source_group=r["source_group"],
                        base_recording_id=r.get("base_recording_id", r["origin_id"]),
                        correspondence="same_utterance_ssl__same_segment_specialists",
                    )
                write_jsonl(part, batch)
            if [r["id"] for r in batch] != [r["id"] for r in req]:
                raise ValueError(f"Observation part order differs: {part}")
            parts.extend(batch)
            if start // MAX_PART % 16 == 0:
                print(f"{split} evidence {len(parts)}/{len(rows)}", flush=True)
    write_jsonl(path, parts)
    summary = dict(
        requested=len(rows),
        ssl_valid=sum(r["ssl_raw"] is not None for r in parts),
        ssl_sources=dict(Counter(r["ssl_source"] for r in parts)),
        full_valid=sum(all(all(x) for x in r["valid"]) for r in parts),
        all_specialists_missing=sum(not any(any(x) for x in r["valid"]) for r in parts),
    )
    atomic_json(stage / "coverage.json", summary)
    return parts
