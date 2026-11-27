"""Two-way frozen-SSL development screen on a fixed ASVspoof2021 DF VCC sample."""

import argparse
import csv
import io
import json
import re
import tarfile
import time
from collections import Counter, defaultdict
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from ontoresponse.common import Blocked, atomic_json, file_info, read_jsonl, write_jsonl
from ontoresponse.data.audio import coverage, quality
from ontoresponse.data.connected import connected_groups
from ontoresponse.data.prepare import asv_label, validate_splits
from ontoresponse.evaluation.metrics import metrics
from ontoresponse.experts.base import AudioInput, FrozenExpert

from . import acoustic_features as acoustic
from . import screen_features as screen
from .ssl_diagnostic import threshold

SOURCES = ("vcc2018", "vcc2020")
ROLE = dict(
    official_subset="eval",
    project_role="development_exploration",
    independent_confirmation=False,
)
PILOT = Path("reports/acoustic-response-v2/pilot")
TTA = Path(os.environ.get("ONTORESPONSE_TTA_ROOT", "../TTA")) / "outputs_v2/ssl_aasist"


def prepare(out, data, archive_path, *, retain_manifest=None):
    keys = Path(data["asv2021df_keys"]) / "DF/CM/trial_metadata.txt"
    df_root = Path(data["asv2021df"])
    audio_dirs = sorted(df_root.glob("*/ASVspoof2021_DF_eval/flac"))
    key_rows = {}
    for parts in map(str.split, keys.open()):
        if parts[3] in SOURCES:
            key_rows[parts[1]] = parts
    targets, variants = {}, defaultdict(dict)
    with tarfile.open(archive_path) as archive:
        mapping = io.TextIOWrapper(archive.extractfile("ASVspoof2021_DF_VCC_MetaInfo.tsv"))
        seen = set()
        for row in csv.DictReader(mapping, delimiter="\t"):
            ident = row["ASVspoof_ID"]
            speaker, _, codec, source, attack, label, trim, subset, vocoder, *_ = key_rows[ident]
            if ident in seen:
                raise ValueError(f"Duplicate VCC mapping trial {ident}")
            seen.add(ident)
            y = asv_label(label)
            parent = row["VC_source_VCC_ID" if y else "VCC_ID"]
            match = re.fullmatch(r"([A-Z0-9]+)[/_](E?\d+)(?:_(HUB|SPO))?", parent)
            target = row["TTS_VC_target_speaker"]
            if not match or target != speaker or (not y and match[1] != speaker):
                raise Blocked(
                    f"Cannot resolve VCC speaker/source for {ident}: {parent}, {target}, {speaker}"
                )
            # Normalize the official source aliases, with no year prefix on identities.
            src = f"vcc:{match[1]}/{match[2]}"
            base = f"{src}:vc:{target}:{attack}" if y else src
            record = dict(
                id=ident,
                origin_id=ident,
                base_recording_id=base,
                speaker_id=f"vcc:{target}",
                linked_speaker_ids=[f"vcc:{match[1]}"],
                source_ids=[src],
                source=source,
                label=y,
                codec=codec,
                trim=trim,
                attack_id=attack,
                vocoder=vocoder,
                **ROLE,
            )
            record["official_subset"] = subset
            existing = targets.setdefault(base, record)
            if any(existing[k] != record[k] for k in ("label", "speaker_id", "source_ids")):
                raise Blocked(f"Ambiguous VCC target identity {base}")
            condition = (subset, trim, codec, source)
            if condition in variants[base]:
                raise Blocked(f"More than one official VCC trial for {base} in {condition}")
            variants[base][condition] = record
    if seen != set(key_rows):
        raise Blocked("VCC keys are missing official source mappings")

    # Collapse codec variants only after mapping every official VCC trial.
    grouped = connected_groups(
        [dict(row, id=base, origin_id=base) for base, row in targets.items()],
        {base: row["source_ids"] for base, row in targets.items()},
    )
    group_sources = defaultdict(set)
    for base, rows in variants.items():
        group_sources[grouped[base]].update(r["source"] for r in rows.values())
    mixed = {group for group, sources in group_sources.items() if len(sources) > 1}
    buckets = defaultdict(list)
    excluded = Counter()
    for base, by_codec in variants.items():
        for (subset, trim, codec, _), row in by_codec.items():
            if (subset, trim) == ("eval", "notrim"):
                key = codec, row["source"], row["label"]
                if grouped[base] in mixed:
                    excluded[key] += 1
                else:
                    buckets[key].append(dict(row, source_group=grouped[base]))
    common = set.intersection(
        *[
            {c for c, src, label in buckets if (src, label) == (s, y)}
            for s in SOURCES
            for y in (0, 1)
        ]
    )
    metadata = dict(
        **ROLE,
        keys=str(keys),
        mapping=str(archive_path),
        full_vcc_trials=len(seen),
        full_vcc_base_recordings=len(targets),
        source_components=len(group_sources),
        mixed_components=len(mixed),
        mixed_base_recordings=sum(g in mixed for g in grouped.values()),
        seed=17,
    )
    atomic_json(out / "selection.json", metadata)
    if not common:
        raise Blocked("No common codec with both labels after exclusion of mixed components")
    if retain_manifest and "nocodec" not in common:
        raise Blocked("Expanded DF selection requires the original nocodec condition")
    codec = "nocodec" if "nocodec" in common else min(common)
    retained = {r["id"]: r for r in read_jsonl(retain_manifest)} if retain_manifest else {}
    rng = np.random.default_rng(17)
    selected = []
    for source in SOURCES:
        candidates = [sorted(buckets[codec, source, y], key=lambda r: r["id"]) for y in (0, 1)]
        n = min(256, *map(len, candidates))
        for part in candidates:
            if retain_manifest:
                selected.extend(expand_strata(part, retained, rng))
            else:
                selected.extend(part[i] for i in rng.choice(len(part), n, replace=False))
    for r in selected:
        paths = [d / (r["id"] + ".flac") for d in audio_dirs]
        paths = [p for p in paths if p.is_file()]
        if len(paths) != 1:
            raise Blocked(f"Expected one local audio file for {r['id']}, got {len(paths)}")
        r["audio"] = str(paths[0])
    selected.sort(key=lambda r: r["id"])
    for field in (
        "origin_id",
        "base_recording_id",
        "source_group",
        "speaker_id",
        "linked_speaker_ids",
        "source_ids",
    ):
        identities = [set() for _ in SOURCES]
        for row in selected:
            value = row[field]
            identities[SOURCES.index(row["source"])].update(
                value if isinstance(value, list) else [value]
            )
        if identities[0] & identities[1]:
            raise ValueError(f"Cross-source overlap in {field}")
    if retained and not retained.keys() <= {r["id"] for r in selected}:
        raise ValueError("Expanded DF selection lost an original trial")
    for fold, source in enumerate(SOURCES if not retain_manifest else ()):
        rows = [
            dict(r, role="fusion_train" if r["source"] == source else "fusion_val")
            for r in selected
        ]
        validate_splits(rows)
        write_jsonl(out / f"fold{fold}.jsonl", rows)
    write_jsonl(out / "manifest.jsonl", selected)
    metadata.update(
        codec=codec,
        common_codecs=sorted(common),
        selected=len(selected),
        candidate_counts={s: [len(buckets[codec, s, y]) for y in (0, 1)] for s in SOURCES},
        excluded_counts={s: [excluded[codec, s, y] for y in (0, 1)] for s in SOURCES},
    )
    atomic_json(out / "selection.json", metadata)


def expand_strata(candidates, retained, rng):
    kept = [r for r in candidates if r["id"] in retained]
    for row in kept:
        if any(row[k] != retained[row["id"]][k] for k in
               ("label", "source", "source_group", "base_recording_id", "codec", "trim")):
            raise ValueError(f"Retained DF identity differs for {row['id']}")
    quota = min(2048, len(candidates)) - len(kept)
    strata = defaultdict(list)
    for row in candidates:
        if row["id"] not in retained:
            strata[row["attack_id"], row["speaker_id"]].append(row)
    total = len(candidates) - len(kept)
    if not quota:
        return kept
    slots = {key: quota * len(part) // total for key, part in strata.items()}
    order = sorted(strata, key=lambda key: (-(quota * len(strata[key]) % total), key))
    for key in order[:quota - sum(slots.values())]:
        slots[key] += 1
    for key, part in sorted(strata.items()):
        kept.extend(part[i] for i in rng.choice(len(part), slots[key], replace=False))
    return kept


def cached_hidden(rows, spec, crop):
    root = TTA / "cache-target-asv2021_df_eval"
    bundle = TTA / "frozen"
    job_path = root.with_suffix(".shards") / "shard-00000-of-00001.job.json"
    index = json.loads((root / "index.json").read_text())
    job = json.loads(job_path.read_text())
    export = json.loads((bundle / "bundle.json").read_text())
    ident = index["identity"]
    preprocess = dict(
        decode="soundfile_float32_mono_mean_require_16khz",
        eval_unit="repeat_or_crop_first_64600",
        train_unit="repeat_or_random_crop_64600_seed_epoch_sample_index",
    )
    if (
        job["cache_identity"] != ident
        or job["bundle_ref"] != str(bundle / "bundle.json")
        or index["status"] != "READY"
        or not Path(spec["checkpoint"]).samefile(ident["checkpoint_ref"])
        or export["checkpoint_ref"] != ident["checkpoint_ref"]
        or export["initialization"]["artifact_ref"] != spec["frontend"]
        or export["preprocess"] != ident["preprocess"]
        or ident["preprocess"] != preprocess
        or crop
        != dict(
            samples=64600,
            starts=[0],
            padding="repeat",
            aggregation="mean_hidden_mean_logits",
        )
        or job["numerical_mode"] != ident["numerical_mode"]
        or "input_condition" in job["numerical_mode"]
        or export["class_index_map"]
        != dict(spoof=spec["spoof_index"], bonafide=spec["bonafide_index"])
    ):
        raise ValueError("TTA view/cache identity differs from the current original SSL expert")
    frozen = torch.load(
        bundle / export["detector_state_ref"],
        map_location="cpu",
        mmap=True,
        weights_only=False,
    )
    current = torch.load(spec["checkpoint"], map_location="cpu", mmap=True, weights_only=False)
    a, b = frozen["model_state"], current[spec["state_key"]]
    if (
        frozen["architecture"]["repository_ref"] != spec["repository"]
        or a.keys() != b.keys()
        or any(not torch.equal(a[k], b[k]) for k in a)
    ):
        raise ValueError("TTA frozen state differs from current SSL expert")
    weight, bias = b["out_layer.weight"], b["out_layer.bias"]
    wanted = {r["id"]: Path(r["audio"]) for r in rows}
    paths = {}
    with Path(job["manifest_ref"]).open() as f:
        for line in f:
            r = json.loads(line)
            if r["sample_id"] in wanted:
                paths[r["sample_id"]] = Path(job["data_roots"][r["root_key"]]) / r["audio_relpath"]
    matched = {i for i, p in paths.items() if wanted[i] == p}
    hidden = {}
    for chunk in index["chunks"]:
        ids = json.loads((root / chunk["ids_ref"]).read_text())
        offsets = [(i, ident) for i, ident in enumerate(ids) if ident in matched]
        if not offsets:
            continue
        try:
            data = np.load(root / chunk["array_ref"], mmap_mode="r", allow_pickle=False)
        except FileNotFoundError:
            continue
        if (
            data.shape != (len(ids), index["num_views"], weight.shape[1])
            or data.dtype != np.float32
        ):
            raise ValueError("TTA cached shape or dtype mismatch")
        for i, ident in offsets:
            if ident in hidden:
                raise ValueError(f"Duplicate TTA cache ID: {ident}")
            if np.isfinite(data[i, 0]).all():
                hidden[ident] = data[i, 0].copy()
    return hidden, weight, bias, str(root)


def extract(out, cfg, device):
    spec = next(s for s in cfg["experts"] if s["id"] == "ssl_aasist")
    crop = cfg["crop"]
    identity = json.loads((PILOT / "evidence-info.json").read_text())["experts"][spec["id"]]
    for name, path in (
        ("checkpoint", spec["checkpoint"]),
        ("frontend", spec["frontend"]),
        ("source", Path(spec["repository"]) / spec["module"]),
    ):
        if identity[name] != file_info(path):
            raise Blocked(f"Phase 1 SSL {name} metadata has changed")
    rows = read_jsonl(out / "manifest.jsonl")
    try:
        hits, weight, bias, cache_path = cached_hidden(rows, spec, crop)
        rejection = None
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        hits, cache_path = {}, None
        rejection = str(exc)
    print(f"Compatible SSL original cache rows: {len(hits)}/{len(rows)}", flush=True)
    if rejection:
        print(f"Cache rejected: {rejection}", flush=True)
    records, measurements, evidence, pending = [], [], {}, []
    x = np.zeros((len(rows), 16), dtype=np.float32)
    valid = np.zeros(x.shape, dtype=bool)
    for j, r in enumerate(rows):
        ident = r["id"]
        try:
            wave, rate, decode = acoustic.read_audio_with_metadata(r["audio"])
            x[j], valid[j], details = acoustic.extract_features(
                wave, rate, include_periodicity=False
            )
            span = coverage(len(wave), crop)
            if span["unique_samples"] != details["crop_stop"] or span["starts"] != [
                details["crop_start"]
            ]:
                raise ValueError("Acoustic and SSL windows disagree")
            measurements.append(dict(id=ident, **details, audio_decode=decode))
            q = quality(wave)
            if ident in hits and decode["reader"] == "soundfile":
                h = hits[ident]
                logits = torch.nn.functional.linear(torch.from_numpy(h), weight, bias)
                score = float(logits[spec["spoof_index"]] - logits[spec["bonafide_index"]])
                evidence[ident] = h, score, q
                records.append(dict(id=ident, status="cached"))
            else:
                pending.append((AudioInput(ident, wave), q))
        except (ValueError, RuntimeError, OSError) as exc:
            records.append(dict(id=ident, status="failed", reason=str(exc)))
    if pending:
        print(f"Original SSL forward needed for {len(pending)} rows on {device}", flush=True)
        expert = FrozenExpert(spec, crop, device)
        if expert.identity != identity:
            raise Blocked("Original-only inference expert differs from the fixed phase 1 expert")
        try:
            for item, q in pending:
                try:
                    pred = expert.predict_utterances([item])
                    if pred.ids != [item.id] or not pred.valid[0]:
                        raise ValueError("Invalid original SSL output")
                    evidence[item.id] = (
                        pred.embeddings[0].numpy(),
                        float(pred.spoof_margins[0]),
                        q,
                    )
                    records.append(dict(id=item.id, status="inferred"))
                except (ValueError, RuntimeError, OSError) as exc:
                    records.append(dict(id=item.id, status="failed", reason=str(exc)))
        finally:
            expert.close()
    write_jsonl(out / "coverage.jsonl", records)
    ids = [r["id"] for r in rows]
    names, groups = acoustic.NAMES[:16], acoustic.GROUPS[:16]
    meta = dict(
        schema="ontoresponse-acoustic-exploration-1",
        policy=acoustic.POLICY,
        records=measurements,
    )
    np.savez_compressed(
        out / "acoustic.npz",
        ids=ids,
        values=x,
        valid=valid,
        names=names,
        groups=groups,
        metadata=json.dumps(meta),
    )
    atomic_json(
        out / "extraction.json",
        dict(
            counts=dict(Counter(r["status"] for r in records)),
            cache=cache_path,
            cache_rejection=rejection,
            acoustic_missing=int((~valid).sum()),
        ),
    )
    if len(evidence) != len(ids):
        raise Blocked(f"Original SSL evidence incomplete, see {out / 'coverage.jsonl'}")
    hidden, scores, q = zip(*(evidence[i] for i in ids))
    meta = dict(schema="onto-screen-raw-v1", expert_identities={spec["id"]: identity})
    np.savez_compressed(
        out / "evidence_raw.npz",
        ids=ids,
        expert_ids=[spec["id"]],
        probe_ids=["original"],
        scores=np.asarray(scores).reshape(-1, 1, 1),
        valid=np.ones((len(ids), 1, 1), bool),
        hidden_0=np.asarray(hidden),
        quality=np.asarray(q),
        metadata=json.dumps(meta),
    )


def evaluate(out):
    manifest = read_jsonl(out / "manifest.jsonl")
    ids = [r["id"] for r in manifest]
    evidence, offsets = screen.aligned(out / "evidence_raw.npz", ids)
    frozen = evidence["scores"][offsets, 0, 0]
    acoustic_data, acoustic_indices = screen.aligned(out / "acoustic.npz", ids)
    acoustic_valid = acoustic_data["valid"][acoustic_indices]
    y = np.asarray([r["label"] for r in manifest])
    summary = dict(**ROLE, folds=[])
    for fold, source in enumerate(SOURCES):
        folder = out / f"screen_fold{fold}"
        args = SimpleNamespace(
            manifest=out / f"fold{fold}.jsonl",
            output=folder,
            evidence=out / "evidence_raw.npz",
            acoustics=out / "acoustic.npz",
            acoustic_groups=["spectral", "temporal"],
            arms=("B", "B_A"),
        )
        screen.run(args)
        result = json.loads((folder / "summary.json").read_text())
        if any(not m["converged"] for m in result["arms"].values()):
            args.max_iter = 3000
            args.output = out / f"screen_fold{fold}_retry"
            screen.run(args)
        result = json.loads((args.output / "summary.json").read_text())
        result.pop("official_test_used")
        result.update(ROLE, arms={f"{name}_SSL": m for name, m in result["arms"].items()})
        atomic_json(args.output / "summary.json", result)
        rows = read_jsonl(args.output / "predictions.jsonl")
        scores = {"S_SSL": frozen}
        for arm in ("B", "B_A"):
            by_id = {r["id"]: r["logit"] for r in rows if r["model"] == arm}
            scores[f"{arm}_SSL"] = np.array([by_id[i] for i in ids])
        train = np.array([r["source"] == source for r in manifest])
        valid = ~train
        results, predictions = {}, []
        for name, values in scores.items():
            space = "raw_margin" if name == "S_SSL" else "raw_logit"
            cutoff, rule = threshold(y[train], values[train])
            selected = values[valid] >= cutoff
            stats = metrics(y[valid], values[valid])
            stats["eer_percent"] = 100 * stats.pop("eer")
            stats.update(
                threshold=cutoff,
                threshold_space=space,
                threshold_rule=rule,
                requested=int(valid.sum()),
                fp=int((selected & (y[valid] == 0)).sum()),
                fn=int((~selected & (y[valid] == 1)).sum()),
                fpr=float(selected[y[valid] == 0].mean()),
                fnr=float((~selected[y[valid] == 1]).mean()),
            )
            by_metadata = {}
            for key in ("codec", "attack_id", "vocoder"):
                column = np.asarray([r[key] for r in manifest])
                slices = {}
                for value in sorted(set(column[valid])):
                    subset = valid & (column == value)
                    real = int((y[subset] == 0).sum())
                    spoof = int((y[subset] == 1).sum())
                    eer = (
                        100 * metrics(y[subset], values[subset])["eer"] if real and spoof else None
                    )
                    slices[value] = dict(bonafide=real, spoof=spoof, eer_percent=eer)
                by_metadata[key] = slices
            stats["by_metadata"] = by_metadata
            if name != "S_SSL":
                fit = result["arms"][name]
                stats.update(
                    bce_uncalibrated=fit["val"]["nll_uncalibrated"],
                    dimensions=fit["dimensions"],
                    converged=fit["converged"],
                    iterations=fit["iterations"],
                )
            results[name] = stats
            for j, r in enumerate(manifest):
                predictions.append(
                    dict(
                        id=r["id"],
                        model=name,
                        label=r["label"],
                        role="fusion_train" if train[j] else "fusion_val",
                        score=float(values[j]),
                        score_space=space,
                        threshold=float(cutoff),
                        threshold_space=space,
                        predicted_label=int(values[j] >= cutoff),
                        status="scored",
                    )
                )
        write_jsonl(out / f"predictions_fold{fold}.jsonl", predictions)
        a, b, c = (results[name]["eer_percent"] for name in ("S_SSL", "B_SSL", "B_A_SSL"))
        summary["folds"].append(
            dict(
                train_source=source,
                val_source=SOURCES[1 - fold],
                results=results,
                adaptation_delta_pp=b - a,
                acoustic_delta_pp=c - b,
                missing=dict(
                    train_acoustic_cells=int((~acoustic_valid[train]).sum()),
                    val_acoustic_cells=int((~acoustic_valid[valid]).sum()),
                    original_ssl_rows=0,
                ),
                output=str(args.output),
                max_iter=getattr(args, "max_iter", 1000),
            )
        )
    atomic_json(out / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "extract", "evaluate"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    start = time.monotonic()
    torch.set_num_threads(2)
    cfg = yaml.safe_load(Path("configs/round1-batch.yaml").read_text())
    if args.step == "prepare":
        args.output.mkdir(parents=True, exist_ok=False)
        data = yaml.safe_load(Path("configs/local.yaml").read_text())["data"]
        prepare(args.output, data, cfg["batch"]["source_map"])
    elif args.step == "extract":
        if (args.output / "evidence_raw.npz").exists():
            raise FileExistsError("Use the existing evidence or a new report directory")
        extract(args.output, cfg, args.device)
    else:
        evaluate(args.output)
    print(f"{args.step} completed in {time.monotonic() - start:.2f} s")


if __name__ == "__main__":
    main()
