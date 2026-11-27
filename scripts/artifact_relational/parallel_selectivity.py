"""Bounded CPU over-smoothing intervention on locked shared manifests."""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from ontoresponse.common import Blocked, atomic_json, read_jsonl
from scripts.artifact_relational.specialists import (
    MLP_Smooth,
    SEGMENT,
    apply_lsf_mod,
    atomic_torch,
    codec_roundtrip,
    extract_proxy_scalars_LSF,
    finite_value,
    fixed_segment,
    observe_batch,
    prepared,
    set_seed,
    smooth_trajectory,
)

ORIGINAL = "original"
MP3_64 = "mp3_64"
MP3_32 = "mp3_32"
CONTROL_CONDITIONS = (ORIGINAL, MP3_64)
ALL_CONDITIONS = (*CONTROL_CONDITIONS, MP3_32)
SEEDS = (17, 29, 43)
MODES = ("M0", "M1")
EPOCHS = 50
CHECK_EPOCHS = (10, 20, 30, 40, 50)
BATCH = 128
PART = 128


def check_deadline(deadline):
    if time.time() >= deadline:
        raise Blocked("Initial stage wall-clock budget reached")


def feature_row(row, conditions, controlled):
    features = np.full((len(conditions), 2 if controlled else 1, 13), np.nan, dtype=np.float32)
    lsf_attempts = np.zeros(len(conditions), dtype=bool)
    codec_attempts = np.zeros(len(conditions), dtype=bool)
    errors = {}
    try:
        real, segment = prepared(row)
    except (Blocked, ValueError, OSError, RuntimeError) as exc:
        return row["id"], features, lsf_attempts, codec_attempts, {}, {"decode": str(exc)}
    for axis, condition in enumerate(conditions):
        try:
            waveform = real
            if condition != ORIGINAL:
                codec_attempts[axis] = True
                bitrate = int(condition.split("_")[1])
                waveform, meta = codec_roundtrip(real, "libmp3lame", bitrate)
                if len(waveform) != len(real):
                    raise ValueError("MP3 alignment changed the specialist interval")
                segment[condition] = {
                    k: meta[k] for k in ("encoded_bytes", "alignment", "manual_shift_samples")
                }
            view = fixed_segment(waveform)
            lsf_attempts[axis] = True
            trajectory = finite_value(lambda: smooth_trajectory(view))
            if trajectory.shape[1] != 20:
                raise ValueError("Expected 20 LSF frequencies after excluding LPC gain")
            features[axis, 0] = finite_value(lambda: extract_proxy_scalars_LSF(trajectory))
            if controlled:
                features[axis, 1] = finite_value(
                    lambda: extract_proxy_scalars_LSF(apply_lsf_mod(trajectory, sigma=2))
                )
        except (Blocked, ValueError, OSError, RuntimeError, FloatingPointError) as exc:
            errors[condition] = str(exc)
    return row["id"], features, lsf_attempts, codec_attempts, segment, errors


def write_npz(path, **arrays):
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def extract(rows, area, conditions, controlled, workers, deadline):
    area.mkdir(parents=True, exist_ok=True)
    results = []
    lsf_attempts = np.zeros(len(conditions), dtype=int)
    codec_attempts = np.zeros(len(conditions), dtype=int)
    failures = 0
    job = partial(feature_row, conditions=conditions, controlled=controlled)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(rows), PART):
            check_deadline(deadline)
            part = area / f"{start // PART:05d}.npz"
            chunk = rows[start : start + PART]
            ids = [row["id"] for row in chunk]
            if not part.exists():
                requests = [dict(id=row["id"], audio=row["audio"]) for row in chunk]
                batch = list(pool.map(job, requests, chunksize=4))
                returned, values, lsf_tried, codec_tried, segment, errors = zip(*batch, strict=True)
                if list(returned) != ids:
                    raise ValueError("Feature part differs from locked recording IDs")
                write_npz(
                    part,
                    ids=np.array(ids),
                    conditions=np.array(conditions),
                    features=np.stack(values),
                    lsf_attempts=np.stack(lsf_tried),
                    codec_attempts=np.stack(codec_tried),
                    segments=np.array([json.dumps(x, ensure_ascii=False) for x in segment]),
                    failures=np.array([json.dumps(x, ensure_ascii=False) for x in errors]),
                )
            with np.load(part, allow_pickle=False) as batch:
                if batch["ids"].tolist() != ids or batch["conditions"].tolist() != list(conditions):
                    raise ValueError("Existing part differs from locked recording IDs or conditions")
                values = batch["features"]
                results.append(values)
                lsf_attempts += batch["lsf_attempts"].sum(0)
                codec_attempts += batch["codec_attempts"].sum(0)
                failures += int(np.sum(batch["failures"] != "{}"))
            if start == 0 or (start // PART + 1) % 8 == 0 or start + PART >= len(rows):
                print(f"{area.name} views: {min(start + PART, len(rows))}/{len(rows)} recordings", flush=True)
    values = np.concatenate(results)
    valid = np.isfinite(values).all(-1)
    summary = {
        "recordings": len(rows),
        "requested_views": len(rows) * len(conditions),
        "lsf_trajectory_attempts": int(lsf_attempts.sum()),
        "codec_view_attempts": int(codec_attempts.sum()),
        "recordings_with_errors": failures,
        "conditions": {
            condition: {
                "lsf_trajectory_attempts": int(lsf_attempts[i]),
                "codec_view_attempts": int(codec_attempts[i]),
                "valid_control": int(valid[:, i, 0].sum()),
                "valid_pair": int(valid[:, i].all(1).sum()) if controlled else None,
            }
            for i, condition in enumerate(conditions)
        },
    }
    atomic_json(area / "summary.json", summary)
    return values, valid, summary


def paired_schedule(n, seed):
    rng = np.random.default_rng(seed)
    return [(rng.permutation(n), rng.integers(0, 2, size=n)) for _ in range(EPOCHS)]


def operation_bce(y, z):
    return float(np.mean(np.logaddexp(0, z) - y * z, dtype=np.float64))


def train_one(path, mode, seed, train, val, stats, schedule, deadline):
    history_path = path.with_suffix(".json")
    if path.is_file() and history_path.is_file():
        return json.loads(history_path.read_text())
    set_seed(seed)
    model = MLP_Smooth().cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    criterion = nn.BCEWithLogitsLoss()
    mean, scale = stats
    yy = torch.tensor([0., 1.], dtype=torch.float32)
    history = []
    best = float("inf")
    updates = 0
    condition_counts = np.zeros(2, dtype=int)
    for epoch, (order, conditions) in enumerate(schedule, start=1):
        check_deadline(deadline)
        model.train()
        actual = conditions if mode == "M1" else np.zeros_like(conditions)
        condition_counts += np.bincount(actual, minlength=2)
        for ix in np.array_split(order, np.arange(BATCH // 2, len(order), BATCH // 2)):
            features = torch.from_numpy(train[ix, actual[ix]].reshape(-1, 13))
            y = yy.repeat(len(ix))
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model((features - mean) / scale), y)
            loss.backward()
            optimizer.step()
            updates += 1
        if epoch not in CHECK_EPOCHS:
            continue
        model.eval()
        z = np.asarray(observe_batch(model, val.reshape(-1, 13), stats, "cpu", BATCH))
        tags = np.tile([0, 1], len(z) // 2)
        bce = operation_bce(tags, z)
        history.append(dict(epoch=epoch, updates=updates, validation_bce=bce))
        if bce < best:
            best = bce
            best_epoch = epoch
            atomic_torch(path, {
                "state": model.state_dict(), "mean": mean, "scale": scale,
                "epoch": epoch, "validation_bce": bce,
                "segment": SEGMENT, "fit_count": len(train), "val_count": len(val),
                "classes": ["flow_control", "operation_target"],
                "mode": mode, "seed": seed,
            })
        print(f"{mode} seed={seed} epoch={epoch} balanced_val_bce={bce:.6f}", flush=True)
    info = {
        "mode": mode, "seed": seed, "checkpoint": str(path), "history": history,
        "selected_epoch": best_epoch, "selected_bce": best, "optimizer_updates": updates,
        "pairs_by_condition": dict(zip(CONTROL_CONDITIONS, condition_counts.tolist(), strict=True)),
        "train_pairs_per_epoch": len(train), "validation_recordings_per_condition": len(val),
    }
    atomic_json(history_path, info)
    return info


def read_head(path):
    frozen = torch.load(path, map_location="cpu", weights_only=True)
    model = MLP_Smooth().cpu()
    model.load_state_dict(frozen["state"])
    return model.eval(), (frozen["mean"], frozen["scale"])


def score_cache(features, valid, model, stats):
    return_values = np.full(valid.shape, np.nan, dtype=np.float32)
    logits = np.asarray(observe_batch(model, features[valid], stats, "cpu", BATCH), dtype=np.float32)
    if not np.isfinite(logits).all():
        raise ValueError("Over-smoothing score became nonfinite on valid features")
    return_values[valid] = logits
    return return_values


def distribution(values):
    assert len(values) > 0
    p05, p25, median, p75, p95 = np.quantile(values, [.05, .25, .5, .75, .95])
    return dict(n=len(values), mean=float(np.mean(values, dtype=np.float64)),
                p05=float(p05), q25=float(p25), median=float(median),
                q75=float(p75), p95=float(p95))


def operation_summary(scores, validation_mask):
    # One pooled threshold from the two locked validation control views only.
    controls = scores[validation_mask, :2, 0].astype(np.float64).ravel()
    allowed = len(controls) // 20
    tau = float(np.nextafter(np.sort(controls)[-allowed - 1], np.inf))
    checks = {
        "value": tau, "space": "operation_logit", "n_controls": len(controls),
        "n_recordings": int(validation_mask.sum()), "target_false_alert_rate": .05,
        "n_false_alerts": int((controls >= tau).sum()),
    }
    checks["actual_false_alert_rate"] = checks["n_false_alerts"] / checks["n_controls"]
    by_condition = {}
    for i, name in enumerate(ALL_CONDITIONS):
        paired = np.isfinite(scores[:, i]).all(1)
        if i < 2:
            paired &= validation_mask
        c, t = scores[paired, i].astype(np.float64).T
        if not len(c):
            raise Blocked(f"No usable held-out operation pairs for {name}")
        y = np.r_[np.zeros(len(c)), np.ones(len(t))]
        z = np.r_[c, t]
        fp, fn = int((c >= tau).sum()), int((t < tau).sum())
        overlap = paired & np.isfinite(scores[:, 0]).all(1)
        shift = scores[overlap, i, 0] - scores[overlap, 0, 0]
        by_condition[name] = {
            "requested_recordings": len(scores), "paired_recordings": len(c),
            "operation_auroc": float(roc_auc_score(y, z)),
            "operation_bce": operation_bce(y, z),
            "controls": distribution(c), "targets": distribution(t),
            "within_recording_target_minus_control": distribution(t - c),
            "false_alerts": fp, "misses": fn, "false_alert_rate": fp / len(c),
            "miss_rate": fn / len(t),
            "control_shift_vs_original": distribution(shift) if len(shift) else None,
            "abs_control_shift_vs_original": distribution(np.abs(shift)) if len(shift) else None,
        }
    return dict(operation_threshold=checks, conditions=by_condition)


def execute(root, workers, deadline):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Set CUDA_VISIBLE_DEVICES='' for the CPU-only protocol")
    if not 1 <= workers <= 3:
        raise ValueError("Use at most three feature workers when codec children are active")
    if not (root / "config.json").is_file():
        raise Blocked("Wait for the coordinator's protocol lock")
    out = root / "selectivity"
    out.mkdir(exist_ok=True)
    check_deadline(deadline)
    rows = read_jsonl(root / "shared" / "specialist-train.jsonl")
    df = read_jsonl(root / "shared" / "df-selection.jsonl")
    assert len(df) == 4866
    assert all(r["label"] == 0 and r["operation_role"] in ("fit", "val") for r in rows)
    splits = {role: np.array([r["operation_role"] == role for r in rows]) for role in ("fit", "val")}
    assert not ({r["speaker_id"] for r in rows if r["operation_role"] == "fit"}
                & {r["speaker_id"] for r in rows if r["operation_role"] == "val"})
    if not all(mask.sum() >= 2 for mask in splits.values()):
        raise Blocked("Reliable exclusions left no trainable speaker-held operation pool")
    vals = [row for row in rows if row["operation_role"] == "val"]
    requests = 2 * len(rows) + len(vals) + 2 * len(df)
    if len(rows) > 2580 or len(vals) > 523 or requests > 15415:
        raise ValueError("Initial acoustic scope exceeds the fixed view ceiling")
    features, valid, controlled = extract(
        rows, out / "operation-original-mp3_64", CONTROL_CONDITIONS, True, workers, deadline
    )
    complete = valid.all((1, 2))
    fit = splits["fit"] & complete
    val = splits["val"] & complete
    if fit.sum() < 2 or val.sum() < 2:
        raise Blocked("No usable jointly valid S0/S1 pairs in locked operating conditions")
    ref = features[fit, 0].reshape(-1, 13)
    mean = ref.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(ref.std(axis=0, dtype=np.float64), 1e-6).astype(np.float32)
    stats = (torch.from_numpy(mean), torch.from_numpy(scale))
    atomic_json(out / "operation-normalization.json", {
        "mean": mean.tolist(), "scale": scale.tolist(), "source": "operation_fit_original_both_actions",
        "fit_ids": [row["id"] for row, keep in zip(rows, fit, strict=True) if keep],
        "validation_ids": [row["id"] for row, keep in zip(rows, val, strict=True) if keep],
        "requested_fit_recordings": int(splits["fit"].sum()),
        "requested_val_recordings": int(splits["val"].sum()),
    })
    (out / "weights").mkdir(exist_ok=True)
    trained = {}
    for seed in SEEDS:
        schedule = paired_schedule(int(fit.sum()), seed)
        for mode in MODES:
            tag = f"{mode}-seed{seed}"
            trained[tag] = train_one(out / "weights" / f"{tag}.pt", mode, seed,
                                     features[fit], features[val], stats, schedule, deadline)
        if trained[f"M0-seed{seed}"]["optimizer_updates"] != trained[f"M1-seed{seed}"]["optimizer_updates"]:
            raise ValueError("M0/M1 optimizer-step counts diverged")
    assert len(trained) == 6
    atomic_json(out / "operation-lock.json", {"models": trained, "status": "weights_locked"})
    unseen, unseen_valid, held = extract(
        vals, out / "operation-heldout-mp3_32", (MP3_32,), True, workers, deadline
    )
    held_features = np.concatenate([features[splits["val"]], unseen], axis=1)
    held_valid = np.concatenate([valid[splits["val"]], unseen_valid], axis=1)
    models = {tag: read_head(info["checkpoint"]) for tag, info in trained.items()}
    logits = {tag: score_cache(held_features, held_valid, *head) for tag, head in models.items()}
    operation = {tag: operation_summary(scores, val[splits["val"]]) for tag, scores in logits.items()}
    write_npz(out / "operation-predictions.npz", ids=np.array([r["id"] for r in vals]),
              tags=np.array(list(logits)), conditions=np.array(ALL_CONDITIONS),
              actions=np.array(["flow_control", "operation_target"]), scores=np.stack(list(logits.values())))
    atomic_json(out / "operation-summary.json", operation)
    df_features, df_valid, natural_cache = extract(
        df, out / "df-oversmooth-features", CONTROL_CONDITIONS, False, workers, deadline
    )
    df_logits = {tag: score_cache(df_features, df_valid, *head)[:, :, 0] for tag, head in models.items()}
    write_npz(out / "df-operation-scores.npz", ids=np.array([r["id"] for r in df]),
              tags=np.array(list(df_logits)), conditions=np.array(CONTROL_CONDITIONS),
              scores=np.stack(list(df_logits.values())), valid=df_valid[:, :, 0])
    atomic_json(out / "df-operation-score-metadata.json", {
        "status": "frozen_operation_scores_only",
        "weights": {tag: info["checkpoint"] for tag, info in trained.items()},
        "operation_normalization": str(out / "operation-normalization.json"),
        "features": str(out / "df-oversmooth-features"),
        "roles": "all requested IDs only; no natural head fitted when grouped directions are unexecutable",
        "old_cached_purpose": "existing formal cache contains scalar scores, not reusable 13-dimensional features",
    })
    resources = {
        "specialist_fits": len(trained), "natural_fits": 0, "single_score_fits": 0,
        "requested_acoustic_views": requests,
        "lsf_trajectory_attempts": sum(c["lsf_trajectory_attempts"] for c in (controlled, held, natural_cache)),
        "codec_view_attempts": sum(c["codec_view_attempts"] for c in (controlled, held, natural_cache)),
        "new_historical_views": 0, "phase_forwards": 0, "ssl_forwards": 0, "gpu_tasks": 0,
        "feature_workers": workers,
        "controlled_original_mp3_64": controlled, "held_out_mp3_32": held, "df_cache": natural_cache,
    }
    atomic_json(out / "resources.json", resources)
    print("B controlled intervention and DF operation-score export completed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", required=True, type=int)
    parser.add_argument("--deadline-epoch", required=True, type=float)
    args = parser.parse_args()
    torch.set_num_threads(1)
    started = time.monotonic()
    try:
        execute(args.output, args.workers, args.deadline_epoch)
    except Blocked as exc:
        atomic_json(args.output / "selectivity" / "status.json",
                    {"status": "blocked", "reason": str(exc), "elapsed_seconds": time.monotonic() - started})
        raise
    atomic_json(args.output / "selectivity" / "status.json",
                {"status": "complete_executable_scope", "elapsed_seconds": time.monotonic() - started})


if __name__ == "__main__":
    main()
