"""ASVspoof2019 operation classifiers based on the two MIT NII experts."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from external.nii_artifact.features import (
    apply_lsf_mod,
    extract_phase_features,
    extract_proxy_scalars_LSF,
    get_lsf,
    stft_to_min_phase,
)
from external.nii_artifact.models import LCNN, MLP_Smooth
from ontoresponse.common import Blocked, atomic_json, read_jsonl, write_jsonl
from ontoresponse.data.audio import read_audio_details
from ontoresponse.train.fit import atomic_torch, set_seed
from ontoresponse.transforms.probes import codec_roundtrip

KIND = ("oversmooth", "phase")
SR, LENGTH, WIN, HOP = 16000, 48000, 512, 256
SEGMENT = dict(
    sample_rate=SR,
    samples=LENGTH,
    start=0,
    padding="repeat_after_codec",
    normalization="peak_after_view",
    stft_win=WIN,
    stft_hop=HOP,
    lpc_order=20,
    lsf_columns="frequency_only_without_lpc_gain",
    lsf_sigma=2.0,
    lsf_dither=1e-6,
    codec_kbps=64,
)


def fixed_segment(x):
    y = np.resize(x, LENGTH).astype(np.float32, copy=False)
    peak = np.abs(y).max()
    if peak < 1e-7:
        raise ValueError("Silent specialist segment")
    return y / peak


def smooth_trajectory(x):
    # The upstream dither stabilizes LPC on silent frames. Identical across views.
    dither = np.random.default_rng(17).standard_normal(LENGTH) * 1e-6
    # SPTK returns LPC gain in column zero; it is not a line spectral frequency.
    return get_lsf(x + dither, order=20, frame_length=WIN, hop_length=HOP)[:, 1:]


def phase_features(x, degrade=False):
    y = stft_to_min_phase(x, SR, WIN, HOP, degrade=degrade)
    return extract_phase_features(y, SR, WIN, HOP)["unwrapped"].astype(np.float32)


def prepared(row):
    x, decode = read_audio_details(row["audio"])
    x = x[:LENGTH]
    if len(x) < WIN:
        raise ValueError("Fewer than one complete specialist frame")
    return x, dict(
        start=0, real_samples=len(x), padded=LENGTH - len(x), decoder=decode["reader"]
    )


def finite_value(f):
    x = f()
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite operation features")
    return x


def features_for(row, controls=False, mp3=False):
    metadata = {}
    specs = {}
    issues = {}
    try:
        real, metadata = prepared(row)
    except (ValueError, RuntimeError, OSError) as e:
        return row["id"], specs, metadata, {"decode": str(e)}
    views = {"original": fixed_segment(real)}
    if mp3:
        try:
            proc, info = codec_roundtrip(real, "libmp3lame", 64)
            if len(proc) != len(real):
                raise ValueError("MP3 alignment changed the specialist interval")
            views["mp3"] = fixed_segment(proc)
            metadata["mp3"] = {
                k: info[k]
                for k in ("encoded_bytes", "alignment", "manual_shift_samples")
            }
        except (ValueError, RuntimeError, OSError, Blocked) as e:
            issues["mp3"] = str(e)
    for view, x in views.items():
        for name in KIND:
            try:
                if name == "oversmooth":
                    traj = finite_value(lambda: smooth_trajectory(x))
                    specs[name, view] = finite_value(
                        lambda: extract_proxy_scalars_LSF(traj)
                    )
                    if controls and view == "original":
                        # Gaussian smoothing is over the LSF time axis, before summarization.
                        specs[name, "control"] = specs[name, view]
                        specs[name, "target"] = finite_value(
                            lambda: extract_proxy_scalars_LSF(
                                apply_lsf_mod(traj, sigma=2)
                            )
                        )
                else:
                    # Deployment uses the same phase-preserving flow as operation label 0.
                    specs[name, view] = finite_value(lambda: phase_features(x))
                    if controls and view == "original":
                        specs[name, "control"] = specs[name, view]
                        specs[name, "target"] = finite_value(
                            lambda: phase_features(x, degrade=True)
                        )
                        specs[name, "raw"] = finite_value(
                            lambda: extract_phase_features(x, SR, WIN, HOP)["unwrapped"]
                        )
            except (ValueError, RuntimeError, FloatingPointError) as e:
                issues[f"{name}:{view}"] = str(e)
    return row["id"], specs, metadata, issues


def make_models():
    return {"oversmooth": MLP_Smooth(), "phase": LCNN()}


def op_split(rows):
    real = sorted((r for r in rows if r["label"] == 0), key=lambda r: r["id"])
    speakers = sorted({r["speaker_id"] for r in real})
    rng = np.random.default_rng(17)
    held = set(rng.choice(speakers, max(1, round(0.2 * len(speakers))), replace=False))
    return [
        dict(r, operation_role="val" if r["speaker_id"] in held else "fit")
        for r in real
    ]


def observe_batch(model, data, stats, device, batch=48):
    mean, scale = stats
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(data), batch):
            inputs = torch.as_tensor(
                np.asarray(data[start : start + batch]), device=device
            )
            outputs.extend(model((inputs - mean) / scale).cpu().tolist())
    return outputs


def train_specialists(rows, out, workers, device):
    rows = op_split(rows)
    manifest = out / "specialist-train.jsonl"
    if manifest.exists():
        if read_jsonl(manifest) != rows:
            raise ValueError("Existing speaker-held validation differs")
    else:
        write_jsonl(manifest, rows)
    rng = np.random.default_rng(17)
    val_ids = sorted(r["id"] for r in rows if r["operation_role"] == "val")
    controls = set(rng.choice(val_ids, min(256, len(val_ids)), replace=False))
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        from functools import partial

        futures = pool.map(partial(features_for, controls=True), rows, chunksize=4)
        for row, (ident, xs, meta, bad) in zip(rows, futures, strict=True):
            if ident != row["id"]:
                raise ValueError("Specialist extraction ID drift")
            results[ident] = xs, meta, bad
    if not all(results[r["id"]][0] for r in rows):
        print(
            "Some specialist training audio could not be processed; see validity rows",
            flush=True,
        )
    validity = out / "specialist-validity.jsonl"
    if not validity.exists():
        write_jsonl(
            validity,
            [
                dict(id=i, valid=[list(k) for k in x], failures=b)
                for i, (x, _, b) in results.items()
            ],
        )
    for name in KIND:
        if (out / f"{name}-training.json").is_file() and (out / f"{name}.pt").is_file():
            continue
        set_seed(17)
        if name == "phase" and str(device).startswith("cuda"):
            # CUDA adaptive-max-pool backward in the upstream LCNN is nondeterministic.
            torch.use_deterministic_algorithms(True, warn_only=True)
        # Initialize actual model after setting seed.
        model = (MLP_Smooth() if name == "oversmooth" else LCNN()).to(device)
        data, labels = {}, {}
        for role in ("fit", "val"):
            role_ids = [
                r["id"]
                for r in rows
                if r["operation_role"] == role
                and all((name, v) in results[r["id"]][0] for v in ("control", "target"))
            ]
            if len(role_ids) < 2:
                raise Blocked(f"Missing paired operation inputs for {name}/{role}")
            stack = np.stack(
                [
                    results[i][0][name, v]
                    for i in role_ids
                    for v in ("control", "target")
                ]
            )
            data[role] = torch.from_numpy(stack)
            labels[role] = torch.arange(len(stack)) % 2
        x = data["fit"].numpy()
        # LCNN uses a scalar phase normalization rather than learned frequency/time templates.
        axis = 0 if name == "oversmooth" else None
        mean = (
            x.mean(axis, dtype=np.float64).astype(np.float32)
            if axis is not None
            else np.float32(x.mean(dtype=np.float64))
        )
        scale = np.maximum(x.std(axis, dtype=np.float64), 1e-6).astype(np.float32)
        stats = tuple(torch.as_tensor(a, device=device) for a in (mean, scale))
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        loss_fn = nn.BCEWithLogitsLoss()
        best, best_epoch, history = float("inf"), 0, []
        bs = 48 if name == "phase" else 128
        for epoch in range(1, 51):
            model.train()
            for ix in torch.randperm(len(x)).split(bs):
                if len(ix) == 1:
                    continue
                xx = (data["fit"][ix].to(device) - stats[0]) / stats[1]
                yy = labels["fit"][ix].to(device, dtype=torch.float32)
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(xx), yy)
                loss.backward()
                opt.step()
            model.eval()
            z = np.asarray(observe_batch(model, data["val"].numpy(), stats, device, bs))
            y = labels["val"].numpy()
            val = float(np.mean(np.logaddexp(0, z) - y * z))
            auc = float(roc_auc_score(y, z))
            history.append(dict(epoch=epoch, val_bce=val, auc=auc))
            print(f"{name} epoch {epoch} val_bce={val:.5f} auc={auc:.5f}", flush=True)
            if val < best - 1e-6:
                best, best_epoch = val, epoch
                atomic_torch(
                    out / f"{name}.pt",
                    dict(
                        state=model.state_dict(),
                        mean=stats[0].cpu(),
                        scale=stats[1].cpu(),
                        epoch=epoch,
                        validation_bce=val,
                        fit_count=len(data["fit"]) // 2,
                        val_count=len(data["val"]) // 2,
                        segment=SEGMENT,
                        classes=["flow_control", "operation_target"],
                    ),
                )
            if epoch - best_epoch >= 8:
                break
        atomic_json(out / f"{name}-training.json", history)
    selected = [r for r in rows if r["id"] in controls]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        from functools import partial

        data = list(
            pool.map(
                partial(features_for, controls=True, mp3=True), selected, chunksize=4
            )
        )
    fitted = load_models(out, device)
    payload = {}
    control_rows = [
        dict(id=ident, **metadata, failures=bad, observations={})
        for ident, _, metadata, bad in data
    ]
    for name, (model, stats) in fitted.items():
        for view in ("original", "control", "target", "mp3"):
            key = (name, "raw" if name == "phase" and view == "original" else view)
            indices = [j for j, (_, xs, _, _) in enumerate(data) if key in xs]
            vs = observe_batch(model, [data[j][1][key] for j in indices], stats, device)
            for j, v in zip(indices, vs, strict=True):
                control_rows[j]["observations"].setdefault(name, {})[view] = v
        suitable = [
            r["observations"][name]
            for r in control_rows
            if {"control", "target"} <= r["observations"].get(name, {}).keys()
        ]
        c = np.array([r["control"] for r in suitable])
        t = np.array([r["target"] for r in suitable])
        mp3 = [r["mp3"] - r["control"] for r in suitable if "mp3" in r]
        process = [r["control"] - r["original"] for r in suitable if "original" in r]
        payload[name] = dict(
            requested=len(data),
            valid_operation_pairs=len(c),
            valid_mp3=len(mp3),
            operation_auc=roc_auc_score(
                np.r_[np.zeros(len(c)), np.ones(len(c))], np.r_[c, t]
            ),
            target_delta_median=float(np.median(t - c)),
            target_increase=float((t > c).mean()),
            mp3_delta_median=float(np.median(mp3)) if mp3 else None,
            mp3_abs_delta_median=float(np.median(np.abs(mp3))) if mp3 else None,
            flow_delta_median=float(np.median(process)) if process else None,
        )
    write_jsonl(out / "controlled-predictions.jsonl", control_rows)
    atomic_json(out / "controlled-summary.json", payload)


def load_models(out, device):
    models = {}
    for name, model in make_models().items():
        cp = torch.load(out / f"{name}.pt", map_location=device, weights_only=True)
        model.load_state_dict(cp["state"])
        models[name] = model.to(device).eval(), (cp["mean"], cp["scale"])
    return models
