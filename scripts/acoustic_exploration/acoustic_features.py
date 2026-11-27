#!/usr/bin/env python3
"""Small, label-free acoustic observations; no claim of a universal fake cue.

Only real samples from [0, 64600) are measured. No repeat padding, resampling,
centering, VAD, learned features, or detector inference is performed.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal.windows import hann

SR, CROP, WINDOW, HOP, NFFT = 16000, 64600, 400, 160, 512
BANDS = [(0, 2000), (2000, 4000), (4000, 6000), (6000, 8000)]
NAMES = [f"band_{lo}_{hi}hz_share_{s}" for lo, hi in BANDS for s in ("mean", "std")]
NAMES += ["spectral_flatness_median", "spectral_flatness_iqr",
          "centroid_nyquist_mean", "centroid_nyquist_std",
          "spectral_shape_flux_mean", "spectral_shape_flux_p90",
          "spectral_shape_second_difference_mean", "spectral_shape_second_difference_p90",
          "periodicity_proxy_median", "periodicity_proxy_iqr"]
GROUPS = ["spectral"] * 12 + ["temporal"] * 4 + ["periodicity"] * 2
POLICY = dict(sample_rate_hz=SR, crop_start=0, max_real_samples=CROP,
              short_input="no_repeat_or_padding", channel_rule="arithmetic_mean",
              stft_window_samples=WINDOW, stft_window="periodic_Hann",
              stft_hop_samples=HOP, stft_nfft=NFFT, center=False,
              frame_boundary_padding=False, active_frame_relative_power_db=-40,
              periodicity_window_samples=640, periodicity_hop_samples=HOP,
              periodicity_lag_hz_range=[60, 400],
              periodicity_definition="peak_overlap_energy_normalized_autocorrelation",
              reader_policy="project_native_float32_when_importable_else_standalone",
              measurement_scope="original_audio_only; same_probe_instance_not_verified",
              note="Energy threshold is numerical filtering, not a speech VAD.")


def read_audio_with_metadata(path):
    """Reuse the project's unpadded native samples when its package is available."""
    path = Path(path)
    if importlib.util.find_spec("ontoresponse") is not None:
        from ontoresponse.data.audio import read_audio_details
        x, detail = read_audio_details(path)
        if detail.get("samplerate") != SR:
            raise ValueError(f"Expected {SR} Hz; no implicit resampling")
        return x, SR, dict(detail, reader_policy="project_native_float32",
                           project_reader_reused=True,
                           same_probe_instance_verified=False)
    # A broken installed project is not silently bypassed. This branch is only
    # for standalone use when no ontoresponse package can be found.
    reader = "soundfile_float64"
    try:
        import soundfile as sf
    except ImportError:
        if path.suffix.lower() != ".wav":
            raise ValueError("Install soundfile to read this non-WAV file")
        sr, x = wavfile.read(path)
        if x.dtype.kind == "u":
            midpoint = float(2 ** (x.dtype.itemsize * 8 - 1))
            x = (x.astype(np.float64) - midpoint) / midpoint
        elif x.dtype.kind == "i":
            x = x.astype(np.float64) / float(2 ** (x.dtype.itemsize * 8 - 1))
        elif x.dtype.kind != "f":
            raise ValueError("Unsupported WAV sample dtype")
        reader = "scipy_wavfile"
    else:
        x, sr = sf.read(path, dtype="float64", always_2d=False)
    x = np.asarray(x, dtype=np.float64)
    channels = x.shape[1] if x.ndim == 2 else 1
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != SR:
        raise ValueError(f"Expected {SR} Hz, got {sr}; no implicit resampling")
    detail = dict(reader=reader, samplerate=sr, channels=channels, frames=len(x),
                  reader_policy="standalone_native_float64",
                  project_reader_reused=False, same_probe_instance_verified=False)
    return x, sr, detail


def read_audio(path):
    x, sr, _ = read_audio_with_metadata(path)
    return x, sr


def _real_crop(wave, sr):
    x = np.asarray(wave, dtype=np.float64)
    if sr != SR or x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected finite mono waveform at 16000 Hz")
    if len(x) < WINDOW:
        raise ValueError("Fewer than 400 real samples")
    original_length = len(x)
    x = x[:CROP]
    if np.sqrt(np.mean(x * x)) < 1e-7:
        raise ValueError("Silent measured segment")
    return x, original_length


def _frames(x, length):
    if len(x) < length:
        return np.empty((0, length), dtype=np.float64)
    return np.lib.stride_tricks.sliding_window_view(x, length)[::HOP]


def _active(frames):
    if not len(frames):
        return np.zeros(0, dtype=bool)
    energy = np.mean(frames * frames, axis=1)
    return (energy >= energy.max() * 1e-4) & (energy > 1e-14)


def _spectra(x):
    frames = _frames(x, WINDOW)
    win = hann(WINDOW, sym=False)
    spectrum = np.fft.rfft(frames * win, n=NFFT, axis=1)
    # One-sided power contributions in FS^2/bin; their sum is window-weighted RMS^2.
    power = np.abs(spectrum) ** 2 / (NFFT * np.sum(win * win))
    power[:, 1:-1] *= 2
    return power, np.fft.rfftfreq(NFFT, 1 / SR), _active(frames)


def _periodicity(x):
    frames = _frames(x, 640)
    frames = frames[_active(frames)]
    if not len(frames):
        return np.array([]), np.arange(267), np.array([])
    centered = frames - frames.mean(axis=1, keepdims=True)
    energy = np.sum(centered * centered, axis=1)
    centered = centered[energy > 1e-14]
    if not len(centered):
        return np.array([]), np.arange(267), np.array([])
    # FFT autocorrelation, then overlap-specific energy normalization per lag.
    corr = np.fft.irfft(np.abs(np.fft.rfft(centered, n=2048, axis=1)) ** 2,
                        n=2048, axis=1)[:, :267]
    cumulative = np.pad(np.cumsum(centered * centered, axis=1), ((0, 0), (1, 0)))
    lags = np.arange(267)
    denom = np.sqrt(cumulative[:, 640 - lags] *
                    (cumulative[:, -1, None] - cumulative[:, lags]))
    normalized = np.clip(corr / np.maximum(denom, 1e-14), -1, 1)
    peaks = normalized[:, 40:267].max(axis=1)
    return peaks, lags, normalized.mean(axis=0)


def extract_features(wave, sr=SR, *, include_periodicity=True):
    """Return 16 acoustic values and masks, with two optional periodicity values."""
    x, original_length = _real_crop(wave, sr)
    power, frequencies, active = _spectra(x)
    width = 18 if include_periodicity else 16
    values, valid = np.zeros(width, dtype=np.float32), np.zeros(width, dtype=bool)
    if active.any():
        p = power[active]
        shares = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-30)
        numbers = []
        for lo, hi in BANDS:
            use = (frequencies >= lo) & ((frequencies < hi) if hi < 8000 else (frequencies <= hi))
            band = shares[:, use].sum(axis=1)
            numbers.extend([band.mean(), band.std()])
        positive = np.maximum(shares[:, 1:], 1e-12)  # DC excluded for flatness only.
        flatness = np.exp(np.mean(np.log(positive), axis=1)) / positive.mean(axis=1)
        centroid = shares @ (frequencies / (SR / 2))
        numbers.extend([np.median(flatness), np.percentile(flatness, 75) - np.percentile(flatness, 25),
                        centroid.mean(), centroid.std()])
        values[:12], valid[:12] = numbers, True
    amplitude = np.sqrt(power)
    shape = amplitude / np.maximum(np.linalg.norm(amplitude, axis=1, keepdims=True), 1e-30)
    pairs = active[1:] & active[:-1]
    triples = active[2:] & active[1:-1] & active[:-2]
    for start, differences, mask in ((12, np.diff(shape, axis=0), pairs),
                                     (14, np.diff(shape, n=2, axis=0), triples)):
        change = np.linalg.norm(differences[mask], axis=1)
        if len(change):
            values[start:start + 2], valid[start:start + 2] = [change.mean(), np.percentile(change, 90)], True
    periodicity_frames = 0
    if include_periodicity:
        peaks, _, _ = _periodicity(x)
        periodicity_frames = len(peaks)
        if periodicity_frames:
            values[16:] = [np.median(peaks), np.percentile(peaks, 75) - np.percentile(peaks, 25)]
            valid[16:] = True
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite acoustic observation")
    details = dict(original_samples=original_length, real_samples=len(x),
                   crop_start=0, crop_stop=len(x), stft_frames=len(power),
                   active_stft_frames=int(active.sum()), temporal_pairs=int(pairs.sum()),
                   temporal_triples=int(triples.sum()), periodicity_frames=periodicity_frames)
    return values, valid, details


def extract_manifest(manifest, output, max_origins=1024):
    manifest, output = Path(manifest), Path(output)
    meta_path = output.with_suffix(".metadata.json")
    if output.suffix != ".npz" or output.exists() or meta_path.exists():
        raise ValueError("Use a new output path ending in .npz")
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    required = {"id", "audio", "origin_id"}
    if not rows or any(not required.issubset(row) for row in rows):
        raise ValueError("Manifest needs id,audio,origin_id for each row; labels are optional and unused")
    ids = [str(row["id"]) for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate ids")
    if not 1 <= max_origins <= 1024 or len({str(row["origin_id"]) for row in rows}) > max_origins:
        raise ValueError("Exploration permits at most 1024 origins; provide a prepared pilot manifest")
    values, valid = np.zeros((len(rows), 18), np.float32), np.zeros((len(rows), 18), bool)
    records = []
    for i, row in enumerate(rows):
        path = Path(row["audio"])
        if not path.is_absolute():
            path = manifest.parent / path
        try:
            wave, sr, audio_decode = read_audio_with_metadata(path)
            values[i], valid[i], detail = extract_features(wave, sr)
            records.append(dict(id=ids[i], status="valid", audio_decode=audio_decode, **detail))
        except Exception as exc:
            records.append(dict(id=ids[i], status="failed", error=f"{type(exc).__name__}: {exc}"))
    metadata = dict(schema="ontoresponse-acoustic-exploration-1", policy=POLICY,
                    feature_groups=dict(zip(NAMES, GROUPS)), records=records,
                    note="Labels and source fields are not feature-extractor inputs.")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, ids=np.asarray(ids), values=values, valid=valid,
                        names=np.asarray(NAMES), groups=np.asarray(GROUPS),
                        metadata=np.asarray(json.dumps(metadata)))
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    failures = sum(record["status"] == "failed" for record in records)
    print(json.dumps(dict(output=str(output), requests=len(rows), failures=failures,
                          features=18, metadata=str(meta_path))))
    return 2 if failures else 0


def plot_audio(audio, output, *, absolute_scale=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output = Path(output)
    if output.exists():
        raise ValueError("Use a new plot output path")
    wave, sr = read_audio(audio)
    x, original_length = _real_crop(wave, sr)
    power, frequencies, active = _spectra(x)
    _, _, details = extract_features(x, sr)
    details["original_samples"] = original_length
    peaks, lags, acf = _periodicity(x)
    fig, ax = plt.subplots(4, 1, figsize=(11, 10), layout="constrained")
    ax[0].plot(np.arange(len(x)) / SR, x, lw=0.6, color="#195c8c")
    ax[0].set(xlabel="Time (s)", ylabel="Amplitude (FS)",
              title=f"Real samples only: 0–{len(x)/SR:.3f} s; input {original_length/SR:.3f} s; no repeat padding")
    if absolute_scale:
        ax[0].set(xlim=(0, len(x) / SR), ylim=(-1, 1))
    centers = (np.arange(len(power)) * HOP + WINDOW / 2) / SR
    image = ax[1].pcolormesh(centers, frequencies / 1000,
                            10 * np.log10(np.maximum(power.T, 1e-12)),
                            vmin=-100, vmax=0, shading="nearest", cmap="magma")
    ax[1].set(xlabel="Frame center (s)", ylabel="Frequency (kHz)",
              title="One-sided STFT power per bin; identical fixed color scale for all plots")
    if absolute_scale:
        ax[1].set(xlim=(0, len(x) / SR), ylim=(0, SR / 2000))
    fig.colorbar(image, ax=ax[1], label="dB re 1 FS²/bin")
    mean_power = power[active].mean(axis=0) if active.any() else power.mean(axis=0)
    if not absolute_scale:
        mean_power /= max(mean_power.sum(), 1e-30)
    ax[2].plot(frequencies / 1000, 10 * np.log10(np.maximum(mean_power, 1e-12)), color="#195c8c")
    ax[2].set(xlabel="Frequency (kHz)",
              ylabel="dB re 1 FS²/bin" if absolute_scale else "dB of total spectral power",
              ylim=(-100, 0), title="Mean STFT power per bin" if absolute_scale
              else "Mean spectrum normalized to unit total power")
    if absolute_scale:
        ax[2].set(xlim=(0, SR / 2000))
    for boundary in (2, 4, 6):
        ax[2].axvline(boundary, color="grey", lw=0.7, ls="--")
    if len(peaks):
        ax[3].plot(lags / SR * 1000, acf, color="#195c8c")
        ax[3].axvspan(1000 / 400, 1000 / 60, alpha=0.12, color="#195c8c")
    else:
        ax[3].text(0.5, 0.5, "Insufficient valid 40 ms frames", transform=ax[3].transAxes, ha="center")
    ax[3].set(xlabel="Lag (ms)", ylabel="Normalized correlation", ylim=(-1.05, 1.05),
              title="Mean frame autocorrelation; shaded lags define periodicity proxy, not F0 or HNR")
    fig.suptitle("Acoustic observations — no authenticity conclusion", fontsize=14)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(json.dumps(dict(output=str(output), details=details)))
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("extract")
    extract.add_argument("--manifest", required=True)
    extract.add_argument("--output", required=True)
    extract.add_argument("--max-origins", type=int, default=1024)
    plot = commands.add_parser("plot")
    plot.add_argument("--audio", required=True)
    plot.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "extract":
        return extract_manifest(args.manifest, args.output, args.max_origins)
    plot_audio(args.audio, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
