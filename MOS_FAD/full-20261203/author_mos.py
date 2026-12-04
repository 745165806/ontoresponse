"""Run the published BVCC LDNet checkpoint on audio paths, one utterance at a time."""

import argparse
import csv
import sys
from pathlib import Path

import librosa
import numpy as np
import torch
import yaml
from scipy.signal.windows import hamming

from common_full import OUT

UPSTREAM = OUT / "tools/LDNet"
sys.path.insert(0, str(UPSTREAM))
from models.LDNet import LDNet


@torch.inference_mode()
def score(paths, output):
    torch.set_num_threads(2)
    release = UPSTREAM / "exp/Pretrained-LDNet-ML-2337"
    model = LDNet(yaml.safe_load((release / "config.yml").read_text()))
    weights = torch.load(
        release / "model-27000.pt", weights_only=True, map_location="cpu"
    )
    model.load_state_dict(weights, strict=True)
    model.eval()
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["audio", "frames_used", "ldnet_predicted_mos"])
        for path in paths:
            wave, _ = librosa.load(path, sr=16000, mono=True)
            # BVCCDataset uses the symmetric Hamming window via scipy.signal.hamming.
            frames = np.abs(
                librosa.stft(
                    wave, n_fft=512, hop_length=256, win_length=512, window=hamming
                )
            ).T[:1250]
            tensor = torch.from_numpy(frames.copy()).unsqueeze(0)
            value = model.mean_listener_inference(tensor).item()
            if not np.isfinite(value):
                raise ValueError(f"Nonfinite LDNet prediction for {path}")
            writer.writerow([str(path), len(frames), value])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    score(args.audio, args.output)
