"""Evaluate individual files with the authors' published MOSNet CNN-BLSTM."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import scipy.signal

UPSTREAM = Path(__file__).resolve().parent / "tools/MOSNet"
sys.path.insert(0, str(UPSTREAM))
from model import CNN_BLSTM
import utils


def main(paths, output):
    # SciPy moved this same symmetric window into scipy.signal.windows.
    if not hasattr(scipy.signal, "hamming"):
        scipy.signal.hamming = scipy.signal.windows.hamming
    model = CNN_BLSTM().build()
    model.load_weights(str(UPSTREAM / "pre_trained/cnn_blstm.h5"))
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["audio", "mosnet_predicted_mos"])
        for path in paths:
            frames = utils.get_spectrograms(str(path))
            value = float(model(frames[None], training=False)[0].numpy().item())
            if not np.isfinite(value):
                raise ValueError(f"Nonfinite MOSNet prediction for {path}")
            writer.writerow([str(path), value])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.audio, args.output)
