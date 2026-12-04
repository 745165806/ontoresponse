"""Recover the single DF decoder failure from its original PCM and finish official scoring."""

import argparse
import csv
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from common_full import DOMAIN, OUT, pack, put_json
from evaluate_full import df_scores, replay_df, verify_overlap
from score_full import Worker

FINAL = OUT / "df-final"
TRIAL = "DF_E_2101080"


def score_one(device):
    with (OUT / "df-failures.csv").open() as stream:
        failures = list(csv.DictReader(stream))
    assert [row["id"] for row in failures] == [TRIAL]
    with np.load(OUT / "inputs/df/00080.npz") as block:
        pos = np.flatnonzero(block["ids"] == TRIAL).item()
        source = Path(str(block["audio"][pos]))
        metadata = {k: block[k][pos] for k in ("ids", "label", "group", "subset")}
    original = sf.info(source)
    reference = FINAL / "reference" / (TRIAL + ".flac")
    reference_pcm, sr = sf.read(reference, dtype="int16")
    # Decode the registered source with no gain, normalization, dither or resampling.
    command = ["/usr/bin/sox", "-D", str(source), "-t", "s16", "-L", "-"]
    audio = subprocess.run(command, capture_output=True, check=True)
    pcm = np.frombuffer(audio.stdout, dtype="<i2")
    assert not audio.stderr and original.subtype == "PCM_16"
    assert original.channels == 1 and original.samplerate == sr == 16000
    assert len(pcm) == original.frames == 28672
    np.testing.assert_array_equal(pcm, reference_pcm)
    margins = np.full((1, 3, 3), np.nan)
    with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
        wav = Path(tmp) / (TRIAL + ".wav")
        sf.write(wav, pcm, sr, subtype="PCM_16")
        np.testing.assert_array_equal(sf.read(wav, dtype="int16")[0], pcm)
        worker = Worker(device)
        try:
            quality = worker.batch([TRIAL], [str(wav)], margins, df=True)
        finally:
            worker.pool.shutdown()
        tags, cols = df_scores(margins, quality)
    metadata.update(q=quality[0], scores=np.column_stack(cols)[0])
    pack(
        FINAL / "recovered-observations.npz",
        ids=[TRIAL],
        margins=margins[:, :, 0],
        mos_raw=quality,
        tags=tags,
        scores=np.column_stack(cols),
    )
    put_json(
        FINAL / "recovery.json",
        dict(
            id=TRIAL,
            registered_audio=str(source),
            decoder=command,
            exit=audio.returncode,
            sample_rate=sr,
            channels=1,
            samples=len(pcm),
            unequal_pcm_samples=int(np.count_nonzero(pcm != reference_pcm)),
            reference_dataset="SpeechAntiSpoofingBenchmarks/ASVspoof2021_DF",
            reference_row=20504,
            reference_file=str(reference.relative_to(FINAL)),
            first_pass=str(failures[0]["exception"]),
            device=device,
        ),
    )
    return tags, metadata


def main(device):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tags, trial = score_one(device)
    with np.load(OUT / "df-predictions.npz") as stored:
        data = dict(stored)
    ids = data["ids"]
    assert len(ids) + 1 == DOMAIN["df"] and np.all(ids[:-1] < ids[1:])
    assert TRIAL not in ids and tags == data["tags"].tolist()
    i = np.searchsorted(ids, TRIAL)
    for key, value in trial.items():
        data[key] = np.insert(data[key], i, value, axis=0)
    path = FINAL / "df-predictions.npz"
    pack(path, **data)
    with np.load(path) as saved:
        reloaded = dict(saved)
    # All first-pass predictions and their trial IDs must survive the merge bit for bit.
    with np.load(OUT / "df-predictions.npz") as previous:
        keep = reloaded["ids"] != TRIAL
        for k in trial:
            np.testing.assert_array_equal(reloaded[k][keep], previous[k])
    replay_df(reloaded, target=FINAL)
    put_json(
        FINAL / "df-replay.json",
        dict(
            planned=DOMAIN["df"],
            actual=len(reloaded["ids"]),
            models=len(tags),
            restored_trials=1,
            unchanged_trials=len(ids),
            overlap=verify_overlap("df", reloaded),
        ),
    )
    print(
        "Full DF verified:",
        len(reloaded["ids"]),
        "trials;",
        len(tags),
        "locked policies.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    main(parser.parse_args().device)
