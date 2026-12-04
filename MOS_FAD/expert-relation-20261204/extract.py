"""Extract only missing frozen views. The forward path accepts waveforms and opaque IDs."""

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import soundfile as sf
import torch

from data import BASE, DEADLINE, HERE, ROOT, blocks, folder, pack
from score_full import OPS, VIEWS, Worker, apply_probe
from ontoresponse.data.audio import read_audio
from ontoresponse.common import Blocked

sys.path.insert(0, str(ROOT / "scripts"))
from acoustic_concept.followup_eval import external_audio

RECOVERY = json.loads((BASE / "df-final/recovery.json").read_text())


def prepare_row(path, member, domain, blank):
    if domain != "df":
        x = external_audio(path, member or None)
    elif Path(path).name == RECOVERY["id"] + ".flac":
        command = [
            path if arg == RECOVERY["registered_audio"] else arg
            for arg in RECOVERY["decoder"]
        ]
        decoded = subprocess.run(command, capture_output=True, check=True)
        assert not decoded.stderr
        pcm = np.frombuffer(decoded.stdout, dtype="<i2")
        ref, sr = sf.read(BASE / "df-final" / RECOVERY["reference_file"], dtype="int16")
        np.testing.assert_array_equal(pcm, ref)
        assert sr == 16000
        x = pcm.astype(np.float32) / 32768
    else:
        x = read_audio(path)
    views = {"original": x}
    for v in (1, 2):
        if blank[:, v].any():
            views[VIEWS[v]] = apply_probe(x, OPS[VIEWS[v]])[0]
    return x, views


def block(worker, domain, key, dest):
    with np.load(key) as data:
        ids, paths, members, arr, q = (
            data[k] for k in ("ids", "audio", "member", "margins", "q")
        )
    errors = []

    def run(indices):
        waves = list(
            worker.pool.map(
                lambda i: prepare_row(
                    str(paths[i]), str(members[i]), domain, ~np.isfinite(arr[i])
                ),
                indices,
            )
        )
        # The same opaque trial index is passed to each expert for a given recording.
        opaque = [f"trial-{key.stem}-{i}" for i in indices]
        subset, qs = arr[indices].copy(), q[indices].copy()
        q[indices] = worker.measured_views(opaque, waves, subset, [0, 1, 2], qs)
        arr[indices] = subset

    recoverable = (ValueError, RuntimeError, OSError, Blocked)
    for j in range(0, len(ids), 16):
        indices = list(range(j, min(j + 16, len(ids))))
        try:
            run(indices)
        except recoverable as exc:
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
            for i in indices:
                try:
                    run([i])
                except recoverable as problem:
                    errors.append(
                        [str(ids[i]), type(problem).__name__, str(problem)[:900]]
                    )
    pack(
        dest,
        ids=ids,
        q=q,
        margins=arr,
        errors=np.asarray([json.dumps(e) for e in errors], dtype=str),
    )
    return len(ids), len(errors)


def main(device):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    worker = Worker(device)
    try:
        with torch.inference_mode():
            for domain in ("fit", "dev", "fmfcc", "df"):
                if domain == "fmfcc":
                    while not (HERE / "locked.json").exists():
                        if time.time() >= DEADLINE:
                            raise TimeoutError("24h wall-clock deadline")
                        time.sleep(10)
                for p in blocks(domain):
                    if time.time() >= DEADLINE - 900:
                        raise TimeoutError(
                            "deadline: reserve final 15 minutes for reporting"
                        )
                    out = folder("parts", domain) / p.name
                    if out.exists():
                        continue
                    with (folder("locks", domain) / (p.stem + ".lock")).open(
                        "a"
                    ) as lock:
                        try:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            continue
                        if out.exists():
                            continue
                        t = time.monotonic()
                        n, err = block(worker, domain, p, out)
                        print(
                            domain,
                            p.stem,
                            n,
                            "seconds",
                            round(time.monotonic() - t, 2),
                            "failed",
                            err,
                            flush=True,
                        )
    finally:
        worker.pool.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", required=True)
    main(p.parse_args().device)
