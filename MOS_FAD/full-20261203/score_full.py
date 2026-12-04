"""Restartable full-domain scoring with the locked MOS and expert observation protocol."""

import argparse
import fcntl
import inspect
import time
import json
import sys

import numpy as np
from concurrent.futures import ThreadPoolExecutor
from common_full import DOMAIN, PARENT, ROOT, dir_for, load_rows, pack
import librosa
import torch
from torch.nn.utils.rnn import pad_sequence
from observe import CFG, SPECS, VIEWS
from ontoresponse.data.audio import read_audio
from ontoresponse.experts.base import AudioInput, FrozenExpert
from ontoresponse.transforms.probes import apply_probe
import yaml

sys.path.insert(0, str(PARENT / "upstream"))
import NISQA_lib as upstream


class Naturalness:
    def __init__(self, device):
        ck = torch.load(
            PARENT / "upstream/nisqa_tts.tar", map_location="cpu", weights_only=True
        )
        self.cfg = cfg = ck["args"]
        self.device = device
        self.model = upstream.NISQA(
            **{
                k: v
                for k, v in cfg.items()
                if k in inspect.signature(upstream.NISQA).parameters
            }
        )
        self.model.load_state_dict(ck["model_state_dict"])
        self.model.to(device).eval()
        assert (
            cfg["ms_n_fft"],
            cfg["ms_seg_length"],
            cfg["ms_seg_hop_length"],
            cfg["ms_n_mels"],
        ) == (4096, 15, 1, 48)
        self.window = torch.hann_window(320, device=device)
        self.filters = torch.from_numpy(
            librosa.filters.mel(sr=16000, n_fft=4096, n_mels=48, fmax=8000)
        ).to(device)

    def segments(self, w):
        # Explicitly reflect-pad each real signal as in librosa, including signals shorter than n_fft/2.
        x = torch.as_tensor(np.pad(w, (2048, 2048), mode="reflect"), device=self.device)
        spec = torch.stft(
            x,
            4096,
            hop_length=160,
            win_length=320,
            window=self.window,
            center=False,
            return_complex=True,
        )
        mel = self.filters @ spec.abs()
        db = 20 * torch.log10(mel.clamp_min(1e-4))
        db = torch.maximum(db, db.amax() - 80)
        if db.size(1) < 15:
            raise ValueError("NISQA requires 15 mel frames; raw audio is too short")
        return db.unfold(1, 15, 1).permute(1, 0, 2).unsqueeze(1)

    def score(self, waves):
        seg = [self.segments(w) for w in waves]
        n = torch.tensor([len(s) for s in seg], device=self.device)
        allseg = torch.cat(seg)
        # The frozen CNN operates independently per frame window; chunk to bound activations.
        enc = torch.cat(
            [
                self.model.cnn.model(x.contiguous(memory_format=torch.channels_last))
                for x in allseg.split(1024)
            ]
        )
        x = pad_sequence(enc.split(n.tolist()), batch_first=True)
        x, n = self.model.time_dependency(x, n)
        x, n = self.model.time_dependency_2(x, n)
        return self.model.pool(x, n).ravel().cpu().numpy()

    def validate(self, rows):
        c = self.cfg
        d = self.device
        errors = []
        for r in rows:
            a = upstream.get_librosa_melspec(
                r["audio"],
                sr=c["ms_sr"],
                n_fft=c["ms_n_fft"],
                hop_length=c["ms_hop_length"],
                win_length=c["ms_win_length"],
                n_mels=c["ms_n_mels"],
                fmax=c["ms_fmax"],
            )
            s, n = upstream.segment_specs(r["audio"], a, 15, 1)
            p = self.model(s[None].to(d), torch.tensor([int(n)], device=d)).item()
            q = self.score([read_audio(r["audio"])])[0]
            errors.append(abs(p - float(q)))
        if max(errors) > 1.0e-4:
            raise ValueError(("MOS parity", errors))
        return errors


def prepare(path, need):
    x = read_audio(path)
    v = {"original": x}
    for i in need:
        if i:
            v[VIEWS[i]] = apply_probe(x, OPS[VIEWS[i]])[0]
    return x, v


OPS = {
    s["id"]: s
    for s in yaml.safe_load((ROOT / "configs/probes.yaml").read_text())["probes"]
}


class Worker:
    def __init__(self, device):
        self.device = device
        self.natural = Naturalness(device)
        self.models = {}
        self.pool = ThreadPoolExecutor(max_workers=8)

    def get(self, j):
        if j not in self.models:
            self.models[j] = FrozenExpert(SPECS[j], CFG["crop"], device=self.device)
        return self.models[j]

    def batch(self, ids, paths, arr, df):
        q = np.full(len(paths), np.nan)
        js = [0] if df else [0, 1, 2]

        def prep(i):
            return prepare(
                paths[i], [v for v in js if not np.isfinite(arr[i, :, v]).all()]
            )

        xx = list(self.pool.map(prep, range(len(paths))))
        return self.measured_views(ids, xx, arr, js, q)

    def measured_views(self, ids, xx, arr, js, q):
        """Fill only absent MOS and expert observations on prepared waveform views."""
        missing_q = np.flatnonzero(~np.isfinite(q))
        if missing_q.size:
            q[missing_q] = self.natural.score([xx[i][0] for i in missing_q])
        for j in range(3):
            ix = [
                (i, v)
                for i in range(len(ids))
                for v in js
                if not np.isfinite(arr[i, j, v])
            ]
            if ix:
                inp = [
                    AudioInput(str(ids[i]) + "::" + VIEWS[v], xx[i][1][VIEWS[v]])
                    for i, v in ix
                ]
                p = self.get(j).predict_utterances(inp, batch_size=24)
                assert p.ids == [x.id for x in inp] and p.valid.all()
                for (i, v), val in zip(ix, p.spoof_margins, strict=True):
                    arr[i, j, v] = float(val)
        assert np.isfinite(q).all() and np.isfinite(arr[:, :, js]).all()
        return q

    def block(self, f, dest, domain):
        with np.load(f) as obj:
            ids, paths, arr = (obj[s].copy() for s in ["ids", "audio", "margins"])
        errors = []
        q = np.full(len(ids), np.nan)
        for b in range(0, len(ids), 16):
            sl = slice(b, b + 16)
            try:
                q[sl] = self.batch(ids[sl], paths[sl], arr[sl], domain == "df")
            except (RuntimeError, ValueError, OSError) as exc:
                if isinstance(exc, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
                for i in range(b, min(b + 16, len(ids))):
                    try:
                        q[i] = self.batch(
                            ids[i : i + 1],
                            paths[i : i + 1],
                            arr[i : i + 1],
                            domain == "df",
                        )[0]
                    except (RuntimeError, ValueError, OSError) as e:
                        errors.append([str(ids[i]), type(e).__name__, str(e)[:600]])
        pack(
            dest,
            ids=ids,
            q=q,
            margins=arr,
            errors=np.array([json.dumps(e) for e in errors], dtype=str),
        )
        return len(errors)


def main(device, only):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with torch.inference_mode():
        worker = Worker(device)
        fixtures = load_rows(PARENT / "S/manifest.jsonl")
        errors = worker.natural.validate(
            fixtures[:4] + fixtures[255:257] + fixtures[-2:]
        )
        print("MOS parity", errors, flush=True)
        for domain in only or DOMAIN:
            inp = dir_for("inputs", domain)
            out = dir_for("parts", domain)
            for f in sorted(inp.glob("*.npz")):
                if f.name.endswith(".partial.npz"):
                    continue
                dest = out / f.name
                if dest.exists():
                    continue
                with (out / (f.stem + ".lock")).open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if dest.exists():
                        continue
                    t = time.monotonic()
                    ne = worker.block(f, dest, domain)
                    print(
                        domain,
                        f.stem,
                        round(time.monotonic() - t, 2),
                        "failed",
                        ne,
                        flush=True,
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True)
    parser.add_argument("--domains", nargs="*", choices=list(DOMAIN))
    a = parser.parse_args()
    main(a.device, a.domains)
