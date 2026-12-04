"""Prepare complete score-protocol blocks from measured, version-matched inputs."""

import csv
import gzip
import json
import numpy as np
from common_full import DOMAIN, OUT, PARENT, ROOT, dir_for, load_rows, pack, put_json
import torch
from settings import ROUND, LA
from observe import CFG, SPECS, check_identity
from ontoresponse.ontology.registry import OntologyRegistry


def existing(domain):
    root = ROUND / "test_evidence" / domain
    rr = load_rows(root / "manifest.jsonl")
    previous = ROOT / "reports/rawnet2-three-domain-20261120" / domain
    config = json.loads((previous / "evaluation-config.json").read_text())
    assert config["crop"] == CFG["crop"]
    for key in ("id", "checkpoint", "spoof_index", "bonafide_index"):
        assert config["expert"][key] == SPECS[2][key]
    past = load_rows(previous / "predictions.jsonl")
    lookup = {r["id"]: r for r in past}
    assert len(rr) == len(lookup) == len(past) == DOMAIN[domain] and {
        r["id"] for r in rr
    } == set(lookup)
    files = sorted((root / "parts").glob("*/evidence.pt"))
    pos = 0
    for f in files:
        dest = dir_for("inputs", domain) / (f.parent.name + ".npz")
        z = torch.load(f, mmap=True, weights_only=False, map_location="cpu")
        b = z["batch"]
        probes = ["original", *z["probe_ids"]]
        assert probes == ["original", *OntologyRegistry().probe_ids]
        for j, k in enumerate(["aasist", "ssl_aasist"]):
            check_identity(b.identities[k], j)
        idx = [probes.index(v) for v in ("original", "mp3_64k", "bandwidth_3p4k")]
        part = rr[pos : pos + len(b.ids)]
        ids = [r["id"] for r in part]
        pos += len(ids)
        ix = {s: j for j, s in enumerate(b.ids)}
        assert set(ix) == set(ids)
        ind = [ix[s] for s in ids]
        assert all(b.audit[j]["audio"] == r["audio"] for j, r in zip(ind, part))
        y = np.array([r["label"] for r in part], np.int8)
        old = np.array(
            [
                [
                    lookup[i][k]
                    for k in ["aasist_margin", "ssl_aasist_margin", "rawnet2_margin"]
                ]
                for i in ids
            ]
        )
        assert np.array_equal(y, [lookup[i]["label"] for i in ids]) and np.array_equal(
            y, b.labels[ind].numpy()
        )
        assert b.valid[ind, :2][:, :, idx].all()
        arr = np.full((len(ids), 3, 3), np.nan)
        arr[:, :2, :] = b.scores[ind, :2][:, :, idx].numpy()
        assert np.allclose(arr[:, :2, 0], old[:, :2], rtol=0, atol=1e-5)
        arr[:, 2, 0] = old[:, 2]
        if not dest.exists():
            pack(
                dest,
                ids=ids,
                label=y,
                audio=[r["audio"] for r in part],
                group=[r["speaker_id"] for r in part],
                subset=["eval"] * len(y),
                margins=arr,
            )
    assert pos == len(rr)
    print(domain, pos, flush=True)


def df():
    groups = {}
    for line in (LA / "ASVspoof2021_DF_keys_full/DF/CM/trial_metadata.txt").open():
        a = line.split()
        groups[a[1]] = a[0]

    def save(rows, j):
        ids = [r["id"] for r in rows]
        y = [int(r["label"] == "spoof") for r in rows]
        paths = [str(LA / r["audio_relative_to_LA"]) for r in rows]
        arr = np.full((len(ids), 3, 3), np.nan)
        dest = dir_for("inputs", "df") / f"{j:05}.npz"
        # External DF cached embeddings failed direct per-recording forward parity.
        pack(
            dest,
            ids=ids,
            label=np.array(y, np.int8),
            group=[groups[i] for i in ids],
            subset=[r["official_split"] for r in rows],
            audio=paths,
            margins=arr,
        )

    part = []
    total = 0
    j = 0
    with gzip.open(PARENT / "R/manifest.tsv.gz", "rt") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["dataset"] == "2021_DF":
                part.append(r)
                total += 1
                if len(part) == 256:
                    save(part, j)
                    part = []
                    j += 1
    if part:
        save(part, j)
    assert total == DOMAIN["df"]
    print("df", total, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for d in DOMAIN:
        df() if d == "df" else existing(d)
    put_json(OUT / "inputs/complete.json", DOMAIN)
