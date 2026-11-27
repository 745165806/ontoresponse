"""Render fixed speaker-stratified held-out operation checks from saved scores."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

from ontoresponse.common import read_jsonl

matplotlib.use("Agg")
from matplotlib import pyplot as plt

CONDITIONS = ("original", "control", "target", "mp3")
LABELS = ("Original", "Flow control", "Target", "MP3 64k")


def render(out):
    path = out / "controlled-figures"
    path.mkdir(exist_ok=False)
    manifest = {r["id"]: r for r in read_jsonl(out / "specialist-train.jsonl")}
    results = read_jsonl(out / "controlled-predictions.jsonl")
    speakers = defaultdict(list)
    for r in results:
        row = manifest[r["id"]]
        if row["operation_role"] != "val":
            raise ValueError("Operation figure must use held-out speakers")
        speakers[row["speaker_id"]].append(r)
    rng = np.random.default_rng(17)
    kinds = ("oversmooth", "phase")
    domains = {}
    for name in kinds:
        scores = [s for r in results for s in r["observations"].get(name, {}).values()]
        pad = 0.05 * (max(scores) - min(scores))
        domains[name] = min(scores) - pad, max(scores) + pad
    saved = []
    for speaker, group in sorted(speakers.items()):
        group = sorted(group, key=lambda r: r["id"])
        for i in rng.choice(len(group), min(4, len(group)), replace=False):
            row = group[i]
            ident = row["id"]
            fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
            for name, ax in zip(kinds, axes, strict=True):
                items = row["observations"].get(name, {})
                y = [items.get(c, np.nan) for c in CONDITIONS]
                ax.bar(LABELS, y, color=("#466d87", "#466d87", "#b75c31", "#579273"))
                ax.axhline(0, color="0.5", linewidth=0.7)
                ax.set(ylim=domains[name], ylabel="Operation logit", title=name)
                ax.tick_params(axis="x", labelrotation=22)
            fig.suptitle(f"{ident} · {speaker} · held-out bona fide")
            fig.savefig(path / f"{ident}.png", dpi=140)
            plt.close(fig)
            saved.append(dict(id=ident, speaker_id=speaker, file=f"{ident}.png"))
    (path / "index.json").write_text(json.dumps(dict(seed=17, cases=saved), indent=2))
    print(len(saved), "predetermined held-out score plots")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    render(parser.parse_args().run)
