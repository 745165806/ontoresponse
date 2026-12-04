"""Evaluate the three existing single-expert margins over the entire S test lists."""

import csv
import json

import numpy as np
from sklearn.metrics import roc_curve

from common_full import DOMAIN, OUT, PARENT, ROOT, dir_for
from ontoresponse.evaluation.metrics import _eer
from scripts.expert_benchmark import official_eer


def main():
    with (PARENT / "S/locked.json").open() as stream:
        registry = json.load(stream)
    threshold = next(
        r["threshold_spoof"] for r in registry["models"] if r["tag"] == "A"
    )
    records = []
    for domain in DOMAIN:
        if domain == "df":
            continue
        ids, labels, scores = [], [], []
        for path in sorted(dir_for("inputs", domain).glob("*.npz")):
            with np.load(path) as block:
                ids.extend(block["ids"])
                labels.append(block["label"])
                scores.append(block["margins"][:, :, 0])
        y, s = np.concatenate(labels), np.concatenate(scores)
        assert len(set(ids)) == len(ids) == DOMAIN[domain] and np.isfinite(s).all()
        recipe = json.loads(
            (ROOT / "reports/rawnet2-three-domain-20261120" / domain / "evaluation-config.json").read_text()
        )
        for j, name in enumerate(["AASIST", "SSL+AASIST", "RawNet2-retrained"]):
            x = s[:, j]
            fpr, tpr, _ = roc_curve(y, x, drop_intermediate=False)
            row = dict(
                domain=domain,
                expert=name,
                n=len(y),
                real=int(sum(y == 0)),
                spoof=int(sum(y == 1)),
                eer_pct=100 * _eer(y, x),
                nearest_det_pct=official_eer(recipe, y, -x)["eer_percent"],
                fnr_at_1pct_fpr=100 * (1 - np.interp(0.01, fpr, tpr)),
                locked_threshold="",
                fixed_fp="",
                fixed_fn="",
            )
            if name == "SSL+AASIST":
                row.update(
                    locked_threshold=threshold,
                    fixed_fp=int(sum((y == 0) & (x >= threshold))),
                    fixed_fn=int(sum((y == 1) & (x < threshold))),
                )
            records.append(row)
    with (OUT / "single-experts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
