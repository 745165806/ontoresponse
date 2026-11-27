"""Exercise validation-only availability through the actual linear screen."""

import json
from argparse import Namespace

import numpy as np

from scripts.acoustic_exploration import screen_features as screen


def test_train_missing_features_including_specific_response(tmp_path, monkeypatch):
    ids = np.array(["t0", "t1", "v0", "v1"])
    rows = [
        dict(
            id=i,
            origin_id=i,
            source_group=i[0],
            role="fusion_train" if i[0] == "t" else "fusion_val",
            label=int(i[1]),
        )
        for i in ids
    ]
    manifest = tmp_path / "rows.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    experts = ["e0", "e1"]
    crop = dict(
        samples=64600,
        starts=[0],
        padding="repeat",
        aggregation="mean_hidden_mean_logits",
    )
    metadata = dict(expert_identities={e: dict(crop=crop) for e in experts})
    valid = np.ones((4, 2, 3), bool)
    valid[:2, 0, 1] = False  # A single probe absent in training for an active expert.
    valid[:2, 1, 0] = False  # Other expert has no training anchors.
    evidence = tmp_path / "e.npz"
    np.savez(
        evidence,
        ids=ids,
        scores=np.arange(24.0).reshape(4, 2, 3),
        valid=valid,
        expert_ids=experts,
        probe_ids=["original", "p1", "p2"],
        metadata=json.dumps(metadata),
        quality=np.zeros((4, 4)),
        hidden_0=np.ones((4, 1)),
        hidden_1=np.ones((4, 1)),
    )
    acoustics = tmp_path / "a.npz"
    np.savez(
        acoustics,
        ids=ids,
        values=np.arange(8.0).reshape(4, 2),
        valid=[[False, True], [False, True], [True, True], [True, True]],
        names=["absent", "present"],
        groups=["spectral", "temporal"],
        metadata=json.dumps(
            dict(
                schema="ontoresponse-acoustic-exploration-1",
                policy=dict(sample_rate_hz=16000, crop_start=0, max_real_samples=64600),
            )
        ),
    )
    designs = []
    original = screen.LogisticRegression.decision_function

    def capture(model, x):
        designs.append(x.copy())
        return original(model, x)

    monkeypatch.setattr(screen.LogisticRegression, "decision_function", capture)
    out = tmp_path / "result"
    screen.run(
        Namespace(
            manifest=manifest,
            evidence=evidence,
            acoustics=acoustics,
            output=out,
            acoustic_groups=["spectral", "temporal"],
        )
    )
    with np.load(out / "linear_models.npz") as fitted:
        names = fitted["B_R_A_feature_names"].tolist()
        for key in (
            "score:e1",
            "hidden:e1:0",
            "delta:e0:p1",
            "delta:e1:p1",
            "delta:e1:p2",
            "absent",
        ):
            for prefix in ("", "valid:"):
                assert not designs[-1][:, names.index(prefix + key)].any()
        for key in ("delta:e0:p2", "score:e0", "present"):
            assert designs[-1][:, names.index("valid:" + key)].all()
