import copy
import json
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from test_workflow import fixture

from ontoresponse.evidence.dataset import load_batch
from ontoresponse.models.factory import build_model
from ontoresponse.ontology.registry import OntologyRegistry
from ontoresponse.train.fit import forward, restore
from ontoresponse.train.pilot import predict_batches
from reference.core import ExpertStats
from scripts.round1_batch import (
    cache_directory,
    check_evidence,
    evaluate_ready_models,
    extract_parts,
    pilot_rows,
    refit,
    run_work_queue,
    score_dataset,
)
from scripts.round1_batch import (
    test_rows as evaluation_rows,
)


def test_pilot_preserves_two_complete_groups_and_cap():
    pool = [
        dict(id=f"{g}-{y}-{i}", source_group=g, label=y)
        for g in ("a", "b")
        for y in (0, 1)
        for i in range(8)
    ]
    chosen = pilot_rows(pool, 16, 17)
    assert len(chosen) == 16 and len({r["id"] for r in chosen}) == 16
    for group in ("a", "b"):
        assert sum(r["source_group"] == group and r["label"] == 0 for r in chosen) == 4
    with pytest.raises(ValueError):
        pilot_rows(pool, 1028, 17)


def test_progress_and_hidden_are_not_in_la_eval(tmp_path):
    path = tmp_path / "keys.txt"
    path.write_text(
        "s a none loc A07 spoof notrim eval\n"
        "s b none loc A07 spoof notrim progress\n"
        "s c none loc bonafide bonafide only_speech hidden\n"
    )
    rows = evaluation_rows(
        {"data": {"asv2021la": str(tmp_path), "asv2021la_keys": str(path)}},
        "asv2021_la",
    )
    assert [r["id"] for r in rows] == ["2021LA:a"]
    assert rows[0]["official_phase"] == "eval" and rows[0]["role"] == "test"
    path.write_text("s a none loc A07 unknown notrim eval\n")
    with pytest.raises(ValueError, match="Unknown ASVspoof label"):
        evaluation_rows(
            {"data": {"asv2021la": str(tmp_path), "asv2021la_keys": str(path)}},
            "asv2021_la",
        )


def test_partial_probe_failure_cannot_be_silently_packed():
    valid = dict(
        id="a",
        complete_all_experts=True,
        experts={"e": dict(measurements=[dict(status="valid")])},
    )
    check_evidence([valid])
    broken = copy.deepcopy(valid)
    broken["experts"]["e"]["measurements"][0]["status"] = "failed"
    with pytest.raises(RuntimeError, match="Incomplete"):
        check_evidence([broken])


def test_batched_prediction_and_fixed_epoch_refit(tmp_path):
    cfg, index, ledger, _, _ = fixture(tmp_path)
    train = load_batch(cfg, index, ledger, "fusion_train")
    val = load_batch(cfg, index, ledger, "fusion_val")
    reg = OntologyRegistry()
    stats = ExpertStats.fit(*train.inputs(), role="fusion_train")
    model = build_model(
        [h.shape[-1] for h in train.hidden], reg, "typed_response", 8
    ).eval()
    with torch.inference_mode():
        expected = forward(model, val, stats, reg)
    actual = predict_batches(model, val, stats, reg, 1)
    torch.testing.assert_close(actual.logits, expected.logits, atol=1e-6, rtol=1e-5)
    assert actual.observed.tolist() == expected.observed.tolist()
    cfg["output"] = str(tmp_path / "refit")
    cfg["pilot"] = dict(learning_rate=0.001, weight_decay=0.0001, batch_size=2)
    checkpoint = refit(cfg, "typed_response", 17, train, 8, 2, reg)
    cp, loaded, scaler, registry = restore(checkpoint)
    assert cp["epochs"] == 2 and cp["train_ids"] == train.ids and cp["val_ids"] == []
    assert not set(cp["train_ids"]) & set(val.ids)
    assert len(cp["history"]) == 2
    assert torch.isfinite(
        predict_batches(loaded, val, scaler, registry, 2).logits
    ).all()
    assert (
        json.loads(
            (Path(checkpoint).parent / "history.jsonl").read_text().splitlines()[-1]
        )["epoch"]
        == 2
    )


def test_parameterless_refit_selects_on_development_and_never_creates_optimizer(
    tmp_path,
):
    cfg, index, ledger, _, _ = fixture(tmp_path)
    train = load_batch(cfg, index, ledger, "fusion_train")
    scores = train.scores.clone()
    signal = train.labels * 2 - 1
    scores[:, 0, 0] = -signal
    scores[:, 1, 0] = signal
    scores[:, 2, 0] = 0
    groups = ["a", "a", "b", "b"]
    train = replace(
        train,
        scores=scores,
        groups=groups,
        audit=[dict(r, source_group=g) for r, g in zip(train.audit, groups)],
    )
    cfg["output"] = str(tmp_path / "single-refit")
    # A parameterless expert must work without optimizer settings or optimizer construction.
    with patch("torch.optim.AdamW", side_effect=AssertionError("No optimizer allowed")):
        checkpoint = refit(
            cfg, "best_single_expert", 17, train, 64, 1, OntologyRegistry()
        )
    cp, model, stats, reg = restore(checkpoint)
    assert int(model.chosen_expert) == 1
    assert cp["epochs"] == 0 and cp["history"] == []
    assert cp["single_expert_selection"]["test_used"] is False
    assert cp["single_expert_selection"]["chosen"]["mean_eer"] == 0
    assert torch.isfinite(predict_batches(model, train, stats, reg, 2).logits).all()
    # Re-entering a completed refit reuses the checkpoint.
    assert refit(cfg, "best_single_expert", 17, train, 64, 1, reg) == checkpoint
    forbidden = replace(train, audit=[dict(r, role="test") for r in train.audit])
    cfg["output"] = str(tmp_path / "forbidden-selection")
    with pytest.raises(ValueError, match="development evidence only"):
        refit(cfg, "best_single_expert", 17, forbidden, 64, 1, reg)


def test_completed_parts_survive_changed_worker_count_without_reextraction(tmp_path):
    cfg = dict(
        output=str(tmp_path),
        batch=dict(
            devices=["cuda:0", "cuda:1"], extract_part_size=2, max_dataset_origins=20
        ),
    )
    rows = [dict(id=str(i)) for i in range(10)]
    paths = [tmp_path / "test/parts" / f"{i:05d}" / "evidence.pt" for i in range(5)]
    for i, path in enumerate(paths):
        path.parent.mkdir(parents=True)
        part = rows[2 * i : 2 * i + 2]
        torch.save(
            {"batch": SimpleNamespace(ids=[r["id"] for r in part], audit=part)}, path
        )
    with patch(
        "subprocess.run", side_effect=AssertionError("Completed parts must be reused")
    ):
        assert extract_parts(cfg, rows, "test", workers_per_gpu=3) == paths
        assert (
            extract_parts(cfg, rows, "test", workers_per_gpu=3, dynamic_queue=True)
            == paths
        )
    with pytest.raises(ValueError, match="1..4"):
        extract_parts(cfg, rows, "test", workers_per_gpu=5)
    manifest = tmp_path / "test/manifest.jsonl"
    original = manifest.read_bytes()
    with pytest.raises(ValueError, match="Existing manifest"):
        extract_parts(cfg, list(reversed(rows)), "test")
    assert manifest.read_bytes() == original
    torch.save({"batch": SimpleNamespace(ids=["0", "1"], audit=rows[2:4])}, paths[0])
    with pytest.raises(ValueError, match="Packed evidence"):
        extract_parts(cfg, rows, "test")


def test_test_only_requires_all_final_models_and_cannot_enter_training(tmp_path):
    import yaml

    cfg = dict(output=str(tmp_path), batch=dict(models=["typed_response"], seeds=[17]))
    (tmp_path / "execution_config.yaml").write_text(yaml.safe_dump(cfg))
    checkpoint = tmp_path / "final/typed_response-seed17/model.pt"
    (tmp_path / "models-ready.json").write_text(
        json.dumps(dict(checkpoints=[str(checkpoint)]))
    )
    (tmp_path / "selection.json").write_text("{}")
    with pytest.raises(ValueError, match="Missing final checkpoints"):
        evaluate_ready_models(cfg)
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"Unit existence fixture; inference is mocked below")
    with (
        patch("scripts.round1_batch.run_test_phase") as score,
        patch(
            "scripts.round1_batch.refit", side_effect=AssertionError("No retraining")
        ),
    ):
        evaluate_ready_models(cfg, 3)
        score.assert_called_once_with(cfg, [str(checkpoint)], 3, None, None, False)
    (tmp_path / "models-ready.json").write_text(
        json.dumps(dict(checkpoints=[str(checkpoint)] * 2))
    )
    with pytest.raises(ValueError, match="final checkpoints"):
        evaluate_ready_models(cfg)


def test_test_eer_report_rejects_partial_data_and_requires_all_seeds(tmp_path):
    from scripts.report_round1_tests import summarize_tests

    def save(seed, n, eer):
        path = (
            tmp_path / "tests/asv2019_eval" / f"typed_response-seed{seed}/report.json"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(n=n, requested=n, failed=0, eer=eer)))

    save(17, 512, 0.1)
    save(29, 71237, 0.02)
    save(43, 71237, 0.03)
    first = summarize_tests(tmp_path)
    assert first["models"] == []
    assert len(first["datasets"]["asv2019_eval"]["incomplete_or_invalid_reports"]) == 1
    save(17, 71237, 0.01)
    report = summarize_tests(tmp_path)
    data = report["models"][0]["datasets"]["asv2019_eval"]
    assert data["eer_percent_mean"] == 2 and data["eer_percent_seed_std"] == 1
    assert "asv2021_la" not in report["models"][0]["datasets"]


def test_fast_cache_preserves_existing_work_and_namespaces_new_parts(tmp_path):
    cfg = dict(output=str(tmp_path / "run"))
    part = tmp_path / "run/test_evidence/dataset/parts/00001"
    scratch = tmp_path / "ssd"
    assert (
        cache_directory(cfg, part, "test_evidence/dataset", scratch)
        == scratch / "run/test_evidence/dataset/00001/temporary_cache"
    )
    legacy = part / "temporary_cache"
    legacy.mkdir(parents=True)
    (legacy / "existing.npz").write_bytes(b"Completed measurement fixture")
    assert cache_directory(cfg, part, "test_evidence/dataset", scratch) == legacy
    assert cache_directory(cfg, part, "test_evidence/dataset") == legacy


def test_dynamic_device_queue_assigns_every_task_once_and_both_devices_work():
    barrier = threading.Barrier(2)
    local = threading.local()
    seen = []

    def action(item, device):
        if not getattr(local, "ready", False):
            local.ready = True
            barrier.wait(timeout=5)
        time.sleep(0.001 if device == "cuda:0" else 0.005)
        seen.append((item, device))

    run_work_queue(range(20), ["cuda:0", "cuda:1"], action)
    assert sorted(i for i, _ in seen) == list(range(20))
    assert {d for _, d in seen} == {"cuda:0", "cuda:1"}


def test_dynamic_queue_propagates_failure_and_stops_dispatching_rest():
    barrier = threading.Barrier(2)
    seen = []

    def action(item, device):
        seen.append(item)
        barrier.wait(timeout=5)
        if item == 0:
            raise RuntimeError("worker failed")
        time.sleep(0.02)

    with pytest.raises(RuntimeError, match="worker failed"):
        run_work_queue(range(100), ["cuda:0", "cuda:1"], action)
    assert sorted(seen) == [0, 1]


def test_parallel_scoring_keeps_each_models_full_evidence_on_both_devices(tmp_path):
    barrier = threading.Barrier(2)
    seen = []
    cfg = {"batch": {"devices": ["cuda:0", "cuda:1"]}, "output": str(tmp_path)}
    paths = ["part-a.pt", "part-b.pt"]

    def score(config, dataset, evidence, checkpoint, device):
        barrier.wait(timeout=5)
        assert config is cfg and dataset == "asv2019_eval" and evidence == paths
        seen.append((checkpoint, device))

    with patch("scripts.round1_batch._score_checkpoint", side_effect=score):
        score_dataset(
            cfg, "asv2019_eval", paths, ["model-a", "model-b"], parallel_devices=True
        )
    assert {name for name, _ in seen} == {"model-a", "model-b"}
    assert {d for _, d in seen} == {"cuda:0", "cuda:1"}
    progress = json.loads((tmp_path / "progress.json").read_text())
    assert progress["completed_models"] == progress["total_models"] == 2
    assert progress["devices"] == ["cuda:0", "cuda:1"]


def test_progress_counts_out_of_order_final_short_part(tmp_path):
    from scripts.report_round1_tests import summarize_tests

    for index in (0, 278):
        pack = (
            tmp_path
            / "test_evidence/asv2019_eval/parts"
            / f"{index:05d}"
            / "evidence.pt"
        )
        pack.parent.mkdir(parents=True)
        pack.write_bytes(b"Synthetic completed-part marker; no model inference")
    report = summarize_tests(tmp_path)
    progress = report["datasets"]["asv2019_eval"]["extraction"]
    assert progress["packed_parts"] == 2
    assert progress["packed_requests"] == 256 + 69
    assert progress["total_parts"] == 279
    assert report["datasets"]["asv2021_la"]["extraction"]["packed_requests"] == 0


@pytest.mark.parametrize(
    "change",
    [None, "missing", "duplicate", "label", "observation", "eer", "nan", "expert_eer"],
)
def test_full_prediction_recalculation_checks_protocol_and_shared_observations(
    tmp_path, monkeypatch, change
):
    import scripts.report_round1_tests as reporting
    from ontoresponse.evaluation.metrics import metrics

    expected = [
        dict(
            id=str(i),
            label=int(i >= 2),
            source_group=str(i),
            condition="no_new_processing",
        )
        for i in range(4)
    ]
    monkeypatch.setitem(reporting.EXPECTED, "asv2019_eval", 4)
    monkeypatch.setattr("scripts.round1_batch.test_rows", lambda cfg, dataset: expected)
    cfg = dict(
        output=str(tmp_path),
        batch=dict(models=["a", "b"], seeds=[17]),
        experts=[dict(id="e")],
    )
    scores = [-1.0, 0.5, 0.5, 1.0]
    computed = metrics([r["label"] for r in expected], scores)
    for model in ("a", "b"):
        folder = tmp_path / "tests/asv2019_eval" / f"{model}-seed17"
        folder.mkdir(parents=True)
        records = [
            dict(
                r,
                logit=s,
                dataset="asv2019_eval",
                status="scored",
                expert_margins=dict(e=s),
            )
            for r, s in zip(expected, scores)
        ]
        report = dict(
            computed, requested=4, failed=0, original_expert_margins=dict(e=computed)
        )
        if model == "b":
            if change == "missing":
                records.pop()
            if change == "duplicate":
                records[-1] = records[0]
            if change == "label":
                records[0]["label"] = 1
            if change == "observation":
                records[0]["expert_margins"]["e"] = 0.2
            if change == "eer":
                report["eer"] = 0.4
            if change == "nan":
                report["eer"] = float("nan")
            if change == "expert_eer":
                report["original_expert_margins"] = {"e": {"eer": float("nan")}}
        (folder / "report.json").write_text(json.dumps(report))
        (folder / "per_utterance_predictions.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in records)
        )
    upstream = tmp_path / "upstream_metric.py"
    upstream.write_text(
        "import numpy as np\ndef compute_eer(target, nontarget):\n    assert np.array_equal(target, [1.0, -0.5])\n    assert np.array_equal(nontarget, [-0.5, -1.0])\n    return 0.25, 0.0\n"
    )
    if change:
        with pytest.raises(ValueError):
            reporting.verify_predictions(cfg, "asv2019_eval", upstream)
    else:
        result = reporting.verify_predictions(cfg, "asv2019_eval", upstream)
        assert result["status"] == "passed" and result["model_seed_reports"] == 2
        assert result["models"][0]["eer_percent"] == 25.0
        assert result["original_expert_margins"]["e"]["nearest_det_eer_percent"] == 25.0
