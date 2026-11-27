"""Lock roles and score the executable historical comparison for this study."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from ontoresponse.common import atomic_json, read_jsonl, write_jsonl
from ontoresponse.data.connected import connected_groups
from scripts.artifact_relational.experiment import benchmark_groups
from scripts.artifact_relational.fusion import auc_free_eer, balanced_bce
from scripts.artifact_relational.residual_regularization import (
    BENCHMARKS,
    load_split,
    low_fpr_points,
    save_predictions,
)

STUDY = Path("codex_parallel_evidence_experiments_20261123.txt")
FORMAL = Path("reports/artifact-relational-asv19/run-20261122-lsf")
SOURCE_MAP = Path("reports/expert-benchmark-20261111/ASVspoof2019_2021_VCTK_VCC_MetaInfo.tar.gz")
DIRECTIONS = {"18to20": ("vcc2018", "vcc2020"), "20to18": ("vcc2020", "vcc2018")}
COUNTS = {"vcc2018": (420, 2048), "vcc2020": (350, 2048)}
SEEDS = (17, 29, 43)
CHECKS = (25, 50, 100, 250, 500, 1500)
SPEC_VIEW_LIMIT = 15415
BYTES_LIMIT = 2_000_000_000


def read_json(path):
    return json.loads(path.read_text())


def counts(rows):
    labels = Counter(row["label"] for row in rows)
    return {"bonafide": labels[0], "spoof": labels[1], "total": len(rows)}


def recording_links(row):
    links = set(row.get("source_ids", []))
    links.add("trial:" + row["id"])
    for field in ("origin_id", "base_recording_id"):
        if row.get(field):
            val = row[field]
            links.add(val if val.startswith(("vcc:", "vctk:")) else "trial:" + val)
    if row.get("acoustic_source"):
        val = row["acoustic_source"]
        links.add(val if val.startswith("vctk:") else "vctk:" + val)
    return links


def speaker_links(row):
    return {row["speaker_id"], *row.get("linked_speaker_ids", [])}


def union_keys(rows, func):
    return {key for row in rows for key in func(row)}


def exclude_recordings(rows, reference):
    known = union_keys(reference, recording_links)
    keep, excluded = [], []
    for row in rows:
        matches = sorted(recording_links(row) & known)
        if matches:
            excluded.append({"id": row["id"], "known_links": matches})
        else:
            keep.append(row)
    return keep, excluded


def components(rows, include_linked=True):
    selected = rows if include_linked else [dict(r, linked_speaker_ids=[]) for r in rows]
    group = connected_groups(selected, {r["id"]: r["source_ids"] for r in selected})
    by_group = {}
    for value in sorted(set(group.values())):
        by_group[value] = counts([r for r in selected if group[r["id"]] == value])
    return group, by_group


def prepare(out, workers):
    start = time.time()
    root = out / "shared"
    root.mkdir(parents=True, exist_ok=False)
    df = read_jsonl(FORMAL / "manifests/df_selection.jsonl")
    asv = read_jsonl(FORMAL / "manifests/train.jsonl")
    specialist = read_jsonl(FORMAL / "specialist-train.jsonl")
    norm = read_json(FORMAL / "normalization.json")
    frozen = read_json(FORMAL / "final-config.json")
    if norm != frozen["stats"] or sum(counts(asv)[key] for key in ("bonafide", "spoof")) != 25380:
        raise ValueError("Formal cache identity differs")
    if not SOURCE_MAP.is_file():
        raise FileNotFoundError(SOURCE_MAP)
    states = {}
    for source, expected in COUNTS.items():
        same_source = [r for r in df if r["source"] == source]
        n = counts(same_source)
        if (n["bonafide"], n["spoof"]) != expected:
            raise ValueError(f"DF source count differs: {source}")
    for direction, (source, opposite) in DIRECTIONS.items():
        train_pool = [r for r in df if r["source"] == source]
        outer = [r for r in df if r["source"] == opposite]
        retained, excluded = exclude_recordings(train_pool, outer)
        groups, exact = components(retained)
        _, target_groups = components(retained, include_linked=False)
        if len(exact) != 1:
            raise ValueError("Expected role evidence changed; a grouped split must be reconsidered")
        states[direction] = dict(
            state="not_executable", reason="one indivisible source/speaker/derivative component",
            training_source=source, outer_source=opposite, eligible_pool_before_filter=counts(train_pool),
            eligible_pool_after_filter=counts(retained), known_link_exclusions=excluded,
            fixed_outer=counts(outer), fit=None, inner_val=None, selected_subset_components=exact,
            selected_subset_target_speaker_components=target_groups,
            registered_components=sorted({r["source_group"] for r in retained}),
            cross_source_speaker_overlap=sorted(union_keys(retained, speaker_links) &
                                                union_keys(outer, speaker_links)),
        )
        roles = [dict(
            r, study_role="unassigned_single_component", study_group=groups[r["id"]]
        ) for r in retained]
        blocked_ids = {r["id"] for r in excluded}
        roles += [dict(r, study_role="excluded_known_cross_source_link")
                  for r in train_pool if r["id"] in blocked_ids]
        roles += [dict(r, study_role="reserved_outer_source") for r in outer]
        write_jsonl(root / f"{direction}.jsonl", roles)
    asv_keep, asv_removed = exclude_recordings(asv, df)
    spec_keep, spec_removed = exclude_recordings(specialist, df)
    by_role = {}
    for role in ("fit", "val"):
        original = [r for r in specialist if r["operation_role"] == role]
        kept = [r for r in spec_keep if r["operation_role"] == role]
        by_role[role] = dict(before=counts(original), retained=counts(kept),
                             speakers=sorted(union_keys(kept, speaker_links)))
    fit = [r for r in spec_keep if r["operation_role"] == "fit"]
    val = [r for r in spec_keep if r["operation_role"] == "val"]
    if not fit or not val:
        raise ValueError("Specialist partition empty after source exclusions")
    if union_keys(fit, speaker_links) & union_keys(val, speaker_links):
        raise ValueError("Specialist fit and validation speaker overlap")
    if union_keys(fit, recording_links) & union_keys(val, recording_links):
        raise ValueError("Specialist fit and validation recording overlap")
    roles = dict(
        directions=states, protocol="original/component and speaker connectivity, split seed 17",
        metadata_only=True, recorded_map=str(SOURCE_MAP),
        mapping_scope="Canonical source IDs and known links only; no cross-corpus alias inference",
        asv2019_train=dict(observed_manifest=str(FORMAL / "manifests/train.jsonl"),
                           before=counts(asv), retained=counts(asv_keep),
                           cross_vcc_known_link_exclusions=asv_removed,
                           cross_vcc_speakers=sorted(union_keys(asv, speaker_links) &
                                                     union_keys(df, speaker_links)),
                           roles="hypothetical gradient pool; neither direction formed"),
        specialist=dict(roles=by_role, cross_vcc_known_link_exclusions=spec_removed,
                        cross_vcc_speakers=sorted(union_keys(spec_keep, speaker_links) &
                                                  union_keys(df, speaker_links))),
    )
    write_jsonl(root / "df-selection.jsonl", df)
    write_jsonl(root / "specialist-train.jsonl", spec_keep)
    atomic_json(root / "roles.json", roles)
    atomic_json(out / "config.json", dict(
        state="locked", source_task=str(STUDY), historical_input=str(FORMAL),
        split_seed=17, model_seeds=SEEDS, records=COUNTS, direction_roles=states,
        natural_head=dict(family="F1_match", width=57, parameters=4105, C=.25, strength=.1,
                          updates=1500, checks=CHECKS, batch=512, lr=.001, weight_decay=.001,
                          selection=["inner-val balanced BCE", "inner-val EER", "update"],
                          coverage_modes=["D0", "Dmix"], selectivity_modes=["M0", "M1"],
                          ssl_ref="formal fixed SSL", positive_affine=dict(
                              min_a=1e-6, penalty=1e-4, iterations=500)),
        specialist=dict(modes=["M0", "M1"], condition_sampling={"M0": [1, 0], "M1": [.5, .5]},
                        train_conditions=["original", "mp3_64"], heldout_condition="mp3_32",
                        validation_checks=[10, 20, 30, 40, 50], epochs=50, batch=128,
                        lr=.001, weight_decay=.01, operation_fpr_budget=.05,
                        scaler="fit speakers, original paired operations only"),
        score_spaces=dict(stats=norm, ssl_identity=frozen["ssl_identity"],
                          specialists=frozen["specialist_checkpoints"]),
        gates=dict(macro_eer_improvement_min_pp=.20, paired_seeds_per_direction=2,
                   conditions_auc_difference_min=-.01, require_both_directions=True),
        budgets=dict(cumulative_fits=36, initial_lsf_views=SPEC_VIEW_LIMIT, total_result_bytes=BYTES_LIMIT,
                     initial_wall_minutes=90, initial_start_epoch=start, initial_deadline_epoch=start + 90*60,
                     conditional_history_views=502384, conditional_history_minutes=180,
                     max_experiment_processes=8, feature_workers=workers, blas_omp_threads=1,
                     gpu_tasks=0, ssl_forward=0, phase_forward=0),
    ))
    (out / "PLAN.txt").write_text(
        "按任务书固定两条互不调参的研究线。各方向先核对已登记源音频、派生与说话人连接。"
        "当前两个训练来源都只有一个连通组件，无法作合法的 fit/inner-val。"
        "A 保存不可执行结论。B 依原协议完成六个 CPU 过平滑操作模型、三条件配对评价和固定 DF 的两视图缓存。"
        "两支状态写定后锁定统一历史候选。B 的自然方向条件未满足，历史复测仅保存可用固定 SSL。"
        "各方向保留外层清单及分母，无内验证阈值。原任务全文与精确预算见本目录 config.json 指向的任务书。\n"
    )
    print(f"Locked {out}/config.json with initial deadline {start + 90*60:.3f}", flush=True)
    print({d: (s["eligible_pool_after_filter"], len(s["selected_subset_components"])) for d, s in states.items()})
    print({r: (s["retained"], len(s["speakers"])) for r, s in by_role.items()})


def ranking_metrics(y, score):
    both = len(np.unique(y)) == 2
    return dict(requested=len(y), bonafide=int((y == 0).sum()), spoof=int((y == 1).sum()),
                eer_percent=auc_free_eer(y, score),
                roc_auc=float(roc_auc_score(y, score)) if both else None,
                balanced_bce=balanced_bce(y, score) if both else None,
                bce_space="fixed ASV2019 normalized SSL, uncalibrated",
                threshold=None, fixed_fpr=None, fixed_fnr=None,
                fnr_at_fpr=low_fpr_points(y, score))


def history(out):
    cfg = read_json(out / "config.json")
    a = read_json(out / "coverage/decision.json")
    b = read_json(out / "selectivity/decision.json")
    if a["historical_available"] != ["S"] or b["passed"]:
        raise ValueError("Historical candidates differ from the blocked-direction protocol")
    final = out / "final"
    final.mkdir(exist_ok=False)
    atomic_json(final / "candidates.json", dict(
        state="locked", branches={"A": a, "B": b}, historical_candidates=["S"],
        threshold=None, reason="neither direction has a valid source inner-val; rank-only fixed SSL",
        history_new_acoustic_views=0,
    ))
    print("Locked final/candidates.json before historical caches", flush=True)
    stats = cfg["score_spaces"]["stats"]
    for split in BENCHMARKS:
        rows, data = load_split(FORMAL, split)
        u = data.arrays(stats)[0]
        if not np.isfinite(u).all():
            raise ValueError(f"{split}: missing fixed SSL")
        dest = final / split
        dest.mkdir()
        groups = benchmark_groups(split, rows, data.y)
        overall = ranking_metrics(data.y, u)
        atomic_json(dest / "summary.json", dict(
            dataset=split, history=True, candidate="S", overall=overall, full_coverage=True,
            groups={field: {name: ranking_metrics(data.y[ix], u[ix])
                            for name, ix in levels.items()} for field, levels in groups.items()},
        ))
        save_predictions(dest / "predictions.npz", dict(
            ids=np.array([r["id"] for r in rows]), labels=data.y,
            ssl_raw=data.ssl, score=u,
        ))
        print(f"{split} baseline only: n={len(rows)} EER={overall['eer_percent']:.6f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "history"))
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    if a.stage == "prepare":
        prepare(a.output, a.workers)
    else:
        history(a.output)


if __name__ == "__main__":
    main()
