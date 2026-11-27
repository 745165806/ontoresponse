"""Small, fixed-regularization information screen; NOT the ontology model.

Reads real frozen observations exported from existing EvidenceBatch objects.
No expert inference, test-set selection, resampling, or cache rebuilding.
"""
from __future__ import annotations

import argparse
import json
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

ARMS = {"B": "B", "B_R": "BR", "B_A": "BA", "B_R_A": "BRA"}


def as_numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def save_evidence_batches(path, batches, expert_ids, probe_ids, crop_policy=None):
    """Call from the real runner after loading fusion_train and fusion_val.

    probe_ids includes 'original' first. Export RAW, unstandardized observations.
    No waveform inference, labels, fitted fusion predictions, or pickle required.
    crop_policy is optional when every actual expert identity already has its
    verified 'crop' field. If supplied, use the policy of the cached observations,
    not a new configuration guessed to match the acoustic extractor.
    """
    if not batches or list(probe_ids)[0] != "original":
        raise ValueError("Need nonempty raw batches and original-first view order")
    if any(b.identities != batches[0].identities for b in batches[1:]):
        raise ValueError("Expert identities differ across exported batches")
    ids = [str(i) for b in batches for i in b.ids]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate recording id")
    metadata = {"schema": "onto-screen-raw-v1",
                "expert_identities": batches[0].identities}
    if crop_policy is not None:
        metadata["expert_crop_policy"] = crop_policy
    data = dict(ids=np.asarray(ids), expert_ids=np.asarray(expert_ids),
                probe_ids=np.asarray(probe_ids),
                scores=np.concatenate([as_numpy(b.scores) for b in batches]),
                valid=np.concatenate([as_numpy(b.valid) for b in batches]),
                quality=np.concatenate([as_numpy(b.quality) for b in batches]),
                metadata=np.asarray(json.dumps(metadata)))
    if data["scores"].shape[1:] != (len(expert_ids), len(probe_ids)):
        raise ValueError("Expert/view order mismatch")
    for e in range(len(expert_ids)):
        data[f"hidden_{e}"] = np.concatenate([as_numpy(b.hidden[e])[:, 0] for b in batches])
    target = Path(path)
    if target.suffix != ".npz" or target.exists():
        raise ValueError("Use a new .npz output path")
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **data)


def index_ids(ids):
    ids = [str(i) for i in ids]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate id in input")
    return {v: i for i, v in enumerate(ids)}


def aligned(path, ids):
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k].copy() for k in f.files}
    lookup = index_ids(data["ids"])
    absent = [i for i in ids if i not in lookup]
    if absent:
        raise ValueError(f"{path}: missing {len(absent)} requested ids, first={absent[:3]}")
    return data, np.asarray([lookup[i] for i in ids])


def verified_crop_policy(metadata, expert_ids):
    """Verify the original real interval from explicit or actual identity metadata."""
    def signature(policy):
        if not isinstance(policy, dict):
            raise ValueError("BLOCKED: missing expert crop policy")
        required = ("samples", "starts", "padding", "aggregation")
        if any(key not in policy for key in required):
            raise ValueError("BLOCKED: incomplete expert crop policy")
        # data.audio.crop_starts uses 'fixed' when strategy is absent.
        return (policy.get("strategy", "fixed"), policy["samples"],
                policy["starts"], policy["padding"], policy["aggregation"])

    identities = metadata.get("expert_identities", {})
    crops = [identities.get(name, {}).get("crop")
             if isinstance(identities.get(name), dict) else None
             for name in expert_ids]
    explicit = metadata.get("expert_crop_policy")
    if explicit is None:
        if not crops or any(policy is None for policy in crops):
            raise ValueError("BLOCKED: verified crop metadata required for every expert; "
                             "re-export actual metadata or provide verified crop_policy")
        policy, source = crops[0], "actual_expert_identities"
    else:
        policy, source = explicit, "explicit_verified_crop_policy"
    resolved = signature(policy)
    if any(signature(item) != resolved for item in crops if item is not None):
        raise ValueError("Expert crop policies disagree with exported metadata")
    if resolved != ("fixed", 64600, [0], "repeat", "mean_hidden_mean_logits"):
        raise ValueError("BLOCKED: acoustic extractor requires the existing fixed "
                         "0:64600 expert interval; cover/multicrop needs an explicit design")
    return policy, source


def fit_scale(x, valid, train, weights):
    """Train-only weighted statistics; missing values stay masked."""
    if x.shape != valid.shape or np.any(valid & ~np.isfinite(x)):
        raise ValueError("Nonfinite observed feature or mask mismatch")
    w = weights[:, None] * valid[train]
    denom = w.sum(0)
    clean = np.where(valid, x, 0.0)
    mean = (clean[train] * w).sum(0) / np.maximum(denom, 1e-12)
    centered = np.where(valid, clean - mean, 0.0)
    var = (centered[train] ** 2 * w).sum(0) / np.maximum(denom, 1e-12)
    scale = np.sqrt(np.maximum(var, 0))
    inactive = denom == 0
    constant = scale < 1e-8
    scale[constant] = 1.0
    z = centered / scale
    z[:, inactive] = 0.0
    return z, dict(mean=mean, scale=scale, inactive=inactive, constant=constant)


def metrics(y, score):
    y, score = np.asarray(y), np.asarray(score, float)
    if not len(y) or not np.isfinite(score).all():
        raise ValueError("Empty or nonfinite metric input")
    out = dict(n=len(y), bonafide=int((y == 0).sum()), spoof=int((y == 1).sum()),
               nll_uncalibrated=float(np.mean(np.logaddexp(0, score) - y * score)),
               brier_uncalibrated=float(np.mean((expit(score) - y) ** 2)))
    if len(np.unique(y)) != 2:
        return dict(out, eer_percent=None, auroc=None, note="single class")
    fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
    d = fpr + tpr - 1
    j = int(np.flatnonzero(d >= 0)[0])
    a = 0 if j == 0 else -d[j - 1] / (d[j] - d[j - 1])
    eer = fpr[0] if j == 0 else fpr[j - 1] + a * (fpr[j] - fpr[j - 1])
    return dict(out, eer_percent=float(100 * eer), auroc=float(roc_auc_score(y, score)))


def run(args):
    arms = tuple(getattr(args, "arms", ARMS))
    need_response = any("R" in ARMS[arm] for arm in arms)
    rows = [json.loads(line) for line in Path(args.manifest).read_text().splitlines() if line.strip()]
    ids = [str(r["id"]) for r in rows]
    index_ids(ids)
    if not rows or {r["role"] for r in rows} != {"fusion_train", "fusion_val"}:
        raise ValueError("Manifest must contain fusion_train and fusion_val ONLY; never test")
    if len({r["origin_id"] for r in rows}) > 1024:
        raise ValueError("Exploration is limited to 1024 origins in train+val combined")
    for key in ("origin_id", "source_group", "speaker_id"):
        seen = {}
        for r in rows:
            if key == "speaker_id" and not r.get(key):
                continue
            if not r.get(key):
                raise ValueError("Missing grouping field " + key)
            if r[key] in seen and seen[r[key]] != r["role"]:
                raise ValueError("Cross-role overlap in " + key)
            seen[r[key]] = r["role"]
    if any(r.get("label") not in (0, 1) for r in rows):
        raise ValueError("Labels must be numeric 0=bonafide, 1=spoof")
    y = np.asarray([r["label"] for r in rows])
    train = np.asarray([r["role"] == "fusion_train" for r in rows])
    val = ~train
    if set(y[train]) != {0, 1} or set(y[val]) != {0, 1}:
        raise ValueError("Both classes required in each role")
    origins = Counter(r["origin_id"] for r in rows if r["role"] == "fusion_train")
    weights = np.asarray([1 / origins[r["origin_id"]] for r in rows if r["role"] == "fusion_train"])
    weights /= weights.mean()
    evidence, ei = aligned(args.evidence, ids)
    acoustic, ai = aligned(args.acoustics, ids)
    expert_ids, probes = evidence["expert_ids"].tolist(), evidence["probe_ids"].tolist()
    emeta = json.loads(str(evidence.get("metadata", np.asarray("{}"))))
    expert_crop, crop_metadata_source = verified_crop_policy(emeta, expert_ids)
    ameta = json.loads(str(acoustic["metadata"]))
    if ameta.get("schema") != "ontoresponse-acoustic-exploration-1":
        raise ValueError("Unknown acoustic definitions; use the accompanying extractor")
    policy = ameta["policy"]
    if (policy["sample_rate_hz"], policy["crop_start"], policy["max_real_samples"]) != (16000, 0, 64600):
        raise ValueError("Unexpected acoustic measurement interval")
    scores = evidence["scores"][ei].astype(float)
    valid = evidence["valid"][ei].astype(bool)
    if scores.shape != valid.shape or scores.shape != (len(ids), len(expert_ids), len(probes)):
        raise ValueError("Invalid expert score axes")
    if not probes or probes[0] != "original" or "original" in probes[1:]:
        raise ValueError("Need exactly one original view in first position")
    if need_response and len(probes) < 2:
        raise ValueError("Response arms require at least one actual probe")
    if np.any(valid & ~np.isfinite(scores)):
        raise ValueError("Nonfinite valid expert scores")
    if not valid[:, :, 0].any(1).all():
        bad = [ids[i] for i in np.flatnonzero(~valid[:, :, 0].any(1))]
        raise ValueError(f"Unscored requests: {len(bad)}; do not drop silently, first={bad[:3]}")
    base = [scores[:, :, 0]]
    bm = [valid[:, :, 0]]
    bn = [f"score:{e}" for e in expert_ids]
    for e, name in enumerate(expert_ids):
        h = evidence[f"hidden_{e}"][ei].astype(float)
        if h.ndim != 2:
            raise ValueError("Export original hidden [N,d], not all views")
        base.append(h)
        bm.append(np.broadcast_to(valid[:, e, 0, None], h.shape))
        bn += [f"hidden:{name}:{j}" for j in range(h.shape[1])]
    q = evidence["quality"][ei].astype(float)
    if q.shape != (len(ids), 4) or not np.isfinite(q).all():
        raise ValueError("Keep the existing 4-dimensional quality contract")
    base.append(q)
    bm.append(np.ones_like(q, dtype=bool))
    bn += [f"quality:{j}" for j in range(4)]
    bmask = np.concatenate(bm, 1)
    b, bs = fit_scale(np.concatenate(base, 1), bmask, train, weights)
    bmask = bmask & ~bs["inactive"][None, :]
    selected = np.isin(acoustic["groups"], args.acoustic_groups)
    if not selected.any():
        raise ValueError("No requested acoustic group is available")
    av = acoustic["values"][ai][:, selected].astype(float)
    am = acoustic["valid"][ai][:, selected].astype(bool)
    an = [str(n) for n in acoustic["names"][selected]]
    if av.ndim != 2 or av.shape[1] != len(an) or len(an) != len(set(an)):
        raise ValueError("Acoustic feature schema mismatch")
    a, astats = fit_scale(av, am, train, weights)
    am = am & ~astats["inactive"][None, :]
    blocks = {"B": (b, bmask, bn), "A": (a, am, an)}
    state = {}
    stats = {"base": bs, "acoustic": astats}
    if need_response:
        _, ss = fit_scale(scores[:, :, 0], valid[:, :, 0], train, weights)
        rmask = (valid[:, :, 1:] & valid[:, :, :1]
                 & ~ss["inactive"][None, :, None])
        response_inactive = ~rmask[train].any(axis=0)
        rmask &= ~response_inactive[None, :, :]
        clean = np.where(valid, scores, 0)
        response = np.where(rmask, (clean[:, :, 1:] - clean[:, :, :1]) / ss["scale"][None, :, None], 0)
        rn = [f"delta:{e}:{p}" for e in expert_ids for p in probes[1:]]
        blocks["R"] = (response.reshape(len(ids), -1), rmask.reshape(len(ids), -1), rn)
        state["response_inactive"] = response_inactive
        stats["score"] = ss
    out = Path(args.output)
    if out.exists():
        raise ValueError("Use a new output directory; do not overwrite experiments")
    out.mkdir(parents=True)
    summary = dict(status="exploratory_linear_screen", official_test_used=False,
        n_train=int(train.sum()), n_val=int(val.sum()), n_origins=len(set(r["origin_id"] for r in rows)),
        missing_acoustic_rows=int((~am.any(1)).sum()), acoustic_missing_rate=(~am).mean(0).tolist(),
        acoustic_names=an, acoustic_groups=args.acoustic_groups, expert_ids=expert_ids, probe_ids=probes,
        expert_crop_policy=expert_crop, crop_metadata_source=crop_metadata_source,
        regularization_C=1.0, classifier="L2 logistic regression; no hyperparameter search",
        eer_method="ROC_linear_interpolation_grouped_ties",
        limitations=["Linear screen only; not the ontology model or original_mlp reproduction",
            "Failure cannot rule out nonlinear evidence value", "NLL/Brier are not independently calibrated",
            "Raw expert observations may overlap upstream expert training; preserve that limitation",
            "Validation results guide exploration, not confirmatory generalization claims"],
        arms={}, frozen_experts={})
    for e, name in enumerate(expert_ids):
        ix = val & valid[:, e, 0]
        result = metrics(y[ix], scores[ix, e, 0]) if ix.any() else {"n": 0}
        # Raw margins are not calibrated logits: do not report their NLL/Brier.
        result.pop("nll_uncalibrated", None)
        result.pop("brier_uncalibrated", None)
        summary["frozen_experts"][name] = dict(result, complete_val_coverage=bool(valid[val, e, 0].all()))
    prediction_rows = []
    for prefix, stat in stats.items():
        for key, value in stat.items():
            state[f"{prefix}_{key}"] = value
    for arm in arms:
        keys = ARMS[arm]
        x = np.concatenate([np.concatenate([blocks[k][0], blocks[k][1].astype(float)], 1) for k in keys], 1)
        names = [n for k in keys for n in (blocks[k][2] + ["valid:" + v for v in blocks[k][2]])]
        model = LogisticRegression(C=1.0, max_iter=getattr(args, "max_iter", 1000), solver="lbfgs", tol=1e-6)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(x[train], y[train], sample_weight=weights)
        score = model.decision_function(x)
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        result = dict(train=metrics(y[train], score[train]), val=metrics(y[val], score[val]),
                      converged=converged, iterations=int(model.n_iter_.max()), dimensions=x.shape[1], by_source_group={})
        for source in sorted({r["source_group"] for r in rows if r["role"] == "fusion_val"}):
            ix = val & np.asarray([r["source_group"] == source for r in rows])
            result["by_source_group"][source] = metrics(y[ix], score[ix])
        summary["arms"][arm] = result
        state[arm + "_coef"], state[arm + "_intercept"] = model.coef_, model.intercept_
        state[arm + "_feature_names"] = np.asarray(names)
        for i, row in enumerate(rows):
            prediction_rows.append(dict(id=ids[i], role=row["role"], label=int(y[i]), model=arm,
                origin_id=row["origin_id"], source_group=row["source_group"],
                logit=float(score[i]), probability_uncalibrated=float(expit(score[i]))))
    state["train_ids"], state["val_ids"] = np.asarray(ids)[train], np.asarray(ids)[val]
    state["acoustic_names"] = np.asarray(an)
    state["acoustic_metadata"] = acoustic.get("metadata", np.asarray("{}"))
    state["evidence_metadata"] = evidence.get("metadata", np.asarray("{}"))
    np.savez_compressed(out / "linear_models.npz", **state)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    with (out / "predictions.jsonl").open("w") as f:
        for row in prediction_rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"status": summary["status"], "output": str(out),
        "val": {k: v["val"] for k, v in summary["arms"].items()}}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "evidence", "acoustics", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=tuple(ARMS))
    parser.add_argument("--acoustic-groups", nargs="+", default=["spectral", "temporal"],
                        choices=["spectral", "temporal", "periodicity"],
                        help="Default: 16 spectral/temporal features; periodicity is a later increment")
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, FileNotFoundError, KeyError) as error:
        parser.exit(2, f"BLOCKED: {error}\n")


if __name__ == "__main__":
    main()
