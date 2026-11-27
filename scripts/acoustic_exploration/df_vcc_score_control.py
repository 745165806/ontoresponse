"""CPU-only score and acoustic control from the locked DF VCC development artifacts."""

import argparse
import json
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from ontoresponse.common import atomic_json, read_jsonl, write_jsonl
from ontoresponse.evaluation.metrics import metrics

from .screen_features import fit_scale, index_ids
from .ssl_diagnostic import threshold

SOURCES = ("vcc2018", "vcc2020")
ROLES = dict(
    official_subset="eval", project_role="development_exploration", independent_confirmation=False
)
MODELS = {"L_S": 1, "L_SA": 17}
MODEL_OPTIONS = dict(C=1.0, solver="lbfgs", tol=1e-6, fit_intercept=True, random_state=17)


def load_inputs(source):
    paths = {
        name: source / filename
        for name, filename in (
            ("manifest", "manifest.jsonl"),
            ("fold0", "fold0.jsonl"),
            ("fold1", "fold1.jsonl"),
            ("evidence", "evidence_raw.npz"),
            ("acoustics", "acoustic.npz"),
            ("prior_summary", "summary.json"),
            ("fold0_features", "screen_fold0/linear_models.npz"),
            ("fold1_features", "screen_fold1/linear_models.npz"),
        )
    }
    manifest = read_jsonl(paths["manifest"])
    ids = [r["id"] for r in manifest]
    index_ids(ids)
    if len(ids) != 1024 or any(any(r[k] != v for k, v in ROLES.items()) for r in manifest):
        raise ValueError("Manifest is not the locked 1,024-trial DF development sample")
    prior = json.loads(paths["prior_summary"].read_text())
    with (
        np.load(paths["fold0_features"], allow_pickle=False) as f0,
        np.load(paths["fold1_features"], allow_pickle=False) as f1,
    ):
        names = f0["acoustic_names"].tolist()
        if len(names) != 16 or len(set(names)) != 16 or names != f1["acoustic_names"].tolist():
            raise ValueError("Previous folds do not agree on the actual 16 acoustic columns")
    with np.load(paths["evidence"], allow_pickle=False) as evidence:
        if evidence["expert_ids"].tolist() != ["ssl_aasist"] or evidence["probe_ids"].tolist() != [
            "original"
        ]:
            raise ValueError("Expected only the frozen SSL original view")
        identity = json.loads(str(evidence["metadata"]))["expert_identities"]["ssl_aasist"]
        if identity["score_direction"] != "higher_is_spoof":
            raise ValueError("Frozen SSL original view must have spoof-oriented margin")
        lookup = index_ids(evidence["ids"])
        raw, valid = evidence["scores"], evidence["valid"]
        if set(lookup) != set(ids) or raw.shape != (1024, 1, 1) or valid.shape != raw.shape:
            raise ValueError("Original SSL evidence does not match locked manifest IDs/shape")
        offsets = [lookup[i] for i in ids]
        score = raw[offsets, 0, 0].astype(float)
        score_valid = valid[offsets, 0, 0]
    with np.load(paths["acoustics"], allow_pickle=False) as acoustics:
        lookup = index_ids(acoustics["ids"])
        columns = index_ids(acoustics["names"])
        values, available = acoustics["values"], acoustics["valid"]
        if (
            set(lookup) != set(ids)
            or values.shape != (1024, len(columns))
            or available.shape != values.shape
        ):
            raise ValueError("Acoustic sidecar does not match locked manifest IDs/shape")
        idx = np.ix_([lookup[i] for i in ids], [columns[name] for name in names])
        features = values[idx].astype(float)
        feature_valid = available[idx]
    x = np.column_stack((score, features))
    valid = np.column_stack((score_valid, feature_valid))
    bad = np.argwhere(~valid | ~np.isfinite(x))
    if len(bad):
        raise ValueError(
            f"Previously valid inputs now invalid: {[(ids[i], j) for i, j in bad[:10]]}"
        )
    return paths, manifest, prior, identity, ["ssl_original_margin", *names], x, valid


def fit_pair(z, y, train):
    attempts = []
    fitted = {}
    for cap in (1000, 3000):
        for name, width in MODELS.items():
            model = LogisticRegression(**MODEL_OPTIONS, max_iter=cap)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(z[train, :width], y[train])
            convergence = [
                str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)
            ]
            attempts.append(
                dict(
                    model=name,
                    max_iter=cap,
                    iterations=int(model.n_iter_[0]),
                    converged=not convergence,
                    convergence_warnings=convergence,
                )
            )
            fitted[name] = model
        if all(r["converged"] for r in attempts[-len(MODELS) :]):
            break
    return fitted, attempts


def evaluate_fold(i, paths, manifest, prior, names, x, valid, out):
    y = np.array([r["label"] for r in manifest])
    fold_rows = read_jsonl(paths[f"fold{i}"])
    lookup = index_ids([r["id"] for r in fold_rows])
    if set(lookup) != {r["id"] for r in manifest}:
        raise ValueError(f"Fold {i} IDs differ from the locked manifest")
    train = np.array([fold_rows[lookup[r["id"]]]["role"] == "fusion_train" for r in manifest])
    for row, is_train in zip(manifest, train, strict=True):
        saved = fold_rows[lookup[row["id"]]]
        if (
            saved != dict(row, role="fusion_train" if is_train else "fusion_val")
            or row["source"] != SOURCES[i if is_train else 1 - i]
        ):
            raise ValueError(f"Locked fold {i} role or metadata mismatch for {row['id']}")
    if Counter(y[train]) != {0: 256, 1: 256} or Counter(y[~train]) != {0: 256, 1: 256}:
        raise ValueError(f"Unexpected class coverage in fold {i}")

    frozen = prior["folds"][i]
    reference = frozen["results"]["S_SSL"]
    if (frozen["train_source"], frozen["val_source"], reference["threshold_space"]) != (
        SOURCES[i],
        SOURCES[1 - i],
        "raw_margin",
    ):
        raise ValueError(f"Saved S operating point has wrong fold or space for fold {i}")
    margin = x[:, 0]
    t_s = reference["threshold"]
    z, scale = fit_scale(x, valid, train, np.ones(train.sum()))
    models, attempts = fit_pair(z, y, train)
    slopes = models["L_S"].coef_[0]
    w_s = float(slopes[0])
    raw_slope = w_s / scale["scale"][0]
    scores = {
        "S": margin,
        **{name: model.decision_function(z[:, : MODELS[name]]) for name, model in models.items()},
    }
    if w_s > 0:
        # Use the same operation order as the data path for exact threshold ties.
        z_threshold = (t_s - scale["mean"][0]) / scale["scale"][0]
        t_ls = float(models["L_S"].decision_function([[z_threshold]])[0])
        thresholds = {"S": (t_s, "prior_saved_S"), "L_S": (t_ls, "affine_mapping_of_prior_saved_S")}
    else:
        thresholds = {"S": (t_s, "prior_saved_S"), "L_S": threshold(y[train], scores["L_S"][train])}
    thresholds["L_SA"] = threshold(y[train], scores["L_SA"][train])
    val = ~train
    results, records = {}, []
    for name, values in scores.items():
        t, rule = thresholds[name]
        yy, ss = y[val], values[val]
        pred = ss >= t
        fp = int(np.sum(pred & (yy == 0)))
        fn = int(np.sum(~pred & (yy == 1)))
        stats = metrics(yy, ss)
        space = "raw_margin" if name == "S" else "raw_logit"
        stats.update(
            eer_percent=100 * stats.pop("eer"),
            fp=fp,
            fn=fn,
            total_errors=fp + fn,
            fpr=fp / stats["bonafide"],
            fnr=fn / stats["spoof"],
            threshold=t,
            threshold_space=space,
            threshold_rule=rule,
        )
        if name != "S":
            stats["bce_uncalibrated"] = float(np.mean(np.logaddexp(0, ss) - yy * ss))
        results[name] = stats
        for j in np.flatnonzero(val):
            record = dict(
                id=manifest[j]["id"],
                model=name,
                label=int(y[j]),
                role="fusion_val",
                status="scored",
                score=float(values[j]),
                score_space=space,
                threshold=t,
                threshold_space=space,
                predicted_label=int(values[j] >= t),
            )
            if name != "S":
                record["probability_spoof_uncalibrated"] = float(expit(values[j]))
            records.append(record)

    for key in ("eer_percent", "fp", "fn"):
        if results["S"][key] != reference[key]:
            raise ValueError(f"Frozen SSL {key} does not reproduce the previous fold {i} result")
    identical_ranking_metric = results["S"]["eer_percent"] == results["L_S"]["eer_percent"]
    identical_decisions = bool(np.array_equal(margin >= t_s, scores["L_S"] >= thresholds["L_S"][0]))
    if w_s > 0 and not (identical_ranking_metric and identical_decisions):
        raise ValueError(f"Positive affine control does not reproduce S in fold {i}")

    parameters = {
        name: dict(
            coefficients=dict(zip(names[: MODELS[name]], model.coef_[0].tolist())),
            intercept=float(model.intercept_[0]),
        )
        for name, model in models.items()
    }
    state_file = out / f"parameters_fold{i}.json"
    prediction_file = out / f"predictions_fold{i}.jsonl"
    atomic_json(
        state_file,
        dict(
            feature_names=names,
            training_ids=[r["id"] for j, r in enumerate(manifest) if train[j]],
            scaling={k: v.tolist() for k, v in scale.items()},
            models=parameters,
        ),
    )
    write_jsonl(prediction_file, records)
    print(f"fold{i}: {len(attempts)} fits, {len(records)} validation predictions", flush=True)
    return dict(
        train_source=SOURCES[i],
        val_source=SOURCES[1 - i],
        training=dict(n=512, bonafide=256, spoof=256),
        validation=dict(n=512, bonafide=256, spoof=256),
        results=results,
        attempts=attempts,
        monotonic_control=dict(
            w_s=w_s,
            raw_margin_slope=raw_slope,
            strictly_increasing=w_s > 0,
            equal_eer=identical_ranking_metric,
            identical_decisions=identical_decisions,
        ),
        acoustic_eer_delta_pp=results["L_SA"]["eer_percent"] - results["S"]["eer_percent"],
        acoustic_bce_delta=results["L_SA"]["bce_uncalibrated"] - results["L_S"]["bce_uncalibrated"],
        parameters=state_file.name,
        predictions=prediction_file.name,
    )


def main():
    start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths, manifest, prior, identity, names, x, valid = load_inputs(args.source)
    args.output.mkdir(parents=True, exist_ok=False)
    folds = [
        evaluate_fold(i, paths, manifest, prior, names, x, valid, args.output) for i in range(2)
    ]
    atomic_json(
        args.output / "summary.json",
        dict(
            **ROLES,
            inputs={k: str(p.resolve()) for k, p in paths.items()},
            ssl_identity=identity,
            feature_names=names,
            model_options=dict(**MODEL_OPTIONS, penalty="l2", max_iter=1000),
            seed=17,
            folds=folds,
            cpu_fits=sum(len(f["attempts"]) for f in folds),
            new_expert_inferences=0,
            new_features_extracted=0,
            new_gpu_tasks=0,
            elapsed_seconds=time.perf_counter() - start,
        ),
    )


if __name__ == "__main__":
    main()
