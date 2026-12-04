"""Score-level MOS-conditioned fusion with optional group shrinkage.

The caller supplies aligned detector scores, one MOS value per utterance and
labels (1 = bona fide, 0 = spoof). Apply any chosen training-fitted score
or MOS scaling before calling these functions and reuse it for evaluation.
The returned logit increases towards bona fide. This reference implements the
fusion head only; it does not estimate MOS, filter data or override decisions
at extreme MOS values. fit() uses full-batch L-BFGS for demonstration.

Run synthetic implementation checks with: python mos_group_gate.py --self-test
Usage: result = fit(scores, mos, labels, groups, strength=0.1, seed=17)
       test_logits = predict_logits(result.x, test_scores, test_mos)
Inspect result.success, result.message and the development metric before use.
"""

import argparse

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def initial_parameters(n_scores, seed=17):
    """Pack gate slopes, gate biases, hidden weights, output weights and bias."""
    if n_scores < 1:
        raise ValueError("at least one detector score is required")
    rng = np.random.default_rng(seed)
    hidden = rng.normal(0, 1 / np.sqrt(n_scores), (n_scores, 3))
    output = rng.normal(0, 1 / np.sqrt(3), 3)
    return np.concatenate((np.zeros(2 * n_scores), hidden.ravel(), output, [0.0]))


def _forward(parameters, scores, mos):
    scores = np.asarray(scores, dtype=float)
    mos = np.asarray(mos, dtype=float)
    parameters = np.asarray(parameters, dtype=float)
    if scores.ndim != 2 or min(scores.shape) < 1 or mos.shape != (scores.shape[0],):
        raise ValueError("expected scores of shape (n, p) and MOS of shape (n,)")
    p = scores.shape[1]
    if parameters.shape != (5 * p + 4,):
        raise ValueError("parameter vector has the wrong shape")
    if not all(np.all(np.isfinite(x)) for x in (scores, mos, parameters)):
        raise ValueError("scores, MOS and parameters must be finite")
    slopes, biases, hidden_flat, output, offset = np.split(
        parameters, [p, 2 * p, 5 * p, 5 * p + 3]
    )
    hidden_weights = hidden_flat.reshape(p, 3)
    gate = expit(mos[:, None] * slopes + biases)
    gated_scores = scores * gate
    hidden = expit(gated_scores @ hidden_weights)
    logits = hidden @ output + offset[0]
    cache = (scores, mos, slopes, hidden_weights, output, gate, gated_scores, hidden)
    return logits, cache


def predict_logits(parameters, scores, mos):
    """Score utterances using trained parameters; no grouping argument is needed."""
    logits, _ = _forward(parameters, scores, mos)
    return logits


def _group_penalty(slopes, groups):
    groups = np.asarray(groups)
    if groups.shape != slopes.shape:
        raise ValueError("supply one group label per score column")
    _, memberships = np.unique(groups, return_inverse=True)
    counts = np.bincount(memberships)
    means = np.bincount(memberships, weights=slopes) / counts
    residual = slopes - means[memberships]
    return np.mean(residual ** 2), 2 * residual / len(slopes)


def loss_and_gradient(parameters, scores, mos, labels, groups=None, strength=0.0):
    """Mean binary cross-entropy plus strength times the mean slope penalty."""
    if not np.isfinite(strength) or strength < 0:
        raise ValueError("strength must be finite and nonnegative")
    logits, cache = _forward(parameters, scores, mos)
    scores, mos, slopes, hidden_weights, output, gate, gated_scores, hidden = cache
    labels = np.asarray(labels, dtype=float)
    if labels.shape != logits.shape or not np.all(np.isin(labels, (0, 1))):
        raise ValueError("expected a vector of binary labels")
    loss = np.mean(np.logaddexp(0.0, (1.0 - 2.0 * labels) * logits))
    d_logits = (expit(logits) - labels) / len(labels)
    d_hidden_pre = d_logits[:, None] * output * hidden * (1 - hidden)
    d_gate_pre = (d_hidden_pre @ hidden_weights.T) * scores * gate * (1 - gate)
    d_slopes = mos @ d_gate_pre
    if strength > 0:
        penalty, penalty_gradient = _group_penalty(slopes, groups)
        loss += strength * penalty
        d_slopes += strength * penalty_gradient
    gradient = np.concatenate((
        d_slopes, d_gate_pre.sum(axis=0), (gated_scores.T @ d_hidden_pre).ravel(),
        hidden.T @ d_logits, [d_logits.sum()],
    ))
    return float(loss), gradient


def fit(scores, mos, labels, groups=None, strength=0.0, seed=17, max_iter=200):
    """Return a SciPy OptimizeResult; use identical seeds/budgets across arms."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 2 or max_iter < 1:
        raise ValueError("expected a score matrix and a positive iteration limit")
    return minimize(
        loss_and_gradient, initial_parameters(scores.shape[1], seed),
        args=(scores, mos, labels, groups, strength), method="L-BFGS-B", jac=True,
        options={"maxiter": max_iter},
    )


def self_test():
    rng = np.random.default_rng(247)
    scores = rng.normal(size=(16, 4))
    mos = rng.normal(size=16)
    labels = np.tile([1., 0.], 8)
    parameters = initial_parameters(4)
    parameters[:4] = [0.0, 0.2, 1.0, 1.4]
    data = (scores, mos, labels)
    true = ["a", "a", "b", "b"]
    renamed = ["y", "y", "x", "x"]
    wrong = ["a", "b", "a", "b"]
    for strength in (0., 0.7):
        expected, analytic = loss_and_gradient(parameters, *data, true, strength)
        named_loss, named_grad = loss_and_gradient(parameters, *data, renamed, strength)
        np.testing.assert_allclose(named_loss, expected)
        np.testing.assert_allclose(named_grad, analytic)
        numeric = np.empty_like(analytic)
        for j, step in enumerate(1e-5 * np.eye(len(parameters))):
            plus = loss_and_gradient(parameters + step, *data, true, strength)[0]
            minus = loss_and_gradient(parameters - step, *data, true, strength)[0]
            numeric[j] = (plus - minus) / 2e-5
        np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=2e-9)
    free_loss, free_grad = loss_and_gradient(parameters, *data)
    for grouping in (true, wrong):
        loss, grad = loss_and_gradient(parameters, *data, grouping, 0.)
        np.testing.assert_array_equal(grad, free_grad)
        np.testing.assert_equal(loss, free_loss)
    true_loss, true_grad = loss_and_gradient(parameters, *data, true, 0.7)
    wrong_loss, wrong_grad = loss_and_gradient(parameters, *data, wrong, 0.7)
    np.testing.assert_allclose(wrong_loss - true_loss, 0.7 * (0.305 - 0.025))
    np.testing.assert_array_equal(true_grad[4:], wrong_grad[4:])
    if np.allclose(true_grad[:4], wrong_grad[:4]):
        raise AssertionError("regrouping must affect the slope gradient")
    fitted = fit(*data, true, strength=0.7, max_iter=12)
    start = loss_and_gradient(initial_parameters(4), *data, true, 0.7)[0]
    if not fitted.fun < start or not np.isfinite(predict_logits(fitted.x, scores, mos)).all():
        raise AssertionError("fit and inference smoke test failed")
    print("PASS: finite-difference gradients, group renaming, wrong grouping, zero strength, fit and inference")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        parser.print_help()
