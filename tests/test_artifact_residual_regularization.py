import pytest
import torch
from torch.nn import functional as F

from scripts.artifact_relational.fusion import residual_loss
from scripts.artifact_relational.residual_regularization import (
    ARCHITECTURES,
    CRITERIA,
    SEEDS,
    STRENGTHS,
    checkpoint_key,
    select,
)


@pytest.mark.parametrize("strength", (0.0, 0.1, 1.0))
def test_residual_loss_uses_original_bce_and_batch_mean(strength):
    ssl = torch.tensor([-.8, .2, .5], dtype=torch.float64)
    delta = torch.tensor([.06, .03, -.11], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([0, 1, 1], dtype=torch.float64)
    # These are precomputed, unequal training-population weights, not batch weights.
    w = torch.tensor([4.0, .5714285714285714, .5714285714285714], dtype=torch.float64)
    c = .25
    bce = F.binary_cross_entropy_with_logits(ssl + delta, y, weight=w)
    expected = bce if strength == 0 else bce + strength * torch.dot(w, delta.square()) / (len(y) * c**2)
    actual = residual_loss(ssl, delta, y, w, c, strength)
    torch.testing.assert_close(actual, expected, atol=0 if strength == 0 else 1e-15, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual, delta, retain_graph=True)[0],
        torch.autograd.grad(expected, delta)[0],
        atol=0 if strength == 0 else 1e-15, rtol=0,
    )


@pytest.mark.parametrize("field", CRITERIA)
def test_checkpoint_priority_and_ineligible_fallback(field):
    row = dict.fromkeys(CRITERIA, 10)
    row.update(eligible=True, dev_eer_percent=0.1)
    i = CRITERIA.index(field)
    better = {**row, field: 9, **dict.fromkeys(CRITERIA[i+1:], 20)}
    assert checkpoint_key(better) < checkpoint_key(row)
    assert checkpoint_key(row) < checkpoint_key({**better, "eligible": False, "dev_eer_percent": .2})


def test_common_lambda_uses_three_seeds_and_ssl_wins_j_tie():
    fits = []
    for arch in ARCHITECTURES:
        for strength in STRENGTHS:
            for seed, j in zip(SEEDS, {0.0: (.0625, .125, .1875),
                                      0.1: (.0625, .25, .25),
                                      1.0: (0., 0., 0.)}[strength], strict=True):
                fits.append(dict(architecture=arch, strength=strength, seed=seed, j=j,
                                 worst_source_fnr=j, df_macro_eer_percent=1.0, df_mean_abs_delta=.03,
                                 epoch=10, dev_eer_percent=.06, eligible=not (strength == 1.0 and seed == 43)))
    candidates, selected = select(fits, {"j": .125})
    for arch in ARCHITECTURES:
        assert not candidates[arch][2]["eligible"]
        assert selected[arch]["strength"] == 0
        assert not selected[arch]["better_than_ssl_j"]
