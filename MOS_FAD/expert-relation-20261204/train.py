"""Train minimal relation corrections on the frozen three-expert MOS-FAD gate."""

import argparse
import csv
import json
import time

import numpy as np
from scipy.special import expit
import torch
from torch import nn
from torch.nn import functional as F

from data import DEADLINE, HERE, PARENT, blocks, folder, observations, put_json
from r_transfer import Head
from replay import roc
from train_s import inputs, threshold

ARMS = ("mos", "free", "correct", "wrong_plus", "wrong_minus")
EXTRA = (
    "abs_freecoef_correct",
    "abs_freecoef_wrong_plus",
    "abs_freecoef_wrong_minus",
    "signed_correct",
    "signed_wrong_plus",
    "signed_wrong_minus",
    "signed_free",
)
SEEDS = (17, 29, 43)


def write_rows(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float64)


class Correction(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.parent = Head("gate")
        pars = json.loads((PARENT / "R/transfer-locked.json").read_text())["gate"][
            "parameters"
        ]
        self.parent.load_state_dict({k: tensor(v) for k, v in pars.items()})
        self.parent.requires_grad_(False)
        self.offset = nn.Parameter(torch.zeros(3, 2, dtype=torch.float64))
        if arm.endswith("free"):
            self.weight = nn.Parameter(torch.zeros(3, 6, dtype=torch.float64))
        elif arm != "mos":
            self.weight = nn.Parameter(torch.zeros(2, dtype=torch.float64))

    def forward(self, features):
        x, q, z, raw = (
            features[:, :3],
            features[:, 3],
            features[:, 4],
            features[:, 5:].reshape(-1, 3, 2),
        )
        gate = (
            self.parent.g(q[:, None])
            + self.offset[:, 0]
            + z[:, None] * self.offset[:, 1]
        )
        u = raw if self.arm.startswith("signed_") else raw.abs()
        if self.arm.endswith("free"):
            gate = gate - F.linear(u.flatten(1), self.weight)
        elif self.arm != "mos":
            if self.arm.endswith("wrong_plus"):
                u = u[:, [1, 2, 0]]
            elif self.arm.endswith("wrong_minus"):
                u = u[:, [2, 0, 1]]
            gate = gate - (u * self.weight).sum(-1)
        return self.parent.out(self.parent.h(x * gate.sigmoid()).sigmoid()).flatten()

    def project(self):
        if self.arm in ("correct", "wrong_plus", "wrong_minus"):
            with torch.no_grad():
                self.weight.clamp_(min=0)

    def saved(self):
        return {
            k: v.detach().tolist()
            for k, v in self.named_parameters()
            if v.requires_grad
        }

    def restore(self, values):
        for name, v in self.named_parameters():
            if v.requires_grad:
                v.data.copy_(tensor(values[name]))


def differences(m):
    return m[:, :, 1:] - m[:, :, :1]


def make_stats(m, q):
    rms = np.sqrt(np.square(differences(m)).mean(axis=0))
    return dict(
        rms=np.where(rms > 0, rms, 1.0).tolist(),
        q_mean=float(q.mean()),
        q_sd=float(q.std()) or 1.0,
    )


def features(m, q, stats):
    normalized = differences(m) / np.asarray(stats["rms"])
    return tensor(
        np.column_stack(
            [
                expit(-m[:, :, 0]),
                q,
                (q - stats["q_mean"]) / stats["q_sd"],
                normalized.reshape(-1, 6),
            ]
        )
    )


def cached(role):
    rows, z, q = inputs({role})
    m = -z.reshape(-1, 3, 3).transpose(0, 2, 1).copy()
    m[:, :, 1:] += m[:, :, :1]
    return m, q, np.array([r["label"] for r in rows]), [r["id"] for r in rows]


def preflight():
    m, q, y, ids = cached("fit")
    ft = features(m, q, make_stats(m, q))
    model = Correction("correct")
    expected = model.parent(ft[:, :3], ft[:, 3]).detach()
    old = {}
    with (PARENT / "R/transfer-predictions.csv").open() as stream:
        old = {r["id"]: float(r["gate"]) for r in csv.DictReader(stream)}
    common = [i for i, s in enumerate(ids) if s in old]
    assert common
    np.testing.assert_allclose(
        expected.sigmoid().numpy()[common],
        [old[ids[i]] for i in common],
        atol=3e-15,
        rtol=0,
    )
    changed, grads = {}, {}
    for arm in (*ARMS, *EXTRA):
        head = Correction(arm)
        torch.testing.assert_close(head(ft), expected, rtol=0, atol=0)
        F.binary_cross_entropy_with_logits(head(ft), tensor(1 - y)).backward()
        assert all(v.grad is None for v in head.parent.parameters())
        grads[arm] = {
            n: float(v.grad.abs().sum())
            for n, v in head.named_parameters()
            if v.requires_grad
        }
        assert min(grads[arm].values()) > 0
        if arm in ("correct", "wrong_plus", "wrong_minus"):
            with torch.no_grad():
                head.weight.fill_(0.5)
                changed[arm] = head(ft).numpy()
    distance = {
        k: float(np.abs(v - changed["correct"]).max())
        for k, v in changed.items()
        if k != "correct"
    }
    assert min(distance.values()) > 0
    put_json(
        HERE / "preflight.json",
        dict(
            n=len(ids),
            saved_parent_scores=len(common),
            wrong_logit_differences=distance,
            gradients=grads,
            zero_correction_reproduces_parent=True,
        ),
    )


def run_fit(arm, seed, train, dev, masks, cal, stats):
    path = folder("fits", "models") / f"{arm}-{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    X, Y = train
    D, dy = dev
    head = Correction(arm)
    optimizer = torch.optim.Adam(
        [p for p in head.parameters() if p.requires_grad], lr=0.01
    )
    rng = torch.Generator().manual_seed(seed)
    weights = torch.where(
        Y > 0.5, len(Y) / (2 * float(Y.sum())), len(Y) / (2 * float((1 - Y).sum()))
    ).double()
    curve = []
    best = None
    start = time.monotonic()
    steps = 0
    for epoch in range(1, 31):
        if time.time() >= DEADLINE - 900:
            raise TimeoutError("24 hour deadline")
        total = 0.0
        for batch in torch.randperm(len(Y), generator=rng).split(256):
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(
                head(X[batch]), Y[batch], weight=weights[batch]
            )
            loss.backward()
            optimizer.step()
            head.project()
            steps += 1
            total += float(loss.detach()) * len(batch)
        with torch.no_grad():
            s = head(D).sigmoid().numpy()
            points = [roc(dy[ix], s[ix])[0] for ix in masks]
            J = float(np.mean(points))
            curve.append(
                dict(
                    epoch=epoch,
                    updates=steps,
                    train_bce=total / len(Y),
                    dev_seen=points[0],
                    dev_held=points[1],
                    J=J,
                )
            )
            if best is None or J < best[0]:
                best = (J, epoch, head.saved())
    J, epoch, params = best
    head.restore(params)
    with torch.no_grad():
        cut = threshold(cal[1], head(cal[0]).sigmoid().numpy())
    rec = dict(
        arm=arm,
        seed=seed,
        epoch=epoch,
        J=J,
        threshold=cut,
        parameters=params,
        steps=steps,
        n_train=len(Y),
        seconds=time.monotonic() - start,
    )
    write_rows(folder("fits", "curves") / f"{arm}-{seed}.csv", curve)
    put_json(path, rec)
    print("fit", arm, seed, epoch, J, steps, flush=True)
    return rec


def main():
    torch.set_num_threads(1)
    preflight()
    while any(
        len(list(folder("parts", r).glob("*.npz"))) != len(blocks(r))
        for r in ("fit", "dev")
    ):
        if time.time() >= DEADLINE - 900:
            raise TimeoutError("24h limit")
        time.sleep(15)
    fit = observations("fit")
    dev = observations("dev")
    for role in (fit, dev):
        if not (np.isfinite(role["margins"]).all() and np.isfinite(role["q"]).all()):
            raise ValueError(
                "incomplete fit/dev observations; inspect extraction errors"
            )
    stats = make_stats(fit["margins"], fit["q"])
    train = (features(fit["margins"], fit["q"], stats), tensor(1 - fit["label"]))
    d = (features(dev["margins"], dev["q"], stats), dev["label"])
    m, q, y, ids = cached("calibrate")
    assert len(ids) == 512 and (y == 0).sum() == 256
    cal = (features(m, q, stats), y)
    ref = Correction("mos")
    with torch.no_grad():
        tau = threshold(y, ref(cal[0]).sigmoid().numpy())
    recs = []
    for seed in SEEDS:
        for arm in ARMS:
            recs.append(
                run_fit(arm, seed, train, d, (dev["seen"], dev["held"]), cal, stats)
            )
    scores = {a: float(np.mean([r["J"] for r in recs if r["arm"] == a])) for a in ARMS}
    additional = any(
        scores["correct"] >= scores[k] for k in ("free", "wrong_plus", "wrong_minus")
    )
    put_json(
        HERE / "development-decision.json",
        dict(
            dev_J=scores,
            additional=additional,
            reason="correct must strictly beat free and both wrong routings on average development J",
            data_opened=["fit", "dev_seen", "dev_held", "calibrate"],
        ),
    )
    if additional:
        for seed in SEEDS:
            for arm in EXTRA:
                recs.append(
                    run_fit(arm, seed, train, d, (dev["seen"], dev["held"]), cal, stats)
                )
    put_json(
        HERE / "locked.json",
        dict(
            stats=stats,
            reference_threshold=tau,
            models=recs,
            fit_n=len(fit["ids"]),
            threshold_space="negative_bonafide_probability_float64",
            dev_seen=int(dev["seen"].sum()),
            dev_held=int(dev["held"].sum()),
            calibration_genuine=256,
        ),
    )
    print("locked", len(recs), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    preflight() if args.preflight else main()
