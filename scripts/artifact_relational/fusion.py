"""Bounded residual heads on exactly two specialist observations and two views."""

import json
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from ontoresponse.common import atomic_json
from ontoresponse.evaluation.metrics import _eer
from ontoresponse.train.fit import atomic_torch, set_seed


def flat_evidence(z, valid):
    """Existing F1 input order, also used by the linear evidence control."""
    z = z.masked_fill(~valid, 0)
    pair = valid.all(dim=2)
    response = (z[:, :, 1] - z[:, :, 0]) * pair
    return torch.cat((z.flatten(1), response, valid.flatten(1), pair), dim=1)


class Residual(nn.Module):
    def __init__(self, family, width, bound):
        super().__init__()
        self.family = family
        self.bound = bound
        dropout = 0.1
        if family in ("F0", "F1"):
            inner = (
                (nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout))
                if family == "F1"
                else ()
            )
            self.readout = nn.Sequential(
                nn.Linear(4 if family == "F0" else 12, width),
                nn.GELU(),
                nn.Dropout(dropout),
                *inner,
                nn.Linear(width, 1),
            )
        else:
            self.encoder = nn.Linear(5, width)
            self.self_projection = nn.Linear(width, width)
            self.messages = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(2 * width + 2, width),
                        nn.GELU(),
                        nn.Linear(width, width),
                    )
                    for _ in range(1 if family == "R1_tied" else 4)
                ]
            )
            self.readout = nn.Sequential(
                nn.Linear(width + 6, width),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(width, 1),
            )
            self.register_buffer("node_types", torch.eye(2).repeat_interleave(2, dim=0))
            self.register_buffer("node_views", torch.eye(2).repeat(2, 1))
            self.register_buffer(
                "sources", torch.tensor([[0, 2], [1, 3], [0, 1], [2, 3]])
            )
            self.register_buffer(
                "targets", torch.tensor([[1, 3], [0, 2], [2, 3], [0, 1]])
            )
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, z, valid):
        if self.family == "F1":
            features = flat_evidence(z, valid)
            observed = valid.flatten(1).any(dim=1)
        elif self.family == "F0":
            z = z.masked_fill(~valid, 0)
            features = torch.cat((z[:, :, 0], valid[:, :, 0]), dim=1)
            observed = valid[:, :, 0].any(dim=1)
        else:
            z = z.masked_fill(~valid, 0)
            pair = valid.all(dim=2)
            zflat, mask = z.flatten(1), valid.flatten(1)
            tags = torch.cat((self.node_types, self.node_views), dim=1)
            h = self.encoder(
                torch.cat((zflat.unsqueeze(-1), tags.expand(len(z), -1, -1)), dim=2)
            )
            h = h * mask.unsqueeze(-1)
            aggregate = torch.zeros_like(h)
            for j, (src, dst) in enumerate(
                zip(self.sources, self.targets, strict=True)
            ):
                observed_edge = mask[:, src] & mask[:, dst]
                delta = (
                    zflat[:, dst] - zflat[:, src]
                    if j < 2
                    else torch.zeros_like(zflat[:, src])
                )
                has_delta = torch.full_like(delta, float(j < 2))
                x = torch.cat(
                    (
                        h[:, src],
                        h[:, dst],
                        delta.unsqueeze(-1),
                        has_delta.unsqueeze(-1),
                    ),
                    dim=2,
                )
                msg = self.messages[j if len(self.messages) > 1 else 0](x)
                aggregate = aggregate.index_add(
                    1, dst, msg * observed_edge.unsqueeze(-1)
                )
            new = (
                h + nn.functional.gelu(self.self_projection(h) + aggregate)
            ) * mask.unsqueeze(-1)
            pool = new.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
            features = torch.cat((pool, mask, pair), dim=1)
            observed = mask.any(dim=1)
        return (self.bound * self.readout(features).squeeze(1).tanh()).masked_fill(
            ~observed, 0
        )


@dataclass(frozen=True)
class Data:
    y: np.ndarray
    ssl: np.ndarray
    q: np.ndarray
    valid: np.ndarray
    source: np.ndarray

    @classmethod
    def read(cls, rows, records):
        if [r["id"] for r in rows] != [r["id"] for r in records]:
            raise ValueError("Split and observations are not aligned")
        return cls(
            np.array([r["label"] for r in rows]),
            np.array([r["ssl_raw"] for r in records], dtype=np.float64),
            np.array([r["observation_scores"] for r in records], dtype=np.float64),
            np.array([r["valid"] for r in records], dtype=bool),
            np.array([r.get("source", r.get("source_group")) for r in rows]),
        )

    def arrays(self, stats):
        u = (self.ssl - stats["ssl_mean"]) / stats["ssl_scale"]
        valid = self.valid & np.array(stats["active"])[None, :, None]
        if np.any(valid & ~np.isfinite(self.q)):
            raise ValueError("Active specialist score is not finite")
        z = (self.q - np.array(stats["obs_mean"])[None, :, None]) / np.array(
            stats["obs_scale"]
        )[None, :, None]
        z = np.where(valid, z, 0)
        return u, torch.as_tensor(z, dtype=torch.float32), torch.from_numpy(valid)


def fit_stats(data):
    if not np.isfinite(data.ssl).all():
        raise ValueError("SSL missing in fusion train")
    y = data.y
    mu = np.mean([data.ssl[y == i].mean() for i in (0, 1)])
    var = np.mean([((data.ssl[y == i] - mu) ** 2).mean() for i in (0, 1)])
    raw = [data.q[data.valid[:, k, 0], k, 0] for k in range(2)]
    return dict(
        ssl_mean=float(mu),
        ssl_scale=float(max(np.sqrt(var), 1e-6)),
        obs_mean=[float(x.mean()) if x.size else 0.0 for x in raw],
        obs_scale=[float(max(x.std(), 1e-6)) if x.size else 1.0 for x in raw],
        active=[bool(len(x)) for x in raw],
    )


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def matched_width(width):
    target = count_parameters(Residual("R1", width, 1.0))
    return min(
        range(2, 256),
        key=lambda w: abs(count_parameters(Residual("F1", w, 1.0)) - target),
    )


def auc_free_eer(y, z):
    valid = np.isfinite(z)
    return 100 * _eer(y[valid], z[valid]) if set(y[valid]) == {0, 1} else None


def balanced_bce(y, z):
    return float(
        np.mean([np.mean(np.logaddexp(0, z[y == j]) - j * z[y == j]) for j in (0, 1)])
    )


def residual_loss(ssl, delta, labels, weights, bound, strength=0.0):
    bce = nn.functional.binary_cross_entropy_with_logits(
        ssl + delta, labels, weight=weights
    )
    if strength == 0:
        return bce
    return bce + strength * (weights * (delta / bound).square()).mean()


def fit_criterion(measured):
    return (
        not measured["eligible"],
        measured["df_macro_eer_percent"],
        measured["df_worst_eer_percent"],
        measured["df_balanced_bce"],
        measured["parameters"],
        measured["bound"],
    )


def residual_scores(model, arrays, device):
    u, z, v = arrays
    model.eval()
    with torch.inference_mode():
        residual = torch.cat(
            [
                model(a.to(device), b.to(device)).cpu()
                for a, b in zip(z.split(2048), v.split(2048), strict=True)
            ]
        ).numpy()
    return u + residual.astype(np.float64), residual


def fit_one(out, spec, train, dev, df, stats, device, check_budget):
    tag = spec["tag"]
    root = out / "fits" / tag
    summary = root / "result.json"
    if summary.is_file():
        return json.loads(summary.read_text())
    root.mkdir(parents=True, exist_ok=True)
    seed, family, width, bound = (spec[k] for k in ("seed", "family", "width", "bound"))
    set_seed(seed)
    net = Residual(family, width, bound).to(device)
    params = count_parameters(net)
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=spec.get("lr", 0.001),
        weight_decay=spec.get("weight_decay", 0.001),
    )
    u, z, valid = train.arrays(stats)
    ua = torch.as_tensor(u, dtype=torch.float32, device=device)
    z, valid = z.to(device), valid.to(device)
    y = torch.as_tensor(train.y, dtype=torch.float32, device=device)
    balance = len(y) / (2 * np.bincount(train.y))
    weights = torch.as_tensor(balance[train.y], dtype=torch.float32, device=device)
    aa, bb = dev.arrays(stats), df.arrays(stats)
    ssl_dev = auc_free_eer(dev.y, aa[0])
    if not (np.isfinite(aa[0]).all() and np.isfinite(bb[0]).all()):
        raise ValueError("Full-coverage SSL development scores are required")
    source = {s: df.source == s for s in ("vcc2018", "vcc2020")}
    best, history = None, []
    for epoch in range(1, 31):
        check_budget()
        net.train()
        for idx in torch.randperm(len(y), device=device).split(512):
            opt.zero_grad(set_to_none=True)
            delta = net(z[idx], valid[idx])
            loss = residual_loss(ua[idx], delta, y[idx], weights[idx], bound)
            loss.backward()
            opt.step()
        a, _ = residual_scores(net, aa, device)
        b, _ = residual_scores(net, bb, device)
        dev_eer = auc_free_eer(dev.y, a)
        source_eer = {s: auc_free_eer(df.y[m], b[m]) for s, m in source.items()}
        measured = dict(
            **spec,
            epoch=epoch,
            parameters=params,
            dev_eer_percent=dev_eer,
            dev_delta_pp=dev_eer - ssl_dev,
            eligible=dev_eer <= ssl_dev + 0.10 + 1e-10,
            df_eer_percent=source_eer,
            df_macro_eer_percent=float(np.mean(list(source_eer.values()))),
            df_worst_eer_percent=max(source_eer.values()),
            df_balanced_bce=balanced_bce(df.y, b),
        )
        history.append(measured)
        if best is None or fit_criterion(measured) < fit_criterion(best):
            best = measured
            atomic_torch(
                root / "model.pt", dict(spec=spec, state=net.state_dict(), stats=stats)
            )
        atomic_json(root / "learning-curve.json", history)
        if epoch - best["epoch"] >= 5:
            break
    atomic_json(summary, best)
    print(
        f"{tag}: epoch {best['epoch']} dev {best['dev_eer_percent']:.5f}% "
        f"DF {best['df_macro_eer_percent']:.5f}% eligible={best['eligible']}",
        flush=True,
    )
    return best


def initial_specs():
    def spec(family, width, bound, reference_width=None):
        tag = f"{family}-w{width}-c{bound:g}-seed17"
        return dict(
            tag=tag,
            family=family,
            width=width,
            bound=bound,
            seed=17,
            reference_width=reference_width,
        )

    return [spec("F0", 16, c) for c in (0.25, 1.0)] + [
        s
        for width in (16, 32)
        for c in (0.25, 1.0)
        for s in (
            spec("F1", matched_width(width), c, width),
            spec("R1", width, c, width),
        )
    ]
