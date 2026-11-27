"""Fixed-budget acoustic branches and the shared attention head."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ontoresponse.common import digest
from .frontends import HOP, SAMPLES, WIN


def shuffle_ranks(sample_id):
    # Reuse the project's stable ID seed. The ordering never depends on the label.
    rng = np.random.default_rng(int(digest([137, sample_id])[:16], 16))
    return np.stack([rng.permutation(16) for _ in range(4)]).astype(np.uint8)


def shuffled_times(valid, ranks):
    # Map the sorted set of valid windows onto a permutation of that same set.
    t = torch.arange(16, device=valid.device).expand_as(valid)
    allowed = torch.where(valid, t, 16).sort(-1).values
    order = torch.where(valid, ranks.long(), 16 + t).argsort(-1).argsort(-1)
    return allowed.gather(-1, order)


def relations(view, t):
    vi, vj = view[:, None], view[None, :]
    ti, tj = t.unsqueeze(-1), t.unsqueeze(-2)
    same, distinct = ti == tj, vi != vj
    r = (same & distinct & ((vi == 0) | (vj == 0))).long()
    r += 2 * (same & ((vi + vj) == 3) & (vi > 0) & (vj > 0) & distinct)
    r += 3 * (same & distinct & ((vi == 3) | (vj == 3)) & (vi > 0) & (vj > 0))
    r += 4 * ((vi == vj) & ((ti-tj).abs() == 1))
    return r


def normalized(x, valid, stats):
    mask = valid & stats['active']
    return torch.where(mask, (x-stats['mean']) / stats['scale'], 0)


class Branch(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.first = nn.Conv1d(dim, 64, 3, padding=1)
        self.second = nn.Conv1d(64, 64, 3, dilation=2, padding=2)
        self.drop = nn.Dropout(0.1)

    def forward(self, x, valid):
        mask = valid.unsqueeze(1)
        x = x.transpose(1, 2) * mask
        x = self.drop(F.gelu(self.first(x))) * mask
        return (F.gelu(self.second(x)) * mask).transpose(1, 2)


class Head(nn.Module):
    def __init__(self, mode, dimension):
        super().__init__()
        self.mode = mode
        self.a = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))
        self.b = nn.Parameter(torch.zeros(()))
        if mode == "A16-N":
            self.readout = nn.Sequential(nn.Linear(33,32),nn.GELU(),nn.Dropout(.1),nn.Linear(32,1))
        else:
            self.ssl = nn.Linear(dimension,64)
            if mode != "S-feat":
                self.branches = nn.ModuleList(Branch(n) for n in (20,40,765))
            views = 1 if mode == "S-feat" else 4
            self.view = nn.Embedding(views, 64)
            self.norm1, self.norm2 = nn.LayerNorm(64), nn.LayerNorm(64)
            self.qkv, self.out = nn.Linear(64,192), nn.Linear(64,64)
            self.ff = nn.Sequential(nn.Linear(64,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,64))
            self.drop = nn.Dropout(.1)
            self.readout = nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,1))
            if mode in ('R','R-shared','R-shuffle'):
                self.bias = nn.Parameter(torch.zeros(4, 1 if mode == 'R-shared' else 4))
            angle = torch.arange(16)[:,None] * torch.exp(-math.log(10000)*torch.arange(0,64,2)/64)
            self.register_buffer('pos', torch.stack((angle.sin(),angle.cos()),-1).reshape(16,64))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def pool(self, h, valid, centers):
        if self.mode == 'G':
            masks = valid[:,None,:]
        else:
            ix = (centers * 16 / SAMPLES).long()
            masks = (ix[None,None,:] == torch.arange(16,device=h.device)[None,:,None]) & valid[:,None,:]
        den = masks.sum(-1)
        return (masks.to(h.dtype) @ h) / den.clamp_min(1).unsqueeze(-1), den>0

    def forward(self, u, h, ssl_valid, ssl_centers, acoustic, masks, stats, a16, ranks, *, disable=None):
        base = F.softplus(self.a)*u + self.b
        if self.mode == 'A16-N':
            return base + self.readout(torch.cat((u[:,None], a16),-1)).squeeze(-1)
        nodes, validity = [], []
        z, v = self.pool(self.ssl(h), ssl_valid, ssl_centers)
        nodes.append(z)
        validity.append(v)
        if self.mode != 'S-feat':
            for i,(encoder, x, mask) in enumerate(zip(self.branches,acoustic,masks)):
                if disable == ('envelope','dynamics','phase')[i]:
                    mask = torch.zeros_like(mask)
                if i < 2:
                    spec = stats[('static','dynamic')[i]]
                    x = normalized(x, mask.unsqueeze(-1), spec)
                    mask = mask & spec['active'].any()
                times = torch.arange(x.shape[1],device=x.device) * HOP + (WIN-1)/2
                z, v = self.pool(encoder(x, mask), mask, times)
                nodes.append(z)
                validity.append(v)
        x = torch.stack(nodes,1)
        mask = torch.stack(validity,1)
        _, nv, nw, _ = x.shape
        views = torch.arange(nv,device=x.device)
        x = x + self.view(views)[None,:,None,:]
        if self.mode != 'G':
            x = x + self.pos
        x = x.flatten(1,2)
        t = torch.arange(nw,device=x.device).repeat(nv)
        if self.mode == 'R-shuffle':
            t = shuffled_times(mask, ranks).flatten(1,2)
        mask = mask.flatten(1,2)
        x = x * mask.unsqueeze(-1)
        # Empty rows bypass the block. Keep a differentiable base even for an empty batch.
        active = mask.any(-1)
        if not bool(active.any()):
            return base
        if not bool(active.all()):
            x, mask = x[active], mask[active]
            if t.ndim == 2:
                t = t[active]
        q, k, v = self.qkv(self.norm1(x)).unflatten(-1,(3,4,16)).permute(2,0,3,1,4).unbind(0)
        att = q @ k.transpose(-1,-2) / 4
        if hasattr(self, 'bias') and disable != 'relations':
            edge = relations(views.repeat_interleave(nw), t)
            if self.mode == 'R-shared':
                edge = (edge > 0).long()
            offset = F.pad(self.bias,(1,0))[:,edge]
            if edge.ndim == 3:
                offset = offset.transpose(0,1)
            att = att + offset
        prob = att.masked_fill(~mask[:,None,None,:], float('-inf')).softmax(-1).to(v.dtype)
        update = (prob @ v).transpose(1,2).flatten(2)
        x = (x + self.drop(self.out(update))) * mask.unsqueeze(-1)
        x = (x + self.drop(self.ff(self.norm2(x)))) * mask.unsqueeze(-1)
        count = mask.sum(1,keepdim=True)
        mean = x.float().sum(1)/count
        var = ((x.float()-mean[:,None]).square()*mask.unsqueeze(-1)).sum(1)/count
        correction = self.readout(torch.cat((mean, (var+1e-8).sqrt()),-1)).squeeze(-1)
        return base + torch.zeros_like(base).masked_scatter(active,correction.to(base.dtype))


def edge_summary(masks,centers,ranks):
    """Counts and absolute vertex-degree changes after applying real validity."""
    occupancy=[]
    for mask,times in zip(masks,centers):
        bins=(times*16/SAMPLES).long()
        memberships=bins[None,:]==torch.arange(16,device=bins.device)[:,None]
        occupancy.append((mask[:,None,:]&memberships[None]).any(-1))
    valid=torch.stack(occupancy,1)
    n=len(valid)
    flat=valid.flatten(1)
    available=flat.unsqueeze(-1)&flat.unsqueeze(-2)
    t=torch.arange(16,device=flat.device).repeat(4)
    views=torch.arange(4,device=flat.device).repeat_interleave(16)
    true=relations(views,t).expand(n,-1,-1)
    wrong=relations(views,shuffled_times(valid,ranks).flatten(1))
    counts={}
    for k in range(1,5):
        correct=(true==k)&available
        scrambled=(wrong==k)&available
        counts[f'r{k}_true_edges']=int(correct.sum())//2
        counts[f'r{k}_shuffled_edges']=int(scrambled.sum())//2
        counts[f'r{k}_degree_abs_difference']=int((correct.sum(-1)-scrambled.sum(-1)).abs().sum())
        counts[f'r{k}_changed_undirected_edges']=int((correct!=scrambled).sum())//2
    return counts
