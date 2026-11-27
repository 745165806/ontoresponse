"""A shared SSL-query detector, conditional value gate and training-only supervision."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .dual_inputs import ATTR, WRONG, membership, support, permute_support
from .heads import Branch, normalized
from .frontends import HOP, WIN


def pool_windows(x, mask, grid):
    valid = mask[:,None] & grid
    count = valid.sum(-1)
    return (valid.to(x.dtype) @ x) / count.clamp_min(1).unsqueeze(-1), count>0


class Detector(nn.Module):
    def __init__(self, mode, alpha, dimension=1024):
        super().__init__()
        self.mode, self.alpha = mode, alpha
        self.ssl = nn.Linear(dimension,64)
        self.branches = nn.ModuleList(Branch(n) for n in (20,40,765))
        self.view = nn.Embedding(4,64)
        angles = torch.arange(16)[:,None]*torch.exp(-math.log(10000)*torch.arange(0,64,2)/64)
        self.register_buffer('pos',torch.stack((angles.sin(),angles.cos()),-1).reshape(16,64))
        self.register_buffer('one_hot',torch.eye(3))
        self.qnorm, self.knorm = nn.LayerNorm(64), nn.LayerNorm(64)
        self.query, self.kv = nn.Linear(64,64), nn.Linear(64,128)
        self.gate = nn.Sequential(nn.Linear(134,16),nn.GELU(),nn.Linear(16,1))
        self.out = nn.Linear(64,64,bias=False)
        self.norm = nn.LayerNorm(64)
        self.ff = nn.Sequential(nn.Linear(64,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,64))
        self.drop = nn.Dropout(.1)
        self.readout = nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,1))
        self.a = nn.Parameter(torch.tensor(math.log(math.expm1(1.))))
        self.b = nn.Parameter(torch.zeros(()))
        if mode == 'A-Mean':
            self.register_buffer('mean_prior', torch.full((3, 1), float('nan')))
        if mode.startswith('B-'):
            self.projections=nn.ModuleList(nn.Sequential(nn.Linear(128,32),nn.GELU(),nn.Linear(32,32)) for _ in range(3))
            self.classifiers=nn.ModuleList([nn.Linear(96,6)] if mode=='B-ID' else [nn.Linear(32,n) for n in (2,5,4)])

    def read_nodes(self, nodes, mask):
        nodes = (nodes + self.drop(self.ff(self.norm(nodes)))) * mask[:,:,None]
        count=mask.sum(1,keepdim=True).clamp_min(1)
        mu=nodes.sum(1)/count
        var=((nodes-mu[:,None]).square()*mask[:,:,None]).sum(1)/count
        return torch.cat((mu,(var+1e-8).sqrt()),-1)

    def forward(self,u,h,length,obs,masks,q,ranks,stats,geometry=(400,320),diagnose=False,zero_gate=False,extra_grid=None):
        field,stride=geometry
        starts=torch.arange(h.shape[1],device=h.device)*stride
        ssl,valid_q=pool_windows(self.ssl(h),starts[None]+field<=length[:,None],membership(starts+(field-1)/2))
        ssl=(ssl+self.view.weight[0]+self.pos)*valid_q[:,:,None]
        acoustic=[]; validity=[]
        centers=torch.arange(masks[0].shape[1],device=u.device)*HOP+(WIN-1)/2
        grid=membership(centers)
        for j,(encoder,x,mask) in enumerate(zip(self.branches,obs,masks)):
            if j<2:
                spec=stats[('static','dynamic')[j]]
                x=normalized(x,mask[:,:,None],spec)
                mask=mask & spec['active'].any()
            value,valid=pool_windows(encoder(x,mask),mask,extra_grid if j==3 else grid)
            acoustic.append((value+self.view.weight[j+1]+self.pos)*valid[:,:,None])
            validity.append(valid)
        valid=torch.stack(validity,1)
        kn=self.knorm(torch.stack(acoustic,1))
        qn=self.qnorm(ssl)
        batch=len(u)
        nviews=len(acoustic)
        context=torch.cat((qn[:,None].expand(-1,nviews,-1,-1),kn,q.transpose(1,2)[:,None].expand(-1,nviews,-1,-1),
                           self.one_hot[None,:,None].expand(batch,-1,16,-1)),-1)
        gate=self.gate(context).squeeze(-1).sigmoid()*valid
        if self.mode in ('A-Ont','A-Wrong','A4-Ont','A4-Wrong','A4-Soft','A4-Soft-Wrong'):
            prior=permute_support(q,valid,ranks) if self.mode in ('A-Wrong','A4-Wrong','A4-Soft-Wrong') else q
            prior=prior.pow(self.alpha)
            if self.mode in ('A4-Soft','A4-Soft-Wrong'):prior=.25+.75*prior
            gate=gate*prior
        elif self.mode in ('A-Mean','A4-Mean','A4-Soft-Mean'):
            gate = gate * self.mean_prior
        if zero_gate: gate=torch.zeros_like(gate)
        query=self.query(qn).unflatten(-1,(4,16)).transpose(1,2)
        key,value=self.kv(kn.flatten(1,2)).unflatten(-1,(2,4,16)).permute(2,0,3,1,4).unbind()
        allowed=valid.flatten(1)[:,None,None,:]
        weights=(query@key.transpose(-2,-1)/4).masked_fill(~allowed,torch.finfo(query.dtype).min).softmax(-1)*allowed
        msg=self.out((weights@(value*gate.flatten(1)[:,None,:,None])).transpose(1,2).flatten(2))*valid_q[:,:,None]
        representation=self.read_nodes(ssl+self.drop(msg),valid_q)
        active=valid_q.any(1)
        base=F.softplus(self.a)*u+self.b
        score=base+self.readout(representation).squeeze(-1)*active
        diag=None
        if diagnose:
            ssl_only=base+self.readout(self.read_nodes(ssl,valid_q)).squeeze(-1)*active
            wrong=permute_support(q,valid,ranks)
            diag=torch.cat((gate.sum((0,2)),valid.sum((0,2)),torch.stack((msg.norm(dim=-1).sum(),valid_q.sum(),
                    (score-ssl_only).abs().sum(),torch.as_tensor(batch,device=u.device),
                    ((wrong!=q)&valid).sum(),valid.sum()))))
        return score,representation,diag


def relations(z, targets, attack, origin, known):
    """Average eligible anchors within each attribute, then the nonempty attributes."""
    same_origin=(origin[:,None]>=0)&(origin[:,None]==origin[None])
    candidates=known[:,None]&known[None]&(attack[:,None]!=attack[None])&~same_origin
    same=targets.T[:,:,None]==targets.T[:,None,:]
    pos=same & candidates[None]
    neg=~same & candidates[None]
    pc=pos.sum(-1); nc=neg.sum(-1)
    anchor=(pc>0)&(nc>0)
    normalized_z=F.normalize(torch.stack(z),dim=-1)
    sim=normalized_z@normalized_z.transpose(-1,-2)/.1
    loss=sim.masked_fill(~candidates[None],-1e4).logsumexp(-1)-(sim*pos).sum(-1)/pc.clamp_min(1)
    counts=anchor.sum(-1)
    means=(loss*anchor).sum(-1)/counts.clamp_min(1)
    stats=torch.stack((counts,(pc*anchor).sum(1),(nc*anchor).sum(1),((pc+nc)*anchor).sum(1)))
    return means.sum()/(counts>0).sum().clamp_min(1),stats


def auxiliary(head,h,attack,origin,y):
    known=(y==1)&(attack>=0)&(attack<6)
    mapped=torch.tensor(ATTR,device=h.device)
    targets=mapped[attack.clamp(0,5)]
    z=[p(h) for p in head.projections]
    if head.mode=='B-ID':
        pairs=[(head.classifiers[0](torch.cat(z,-1)),attack.clamp(0,5))]
    else:
        pairs=[(layer(zk),targets[:,i]) for i,(layer,zk) in enumerate(zip(head.classifiers,z))]
    losses=[(F.cross_entropy(logits,label,reduction='none')*known).sum()/known.sum().clamp_min(1) for logits,label in pairs]
    ce=torch.stack(losses).mean()
    stats=torch.zeros(20,device=h.device)
    stats[0]=known.sum()
    for k,(logits,label) in enumerate(pairs):
        stats[1+k]=((logits.argmax(-1)==label)&known).sum()
    rel=h.sum()*0
    if head.mode in ('B-Rel','B-Shuffle'):
        if head.mode=='B-Shuffle':
            targets=mapped[torch.tensor(WRONG,device=h.device)[attack.clamp(0,5)]]
        rel,pair_stats=relations(z,targets,attack,origin,known)
        stats[4:16]=pair_stats.flatten()
        stats[16]=(pair_stats[0].sum()==0)
    stats[17]=1
    return ce,rel,stats
