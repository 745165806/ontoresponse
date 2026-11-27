"""Strict continued heads. The detector receives waveform-derived inputs only."""
from contextlib import contextmanager
import json
from pathlib import Path
import zlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .dual_heads import Detector
from .dual_inputs import membership, support, permute_support
from .heads import Branch
from .stages_schema import RUN,PARENT


def read(path):
    return json.loads(Path(path).read_text())


@contextmanager
def local_init(seed,key,role):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(zlib.crc32(f'{seed}/{key}/{role}'.encode()))
        yield


def build(mode,seed,device):
    schema=read(RUN/'schemas'/('b3.json' if mode.startswith('B3-') else 'schema.json'))
    with local_init(seed,'detector','C'):
        head=Detector('C',1.)
    src=read(PARENT/'core-selected.json')[f'C-{seed}']['checkpoint']
    head.load_state_dict(torch.load(src,map_location='cpu',weights_only=False)['head'],strict=True)
    head.mode=mode
    if mode.startswith(('A4-','C4')):
        with local_init(seed,'H','branch'):
            head.branches.append(Branch(8))
            view=nn.Embedding(5,64)
            gate=nn.Linear(136,16)
        with torch.no_grad():
            view.weight[:4].copy_(head.view.weight)
            gate.weight[:,:131].copy_(head.gate[0].weight[:,:131])
            gate.weight[:,132:135].copy_(head.gate[0].weight[:,131:134])
            gate.bias.copy_(head.gate[0].bias)
        head.view=view;head.gate[0]=gate;head.one_hot=torch.eye(4)
        prior=read(RUN/'harmonic/stats.json')['mean_prior']
        values=torch.tensor(prior,dtype=torch.float32)[:,None]
        if mode=='A4-Soft-Mean':values=.25+.75*values
        head.register_buffer('mean_prior',values)
    if mode.startswith(('B2-','B3-')):
        fields=(['id'] if mode.endswith('-ID') else schema['base'] if mode.endswith('-Small') else schema['rich'])
        head.fields=fields
        head.projections=nn.ModuleDict();head.classifiers=nn.ModuleDict()
        for key in fields:
            n=len(schema['attacks']) if key=='id' and 'attacks' in schema else 6 if key=='id' else len(schema['fields'][key]['vocabulary'])
            with local_init(seed,key,'projection'):
                head.projections[key]=nn.Sequential(nn.Linear(128,32),nn.GELU(),nn.Linear(32,32))
            with local_init(seed,key,'classifier'):
                head.classifiers[key]=nn.Linear(32,n)
        if fields!=['id']:
            head.register_buffer('labels_table',torch.tensor([schema['correct'][k] for k in fields]).T.contiguous())
            head.register_buffer('wrong_table',torch.tensor([schema['wrong'][k] for k in fields]).T.contiguous())
    return head.to(device),src


def supervision(head,h,attack,origin,truth):
    valid=(attack>=0)&(truth==1)
    ids=attack.clamp_min(0)
    fields=head.fields
    proj=[head.projections[k](h) for k in fields]
    actual=ids[:,None] if fields==['id'] else head.labels_table[ids]
    known=(actual>=0)&valid[:,None]
    targets=actual.clamp_min(0)
    cls=torch.stack([F.cross_entropy(head.classifiers[k](z),targets[:,i],reduction='none') for i,(k,z) in enumerate(zip(fields,proj))],dim=1)
    counts=known.sum(0)
    ce=((cls*known).sum(0)/counts.clamp_min(1)).sum()/(counts>0).sum().clamp_min(1)
    # Report eligible anchors and actual positive/negative uses, separately for each attribute.
    zero=h.new_zeros(len(fields))
    log=torch.stack((counts,zero,zero,zero))
    rel=h.sum()*0
    if 'Rel' in head.mode or 'Shuffle' in head.mode:
        values=head.wrong_table[ids] if 'Shuffle' in head.mode else actual
        candidates=known.T[:,:,None]&known.T[:,None,:]&(ids[:,None]!=ids[None,:])
        if origin.ndim==1:
            shared_origin=(origin[:,None]>=0)&(origin[:,None]==origin[None,:])
        else:
            source,source_speaker,reference=origin.T
            shared_origin=source[:,None]==source[None,:]
            shared_origin|=(reference[:,None]>=0)&(reference[:,None]==reference[None,:])
            maybe_reference=(reference[:,None]>=0)&(reference[:,None]==source_speaker[None,:])
            shared_origin|=maybe_reference|maybe_reference.T
        candidates=candidates&~shared_origin
        same=values.T[:,:,None]==values.T[:,None,:]
        pos=same&candidates;neg=~same&candidates
        npos=pos.sum(-1);nneg=neg.sum(-1);anchor=(npos>0)&(nneg>0)
        z=F.normalize(torch.stack(proj),dim=-1)
        sim=(z@z.transpose(1,2))/.1
        contrast=sim.masked_fill(~candidates,-1e4).logsumexp(-1)-(sim*pos).sum(-1)/npos.clamp_min(1)
        eligible=anchor.sum(1)
        rel=((contrast*anchor).sum(1)/eligible.clamp_min(1)).sum()/(eligible>0).sum().clamp_min(1)
        log=torch.stack((counts,eligible,(npos*anchor).sum(1),(nneg*anchor).sum(1)))
    return ce,rel,log


def harmonic_inputs(track,stats):
    center=torch.arange(track.shape[1],device=track.device)*320+511.5
    grid=membership(center)
    val=track[:,:,:4]
    finite=torch.isfinite(val)&stats['active']
    x=torch.where(finite,(torch.nan_to_num(val)-stats['mean'])/stats['scale'],0)
    x=torch.cat((x,finite.float()),-1)
    supported=torch.isfinite(track[:,:,4])
    mask=finite.any(-1)&supported
    confidence=torch.nan_to_num(track[:,:,4]).clamp(0,1)*mask
    denominator=supported.float()@grid.float().T
    q=(confidence@grid.float().T)/denominator.clamp_min(1)
    return x,mask,q,grid


def rank4(ids):
    from ontoresponse.common import digest
    return np.stack([np.random.default_rng(int(digest([137,str(i)])[:16],16)).permutation(64) for i in ids]).astype(np.uint8)


def detector_input(wave,length,frames,margin,front,stats):
    obs,masks=front(wave,length)
    q=support(obs,masks)
    u=(margin-stats['margin']['mean'])/stats['margin']['scale']
    return u,frames,length,obs,masks,q


def score(head,common,ranks,stats,extra=None):
    u,h,length,obs,masks,q=common
    grid=None
    if extra is not None:
        x,mask,qh,grid=extra;obs=(*obs,x);masks=(*masks,mask);q=torch.cat((q,qh[:,None]),1)
    return head(u,h,length,obs,masks,q,ranks,stats,extra_grid=grid)
