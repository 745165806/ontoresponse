"""Shared physical support, native score sidecars and fixed ontology."""
from pathlib import Path
import time

import numpy as np
import torch

from ontoresponse.common import atomic_json, digest, read_jsonl
from .decoder_repair import common_margin
from .experiment import setup
from .frontends import Acoustic, SpeechFrames, HOP, WIN, SAMPLES
from .training import read

OLD = Path('reports/acoustic-concept-full/run-20261125-094936')
OUT = Path('reports/ontology-dual-track/run-20261125-night')
ROLES = ('fit','dev19','dev_vcc')
MODES = ('C','A-Ont','A-Wrong','B-ID','B-Attr','B-Rel','B-Shuffle')
ATTR = [[0,0,0],[0,0,1],[0,1,1],[0,2,2],[1,3,1],[1,4,3]]
WRONG = [1,4,0,5,2,3]
ATTR_NAMES = [['TTS','VC'],['AR_RNN','FF','CART','VAE','GMM_UBM'],
              ['WaveNet','WORLD','waveform_concat','spectral_filter_OLA']]


def ranks(sample_ids):
    return np.stack([np.random.default_rng(int(digest([137,str(i)])[:16],16)).permutation(48)
                     for i in sample_ids]).astype(np.uint8)


def membership(centers):
    return ((centers * 16 / SAMPLES).long()[None] == torch.arange(16,device=centers.device)[:,None])


def support(features, masks):
    centers = torch.arange(masks[0].shape[1],device=masks[0].device)*HOP+(WIN-1)/2
    grid = membership(centers).float()
    counts = torch.stack((masks[0].float(),masks[1].float(),features[2][:,:,510:].sum(-1)/255),1)
    return (counts @ grid.T)/grid.sum(-1).clamp_min(1)


def permute_support(q, valid, rank):
    flat = q.flatten(1)
    mask = valid.flatten(1)
    n=flat.shape[1]
    t = torch.arange(n,device=q.device)[None].expand_as(mask)
    source = torch.where(mask,rank.long(),n+t).argsort(1)
    dest = torch.where(mask,t,n+t).argsort(1).argsort(1)
    return torch.where(mask, flat.gather(1,source.gather(1,dest)),0).reshape_as(q)


def prep_role(role, ssl, front, device):
    dest=OUT/'native'/f'{role}.npz'
    if dest.is_file():
        return
    rows=read_jsonl(OLD/'manifests'/f'{role}.jsonl')
    ids=np.array([r['id'] for r in rows])
    cache=OLD/'cache'/role
    def disk(name):
        return np.load(cache/f'{name}.npy',mmap_mode='r')
    wave,prefix,frames,length=map(disk,('wave','prefix','frames','length'))
    legacy=common_margin(OLD,role,ids,disk('margin'))
    spot={'fit':0,'dev19':0,'dev_vcc':int(np.where(ids=='DF_E_3024471')[0][0]) if role=='dev_vcc' else 0}[role]//16*16
    ranks_np=ranks(ids)
    margins=[]; q_values=[]; checks=[]
    for i in range(0,len(ids),16):
        ix=slice(i,i+16)
        def tensor(a):
            return torch.from_numpy(np.array(a[ix])).to(device)
        h,margin=ssl.suffix(tensor(prefix))
        margins.append(margin.cpu().numpy())
        if role=='fit':
            obs,masks=front(tensor(wave),tensor(length))
            q_values.append(support(obs,masks).cpu().numpy())
        if i==spot:
            true_h,true_m,true_p=ssl.original(tensor(wave))
            hdiff=float((true_h-tensor(frames).float()).abs().max())
            mdiff=float((true_m-margin).abs().max())
            pdiff=float((true_p-tensor(prefix)).abs().max())
            if hdiff>0.005 or mdiff>1e-4 or pdiff>1e-4:
                raise ValueError(f'Unmatched native path {role} {hdiff} {mdiff} {pdiff}')
            checks=[dict(id=str(k),native=float(a),legacy=float(b),frame_quantization_max=hdiff,
                         prefix_max=pdiff,suffix_margin_max=mdiff) for k,a,b in zip(ids[ix],margins[-1],legacy[ix])]
    m=np.concatenate(margins)
    if not np.isfinite(m).all() or len(m)!=len(ids): raise ValueError(role)
    if role=='fit':
        q=torch.from_numpy(np.concatenate(q_values))
        if not (torch.isfinite(q).all() and q.min()>=0 and q.max()<=1): raise ValueError('q outside physical range')
        valid=q>0
        wrong=permute_support(q,valid,torch.from_numpy(ranks_np))
        changed=(q!=wrong)&valid
        detail={}
        for j,view in enumerate('EDP'):
            values=q[:,j][valid[:,j]].numpy()
            detail[view]=dict(valid_nodes=len(values),quantiles=np.quantile(values,[0,.1,.25,.5,.75,.9,1]).tolist(),
                              fraction_lt_09=float((values<.9).mean()),fraction_lt_05=float((values<.5).mean()))
        atomic_json(OUT/'native/fit_stats.json',dict(n=len(m),mean=float(m.mean(dtype=np.float64)),std=float(m.std(dtype=np.float64)),
                    q=detail,valid_nodes=int(valid.sum()),changed_nodes=int(changed.sum()),unchanged_recordings=int((~changed.flatten(1).any(1)).sum())))
    atomic_json(OUT/'native'/f'{role}-spot.json',checks)
    tmp=dest.with_suffix('.part.npz')
    np.savez(tmp,ids=ids,margin=m,ranks=ranks_np)
    tmp.replace(dest)
    print(role,len(m),'native complete',flush=True)


def prepare():
    cfg,device=setup(OLD)
    torch.cuda.set_device(device)
    ssl=SpeechFrames(cfg['expert'],cfg['crop'],device)
    ssl.set_adapt(False)
    front=Acoustic().to(device)
    atomic_json(OUT/'ontology.json',dict(source='https://arxiv.org/pdf/1911.01601',table='ASVspoof 2019 Table 1',
                attacks={f'A{i+1:02}':[ATTR_NAMES[k][v] for k,v in enumerate(row)] for i,row in enumerate(ATTR)},
                relation_wrong_attack_rows=[v+1 for v in WRONG],conditions={'E':'real frames / nominal frames','D':'real ±4-supported frames / nominal frames','P':'valid adjacent frame-bins / (255 × nominal frames)'},shuffle_seed=137))
    with torch.no_grad():
        for role in ROLES:
            prep_role(role,ssl,front,device)
