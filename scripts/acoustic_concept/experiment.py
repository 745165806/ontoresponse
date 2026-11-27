"""GPU interface checks and fit-only preparation for the fixed acoustic-concept study."""
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ontoresponse.common import atomic_json, read_jsonl
from .data import Cache, PhysicalInputs, Moments, archive_margin, cache_layout, collate, old_a16
from .frontends import Acoustic, SAMPLES, SpeechFrames
from .heads import Head, edge_summary


def setup(out):
    cfg=json.loads((out/'config.json').read_text())
    if not torch.cuda.is_available():
        raise RuntimeError("A real CUDA device is required")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    device=torch.device("cuda",torch.cuda.current_device())
    return cfg,device


def limit_audio_worker_threads(_):
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1,user_api='blas')


def loader(rows,crop,cache,indices=None,workers=4,batch=16):
    data=PhysicalInputs(rows,crop,cache)
    return DataLoader(data,batch_size=batch,num_workers=workers,sampler=indices,collate_fn=collate,pin_memory=True,
                      worker_init_fn=limit_audio_worker_threads)


def mode_stats(device):
    return {k:{'mean':torch.zeros(n,device=device),'scale':torch.ones(n,device=device),'active':torch.ones(n,dtype=torch.bool,device=device)} for k,n in (('static',20),('dynamic',40))}


def smoke(_,out):
    cfg,device=setup(out)
    cache=old_a16()
    speech=SpeechFrames(cfg['expert'],cfg['crop'],device)
    frontend=Acoustic().to(device)
    sample=[]
    for role in cfg['roles']:
        rows=read_jsonl(out/'manifests'/f'{role}.jsonl')
        for label in (0,1):
            row=next(r for r in rows if r['label']==label)
            sample.append(dict(row,study_role=role))
    ix,inputs,errors=next(iter(loader(sample,cfg['crop'],cache,workers=0,batch=len(sample))))
    if errors or ix.tolist()!=list(range(len(sample))):
        raise ValueError(errors)
    wave,length,val,avail,ranks=(a.to(device) for a in inputs)
    stats=mode_stats(device)
    torch.cuda.synchronize()
    started=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        h,m,p=speech.original(wave)
        _,logits=speech.expert._run(wave)
        torch.testing.assert_close(m,logits[:,speech.spoof]-logits[:,speech.real],rtol=0,atol=0)
        hh,mm=speech.suffix(p)
        torch.testing.assert_close(h,hh,atol=2e-5,rtol=1e-5)
        torch.testing.assert_close(m,mm,atol=2e-5,rtol=1e-5)
        quant=(h-h.half().float()).abs().max().item()
        features,masks=frontend(wave,length)
        if any(not torch.isfinite(x).all() for x in features) or masks[2][:,0].any():
            raise ValueError("Nonfinite or invalid first phase frame")
        if not (length<SAMPLES).any() or not (length==SAMPLES).any():
            raise ValueError("Short and normal lengths required")
    torch.cuda.synchronize()
    infer_s=time.perf_counter()-started
    fit=[i for i,r in enumerate(sample) if r['study_role']=='fit']
    target=torch.tensor([sample[i]['label'] for i in fit],device=device,dtype=torch.float)
    spec=torch.cat((val,avail.float()),-1)
    modes={}
    for mode in ('F','R','R-shared','R-shuffle'):
        torch.manual_seed(17)
        modes[mode]=Head(mode,h.shape[-1]).to(device)
    common=dict(modes['F'].named_parameters())
    for mode,head in modes.items():
        assert all(torch.equal(q,dict(head.named_parameters())[k]) for k,q in common.items())
    head=modes['R']
    centers=speech.starts+(speech.field-1)/2
    opt=torch.optim.AdamW(head.parameters(),lr=3e-4)
    def score(head,h,m):
        return head(m,h,speech.valid(length[fit]),centers,[x[fit] for x in features],[x[fit] for x in masks],stats,spec[fit],ranks[fit])
    # The two trial updates only use original fit IDs. Epoch-zero residual weights are zero.
    loss=F.binary_cross_entropy_with_logits(score(head,h[fit].half().float(),m[fit]),target)
    loss.backward()
    assert all(v.grad is None for v in speech.model.parameters())
    opt.step()
    head.eval()
    orig=score(head,h[fit].half().float(),m[fit]).detach()
    with torch.no_grad():
        head.bias[:,0]=2.
        biased=score(head,h[fit].half().float(),m[fit])
        if torch.equal(orig,biased):
            raise ValueError("Relation prior has no forward effect")
    speech.set_adapt(True)
    before=[next(layer.parameters()).detach().clone() for layer in speech.last]
    opt=torch.optim.AdamW([{'params':speech.last.parameters(),'lr':1e-6},{'params':head.parameters(),'lr':1e-4}])
    opt.zero_grad(set_to_none=True)
    hh2,mm2=speech.suffix(p[fit])
    F.binary_cross_entropy_with_logits(score(head,hh2,mm2),target).backward()
    norms=[float(torch.nn.utils.get_total_norm([v.grad for v in layer.parameters() if v.grad is not None])) for layer in speech.last]
    if not all(np.isfinite(norms)) or min(norms)<=0 or any(v.grad is not None for v in speech.model.parameters() if not v.requires_grad):
        raise ValueError("Inexact gradient boundary")
    opt.step()
    updates=[float((b-next(layer.parameters()).detach()).abs().max()) for b,layer in zip(before,speech.last)]
    if min(updates)<=0:
        raise ValueError("Missing actual encoder update")
    return dict(inputs=len(sample),fit_updates=2,sample_ids=[r['id'] for r in sample],lengths=length.tolist(),
                fixed_output_shape=list(h.shape),prefix_shape=list(p.shape),geometry=speech.geometry,field=speech.field,stride=speech.stride,
                new_vs_original_margin_max_abs=0.,cached_prefix_margin_error=(m-mm).abs().max().item(),
                prefix_frame_error=(h-hh).abs().max().item(),fp16_frame_max_error=quant,
                frozen_inference_check_seconds=infer_s,adapt_gradient_norm=norms,adapt_max_update=updates,
                peak_cuda_bytes=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name(),pytorch=torch.__version__)


def prepare(_,out):
    cfg,device=setup(out)
    runtime=json.loads((out/'execution/smoke.json').read_text())['detail']
    speech=SpeechFrames(cfg['expert'],cfg['crop'],device)
    speech.set_adapt(False)
    front=Acoustic().to(device)
    old=old_a16()
    cache_root=out/'cache'
    columns, projected_bytes = cache_layout(cfg['roles'], runtime, cfg['cache_budget_bytes'])
    summary={}
    for role in ('fit','dev19','dev_vcc'):
        rows=read_jsonl(out/'manifests'/f'{role}.jsonl')
        n=len(rows)
        shapes = {name:(np.dtype(dtype), (n, *dims)) for name, (dtype, dims) in columns.items()}
        cache=Cache.create(cache_root/role,shapes,cfg['cache_budget_bytes'],sum(f.stat().st_size for f in cache_root.rglob('*.npy')))
        mark=cache.folder/'progress.json'
        saved=json.loads(mark.read_text()) if mark.is_file() else {}
        start=saved.get('count',0)
        difference=saved.get('margin_difference_max',0.)
        ref=archive_margin(cfg,role,rows)
        begin=time.monotonic()
        with torch.no_grad():
            for i,inputs,errors in loader(rows,cfg['crop'],old,indices=range(start,n)):
                if errors:
                    raise RuntimeError(f"Required development input failed: {errors}")
                wave,length,val,valid,ranks=inputs
                h,m,p=speech.original(wave.to(device))
                if not all(t.isfinite().all() for t in (h,m,p)):
                    raise ValueError("Nonfinite expert output")
                difference=max(difference,float(np.abs(m.cpu().numpy()-ref[i]).max()))
                for name,values in [('wave',wave),('length',length),('a16',val),('valid16',valid),('ranks',ranks),('frames',h.half().cpu()),('margin',ref[i])]:
                    cache.data[name][i]=values
                if 'prefix' in columns:
                    cache.data['prefix'][i] = p.cpu()
                stop=int(i[-1])+1
                if stop%1024==0 or stop==n:
                    cache.flush(stop,dict(margin_difference_max=difference))
                    print(role,stop,n,flush=True)
        summary[role]=dict(count=n,archive_vs_current_max_abs=difference,session_seconds=time.monotonic()-begin)
        if role=='fit':
            from collections import Counter
            edges=Counter()
            labels=np.array([r['label'] for r in rows])
            moments={k:Moments(w,device) for k,w in [('margin',1),('static',20),('dynamic',40),('a16',16)]}
            genuine={k:Moments(w,device) for k,w in [('static',20),('dynamic',40),('phase_cos_sin',2)]}
            with torch.no_grad():
                for a in range(0,n,32):
                    sl=slice(a,a+32)
                    def get(name):
                        return torch.as_tensor(np.array(cache.data[name][sl]),device=device)
                    ac,ma=front(get('wave'),get('length'))
                    acoustic_centers=front.starts+199.5
                    edges.update(edge_summary([speech.valid(get('length')),*ma],[speech.starts+(speech.field-1)/2,*[acoustic_centers]*3],get('ranks')))
                    real=torch.tensor(labels[sl]==0,device=device)
                    for j,key in enumerate(('static','dynamic')):
                        moments[key].add(ac[j],ma[j].unsqueeze(-1))
                        genuine[key].add(ac[j],(ma[j]&real[:,None]).unsqueeze(-1))
                    z=ac[2]
                    genuine['phase_cos_sin'].add(torch.stack((z[:,:,:255],z[:,:,255:510]),-1),((z[:,:,510:]>0)&real[:,None,None]).unsqueeze(-1))
                    moments['a16'].add(get('a16'),get('valid16'))
                    margins=get('margin')[:,None]
                    moments['margin'].add(margins,torch.ones_like(margins,dtype=torch.bool))
            atomic_json(out/'fit-edge-comparison.json',dict(edges))
            atomic_json(out/'stats.json',dict(fit={k:v.result() for k,v in moments.items()},genuine_reference={k:v.result() for k,v in genuine.items()},
                class_weights=(n/(2*np.bincount(labels))).tolist(),fitted_ids=n,scale_floor=1e-8))
    return dict(roles=summary, bytes=sum(f.stat().st_size for f in cache_root.rglob('*.npy')),
                projected_bytes=projected_bytes, stored_prefix='prefix' in columns,
                peak_cuda_bytes=torch.cuda.max_memory_allocated())


def train_frozen(_,out):
    from .training import run_phase
    cfg,device=setup(out)
    return run_phase(cfg,out,'frozen',device)


def train_adapt(_,out):
    from .training import run_phase
    cfg,device=setup(out)
    return run_phase(cfg,out,'adapt',device)


def lock(_,out):
    from .evaluation import lock as lock_models
    return lock_models(json.loads((out/'config.json').read_text()),out)


def evaluate(cfg,out):
    from .evaluation import evaluate as evaluate_models
    return evaluate_models(cfg,out)


def report(cfg,out):
    from .reporting import report as finish
    return finish(cfg,out)
