"""Paired full-epoch fits with development-only selection and deadline admission."""
import csv
import json
import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ontoresponse.common import atomic_json, read_jsonl
from ontoresponse.train.fit import atomic_torch
from .data import tensors
from .dual_heads import Detector, auxiliary, relations
from .dual_inputs import OLD, OUT, ROLES, MODES, ATTR, WRONG, support
from .experiment import setup
from .frontends import Acoustic, SpeechFrames
from .training import Split, grouping, init_seed, rng_state, restore_rng, selection, policy, read, idle_training_devices


class NativeSplit(Split):
    def __init__(self,role,phase,device):
        rows=read_jsonl(OLD/'manifests'/f'{role}.jsonl')
        self.ids=np.array([r['id'] for r in rows])
        self.labels=np.array([r['label'] for r in rows])
        self.device=device
        self.target=torch.tensor(self.labels,dtype=torch.float32,device=device)
        origin={}
        determined=[r.get('acoustic_source') for r in rows]
        self.origin=torch.tensor([origin.setdefault(k,len(origin)) if k else -1 for k in determined],device=device)
        self.attack=torch.tensor([int(r['attack'][1:])-1 if r.get('attack') in ('A01','A02','A03','A04','A05','A06') else -1 for r in rows],device=device)
        self.clean=np.ones(len(rows),bool)
        if role=='dev19':
            excluded=set(read(OLD/'manifests/overlap.json')[role]['matched_ids'])
            self.clean=np.array([k not in excluded for k in self.ids])
            assert self.clean.sum()==16483 and (self.clean&(self.labels==0)).sum()==1505
        with np.load(OUT/'native'/f'{role}.npz') as native:
            assert np.array_equal(native['ids'],self.ids)
            self.raw=torch.from_numpy(native['margin']).to(device)
            self.ranks=torch.from_numpy(native['ranks']).to(device)
        cache=OLD/'cache'/role
        self.wave=np.load(cache/'wave.npy',mmap_mode='r')
        self.length=torch.from_numpy(np.load(cache/'length.npy')).to(device)
        self.frames=self.prefix=None
        col='prefix' if phase=='ft' else 'frames'
        setattr(self,col,np.load(cache/f'{col}.npy',mmap_mode='r'))


def load_stats(device):
    stats=tensors(read(OLD/'stats.json')['fit'],device)
    native=read(OUT/'native/fit_stats.json')
    stats['margin']={'mean':native['mean'],'scale':max(1e-6,native['std'])}
    return stats


def new_head(mode,seed,alpha,device):
    init_seed(seed)
    head=Detector(mode,alpha)
    parent=read(OLD/'selected-frozen.json')[f'F-{seed}']
    state=torch.load(parent['checkpoint'],map_location='cpu',weights_only=False)['head']
    for name,part in [('ssl',head.ssl),('branches',head.branches)]:
        part.load_state_dict({k[len(name)+1:]:v for k,v in state.items() if k.startswith(name+'.')})
    return head.to(device)


def score_batch(d,ix,head,ssl,stats,front,diagnose=False):
    wave=d.batch(d.wave,ix)
    length=d.length[ix]
    obs,masks=front(wave,length)
    q=support(obs,masks)
    if ssl is None:
        h=d.batch(d.frames,ix).float()
        margin=d.raw[ix]
    else:
        h,margin=ssl.suffix(d.batch(d.prefix,ix))
    u=(margin-stats['margin']['mean'])/stats['margin']['scale']
    return head(u,h,length,obs,masks,q,d.ranks[ix],stats,diagnose=diagnose)


def synced(device):
    torch.cuda.synchronize(device)
    return time.monotonic()


def smoke():
    cfg,device=setup(OLD)
    d=NativeSplit('fit','core',device)
    stats=load_stats(device)
    front=Acoustic().to(device)
    ssl=SpeechFrames(cfg['expert'],cfg['crop'],device)
    ssl.set_adapt(True)
    # 16 fit genuine aligned in prepare, plus 16 spoof from the six known systems.
    att=d.attack.cpu().numpy()
    mix=np.concatenate([np.flatnonzero(att==j)[:3 if j<4 else 2] for j in range(6)])
    distinct=np.r_[np.arange(16),mix]
    # Time the resident frozen path used by formal workers. Compact these same 32
    # recordings first so benchmark timings do not include random mmap rereads.
    for key in ('wave','frames','raw','length','ranks','attack','origin','target'):
        setattr(d,key,d.batch(getattr(d,key),distinct))
    ix=np.tile(np.arange(len(distinct)),2)
    head=new_head('B-Rel',17,0,device)
    c=new_head('C',17,0,device)
    assert all(torch.equal(p,head.state_dict()[k]) for k,p in c.state_dict().items())
    head.eval()
    wave=d.batch(d.wave,ix); length=d.length[ix]
    obs,masks=front(wave,length); q=support(obs,masks)
    h=d.batch(d.frames,ix).float()
    u=(d.raw[ix]-stats['margin']['mean'])/stats['margin']['scale']
    with torch.no_grad():
        s,_,_=head(u,h,length,obs,masks,q,d.ranks[ix],stats,zero_gate=True)
        sm,_,_=head(u,h,length,tuple(torch.zeros_like(x) for x in obs),tuple(torch.zeros_like(x) for x in masks),
                    torch.zeros_like(q),d.ranks[ix],stats)
        assert torch.equal(s,sm) and torch.isfinite(s).all()
    targets=torch.tensor(ATTR,device=device)
    world=(targets[:,2]==1).nonzero().flatten().tolist()
    assert world==[1,2,4] and (targets[WRONG,2]==1).nonzero().flatten().tolist()!=world
    dummy=[torch.eye(6,device=device) for _ in range(3)]
    _,pairs=relations(dummy,targets,torch.arange(6,device=device),torch.full((6,),-1,device=device),torch.ones(6,dtype=torch.bool,device=device))
    assert pairs[0].tolist()==[6,2,3] and torch.equal(pairs[1]+pairs[2],pairs[3])
    y=d.target[ix]; attack=d.attack[ix]; origin=d.origin[ix]
    def core_step():
        head.zero_grad(set_to_none=True)
        sc,rep,_=score_batch(d,ix,head,None,stats,front)
        ce,rel,_=auxiliary(head,rep,attack,origin,y)
        loss=F.binary_cross_entropy_with_logits(sc,y)+.1*(ce+rel)
        loss.backward()
    sc,rep,_=score_batch(d,ix,head,None,stats,front)
    ce,rel,_=auxiliary(head,rep,attack,origin,y)
    grads=torch.autograd.grad(ce+rel,(rep,head.branches[0].first.weight))
    g=[float(v.norm()) for v in grads]
    assert min(g)>0 and np.isfinite(g).all()
    head.train()
    core_step()
    ts=synced(device)
    for _ in range(5): core_step()
    core_train=(synced(device)-ts)/5
    head.eval()
    with torch.no_grad():
        ts=synced(device)
        for _ in range(5): score_batch(d,ix,head,None,stats,front)
        core_dev=(synced(device)-ts)/5
        ssl.original(wave[:16])
        ts=synced(device)
        for _ in range(3): _,_,prefix=ssl.original(wave[:16])
        original=(synced(device)-ts)/3
        ts=synced(device)
        for _ in range(5): ssl.suffix(prefix)
        suffix=(synced(device)-ts)/5
        small=tuple(v[:16] for v in obs),tuple(v[:16] for v in masks)
        ts=synced(device)
        for _ in range(5):
            head(u[:16],h[:16],length[:16],*small,q[:16],d.ranks[ix[:16]],stats,diagnose=True)
        head16=(synced(device)-ts)/5
    ssl.set_adapt(True)
    prefix=torch.cat((prefix,prefix),0)
    ts=synced(device)
    for _ in range(3):
        ssl.model.zero_grad(set_to_none=True)
        hh,margin=ssl.suffix(prefix)
        margin.mean().backward()
    ft_extra=(synced(device)-ts)/3
    ft_grads=[float(next(layer.parameters()).grad.norm()) for layer in ssl.last]
    assert min(ft_grads)>0 and all(p.requires_grad==(id(p) in {id(a) for a in ssl.last.parameters()}) for p in ssl.model.parameters())
    atomic_json(OUT/'smoke.json',dict(known_unique_inputs=64,optimization_steps=0,gradient_checks=g,ft_current_margin_gradients=ft_grads,
                worlds=world,eligible_pairs=pairs.tolist(),zero_gate_equal=True,shared_init=True,core_train64_s=core_train,
                core_dev64_s=core_dev,original16_s=original,suffix16_s=suffix,head16_s=head16,
                ft_extra32_s=ft_extra,peak_bytes=torch.cuda.max_memory_allocated(device),gpu=torch.cuda.get_device_name(device)))


def spec(mode,seed,lr,alpha=0.,la=0.,lr_rel=0.,phase='core'):
    return dict(mode=mode,seed=seed,lr=lr,alpha=alpha,la=la,lr_rel=lr_rel,phase=phase)


def trial_name(s):
    return '{phase}-{mode}-{seed}-lr{lr:g}-a{alpha:g}-la{la:g}-r{lr_rel:g}'.format(**s)


def rank_result(r):
    return r['j'],r['tie_bce'],r['epoch']


WORK={}


def worker_init(phase,index):
    torch.cuda.set_device(index)
    cfg,device=setup(OLD)
    stats=load_stats(device)
    data={role:NativeSplit(role,phase,device) for role in ROLES}
    ssl=SpeechFrames(cfg['expert'],cfg['crop'],device) if phase=='ft' else None
    base={k:v.detach().cpu().clone() for k,v in ssl.last.state_dict().items()} if ssl else None
    resident={role:d.preload(['prefix' if ssl else 'frames','wave']) for role,d in data.items()}
    print('resident',phase,index,resident,flush=True)
    WORK.update(started=time.time(),data=data,stats=stats,ssl=ssl,base=base,device=device,front=Acoustic().to(device),
                weights=torch.tensor(read(OLD/'stats.json')['class_weights'],dtype=torch.float32,device=device))


def fit_once(s,micro):
    mode,phase,seed=s['mode'],s['phase'],s['seed']
    name=trial_name(s)
    fit_started=time.time()
    run=WORK.get('run',OUT)
    folder=run/'checkpoints'/name
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').is_file(): return read(folder/'result.json')
    cfg=read(run/'config.json')
    epochs=cfg['epochs'] if phase=='core' else 5
    batch=64 if phase=='core' else 32
    data,stats,ssl,device,front=(WORK[k] for k in ('data','stats','ssl','device','front'))
    head=new_head(mode,seed,s['alpha'],device)
    if mode=='A-Mean':
        values=read(run/'mean_prior.json')['values']
        head.mean_prior.copy_(torch.tensor(values,device=device).reshape(3,1))
    parent=read(OLD/'selected-frozen.json')[f'F-{seed}']['checkpoint']
    groups=grouping(head,s['lr'] if phase=='core' else .0001,1e-4)
    if ssl:
        parent=read(OUT/'core-selected.json')[f'{mode}-{seed}']['checkpoint']
        head.load_state_dict(torch.load(parent,map_location='cpu',weights_only=False)['head'])
        ssl.last.load_state_dict(WORK['base'])
        ssl.set_adapt(True)
        groups+=grouping(ssl.last,1e-6,1e-4)
    opt=torch.optim.AdamW(groups)
    init_seed(seed)
    params=[p for g in groups for p in g['params']]
    history=[]; best=None; step=0; latest=folder/'latest.pt'
    def publish(state):
        current=state['history'][-1]
        if current['epoch']==state['best']['epoch']:
            atomic_torch(folder/'best.pt',{k:state[k] for k in ('head','blocks','spec','best','parent')})
            np.savez(folder/'dev.npz',**state['scores'])
        atomic_json(folder/'history.json',state['history'])
    if latest.exists():
        state=torch.load(latest,map_location='cpu',weights_only=False)
        assert state['spec']==s
        publish(state)
        head.load_state_dict(state['head'])
        if ssl: ssl.last.load_state_dict(state['blocks'])
        opt.load_state_dict(state['optimizer'])
        restore_rng(state['rng'])
        history,best,step=state['history'],state['best'],state['step']
        del state
    train=data['fit']
    lock_rules=policy(OLD)
    for epoch in range(len(history)+1,epochs+1):
        start=time.time()
        torch.cuda.reset_peak_memory_stats(device)
        ix=np.random.default_rng(np.random.SeedSequence([seed,epoch])).permutation(len(train.ids))
        head.train()
        track=torch.zeros(23,device=device)
        ft_checks={}
        for off in range(0,len(ix),batch):
            chunk=ix[off:off+batch]
            opt.zero_grad(set_to_none=True)
            for j in range(0,len(chunk),micro):
                idx=chunk[j:j+micro]
                score,h,_=score_batch(train,idx,head,ssl,stats,front)
                y=train.target[idx]
                det=(F.binary_cross_entropy_with_logits(score,y,reduction='none')*WORK['weights'][y.long()]).mean()
                loss=det
                if mode.startswith('B-'):
                    ce,rel,stat=auxiliary(head,h,train.attack[idx],train.origin[idx],y)
                    loss=loss+s['la']*ce+s['lr_rel']*rel
                    track[:20]+=stat.detach()
                    track[21]+=ce.detach()*len(idx); track[22]+=rel.detach()*len(idx)
                (loss*(len(idx)/len(chunk))).backward()
                track[20]+=det.detach()*len(idx)
            torch.nn.utils.clip_grad_norm_(params,5,error_if_nonfinite=True)
            observed=[]
            if ssl is not None and epoch==1 and off==0:
                for label,param in [('head',head.readout[-1].weight),
                                    ('penultimate',next(ssl.last[0].parameters())),('last',next(ssl.last[1].parameters()))]:
                    observed.append((label,param,param.detach().clone(),float(param.grad.detach().norm())))
            opt.step()
            for label,param,before,grad_norm in observed:
                delta=float((param.detach()-before).abs().max())
                if grad_norm<=0 or delta<=0: raise ValueError(f'No real FT update of {label}')
                ft_checks[label]=dict(gradient_after_clip=grad_norm,max_abs_update=delta)
            step+=1
        head.eval()
        scores={}; dev_aux={}
        with torch.no_grad():
            for role in ROLES[1:]:
                d=data[role]; pred=[]; agg=torch.zeros(20,device=device); clean_agg=torch.zeros_like(agg)
                for off in range(0,len(d.ids),micro):
                    idx=np.arange(off,min(off+micro,len(d.ids)))
                    score,h,_=score_batch(d,idx,head,ssl,stats,front)
                    pred.append(score.double().cpu().numpy())
                    if mode.startswith('B-'):
                        agg+=auxiliary(head,h,d.attack[idx],d.origin[idx],d.target[idx])[2]
                        if role=='dev19':
                            keep=d.clean[idx]
                            if keep.any():
                                clean_agg+=auxiliary(head,h[keep],d.attack[idx][keep],d.origin[idx][keep],d.target[idx][keep])[2]
                scores[role]=np.concatenate(pred);dev_aux[role]=agg.cpu().tolist()
                if role=='dev19': dev_aux['dev19_no_known_overlap']=clean_agg.cpu().tolist()
        dev=selection(data,scores,lock_rules)
        row=dict(epoch=epoch,micro=micro,unique_fit=len(ix),updates=step,seconds=time.time()-start,peak_bytes=torch.cuda.max_memory_allocated(device),
                 train_aux=track[:20].cpu().tolist(),dev_aux=dev_aux,ft_first_update=ft_checks,train_losses=(track[20:]/len(ix)).cpu().tolist(),**dev)
        if best is None or rank_result(row)<rank_result(best): best=row
        history.append(row)
        state=dict(head=head.state_dict(),blocks=ssl.last.state_dict() if ssl else None,spec=s,parent=parent,optimizer=opt.state_dict(),
                   history=history,best=best,step=step,rng=rng_state(),scores=scores if best['epoch']==epoch else {})
        atomic_torch(latest,state)
        publish(state)
        print(name,epoch,epochs,'J',row['j'],'s',round(time.time()-start,2),flush=True)
    res=dict(**s,checkpoint=str(folder/'best.pt'),history=str(folder/'history.json'),parent=parent,epochs=epochs,micro=micro,
             process_seconds=time.time()-fit_started,parameters=sum(p.numel() for p in params),head_parameters=sum(p.numel() for p in head.parameters()),seconds=sum(r['seconds'] for r in history),
             peak_bytes=max(r['peak_bytes'] for r in history),device=str(device),gpu=torch.cuda.get_device_name(device),
             **{k:best[k] for k in ('epoch','j','tie_bce')})
    atomic_json(folder/'result.json',res)
    return res


def fit_safe(s):
    micro=64 if s['phase']=='core' else 32
    while True:
        try:
            return fit_once(s,micro)
        except torch.OutOfMemoryError:
            if micro==1: raise
        micro//=2
        print('OOM; restarting at completed epoch with microbatch',micro,trial_name(s),flush=True)
        torch.cuda.empty_cache()


def budget_gate(label, core, ft, seconds, ncards, admit=True):
    measured=read(OUT/'smoke.json')
    limits=read(OUT/'budget.json')
    # Actual original, per-head and per-suffix times; one shared original per 16.
    # Largest indivisible final source has 148,176 items if there are two workers.
    load=max(253590/ncards,148176)
    batches=math.ceil(load/16)
    evalu=120+batches*(measured['original16_s']+(core+ft)*measured['head16_s']+ft*measured['suffix16_s']+.012)
    reserve=max(7200,1.3*evalu)
    now=time.time()
    ok=now+1.2*seconds+reserve+1800<=limits['deadline']
    row=dict(time=now,stage=label,core_after=core,ft_after=ft,devices=ncards,training_remaining_s=seconds,
             eval_s=evalu,eval_reserved_s=reserve,report_s=1800,deadline=limits['deadline'],admitted=bool(ok and admit))
    with (OUT/'admissions.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
    print('budget',label,row,flush=True)
    return ok


def train():
    if (OUT/'selected_models.json').exists():
        print('Training registry already closed',flush=True)
        return
    cfg0,device=setup(OLD)
    devices=idle_training_devices(device)
    n=len(devices)
    sm=read(OUT/'smoke.json')
    epoch_s=397*(sm['core_train64_s']+.002)+428*sm['core_dev64_s']+2
    ft_epoch=794*(.65*sm['core_train64_s']+sm['ft_extra32_s']+.002)+855*(.65*sm['core_dev64_s']+1.8*sm['suffix16_s'])+12
    cfgpath=OUT/'config.json'
    def estimate(count,epochs,unit,cold):
        return math.ceil(count/n)*epochs*unit+cold
    if not cfgpath.exists():
        epochs=10 if budget_gate('plan-28x10',21,0,estimate(28,10,epoch_s,80),n,False) else 6
        atomic_json(cfgpath,dict(task='OntoResponse_Two_Track_Overnight_Codex_20261125.txt',epochs=epochs,common_input=str(OLD),
                    budget=read(OUT/'budget.json'),gpu_devices=devices,training=cfg0['training'],effective_batch=64,
                    core_search=dict(lr=[.0003,.001],alpha=[.5,1.],lambda_a=[.02,.10],lambda_r=[.02,.10]),
                    ft=dict(epochs=5,effective_batch=32,head_lr=.0001,ssl_lr=.000001),precision='FP32; frozen H stored FP16',
                    thresholds=policy(OLD),margin_stats=read(OUT/'native/fit_stats.json'),warm_start='per seed selected frozen F: ssl projection and three acoustic branches',
                    epoch_estimate_s=epoch_s,ft_epoch_estimate_s=ft_epoch,geometry=[400,320],crop=cfg0['crop']))
    epochs=read(cfgpath)['epochs']
    completed=[]; selected={}
    def pools(phase):
        return [ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=worker_init,initargs=(phase,i)) for i in devices]
    def stop(p):
        for proc in p: proc.shutdown()
    def wave(p,items):
        jobs=[p[j%n].submit(fit_safe,s) for j,s in enumerate(items)]
        rr=[job.result() for job in jobs]
        completed.extend(rr)
        return rr
    def duration(phase,default):
        vals=[r['seconds']/r['epochs'] for r in completed if r['phase']==phase]
        return float(np.quantile(vals,.8))+1 if vals else default
    def note(stage):
        text=f"RUNNING · {stage} · {len(completed)} completed fits · {len(selected)} selected core heads · remaining {(read(OUT/'budget.json')['deadline']-time.time())/3600:.2f} h"
        (OUT/'STATUS.md').write_text(text+'\n',encoding='utf-8')
        with Path('STATUS.md').open('a') as handle: handle.write('\n双路线阶段更新：'+text+'。\n')
        print(text,flush=True)
    saved_core=OUT/'core-selected.json'
    if saved_core.is_file() and len(read(saved_core))==21:
        selected=read(saved_core)
        completed.extend(read(path) for path in sorted((OUT/'checkpoints').glob('core-*/result.json')))
        if len(completed)!=28: raise ValueError('Incomplete candidate history behind saved selection')
        note('restored 28 completed core fits')
    else:
        p=pools('core')
        try:
            # Each block is admitted in full before submitting its dependent jobs.
            core17=estimate(2,epochs,epoch_s,0)+estimate(8,epochs,epoch_s,0)+estimate(4,epochs,epoch_s,80)
            if not budget_gate('seed17 all 14 dependent fits',7,0,core17,n):
                raise RuntimeError('Insufficient time for a matched seed17 block and full evaluation')
            cands=wave(p,[spec('C',17,lr) for lr in (.0003,.001)])
            c=min(cands,key=rank_result)
            lr=c['lr']
            selected['C-17']=c
            first=wave(p,[spec(mode,17,lr,alpha=x if mode.startswith('A-') else 0,la=x if mode.startswith('B-') else 0)
                     for k in (0,1) for mode in ('A-Ont','B-ID','A-Wrong','B-Attr')
                     for x in [((.5,1.) if mode.startswith('A-') else (.02,.10))[k]]])
            def choices(mode,rows):
                return [r for r in rows if r['mode']==mode]
            for mode in ('A-Ont','B-ID','B-Attr'):
                selected[mode+'-17']=min(choices(mode,first),key=rank_result)
            alpha=selected['A-Ont-17']['alpha']; la=selected['B-Attr-17']['la']
            selected['A-Wrong-17']=next(r for r in choices('A-Wrong',first) if r['alpha']==alpha)
            second=wave(p,[spec(mode,17,lr,la=la,lr_rel=x) for x in (.02,.10) for mode in ('B-Rel','B-Shuffle')])
            best=min(choices('B-Rel',second),key=rank_result)
            selected['B-Rel-17']=best
            selected['B-Shuffle-17']=next(r for r in choices('B-Shuffle',second) if r['lr_rel']==best['lr_rel'])
            note('seed17 complete')
            atomic_json(OUT/'core-selected.json',selected)
            for seed in (29,43):
                if not budget_gate(f'core seed{seed}',len(selected)+7,0,estimate(7,epochs,duration('core',epoch_s),15),n): break
                items=[dict(**{k:selected[f'{m}-17'][k] for k in ('mode','lr','alpha','la','lr_rel','phase')},seed=seed) for m in MODES]
                for r in wave(p,items): selected[f"{r['mode']}-{seed}"]=r
                atomic_json(OUT/'core-selected.json',selected); note(f'core seed{seed} complete')
        finally: stop(p)
    saved_ft=OUT/'ft-selected.json'
    adapted=read(saved_ft) if saved_ft.exists() else {}
    completed.extend(adapted.values())
    if len(selected)==21:
        devices=idle_training_devices(device)
        n=len(devices)
        p=pools('ft')
        try:
            for seed in (17,29,43):
                if all(f'{m}-{seed}-FT' in adapted for m in ('C','A-Ont','B-Attr','B-Rel')):
                    continue
                if not budget_gate(f'FT seed{seed} four-model block',21,len(adapted)+4,estimate(4,5,duration('ft',ft_epoch),120),n): break
                items=[dict(**{k:selected[f'{m}-{seed}'][k] for k in ('mode','lr','alpha','la','lr_rel','seed')},phase='ft')
                       for m in ('C','A-Ont','B-Attr','B-Rel')]
                for r in wave(p,items): adapted[f"{r['mode']}-{seed}-FT"]=r
                atomic_json(OUT/'ft-selected.json',adapted);note(f'FT seed{seed} complete')
        finally: stop(p)
    atomic_json(OUT/'ft-selected.json',adapted)
    from .dual_eval import lock
    lock(selected,adapted)
