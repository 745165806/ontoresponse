"""Matched continuation from each seed's frozen C checkpoint, using native fit/dev inputs."""
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from ontoresponse.common import atomic_json
from ontoresponse.train.fit import atomic_torch
from .dual_train import NativeSplit, load_stats, rank_result
from .dual_inputs import ROLES, OLD
from .frontends import Acoustic
from .experiment import setup
from .training import grouping, init_seed, rng_state, restore_rng, selection, policy
from .stages_heads import RUN, PARENT, build, score, detector_input, harmonic_inputs, rank4, read, supervision


def with_h(mode):
    return mode.startswith(('C4','A4-'))


def prepare(mode,device):
    data={r:NativeSplit(r,'core',device) for r in ROLES}
    hs=None
    if with_h(mode):
        info=read(RUN/'harmonic/stats.json')
        hs={k:torch.tensor(info[k],device=device,dtype=torch.bool if k=='active' else torch.float32) for k in ('mean','scale','active')}
    for role,d in data.items():
        if hs is not None:
            root=RUN/'harmonic'/role
            if not (root/'done.json').exists() or not np.array_equal(d.ids,np.load(root/'ids.npy')):raise ValueError(role+' H alignment')
            d.harmonic=np.load(root/'trajectory.npy',mmap_mode='r')
            d.ranks=torch.from_numpy(rank4(d.ids)).to(device)
            d.preload(['harmonic'])
        d.preload(['frames','wave'])
    return data,hs


def batch(d,ix,head,front,stats,hs,permutation_count=None):
    wave=d.batch(d.wave,ix);length=d.length[ix]
    common=detector_input(wave,length,d.batch(d.frames,ix).float(),d.raw[ix],front,stats)
    extra=harmonic_inputs(d.batch(d.harmonic,ix),hs) if hs is not None else None
    if permutation_count is not None:
        from .dual_inputs import membership,permute_support
        from .frontends import HOP,WIN
        _,hmask,qh,hgrid=extra
        mask=common[4]
        original_grid=membership(torch.arange(mask[0].shape[1],device=wave.device)*HOP+(WIN-1)/2)
        v=torch.stack([(m[:,None]&original_grid).any(-1) for m in mask]+[(hmask[:,None]&hgrid).any(-1)],1)
        for j,key in enumerate(('static','dynamic')):v[:,j]&=stats[key]['active'].any()
        q=torch.cat((common[5],qh[:,None]),1)
        wrong=permute_support(q,v,d.ranks[ix])
        permutation_count[0]+=((wrong!=q)&v).sum((0,2));permutation_count[1]+=v.sum((0,2))
    return score(head,common,d.ranks[ix],stats,extra)[:2]


def fit(mode,seed,check=False):
    if (RUN/'locked_models.json').exists():raise RuntimeError('model registry is closed')
    budget=read(RUN/'budget.json')
    if time.time()+budget['min_eval_seconds']+budget['report_seconds']>=budget['deadline']:raise RuntimeError('training reserve reached')
    _,device=setup(OLD)
    cfg=read(RUN/'config.json')
    if torch.cuda.device_count()!=1 or os.environ.get('CUDA_VISIBLE_DEVICES') not in cfg['devices']:
        raise RuntimeError('one registered device required')
    folder=RUN/'checkpoints'/f'{mode}-{seed}'
    if not check:
        folder.mkdir(exist_ok=True)
        if (folder/'result.json').exists():return
    front=Acoustic().to(device);stats=load_stats(device)
    head,parent=build(mode,seed,device)
    training,hs=prepare(mode,device)
    lr=read(PARENT/'core-selected.json')[f'C-{seed}']['lr']
    wei=torch.tensor(read(OLD/'stats.json')['class_weights'],device=device,dtype=torch.float32)
    schema=read(RUN/'schemas'/('b3.json' if mode.startswith('B3') else 'schema.json'))
    la=schema['lambda_a'];lr_rel=schema['lambda_r']*(.25 if 'Weak' in mode else 1.)
    opt=torch.optim.AdamW(grouping(head,lr,1e-4))
    init_seed(seed)
    aux=mode.startswith(('B2-','B3-'))
    d=training['fit']
    if check:
        ix=np.random.default_rng(17).choice(len(d.ids),64,replace=False)
        score0,h=batch(d,ix,head,front,stats,hs)
        dloss=F.binary_cross_entropy_with_logits(score0,d.target[ix])
        loss=dloss
        if aux:
            ce,rel,logs=supervision(head,h,d.attack[ix],d.origin[ix],d.target[ix]);loss=loss+la*ce+lr_rel*rel
        loss.backward()
        evidence=dict(n=64,finite=bool(score0.isfinite().all()),gradient=float(head.readout[-1].weight.grad.norm()),formal_updates=0)
        if aux:evidence.update(ce=float(ce.detach()),relations=float(rel.detach()),counts=logs.tolist())
        if hs is not None:
            from .dual_inputs import membership,permute_support,support
            from .frontends import WIN,HOP
            evidence['H_gradient']=float(head.branches[3].first.weight.grad.norm())
            head.eval()
            with torch.no_grad():
                wave=d.batch(d.wave,ix);length=d.length[ix]
                common=detector_input(wave,length,d.batch(d.frames,ix).float(),d.raw[ix],front,stats)
                t=d.batch(d.harmonic,ix)
                extra=harmonic_inputs(t,hs)
                _,mask,qh,grid=extra
                original_grid=membership(torch.arange(common[4][0].shape[1],device=device)*HOP+(WIN-1)/2)
                valid=torch.stack([((m[:,None]&original_grid).any(-1)) for m in common[4]]+[(mask[:,None]&grid).any(-1)],1)
                q=torch.cat((common[5],qh[:,None]),1)
                perm=permute_support(q,valid,d.ranks[ix])
                evidence['changed_valid']=int(((q!=perm)&valid).sum());evidence['valid_total']=int(valid.sum())
                saved=np.load(RUN/'harmonic/fit/support.npy',mmap_mode='r')
                assert np.allclose(qh.cpu().numpy(),saved[ix],atol=1e-6)
                absent=harmonic_inputs(torch.full_like(t,float('nan')),hs)
                assert not absent[1].any() and not absent[2].any() and torch.isfinite(absent[0]).all()
                c4,_=build('C4',seed,device);c3,_=build('C3-continue',seed,device)
                c4.eval();c3.eval()
                a=score(c4,common,d.ranks[ix],stats,absent)[0]
                b=score(c3,common,d.ranks[ix],stats)[0]
                evidence['C4_missing_H_vs_parent_max']=float((a-b).abs().max())
                assert torch.allclose(a,b,atol=1e-4,rtol=1e-5) and evidence['changed_valid']>0
        if aux:
            head.eval()
            with torch.no_grad():
                ref=batch(d,ix,head,front,stats,hs)[0]
                if hasattr(head,'labels_table'):
                    head.labels_table.fill_(-1);head.wrong_table.fill_(-1)
                after=batch(d,ix,head,front,stats,hs)[0]
                assert torch.equal(ref,after)
                evidence['aux_metadata_detector_max_delta']=float((ref-after).abs().max())
        if not evidence['finite'] or evidence['gradient']<=0:raise ValueError(evidence)
        atomic_json(RUN/'logs'/f'check-{mode}.json',evidence);return
    epochs=10
    extra_data=None
    if mode.startswith('B3-'):
        from .stages_stopa import auxiliary_pool
        extra_data=auxiliary_pool(device)
    state_path=folder/'latest.pt'
    def publish(state):
        if state['best']['epoch']==state['history'][-1]['epoch']:
            atomic_torch(folder/'best.pt',dict(head=state['head'],mode=mode,seed=seed,parent=parent,best=state['best']))
            np.savez(folder/'dev.npz',**state['best_scores'])
        atomic_json(folder/'history.json',state['history'])
    history=[];best=None;step=0
    if state_path.exists():
        state=torch.load(state_path,map_location='cpu',weights_only=False)
        assert (state['mode'],state['seed'],state['parent'])==(mode,seed,parent)
        head.load_state_dict(state['head']);opt.load_state_dict(state['optimizer']);restore_rng(state['rng'])
        history,best,step=state['history'],state['best'],state['step']
        publish(state);del state
    fields=getattr(head,'fields',[])
    rules=policy(OLD)
    for epoch in range(len(history)+1,epochs+1):
        then=time.monotonic();torch.cuda.reset_peak_memory_stats()
        order=np.random.default_rng(np.random.SeedSequence([seed,epoch])).permutation(len(d.ids))
        eligible=torch.zeros((4,len(fields)),device=device);extra_counts=torch.zeros_like(eligible)
        loss_total=torch.zeros(3,device=device);head.train()
        asv_batch=64
        if extra_data is not None:
            extra_order=np.random.default_rng(np.random.SeedSequence([seed,epoch,1701])).permutation(len(extra_data.ids))
            asv_batch=48;new_batch=16
            steps=max(int(np.ceil(len(order)/asv_batch)),int(np.ceil(len(extra_order)/new_batch)))
        else:steps=int(np.ceil(len(order)/asv_batch))
        total_asv=total_new=0
        permutation=torch.zeros((2,4),device=device,dtype=torch.int64) if mode=='A4-Wrong' and epoch==1 else None
        for it in range(steps):
            begin=(it%(int(np.ceil(len(order)/asv_batch))))*asv_batch
            ix=order[begin:begin+asv_batch];total_asv+=len(ix)
            opt.zero_grad(set_to_none=True)
            s,h=batch(d,ix,head,front,stats,hs,permutation);y=d.target[ix]
            det=(F.binary_cross_entropy_with_logits(s,y,reduction='none')*wei[y.long()]).mean()
            ce=rel=det.detach()*0
            if aux:
                ce,rel,counts=supervision(head,h,d.attack[ix],d.origin[ix],y);eligible+=counts.detach()
                if extra_data is not None:
                    start=(it%int(np.ceil(len(extra_order)/new_batch)))*new_batch
                    j=extra_order[start:start+new_batch];total_new+=len(j)
                    ns,nh=batch(extra_data,j,head,front,stats,None)
                    ny=extra_data.target[j]
                    nce,nrel,ncounts=supervision(head,nh,extra_data.attack[j],extra_data.origin[j],ny);extra_counts+=ncounts.detach()
                    if bool((ncounts[0]>0).any()):ce=(ce+nce)/2 if bool((counts[0]>0).any()) else nce
                    if bool((ncounts[1]>0).any()):rel=(rel+nrel)/2 if bool((counts[1]>0).any()) else nrel
                    if cfg.get('stopa_mode')=='MAIN':
                        ndet=(F.binary_cross_entropy_with_logits(ns,ny,reduction='none')*wei[ny.long()]).mean()
                        det=(det+ndet)/2
            loss=det+la*ce+lr_rel*rel
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),5,error_if_nonfinite=True)
            opt.step();step+=1
            loss_total+=torch.stack((det,ce,rel)).detach()
        head.eval();scores={}
        with torch.inference_mode():
            for role in ROLES[1:]:
                split=training[role];parts=[]
                for pos in range(0,len(split.ids),64):
                    ids=np.arange(pos,min(pos+64,len(split.ids)))
                    parts.append(batch(split,ids,head,front,stats,hs)[0].double().cpu().numpy())
                scores[role]=np.concatenate(parts)
        dev=selection(training,scores,rules)
        row=dict(epoch=epoch,seconds=time.monotonic()-then,unique_fit=len(order),asv_exposures=total_asv,
                 new_unique=len(extra_data.ids) if extra_data is not None else 0,new_exposures=total_new,
                 steps=steps,updates=step,micro=asv_batch,train_losses=(loss_total/steps).tolist(),
                 auxiliary_counts=eligible.tolist(),extra_auxiliary_counts=extra_counts.tolist(),peak_bytes=torch.cuda.max_memory_allocated(),**dev)
        if permutation is not None:row['assigned_prior_changes']=permutation.tolist()
        history.append(row)
        if best is None or rank_result(row)<rank_result(best):best=row
        state=dict(mode=mode,seed=seed,parent=parent,head=head.state_dict(),optimizer=opt.state_dict(),
                   history=history,best=best,step=step,rng=rng_state(),best_scores=scores if best['epoch']==epoch else {})
        atomic_torch(state_path,state);publish(state)
        print(mode,seed,epoch,round(100*row['j'],5),round(row['seconds'],2),flush=True)
    atomic_json(folder/'result.json',dict(status='COMPLETE',mode=mode,seed=seed,phase='stages123',tag=f'{mode}-{seed}',
                checkpoint=str(folder/'best.pt'),parent=parent,history=str(folder/'history.json'),epochs=epochs,
                lr=lr,weight_decay=1e-4,lambda_a=la if aux else 0,lambda_r=lr_rel if 'Rel' in mode or 'Shuffle' in mode else 0,
                parameters=sum(p.numel() for p in head.parameters()),fields=fields,epoch=best['epoch'],j=best['j'],
                tie_bce=best['tie_bce'],seconds=sum(r['seconds'] for r in history),peak_bytes=max(r['peak_bytes'] for r in history),
                device=os.environ['CUDA_VISIBLE_DEVICES']))
