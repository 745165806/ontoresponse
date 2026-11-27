"""Matched C/P/W updates using the existing ordinary C and the live two-block FT path."""
import csv
from collections import Counter,defaultdict
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,Dataset
from ontoresponse.common import atomic_json,read_jsonl
from ontoresponse.data.audio import crops
from ontoresponse.evaluation.metrics import _eer
from ontoresponse.train.fit import atomic_torch
from scripts.artifact_relational.fusion import balanced_bce
from .data import collate
from .dual_heads import Detector
from .dual_train import NativeSplit,load_stats,score_batch
from .experiment import setup,limit_audio_worker_threads
from .followup_eval import Inputs,external_audio,atomic_npz
from .frontends import SpeechFrames,Acoustic,SAMPLES
from .paired_data import RUN,M,BASE,OLD,read,batches
from .stages_heads import detector_input,score
from .training import grouping,init_seed,rng_state,restore_rng

PANELS=('clean19','dev_seen','dev_held')


def parents():
    with (BASE/'fit_runs.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['mode']=='C' and r['phase']=='ft']
    assert len(rows)==3 and all(float(r['actual_head_lr'])==1e-4 and float(r['actual_ssl_lr'])==1e-6 for r in rows)
    return {str(r['seed']):r['parent'] for r in rows}


def model(seed):
    cfg,device=setup(OLD)
    src=parents()[str(seed)]
    head=Detector('C',0.).to(device)
    head.load_state_dict(torch.load(src,map_location='cpu',weights_only=False)['head'])
    ssl=SpeechFrames(cfg['expert'],cfg['crop'],device)
    ssl.set_adapt(True)
    params=grouping(head,1e-4,1e-4)+grouping(ssl.last,1e-6,1e-4)
    opt=torch.optim.AdamW(params)
    init_seed(seed)
    return head,ssl,opt,Acoustic().to(device),load_stats(device),cfg,device


class PairedWave(Dataset):
    def __init__(self,rows,crop):
        self.rows=rows;self.crop=crop
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        a=external_audio(r['real_path']);b=external_audio(r['fake_path'],r['member'])
        n=min(len(a),len(b),SAMPLES)
        return i,crops(a[:n],self.crop)[0],crops(b[:n],self.crop)[0],n


def audio_loader(ds,batch_size=16,workers=2):
    return DataLoader(ds,batch_size=batch_size,collate_fn=collate,num_workers=workers,pin_memory=True,
                      multiprocessing_context='spawn' if workers else None,worker_init_fn=limit_audio_worker_threads)


def live(wave,length,head,ssl,front,stats):
    h,margin,_=ssl.original(wave)
    common=detector_input(wave,length,h,margin,front,stats)
    return score(head,common,None,stats)[0]


def ring_permutation(n,seed,epoch,step):
    # Contiguous groups of 2 or 3 remain intact if waveform microbatches must be split.
    perm=np.arange(n);keep=np.ones(n,bool)
    if n==1:keep[:]=False
    rng=np.random.default_rng(np.random.SeedSequence([seed,epoch,step,91]))
    start=0
    while start<n-1:
        size=3 if n-start==3 else 2
        order=rng.permutation(size)+start
        perm[order]=np.roll(order,1);start+=size
    assert len(set(perm))==n and np.all(perm[keep]!=np.flatnonzero(keep))
    return perm,keep


def rank_loss(sr,sf,perm,keep,mode):
    if mode=='C' or not np.any(keep):return (sr.sum()+sf.sum())*0
    ref=sr if mode=='P' else sr[torch.as_tensor(perm,device=sr.device)]
    mask=torch.as_tensor(keep,device=sr.device)
    return F.softplus(ref[mask]-sf[mask]).mean()


def index_batches(pairs,seed,epoch):
    a,w=batches(pairs,seed,epoch);n=max(len(a),len(w))
    return [a[i%len(a)] for i in range(n)],[w[i%len(w)] for i in range(n)]


def pair_loader(data,sampler,workers=3):
    return DataLoader(data,batch_sampler=sampler,num_workers=workers,pin_memory=True,
                      multiprocessing_context='spawn' if workers else None,worker_init_fn=limit_audio_worker_threads)


def input_check(pairs,idx):
    g={(pairs[i]['duration_bin'],pairs[i]['generator_id'],pairs[i]['speaker']) for i in idx}
    assert len(g)==1 and len({pairs[i]['source_id'] for i in idx})==len(idx)


def update(parts,d,idx,pbatch,mode,lam,weights,seed,epoch,step,*,optimize=True,micro=8):
    head,ssl,opt,front,stats,_,device=parts
    _,a,b,l=pbatch;n=len(a)
    opt.zero_grad(set_to_none=True)
    score_a=[]
    # ASV- and WaveFake-domain losses have independent normalizers.
    for off in range(0,len(idx),2*micro):
        ii=idx[off:off+2*micro];y=d.target[ii]
        s=score_batch(d,ii,head,ssl,stats,front)[0].float()
        la=(F.binary_cross_entropy_with_logits(s,y,reduction='none')*weights[y.long()]).sum()/len(idx)
        (.5*la).backward()
        score_a.append((s.detach(),la.detach()))
    perm,valid=ring_permutation(n,seed,epoch,step)
    if micro>=n: bounds=[(0,n)]
    else:
        bounds=[];lo=0
        while lo<n:
            hi=min(n,lo+micro)
            while hi<n and (perm[lo:hi]>=hi).any():hi-=1
            if hi<=lo:raise ValueError('microbatch cannot split a logical permutation group')
            bounds.append((lo,hi));lo=hi
    score_r=[];score_f=[];rs=[];ws=[]
    for lo,hi in bounds:
        lens=l[lo:hi].to(device)
        waves=torch.cat((a[lo:hi],b[lo:hi])).to(device)
        sr,sf=live(waves,torch.cat((lens,lens)),head,ssl,front,stats).float().chunk(2)
        lw=.5*(F.softplus(sr).sum()+F.softplus(-sf).sum())/n
        lp=rank_loss(sr,sf,perm[lo:hi]-lo,valid[lo:hi],mode)
        lp=lp*(int(valid[lo:hi].sum())/max(1,int(valid.sum())))
        (.5*(lw+lam*lp)).backward()
        ws.append(lw.detach());rs.append(lp.detach());score_r.append(sr.detach());score_f.append(sf.detach())
    trainables=[p for g in opt.param_groups for p in g['params']]
    grad=torch.nn.utils.clip_grad_norm_(trainables,5,error_if_nonfinite=True)
    layergrad=torch.stack([next(layer.parameters()).grad.norm() for layer in ssl.last])
    if optimize: opt.step()
    sr,sf=torch.cat(score_r),torch.cat(score_f)
    with torch.no_grad():
        true_gap=sf-sr;wrong_gap=sf-sr[torch.as_tensor(perm,device=device)]
        gap=wrong_gap if mode=='W' else true_gap
        mask=torch.as_tensor(valid,device=device);pair_grad=torch.sigmoid(-gap[mask]).sum()
        # Sums, squared sums and denominators are aggregated on device across steps.
        a_scores=torch.cat([v[0] for v in score_a])
        ys=d.target[idx].bool()
        values=[sum(v[1] for v in score_a),sum(ws),sum(rs),grad,*layergrad,sr.sum(),sr.square().sum(),sf.sum(),sf.square().sum(),
                true_gap.sum(),wrong_gap.sum(),pair_grad,(gap[mask]>5).float().sum(),a_scores[~ys].sum(),a_scores[ys].sum(),
                a_scores[~ys].square().sum(),a_scores[ys].square().sum(),(~ys).sum(),ys.sum()]
        return torch.stack(values).detach(),int(valid.sum())


def dev_setup(cfg,device):
    d=NativeSplit('dev19','ft',device)
    rows={k:read_jsonl(M/(k+'.jsonl')) for k in ('dev_seen','dev_held')}
    unique={r['id']:r for p in rows.values() for r in p}
    items=list(unique.values());index={r['id']:i for i,r in enumerate(items)}
    positions={k:np.array([index[r['id']] for r in v]) for k,v in rows.items()}
    return d,items,positions


def dev_eval(parts,data):
    head,ssl,_,front,stats,cfg,device=parts
    head.eval();d,items,positions=data
    ix=np.flatnonzero(d.clean);pred=[]
    with torch.inference_mode():
        for off in range(0,len(ix),32):
            pred.append(score_batch(d,ix[off:off+32],head,ssl,stats,front)[0].double().cpu().numpy())
        out=np.empty(len(items),np.float64)
        for ids,inp,bad in audio_loader(Inputs(items,cfg['crop'],True)):
            if bad:raise ValueError(bad)
            wave,l,_=inp;out[ids]=live(wave.to(device),l.to(device),head,ssl,front,stats).double().cpu().numpy()
    scores={'clean19':np.concatenate(pred),**{k:out[v] for k,v in positions.items()}}
    y=np.array([r['label'] for r in items])
    labels={'clean19':d.labels[ix],**{k:y[v] for k,v in positions.items()}}
    report={k:dict(n=len(s),eer_pct=100*float(_eer(labels[k],s)),bce=balanced_bce(labels[k],s)) for k,s in scores.items()}
    per_gen={}
    for panel,idx in positions.items():
        gen=np.array([items[i]['generator'] for i in idx]);per_gen[panel]={}
        for g in sorted(set(gen)-{'LJSpeech'}):
            m=(labels[panel]==0)|(gen==g);ss=scores[panel][m]
            per_gen[panel][g]=dict(n=int(m.sum()),eer_pct=100*float(_eer(labels[panel][m],ss)))
    return scores,report,per_gen


def tag(mode,seed,lam):return f'{mode}-{seed}-{lam:g}'


def profile():
    parts=model(17);head,ssl,opt,front,stats,cfg,device=parts
    pairs=read_jsonl(M/'fit-pairs.jsonl');asv,wr=index_batches(pairs,17,1)
    tr=NativeSplit('fit','ft',device)
    # Reuse exact fit input and prefix already present on disk.
    resident=tr.preload(['prefix','wave'])
    d=PairedWave(pairs,cfg['crop'])
    sample=next(iter(pair_loader(d,[wr[0]],0)));input_check(pairs,wr[0])
    n=len(sample[0]);per,keep=ring_permutation(n,17,1,0)
    assert 2<=n<=8 and keep.all()
    weights=torch.tensor(len(tr.ids)/(2*np.bincount(tr.labels)),device=device,dtype=torch.float32)
    assert all(p.requires_grad==(id(p) in {id(v) for v in ssl.last.parameters()}) for p in ssl.model.parameters())
    frozen=[p for p in ssl.model.parameters() if not p.requires_grad];versions=[p._version for p in frozen]
    before=[p.detach().clone() for p in (next(ssl.last[0].parameters()),next(ssl.last[1].parameters()),head.readout[-1].weight)]
    x=torch.tensor([0.,2.],requires_grad=True);y=torch.tensor([1.,4.],requires_grad=True)
    ls=F.softplus(x-y).mean();assert F.softplus(x-(y+1)).mean()<ls and F.softplus((x-1)-y).mean()<ls
    grad=torch.autograd.grad(ls,(x,y));assert torch.all(grad[0]>0) and torch.all(grad[1]<0)
    head.train();v,_=update(parts,tr,asv[0],sample,'P',.1,weights,17,1,0)
    updates=[float((p-b).abs().max()) for p,b in zip((next(ssl.last[0].parameters()),next(ssl.last[1].parameters()),head.readout[-1].weight),before)]
    assert min(updates)>0 and min(v[4:6])>0 and all(p._version==i and p.grad is None for p,i in zip(frozen,versions))
    head.eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        _,aa,bb,ll=sample
        amp=live(aa.to(device),ll.to(device),head,ssl,front,stats)
        assert torch.isfinite(amp).all()
    head.train()
    load_start=time.monotonic()
    ss=[next(iter(pair_loader(d,[z],0))) for z in wr[1:5]]
    decode_s=(time.monotonic()-load_start)/len(ss)
    torch.cuda.synchronize();t=time.monotonic()
    for i,b in enumerate(ss):update(parts,tr,asv[i+1],b,'P',1.,weights,17,1,i+1,optimize=False)
    torch.cuda.synchronize();unit=(time.monotonic()-t)/len(ss)
    head.eval()
    with torch.no_grad():
        wav=torch.cat((aa,bb)).to(device);l=torch.cat((ll,ll)).to(device)
        t=time.monotonic()
        for _ in range(4):live(wav,l,head,ssl,front,stats)
        torch.cuda.synchronize();wf_eval=(time.monotonic()-t)/4/len(wav)
        t=time.monotonic()
        for idx in asv[:4]:score_batch(tr,idx,head,ssl,stats,front)
        torch.cuda.synchronize();asv_eval=(time.monotonic()-t)/4/16
    atomic_json(RUN/'logs/profile.json',dict(full_steps=len(asv),train_step_s=unit,decode_one_worker_step_s=decode_s,real_wave_dev_s=wf_eval,asv_cached_dev_s=asv_eval,
        first_updates=updates,gradient_after_clip=v[4:6].tolist(),frozen_unchanged=len(frozen),amp_check='finite bfloat16; formal FT uses original FP32',
        head_parameters=sum(p.numel() for p in head.parameters()),two_block_parameters=sum(p.numel() for p in ssl.last.parameters()),
        full_parameters=sum(p.numel() for p in ssl.model.parameters())+sum(p.numel() for p in head.parameters()),optimizer_updates_discarded=1,
        profile_resident=resident,peak_bytes=torch.cuda.max_memory_allocated(),input_wave_examples=len(wav),time=time.time()))
    print(read(RUN/'logs/profile.json'),flush=True)


def fit(mode,seed,lam,micro=8):
    protocol=read(RUN/'protocol.json')
    if (RUN/'selected_models.json').exists():raise RuntimeError('final registry already locked')
    folder=RUN/'checkpoints'/tag(mode,seed,lam);folder.mkdir(exist_ok=True)
    if (folder/'result.json').exists():return
    parts=model(seed);head,ssl,opt,front,stats,cfg,device=parts
    tr=NativeSplit('fit','ft',device);tr.preload(['prefix','wave'])
    dev=dev_setup(cfg,device)
    weights=torch.tensor(len(tr.ids)/(2*np.bincount(tr.labels)),device=device,dtype=torch.float32)
    pairs=read_jsonl(M/'fit-pairs.jsonl'); ds=PairedWave(pairs,cfg['crop'])
    current=folder/'latest.pt';history=[];best=None;started=time.time()
    def publish(st):
        if st['best']['epoch']==st['epoch']:
            atomic_torch(folder/'best.pt',{k:st[k] for k in ('head','blocks','best','parent','mode','seed','lambda')})
            atomic_npz(folder/'dev.npz',**st['best_dev'])
        atomic_json(folder/'history.json',st['history'])
    if current.exists():
        s=torch.load(current,map_location='cpu',weights_only=False);assert (s['mode'],s['seed'],s['lambda'])==(mode,seed,lam)
        publish(s);head.load_state_dict(s['head']);ssl.last.load_state_dict(s['blocks']);opt.load_state_dict(s['optimizer'])
        history,best,started=s['history'],s['best'],s['started'];restore_rng(s['rng']);del s
    init_elapsed=time.time()
    for epoch in range(len(history)+1,protocol['epochs']+1):
        if time.time()>=read(RUN/'budget.json')['deadline']-1800:raise TimeoutError('wall-clock ceiling')
        head.train();asv,wr=index_batches(pairs,seed,epoch);start=time.time();track=torch.zeros(20,device=device,dtype=torch.float64)
        na=nw=nv=0
        for step,pbatch in enumerate(pair_loader(ds,wr)):
            idx=asv[step];wi=wr[step]
            assert np.array_equal(pbatch[0].numpy(),wi);input_check(pairs,wi)
            v,valid=update(parts,tr,idx,pbatch,mode,lam,weights,seed,epoch,step,micro=micro)
            track+=v.double();na+=len(idx);nw+=len(wi);nv+=valid
            if step%250==0:atomic_json(folder/'progress.json',dict(epoch=epoch,step=step+1,total=len(asv),clock=time.time(),started=start))
        assert len(np.unique(np.concatenate(wr)))==len(pairs) and len(np.unique(np.concatenate(asv)))==len(tr.ids)
        vals=track.cpu().numpy();pred,report,gens=dev_eval(parts,dev)
        j=float(np.mean([q['eer_pct'] for q in report.values()]));bce=float(np.mean([q['bce'] for q in report.values()]))
        def distribution(total,squared,n):
            mu=total/n;return {'mean':mu,'sd':math.sqrt(max(0,squared/n-mu*mu)),'n':int(n)}
        row=dict(epoch=epoch,J=j,tie_bce=bce,panels=report,generators=gens,steps=len(asv),asv_unique=len(tr.ids),asv_exposures=na,
            asv_unique_real=int((tr.labels==0).sum()),asv_unique_fake=int((tr.labels==1).sum()),wave_real_unique=len({r['source_id'] for r in pairs}),
            wave_fake_unique=len(pairs),pairs_unique=len(pairs),pair_exposures=nw,valid_pairs=nv,valid_fraction=nv/nw,
            mean_step_L_A=vals[0]/len(asv),mean_step_L_W=vals[1]/len(asv),mean_step_L_pair=vals[2]/len(asv),
            grad_norm=vals[3]/len(asv),two_layer_grad_after_clip=(vals[4:6]/len(asv)).tolist(),
            real_logit=distribution(vals[6],vals[7],nw),fake_logit=distribution(vals[8],vals[9],nw),
            asv_real_logit=distribution(vals[14],vals[16],vals[18]),asv_fake_logit=distribution(vals[15],vals[17],vals[19]),
            matched_gap=vals[10]/nw,wrong_gap=vals[11]/nw,ranking_gradient_magnitude=vals[12]/nv,fraction_gap_gt_5=vals[13]/nv,
            peak_bytes=torch.cuda.max_memory_allocated(device),seconds=time.time()-start,micro_pairs=micro)
        if best is None or (j,bce,epoch)<(best['J'],best['tie_bce'],best['epoch']):best=row
        history.append(row)
        st=dict(head=head.state_dict(),blocks=ssl.last.state_dict(),optimizer=opt.state_dict(),rng=rng_state(),history=history,best=best,epoch=epoch,
                best_dev=pred if epoch==best['epoch'] else {},parent=protocol['parents'][str(seed)]['path'],mode=mode,seed=seed,**{'lambda':lam},started=started)
        atomic_torch(current,st);publish(st)
        print(tag(mode,seed,lam),'epoch',epoch,'J',j,'seconds',row['seconds'],flush=True)
    atomic_json(folder/'result.json',dict(tag=tag(mode,seed,lam),mode=mode,seed=seed,lam=lam,checkpoint=str(folder/'best.pt'),parent=protocol['parents'][str(seed)]['path'],
        history=str(folder/'history.json'),epochs=len(history),steps=sum(r['steps'] for r in history),epoch=best['epoch'],J=best['J'],tie_bce=best['tie_bce'],
        dev_held_eer=best['panels']['dev_held']['eer_pct'],start=started,finish=time.time(),gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'],peak_bytes=max(r['peak_bytes'] for r in history)))
