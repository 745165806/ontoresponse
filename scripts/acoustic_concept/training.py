"""Full-ID epochs, fit-only preprocessing, development selection and exact epoch resume."""
import json
import csv
import multiprocessing
import os
import random
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from torch.nn import functional as F

from ontoresponse.common import atomic_json, read_jsonl
from ontoresponse.evaluation.metrics import _eer
from ontoresponse.train.fit import atomic_torch
from scripts.artifact_relational.fusion import balanced_bce
from .data import Cache, tensors
from .frontends import Acoustic, SpeechFrames
from .heads import Head, normalized


def read(path):
    return json.loads(Path(path).read_text())


def metrics(y,s):
    s=np.asarray(s,dtype=np.float64)
    if len(y)!=len(s) or not np.isfinite(s).all():
        raise ValueError("Incomplete finite development predictions")
    return dict(eer=float(_eer(y,s)),balanced_bce=balanced_bce(y,s),n=len(y))


def policy(out):
    path=out/'selection-policy.json'
    if not path.is_file():
        raise ValueError("Development policy required before accessing development performance")
    return read(path)


def selection(data, scores, rules):
    measured={}; domains=[]
    for role,s in scores.items():
        y=data[role].labels
        measured[role]=metrics(y,s)
        if role=='dev19':
            keep=data[role].clean
            measured['dev19_no_known_overlap']=metrics(y[keep],s[keep])
    for domain in rules['domains']:
        domains.append(measured[domain])
    return dict(domains=measured,j=float(np.mean([i['eer'] for i in domains])),
                tie_bce=float(np.mean([i['balanced_bce'] for i in domains])))


def order(v):
    return (v['j'],v['tie_bce'],v['epoch'],v['lr'])


class Split:
    def __init__(self,out,role,stats,device,phase):
        rows=read_jsonl(out/'manifests'/f'{role}.jsonl')
        self.ids=np.asarray([r['id'] for r in rows])
        self.labels=np.asarray([r['label'] for r in rows])
        self.target=torch.as_tensor(self.labels,dtype=torch.float32,device=device)
        self.clean=np.ones(len(rows),bool)
        if role=='dev19':
            blocked=set(read(out/'manifests/overlap.json')[role]['matched_ids'])
            self.clean=np.array([r['id'] not in blocked for r in rows])
        self.device=device
        c=Cache(out/'cache'/role)
        if read(c.folder/'progress.json')['count']!=len(rows):
            raise ValueError(f"Unfinished cache {role}")
        def fetch(name):
            return torch.from_numpy(np.array(c.data[name])).to(device)
        v,valid=fetch('a16'),fetch('valid16')
        self.a16=torch.cat((normalized(v,valid,stats['a16']), (valid&stats['a16']['active']).float()),-1)
        from .decoder_repair import common_margin
        self.raw=torch.from_numpy(np.array(common_margin(out,role,self.ids,c.data['margin']))).to(device)
        self.u=(self.raw-stats['margin']['mean'])/stats['margin']['scale']
        self.frames = self.prefix = None
        if phase!='linear':
            self.wave=c.data['wave']
            self.length=fetch('length')
            self.ranks=fetch('ranks')
            if phase=='frozen':
                self.frames=c.data['frames']
            else:
                self.prefix=c.data.get('prefix')

    def batch(self, array, indices):
        if isinstance(array, torch.Tensor):
            return array[torch.as_tensor(indices,device=self.device)]
        # Fancy indexing obtains a private, writable copy of just the selected
        # rows. The operating system can reuse mapped pages between epochs.
        return torch.from_numpy(array[indices]).to(self.device)

    def preload(self, names):
        """Keep frequently reused exact inputs on the GPU when memory permits."""
        loaded=[]
        for name in names:
            array=getattr(self,name)
            if array is None:
                continue
            free,_=torch.cuda.mem_get_info(self.device)
            if array.nbytes+12*2**30>free:
                continue
            dtype=torch.from_numpy(np.empty((),dtype=array.dtype)).dtype
            try:
                dest=torch.empty(array.shape,dtype=dtype,device=self.device)
            except torch.OutOfMemoryError:
                continue
            for start in range(0,len(array),128):
                ix=slice(start,start+128)
                dest[ix].copy_(torch.from_numpy(np.array(array[ix])))
            setattr(self,name,dest)
            loaded.append(name)
        return loaded


def linear(out,data,cfg,rules):
    split=data['fit']
    def design(d):
        return torch.cat((d.u[:,None],torch.ones_like(d.u[:,None]),d.a16),1).cpu().numpy().astype(np.float64)
    x=design(split)
    y=split.labels
    sample_weights=len(y)/(2*np.bincount(y)[y])
    initial=np.zeros(x.shape[1]);initial[0]=1.
    results=[]
    for reg in cfg['linear']['l2']:
        dest=out/'checkpoints'/f'A16-L-l2-{reg}'
        if (dest/'result.json').is_file():
            results.append(read(dest/'result.json'));continue
        started=time.perf_counter()
        def objective(w):
            s=x@w
            loss=np.mean(sample_weights*(np.logaddexp(0,s)-y*s))+reg*np.dot(w[2:],w[2:])/2
            grad=x.T@(sample_weights*(expit(s)-y))/len(y)
            grad[2:]+=reg*w[2:]
            return loss,grad
        prior=out/'superseded-development-scoring'/dest.name/'result.json'
        if prior.is_file():
            result=read(prior)
            if result['l2']!=reg or result['n']!=len(y) or not result['converged']:
                raise ValueError(f'Incompatible linear fit in {prior}')
            weights=np.asarray(result['weights'],dtype=np.float64)
            result['reused_fit']=str(prior)
        else:
            fit=minimize(objective,initial,jac=True,method='L-BFGS-B',bounds=[(1e-6,None)]+[(None,None)]*(x.shape[1]-1),
                         options=dict(gtol=cfg['linear']['gtol'],maxiter=cfg['linear']['maxiter']))
            if not np.isfinite(fit.fun) or not np.isfinite(fit.x).all():
                raise ValueError("Invalid 16A linear fit")
            weights=fit.x
            result=dict(model='A16-L',phase='linear',seed=None,l2=reg,weights=weights.tolist(),
                        converged=bool(fit.success),optimizer_status=str(fit.message),iterations=int(fit.nit),
                        n=len(y),count=len(weights),elapsed_s=time.perf_counter()-started)
        dest.mkdir(parents=True,exist_ok=True)
        scores={k:design(d)@weights for k,d in data.items() if k!='fit'}
        result.update(checkpoint=str(dest/'result.json'),**selection(data,scores,rules))
        np.savez(dest/'dev.npz',**scores)
        atomic_json(dest/'result.json',result)
        results.append(result)
    return sorted(results,key=lambda m:(m['j'],m['tie_bce'],m['l2']))[0]


def grouping(module,lr,wd):
    decay=[]; plain=[]
    for name,p in module.named_parameters():
        if p.requires_grad:
            target=plain if p.ndim<=1 or name.endswith('bias') else decay
            target.append(p)
    return [dict(params=p,lr=lr,weight_decay=d) for p,d in ((decay,wd),(plain,0.)) if p]


def rng_state():
    return dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),np=np.random.get_state(),python=random.getstate())


def restore_rng(s):
    torch.set_rng_state(s['cpu']); torch.cuda.set_rng_state(s['cuda'])
    np.random.set_state(s['np']);random.setstate(s['python'])


def publish_epoch(folder, state):
    """Rebuild secondary files from the committed latest checkpoint after interruption."""
    if state['epoch'] == state['best']['epoch']:
        from scripts.artifact_relational.residual_regularization import save_predictions
        atomic_torch(folder/'best.pt', state)
        save_predictions(folder/'dev.npz', state['best_dev_scores'])
    atomic_json(folder/'train_log.json', state['history'])


def init_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def tensor_inputs(head,stats,front,wave,length,frames,margin,a16,ranks,geometry,disable=None):
    u=(margin-stats['margin']['mean'])/stats['margin']['scale']
    if head.mode in ('A16-N','S-feat'):
        features=masks=()
    else:
        features,masks=front(wave,length)
    field,stride=geometry
    centers=valid=None
    if head.mode!='A16-N':
        starts=torch.arange(frames.shape[1],device=length.device)*stride
        centers=starts+(field-1)/2
        valid=starts[None]+field<=length[:,None]
    return head(u,frames,valid,centers,features,masks,stats,a16,ranks,disable=disable)


def batch_score(split,index,head,ssl,stats,front,geometry):
    gpu_index=torch.as_tensor(index,device=split.device)
    if head.mode=='A16-N':
        return head(split.u[gpu_index],None,None,None,(),(),stats,split.a16[gpu_index],None)
    wave = None
    if head.mode != 'S-feat' or (ssl is not None and split.prefix is None):
        wave = split.batch(split.wave, index)
    if ssl is not None:
        if split.prefix is None:
            h, margin, _ = ssl.original(wave)
        else:
            h,margin=ssl.suffix(split.batch(split.prefix, index))
    else:
        margin=split.raw[gpu_index]
        h=split.batch(split.frames, index).float()
    return tensor_inputs(head,stats,front,wave,split.length[gpu_index],h,margin,split.a16[gpu_index],split.ranks[gpu_index],geometry)


def fit_run(cfg,out,data,stats,front,geometry,ssl,baseline,mode,phase,seed,lr,rules,device,micro):
    spec=cfg[phase]
    target=spec['effective_batch']
    name=f'{phase}-{mode}-s{seed}-lr{lr:g}'
    folder=out/'checkpoints'/name
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'result.json').exists():
        return read(folder/'result.json')
    init_seed(seed)
    head=Head(mode,read(out/'execution/smoke.json')['detail']['fixed_output_shape'][-1]).to(device)
    groups=grouping(head,spec.get('head_lr',lr),cfg['training']['weight_decay'])
    if ssl is not None:
        ssl.last.load_state_dict(baseline)
        ssl.set_adapt(True)
        parent=read(out/'selected-frozen.json')[f'{mode}-{seed}']
        head.load_state_dict(torch.load(parent['checkpoint'],map_location='cpu',weights_only=False)['head'])
        groups+=grouping(ssl.last,lr,cfg['training']['weight_decay'])
    optimizer=torch.optim.AdamW(groups)
    chosen=None;history=[];step=0
    latest=folder/'latest.pt';bestfile=folder/'best.pt'
    if latest.is_file():
        ck=torch.load(latest,weights_only=False,map_location='cpu')
        head.load_state_dict(ck['head'])
        if ssl is not None: ssl.last.load_state_dict(ck['blocks'])
        optimizer.load_state_dict(ck['optimizer'])
        chosen,history,step=ck['best'],ck['history'],ck['step']
        restore_rng(ck['rng'])
        publish_epoch(folder, ck)
        del ck
    epochs=spec['epochs']; train=data['fit']
    weights=torch.tensor(read(out/'stats.json')['class_weights'],dtype=torch.float32,device=device)
    params=[p for g in groups for p in g['params']]
    for epoch in range(len(history)+1,epochs+1):
        started=time.monotonic()
        torch.cuda.reset_peak_memory_stats(device)
        # The input order depends only on the trial seed and epoch, even on resume.
        ids=np.random.default_rng(np.random.SeedSequence([seed,epoch])).permutation(len(train.labels))
        if len(np.unique(ids))!=len(train.labels): raise ValueError('Non-unique epoch')
        head.train()
        total_loss=torch.zeros((),device=device)
        tracking=[]
        if epoch==1:
            tracking=[head.readout[-1].weight]
            if ssl is not None: tracking += [next(layer.parameters()) for layer in ssl.last]
        before=[p.detach().clone() for p in tracking]
        grad_norms=[]
        for pos in range(0,len(ids),target):
            chunk=ids[pos:pos+target]
            optimizer.zero_grad(set_to_none=True)
            for start in range(0,len(chunk),micro):
                index=chunk[start:start+micro]
                s=batch_score(train,index,head,ssl,stats,front,geometry)
                y=train.target[index]
                cost=(F.binary_cross_entropy_with_logits(s,y,reduction='none')*weights[y.long()]).sum()
                (cost/len(chunk)).backward()
                total_loss+=cost.detach()
            norm=torch.nn.utils.clip_grad_norm_(params,5,error_if_nonfinite=True)
            if pos==0: grad_norms.append(float(norm))
            optimizer.step()
            step+=1
        changes=[float((p.detach()-q).abs().max()) for p,q in zip(tracking,before)]
        if changes and min(changes)<=0: raise RuntimeError("Expected model parameter did not change")
        scores={}
        head.eval()
        with torch.no_grad():
            for role in ('dev19','dev_vcc'):
                split=data[role]
                scores[role]=np.concatenate([batch_score(split,np.arange(i,min(i+micro,len(split.labels))),head,ssl,stats,front,geometry).double().cpu().numpy() for i in range(0,len(split.labels),micro)])
        dev=selection(data,scores,rules)
        record=dict(epoch=epoch,lr=lr,unique_fit_ids=len(ids),updates=step,train_loss=float(total_loss)/len(ids),seconds=time.monotonic()-started,
                    peak_gpu_bytes=torch.cuda.max_memory_allocated(device),tracked_max_updates=changes,first_step_gradient_norm=grad_norms,**dev)
        improved=chosen is None or order(record)<order(chosen)
        if improved: chosen=record
        history.append(record)
        state=dict(head=head.state_dict(),blocks=ssl.last.state_dict() if ssl else None,optimizer=optimizer.state_dict(),scaler=None,precision='float32',
                   epoch=epoch,step=step,best=chosen,history=history,rng=rng_state(),config=dict(mode=mode,phase=phase,seed=seed,lr=lr,micro=micro),
                   base_checkpoint=cfg['expert']['checkpoint'])
        if improved:
            state['best_dev_scores'] = scores
        atomic_torch(latest,state)
        publish_epoch(folder, state)
        print(name,epoch,epochs,'fit',len(ids),'J',record['j'],flush=True)
    result=dict(model=mode,phase=phase,seed=seed,lr=lr,checkpoint=str(bestfile),history=str(folder/'train_log.json'),
                count=sum(p.numel() for p in params),head_count=sum(p.numel() for p in head.parameters()),
                device=str(device),gpu_name=torch.cuda.get_device_name(device),precision='float32',
                completed_epochs=epochs,j=chosen['j'],tie_bce=chosen['tie_bce'],epoch=chosen['epoch'])
    atomic_json(folder/'result.json',result)
    return result


def idle_training_devices(primary):
    """Use additional cards only when the host reports no other compute job."""
    def query(kind, fields):
        output=subprocess.check_output(
            ['nvidia-smi',f'--query-{kind}={fields}','--format=csv,noheader,nounits'],text=True)
        return [[field.strip() for field in row] for row in csv.reader(output.splitlines()) if row]

    visible={str(torch.cuda.get_device_properties(i).uuid).removeprefix('GPU-'):i
             for i in range(torch.cuda.device_count())}
    if primary.index not in visible.values():
        raise RuntimeError('Requested CUDA device is not visible')
    while True:
        occupied={uid for uid,pid in query('compute-apps','gpu_uuid,pid') if pid!=str(os.getpid())}
        eligible=[]
        for uid,free,total,load in query('gpu','uuid,memory.free,memory.total,utilization.gpu'):
            index=visible.get(uid.removeprefix('GPU-'))
            if index is not None and uid not in occupied and float(free)>.8*float(total) and float(load)<10:
                eligible.append(index)
        if eligible:
            return eligible
        print('Waiting for an idle GPU after prior workers exit.',flush=True)
        time.sleep(15)


def train_models(cfg,out,phase,index,modes,candidates=None):
    device=torch.device('cuda',index)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    rules=policy(out)
    stats=tensors(read(out/'stats.json')['fit'],device)
    geom=read(out/'execution/smoke.json')['detail']
    geometry=(geom['field'],geom['stride'])
    roles=('fit','dev19','dev_vcc')
    data={k:Split(out,k,stats,device,phase) for k in roles}
    front=Acoustic().to(device)
    ssl=SpeechFrames(cfg['expert'],cfg['crop'],device) if phase=='adapt' else None
    base={k:v.detach().cpu().clone() for k,v in ssl.last.state_dict().items()} if ssl else None
    large=['prefix' if ssl else 'frames']
    if any(mode not in ('S-feat','A16-N') for mode in modes) or ssl is not None:
        large.append('wave')
    resident={role:split.preload(large) for role,split in data.items()}
    print(phase,device,'resident cache columns',resident,flush=True)
    def fit_one(mode,seed,lr):
        micro=cfg[phase]['effective_batch']
        while True:
            try:
                return fit_run(cfg,out,data,stats,front,geometry,ssl,base,mode,phase,seed,lr,rules,device,micro)
            except torch.OutOfMemoryError:
                if micro<=1: raise
            micro//=2
            torch.cuda.empty_cache()

    if candidates is not None:
        return [fit_one(mode,seed,lr) for mode,seed,lr in candidates]
    final={}
    for mode in modes:
        first=[]
        for seed in (17,29,43):
            choices=cfg[phase]['lr'] if seed==17 else [winner['lr']]
            for lr in choices:
                result=fit_one(mode,seed,lr)
                if seed==17: first.append(result)
                else: final[f'{mode}-{seed}']=result
            if seed==17:
                winner=min(first,key=order)
                final[f'{mode}-17']=winner
    return final


def run_phase(cfg,out,phase,device):
    if phase=='frozen' and not (out/'selected-linear.json').is_file():
        from threadpoolctl import threadpool_limits
        stats=tensors(read(out/'stats.json')['fit'],'cpu')
        data={k:Split(out,k,stats,'cpu','linear') for k in ('fit','dev19','dev_vcc')}
        with threadpool_limits(limits=1):
            atomic_json(out/'selected-linear.json',linear(out,data,cfg,policy(out)))
        del data
    modes=cfg[phase]['models']
    devices=idle_training_devices(device)[:len(modes)]
    assignments={i:modes[j::len(devices)] for j,i in enumerate(devices)}
    if phase=='adapt' and len(devices)>1:
        # Keep each GPU's model and RNG private. Both seed-17 learning rates
        # finish before any seed-29/43 fit can use the selected rate.
        def fit_wave(candidates):
            batches={i:candidates[j::len(devices)] for j,i in enumerate(devices)}
            print('adapt GPU allocations',batches,flush=True)
            with ProcessPoolExecutor(len(devices),mp_context=multiprocessing.get_context('spawn')) as pool:
                jobs=[pool.submit(train_models,cfg,out,phase,i,modes,items) for i,items in batches.items()]
                return [result for job in jobs for result in job.result()],batches
        pilot,first=fit_wave([(m,17,lr) for lr in cfg[phase]['lr'] for m in modes])
        winners={m:min((r for r in pilot if r['model']==m),key=order) for m in modes}
        rest,second=fit_wave([(m,seed,winners[m]['lr']) for seed in (29,43) for m in modes])
        final={f"{r['model']}-{r['seed']}":r for r in [*winners.values(),*rest]}
        assignments=dict(seed17=first,selected_lr=second)
    elif len(devices)==1:
        print(phase,'GPU allocations',assignments,flush=True)
        final=train_models(cfg,out,phase,devices[0],modes)
    else:
        print(phase,'GPU allocations',assignments,flush=True)
        with ProcessPoolExecutor(len(devices),mp_context=multiprocessing.get_context('spawn')) as pool:
            jobs=[pool.submit(train_models,cfg,out,phase,i,m) for i,m in assignments.items()]
            final={k:v for job in jobs for k,v in job.result().items()}
    atomic_json(out/f'selected-{phase}.json',final)
    return dict(completed=len(modes)*4,selected=len(final),assignments=assignments)
