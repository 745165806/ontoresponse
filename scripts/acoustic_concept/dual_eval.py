"""Close the development registry before opening final score streams."""
import copy
import json
import multiprocessing
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ontoresponse.common import atomic_json, read_jsonl
from ontoresponse.data.audio import crops,read_audio
from .data import collate
from .dual_heads import Detector
from .dual_inputs import OLD,OUT,ranks,support
from .dual_train import load_stats
from .evaluation import threshold,ROLES
from .experiment import setup,limit_audio_worker_threads
from .frontends import Acoustic,SpeechFrames,SAMPLES
from .training import metrics,policy,read,idle_training_devices


def lock(core,ft):
    path=OUT/'selected_models.json'
    if path.exists(): raise FileExistsError(path)
    cfg=read(OLD/'config.json')
    y=np.array([r['label'] for r in read_jsonl(OLD/'manifests/dev19.jsonl')])
    vy=np.array([r['label'] for r in read_jsonl(OLD/'manifests/dev_vcc.jsonl')])
    native=np.load(OUT/'native/dev19.npz')
    excluded=set(read(OLD/'manifests/overlap.json')['dev19']['matched_ids'])
    keep=np.array([i not in excluded for i in native['ids']])
    assert keep.sum()==16483 and (keep&(y==0)).sum()==1505
    legacy=next(r for r in read(OLD/'selected_models.json')['instances'] if r['tag']=='S')
    items=[dict(tag='S-legacy',mode='S-legacy',phase='historical',seed=None,checkpoint=legacy['checkpoint'],threshold=legacy['threshold'],
                development_metrics=legacy['development_metrics'])]
    for tag,r in [('S-native',dict(mode='S-native',phase='fixed',seed=None,checkpoint=cfg['expert']['checkpoint'])),*core.items(),*ft.items()]:
        if tag=='S-native':
            s=native['margin'].astype(np.float64)
            v=np.load(OUT/'native/dev_vcc.npz')['margin'].astype(np.float64)
        else:
            with np.load(Path(r['checkpoint']).with_name('dev.npz')) as pack:
                s,v=pack['dev19'],pack['dev_vcc']
        clean=metrics(y[keep],s[keep]); vcc=metrics(vy,v)
        j=(clean['eer']+vcc['eer'])/2; tie=(clean['balanced_bce']+vcc['balanced_bce'])/2
        if tag!='S-native' and (j!=r['j'] or tie!=r['tie_bce']): raise ValueError(tag)
        t=dict(space='raw_logit',role='dev19_no_known_overlap',**threshold(s[keep],y[keep]))
        assert t['k']==15 and t['actual_dev_fpr']<=.01
        items.append(dict(tag=tag,**r,development_metrics=dict(dev19=metrics(y,s),clean19=clean,dev_vcc=vcc,j=j,tie_bce=tie),threshold=t))
    for item in items:
        item['threshold']['threshold_space']='raw_logit'
    settings=read(OUT/'config.json')
    settings.update(class_weights=read(OLD/'stats.json')['class_weights'],relation_temperature=0.1,gate_hidden=16,
                    acoustic_statistics=str(OLD/'stats.json'),ssl_native_receipt=str(OUT/'native/fit_stats.json'),
                    selected_seed17={r['mode']:{k:r[k] for k in ('lr','alpha','la','lr_rel')} for r in core.values() if r['seed']==17})
    atomic_json(OUT/'config.json',settings)
    atomic_json(path,dict(locked_at=time.time(),selection=policy(OLD),instances=items,native_scaling=load_stats('cpu')['margin'],
                           manifests={role:str(OLD/'manifests'/f'{role}.jsonl') for role in ROLES},predictions_per_new_model=253590))
    print('Final registry locked',len(items)-1,'new instances',flush=True)


class WaveInputs(torch.utils.data.Dataset):
    def __init__(self,rows,crop):
        self.rows,self.crop=rows,crop
    def __len__(self):
        return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i]
        try:
            wave=read_audio(row['audio'])
            packed=(crops(wave,self.crop)[0].numpy(),np.array(min(len(wave),SAMPLES)),ranks([row['id']])[0])
            return i,packed,None
        except (RuntimeError,OSError,ValueError) as e:
            return i,None,f'{type(e).__name__}: {e}'


def eval_worker(index,roles,workers):
    process_start=time.time()
    torch.cuda.set_device(index)
    cfg,device=setup(OLD)
    instances=read(OUT/'selected_models.json')['instances']
    tags=[r['tag'] for r in instances]
    front=Acoustic().to(device);stats=load_stats(device)
    speech=SpeechFrames(cfg['expert'],cfg['crop'],device)
    speech.set_adapt(False)
    baseline=speech.last
    heads={}; suffixes={}
    for j,r in enumerate(instances):
        if r['phase'] not in ('core','ft'): continue
        head=Detector(r['mode'],r['alpha']).to(device).eval()
        saved=torch.load(r['checkpoint'],map_location='cpu',weights_only=False)
        head.load_state_dict(saved['head'])
        heads[j]=head
        if r['phase']=='ft':
            block=copy.deepcopy(baseline)
            block.load_state_dict(saved['blocks'])
            suffixes[j]=block.eval()
        del saved
    for role in roles:
        folder=OUT/'predictions'/role
        folder.mkdir(parents=True,exist_ok=True)
        rows=read_jsonl(OLD/'manifests'/f'{role}.jsonl')
        ids=np.array([r['id'] for r in rows]); y=np.array([r['label'] for r in rows])
        n=len(y)
        dest=folder/'scores.npz'
        if dest.exists():
            with np.load(dest) as z:
                assert list(z['tags'])==tags and np.array_equal(z['ids'],ids)
            continue
        with np.load(OLD/'predictions'/role/'scores.npz') as z:
            assert np.array_equal(ids,z['ids']) and np.array_equal(y,z['labels'])
            legacy=z['scores'][:,list(z['tags']).index('S')].copy()
        cfile=folder/'progress.json'
        marker=read(cfile) if cfile.exists() else dict(count=0,errors={},seconds=0,diag={})
        dfile=folder/'partial.npy'
        if marker['count'] and not dfile.exists(): raise ValueError(role)
        mat=np.lib.format.open_memmap(dfile,mode='r+' if dfile.exists() else 'w+',dtype='float64',shape=(n,len(tags)))
        begin=marker['count'];errors=marker['errors'];record=marker;t0=time.time()
        diags={tag:torch.tensor(v,device=device,dtype=torch.float64) for tag,v in marker['diag'].items()}
        loader=DataLoader(WaveInputs(rows,cfg['crop']),batch_size=16,num_workers=workers,sampler=range(begin,n),collate_fn=collate,
                          pin_memory=True,worker_init_fn=limit_audio_worker_threads)
        torch.cuda.reset_peak_memory_stats(device)
        with torch.inference_mode():
            for ib,(ix,inputs,bad) in enumerate(loader):
                end=min(n,begin+(ib+1)*16)
                lo=begin+ib*16
                mat[lo:end]=np.nan
                mat[lo:end,0]=legacy[lo:end]
                for i,e in bad.items(): errors[ids[i]]=e
                if len(ix):
                    wave,length,rank=[a.to(device) for a in inputs]
                    obs,masks=front(wave,length);q=support(obs,masks)
                    speech.last=baseline
                    h,margin,prefix=speech.original(wave)
                    raw_h=h.half().float()
                    mat[ix,1]=margin.cpu().numpy()
                    values=[]
                    for j,head in heads.items():
                        h,raw=raw_h,margin
                        if j in suffixes:
                            speech.last=suffixes[j]
                            h,raw=speech.suffix(prefix)
                        u=(raw-stats['margin']['mean'])/stats['margin']['scale']
                        diag=head.mode in ('C','A-Ont','A-Wrong')
                        sc,_,d=head(u,h,length,obs,masks,q,rank,stats,diagnose=diag)
                        values.append(sc)
                        if diag:
                            if tags[j] not in diags: diags[tags[j]]=torch.zeros_like(d,dtype=torch.float64)
                            diags[tags[j]]+=d
                    mat[ix,2:]=torch.stack(values,1).double().cpu().numpy()
                    for i,j in zip(*np.where(~np.isfinite(mat[ix,1:]))):
                        errors[f'{ids[ix[i]]}@{tags[j+1]}']='nonfinite score'
                if ib%100==99 or end==n:
                    mat.flush()
                    elapsed=marker['seconds']+time.time()-t0
                    record=dict(count=end,seconds=elapsed,errors=errors,diag={k:v.tolist() for k,v in diags.items()})
                    atomic_json(cfile,record)
                    if ib%1000==999: print(role,end,n,'seconds',round(elapsed),flush=True)
        cov=dict(requested=n,scored_new=int(np.isfinite(mat[:,1:]).sum()),new_expected=n*(len(tags)-1),common=int(np.isfinite(mat).all(1).sum()),
                 peak_bytes=torch.cuda.max_memory_allocated(device),elapsed_s=record['seconds'],gpu=torch.cuda.get_device_name(device),
                 failures=errors,metadata=str(OLD/'manifests'/f'{role}.jsonl'))
        atomic_json(folder/'coverage.json',cov)
        temp=folder/'scores.part.npz'
        np.savez(temp,ids=ids,labels=y,tags=np.array(tags),scores=mat)
        temp.replace(dest)
        del mat
        dfile.unlink()
        print(role,cov,flush=True)
    return time.time()-process_start


def evaluate():
    selected=read(OUT/'selected_models.json')
    cfg,device=setup(OLD)
    devices=idle_training_devices(device)[:4]
    partition={d:[] for d in devices}; loads={d:0 for d in devices}
    for role in sorted(ROLES,key=lambda r:-cfg['roles'][r][1]):
        d=min(loads,key=loads.get); partition[d].append(role);loads[d]+=cfg['roles'][role][1]
    print('evaluation by GPU',partition,flush=True)
    with ProcessPoolExecutor(len(devices),mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs=[pool.submit(eval_worker,i,roles,max(1,4//len(devices))) for i,roles in partition.items()]
        process_seconds=[j.result() for j in jobs]
    atomic_json(OUT/'logs/eval-workers.json',dict(assignments=partition,process_seconds=process_seconds))


def report():
    from .dual_report import report as compile_tables, append_tables
    compile_tables()
    report_path=OUT/'REPORT.md'
    previous=report_path.read_text(encoding='utf-8') if report_path.exists() else ''
    if '部分交付' in previous.partition('\n')[0]:
        archived=OUT/'REPORT-development.md'
        if archived.exists() and archived.read_text(encoding='utf-8')!=previous:
            raise ValueError('A different development report is already archived')
        if not archived.exists():
            archived.write_text(previous,encoding='utf-8')
        previous=''
    heading='# 条件声学融合与生成属性关系表示的四域复测'
    intro=previous.partition('\n## 四域整句鉴伪')[0].rstrip() or heading
    temporary=report_path.with_suffix('.pending.md')
    temporary.write_text(intro+'\n',encoding='utf-8')
    append_tables(temporary)
    temporary.replace(report_path)
