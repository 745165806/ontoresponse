"""Score locked detectors in aligned contiguous ranges, retaining original float64 margins."""
import copy
import io
from functools import lru_cache
import zipfile
import math
import os
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import DataLoader
from ontoresponse.common import read_jsonl
from ontoresponse.data.audio import crops, read_audio, validate_audio
from ontology_followup_run import RUN, OLD, PARENT, gpu_setup, read, save
from .data import collate
from .dual_heads import Detector
from .dual_inputs import ranks,support
from .dual_train import load_stats
from .experiment import limit_audio_worker_threads
from .frontends import Acoustic,SpeechFrames,SAMPLES

HIST=('history21la','history19','history_itw','check_vcc')
EXTERNAL=('cosg','wavefake','tiny')


def manifest(role):
    return (OLD if role in HIST else RUN)/'manifests'/f'{role}.jsonl'


@lru_cache(maxsize=1)
def audio_archive(path):
    return zipfile.ZipFile(path)


def external_audio(path,member=None):
    raw=io.BytesIO(audio_archive(path).read(member)) if member else path
    x,sr=sf.read(raw,dtype='float32',always_2d=True)
    if sr<=0 or not len(x) or not np.isfinite(x).all():raise ValueError('invalid waveform')
    x=x.mean(axis=1)
    if sr!=16000:
        gcd=math.gcd(sr,16000)
        x=resample_poly(x,16000//gcd,sr//gcd,window=('kaiser',5.),padtype='constant')
    return validate_audio(x)


class Inputs(torch.utils.data.Dataset):
    def __init__(self,rows,crop,external,ordinal_start=0):
        # Some external filenames spell out the class and system. Use an opaque
        # fixed enumeration only to seed the existing A-Wrong permutation.
        self.inputs=[(f'external-{ordinal_start+i:09d}' if external else r['id'],r['audio'],r.get('member')) for i,r in enumerate(rows)]
        self.crop,self.external=crop,external
    def __len__(self):return len(self.inputs)
    def __getitem__(self,i):
        uid,path,member=self.inputs[i]
        try:
            wave=external_audio(path,member) if self.external else read_audio(path)
            return i,(crops(wave,self.crop)[0].numpy(),np.array(min(len(wave),SAMPLES)),ranks([uid])[0]),None
        except (ValueError,RuntimeError,OSError,zipfile.BadZipFile) as exc:return i,None,repr(exc)


def atomic_npz(path,**values):
    tmp=path.with_suffix('.part.npz')
    np.savez(tmp,**values)
    tmp.replace(path)


class LockedScorer:
    def __init__(self,device,cfg,items):
        self.device=device
        self.front=Acoustic().to(device)
        self.stats=load_stats(device)
        self.speech=SpeechFrames(cfg['expert'],cfg['crop'],device)
        self.speech.set_adapt(False)
        self.base=self.speech.last
        self.heads={};self.suffixes={}
        for r in items:
            if r['phase']=='fixed':continue
            head=Detector(r['mode'],r['alpha'])
            state=torch.load(r['checkpoint'],map_location='cpu',weights_only=False)
            head.load_state_dict(state['head'],strict=True)
            self.heads[r['tag']]=head.eval().to(device)
            if r['phase']=='ft':
                block=copy.deepcopy(self.base)
                block.load_state_dict(state['blocks'],strict=True)
                self.suffixes[r['tag']]=block.eval()
    @torch.inference_mode()
    def scores(self,inputs,tags):
        wave,length,rank=[a.to(self.device) for a in inputs]
        obs,masks=self.front(wave,length)
        q=support(obs,masks)
        self.speech.last=self.base
        h,margin,prefix=self.speech.original(wave)
        raw_h=h.half().float()
        out=[]
        for tag in tags:
            if tag=='S-native':out.append(margin);continue
            h,raw=raw_h,margin
            if tag in self.suffixes:
                self.speech.last=self.suffixes[tag]
                h,raw=self.speech.suffix(prefix)
            u=(raw-self.stats['margin']['mean'])/self.stats['margin']['scale']
            out.append(self.heads[tag](u,h,length,obs,masks,q,rank,self.stats)[0])
        return torch.stack(out,1).double().cpu().numpy()


def score(shard,roles):
    cfg,device=gpu_setup()
    items=read(RUN/'selected_models.json')['instances']
    selected=[r for r in items if any(role not in HIST for role in roles) or not r['previous']]
    if not selected:return
    scorer=LockedScorer(device,cfg,selected)
    stop=read(RUN/'budget.json')['deadline']-1800
    score_ranges(shard,roles,selected,scorer,cfg,RUN,stop)


def score_ranges(shard,roles,selected,scorer,cfg,run,stop=math.inf,get_manifest=manifest):
    for role in roles:
        if time.time()>=stop:return
        folder=run/'predictions'/role
        folder.mkdir(parents=True,exist_ok=True)
        dest=folder/f'part-{shard}.npz'
        if dest.exists():continue
        rows=read_jsonl(get_manifest(role))
        # Preserve original batch boundaries when splitting historic lists.
        mid=min(len(rows),16*math.ceil(len(rows)/32))
        lo,hi=((0,mid),(mid,len(rows)))[shard]
        rows=rows[lo:hi]
        ordinal_start=EXTERNAL.index(role)*1_000_000+lo if role in EXTERNAL else lo
        ds=Inputs(rows,cfg['crop'],role not in HIST,ordinal_start)
        tags=[r['tag'] for r in selected if role not in HIST or not r['previous']]
        n=len(rows);progress=folder/f'progress-{shard}.json'
        buf=folder/f'buffer-{shard}.npy'
        state=read(progress) if progress.exists() else dict(count=0,errors={},seconds=0)
        if progress.exists() and (state['tags']!=tags or state['n']!=n or state['start_index']!=lo):
            raise ValueError('saved partial does not match registered score columns or manifest range')
        if state['count'] and not buf.exists():raise ValueError('missing saved partial')
        mat=np.lib.format.open_memmap(buf,mode='r+' if buf.exists() else 'w+',dtype='float64',shape=(n,len(tags)))
        elapsed=state['seconds'];start=time.monotonic()
        begin=state['count']
        errors=state['errors']
        loader=DataLoader(ds,batch_size=16,num_workers=2,sampler=range(begin,n),collate_fn=collate,pin_memory=True,
                          worker_init_fn=limit_audio_worker_threads,multiprocessing_context='spawn')
        def checkpoint(end):
            mat.flush()
            save(progress,dict(count=end,n=n,start_index=lo,tags=tags,errors=errors,seconds=elapsed+time.monotonic()-start))
        for it,(idx,inp,bad) in enumerate(loader):
            end=min(n,begin+(it+1)*16);start_ix=begin+it*16
            mat[start_ix:end]=np.nan
            if len(idx):
                try:mat[idx]=scorer.scores(inp,tags)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    for j,index in enumerate(idx):mat[index]=scorer.scores([v[j:j+1] for v in inp],tags)[0]
            # Retry only failures, using the same decode and score paths.
            retry=np.flatnonzero(~np.isfinite(mat[start_ix:end]).all(1))+start_ix
            for j in retry:
                ii,v,err=collate([ds[int(j)]])
                if len(ii):mat[ii]=scorer.scores(v,tags)
                if not np.isfinite(mat[j]).all():errors[rows[j]['id']]=err.get(int(j)) or bad.get(int(j)) or 'nonfinite: '+','.join(t for k,t in enumerate(tags) if not np.isfinite(mat[j,k]))
            if it%64==63 or end==n:
                checkpoint(end)
                if time.time()>=stop and end<n:return
        checkpoint(n)
        atomic_npz(dest,ids=np.array([r['id'] for r in rows]),tags=np.array(tags),scores=mat)
        del mat
        buf.unlink()


def merge(role):
    folder=RUN/'predictions'/role
    folder.mkdir(exist_ok=True,parents=True)
    dest=folder/'scores.npz'
    if dest.exists():return
    rows=read_jsonl(manifest(role))
    ids=np.array([r['id'] for r in rows]);y=np.array([r['label'] for r in rows])
    items=read(RUN/'selected_models.json')['instances']
    tags=[r['tag'] for r in items]
    result=np.full((len(ids),len(tags)),np.nan)
    if role in HIST:
        with np.load(PARENT/'predictions'/role/'scores.npz') as z:
            assert np.array_equal(z['ids'],ids) and np.array_equal(z['labels'],y)
            old=[r['tag'] for r in items if r['previous']]
            result[:,[tags.index(t) for t in old]]=z['scores'][:,[list(z['tags']).index(t) for t in old]]
    attempted=np.zeros(len(ids),dtype=bool)
    errors=[]
    midpoint=min(len(ids),16*math.ceil(len(ids)/32))
    for shard,lo in ((0,0),(1,midpoint)):
        part=folder/f'part-{shard}.npz'
        marker=folder/f'progress-{shard}.json'
        info=read(marker) if marker.exists() else {}
        errors.append(info.get('errors',{}))
        if part.exists():
            with np.load(part) as z:
                block=z['scores'];hi=lo+len(block)
                assert np.array_equal(ids[lo:hi],z['ids'])
                result[lo:hi,[tags.index(t) for t in z['tags']]]=block
        elif info.get('count',0):
            n=info['count'];hi=lo+n
            assert info['start_index']==lo
            block=np.load(folder/f'buffer-{shard}.npy',mmap_mode='r')
            result[lo:hi,[tags.index(t) for t in info['tags']]]=block[:n]
        else:continue
        attempted[lo:hi]=True
    if not attempted.any():return
    complete=bool(attempted.all())
    atomic_npz(dest if complete else folder/'partial-scores.npz',ids=ids,labels=y,tags=np.array(tags),scores=result)
    save(folder/'coverage.json',dict(planned=len(ids),attempted=int(attempted.sum()),unprocessed=int((~attempted).sum()),
            common=int(np.isfinite(result).all(1).sum()),by_model=dict(zip(tags,np.isfinite(result).sum(0).tolist())),
            manifest=str(manifest(role)),errors=errors))


def batch(roles,devices):
    from concurrent.futures import ThreadPoolExecutor
    from .followup_schedule import child
    roles=[r for r in roles if not (RUN/'predictions'/r/'scores.npz').exists()]
    if not roles:return
    def worker(k):
        name='eval-'+'-'.join(roles)+f'-{k}'
        args=['score','--shard',str(k),'--roles',*roles]
        rec=child(devices[k],name,args)
        if rec['exit_code'] and time.time()<read(RUN/'budget.json')['deadline']-1800:
            child(devices[k],name+'-retry',args)
    with ThreadPoolExecutor(2) as pool:list(pool.map(worker,(0,1)))
    for role in roles:merge(role)


def evaluate():
    from .followup_schedule import note
    assert (RUN/'selected_models.json').exists()
    devs=read(RUN/'config.json')['devices']
    budget=read(RUN/'budget.json')
    note('所有模型与开发阈值已锁定，开始历史域与完整新增来源逐条评分。')
    def ready(role):
        info=RUN/'data_inventory'/f'{role}.json'
        if not info.exists() or read(info)['status']!='READY':return False
        if role=='tiny':
            from .followup_data import verify_tiny_metadata
            try:
                verify_tiny_metadata()
            except (OSError,RuntimeError,ValueError) as exc:
                status=read(info)
                status.update(status='NOT_READY',error='tiny release verification: '+repr(exc))
                save(info,status)
        return read(info)['status']=='READY'
    batch([*HIST,*[r for r in EXTERNAL if ready(r)]],devs)
    while time.time()<budget['data_deadline'] and not all((RUN/'data_inventory'/f'{r}.json').exists() and read(RUN/'data_inventory'/f'{r}.json').get('status') in ('READY','NOT_READY','BLOCKED') for r in EXTERNAL):
        time.sleep(30)
    if time.time()<budget['deadline']-1800:batch([r for r in EXTERNAL if ready(r)],devs)
