"""Local periodicity measurements on the shared, unpadded speech interval."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import inspect
import json
import os
from pathlib import Path
import sys
import time
import warnings

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
RUN=ROOT/'reports/ontology-research-stages123/run-20261126-205010'
OLD=ROOT/'reports/acoustic-concept-full/run-20261125-094936'
WIN,HOP,SR,LIMIT=1024,320,16000,64600
MAX_FRAMES=(LIMIT-WIN)//HOP+1
WORKERS=8


def track(x,backend):
    if len(x)<WIN:return np.empty((0,5),np.float32)
    windows=np.lib.stride_tricks.sliding_window_view(x,WIN)[::HOP]
    if backend=='pyin':
        import librosa
        f0,on,prob=librosa.pyin(x,sr=SR,frame_length=WIN,hop_length=HOP,center=False,
                                 fmin=50,fmax=600,fill_na=np.nan)
        valid=on & np.isfinite(f0) & (f0>=50) & (f0<=600)
    else:
        import pyworld
        wave=np.asarray(x,dtype=np.float64)
        coarse,times=pyworld.dio(wave,SR,f0_floor=50,f0_ceil=600,frame_period=20)
        refined=pyworld.stonemask(wave,coarse,times,SR)
        centers=(np.arange(len(windows))*HOP+(WIN-1)/2)/SR
        nearest=np.rint(centers/(HOP/SR)).astype(int).clip(0,len(times)-1)
        f0=refined[nearest]
        valid=np.isfinite(f0)&(f0>=50)&(f0<=600)
        prob=valid.astype(np.float32)
    out=np.full((len(windows),5),np.nan,np.float32)
    if len(f0)!=len(windows):raise ValueError('incompatible window grid')
    out[:,4]=np.where(valid,np.nan_to_num(prob),0)
    if not np.any(valid):return out
    logf=np.full(f0.shape,np.nan)
    logf[valid]=np.log2(f0[valid])
    out[:,0]=logf-np.nanmedian(logf)
    out[1:,1]=np.diff(logf)
    out[2:,2]=np.diff(logf,n=2)
    for idx in np.flatnonzero(valid):
        w=windows[idx].astype(np.float64)
        w-=w.mean()
        lag0=round(SR/f0[idx])
        lags=range(max(1,lag0-1),min(WIN-1,lag0+1)+1)
        values=[]
        for lag in lags:
            a,b=w[lag:],w[:-lag]
            denom=np.sqrt((a@a)*(b@b))
            if denom>0:values.append((a@b)/denom)
        if values:out[idx,3]=np.clip(max(values),-1.,1.)
    return out


def init(role,backend):
    global WAVE,LENGTH,ROWS,BACKEND
    BACKEND=backend
    cache=OLD/'cache'/role
    if (cache/'wave.npy').exists():
        WAVE=np.load(cache/'wave.npy',mmap_mode='r')
        LENGTH=np.load(cache/'length.npy',mmap_mode='r')
        ROWS=None
    else:
        WAVE=None
        ROWS=[json.loads(l)['audio'] for l in (OLD/'manifests'/f'{role}.jsonl').read_text().splitlines()]
    warnings.filterwarnings('ignore',message='With fmin=.*')


def one(i):
    if WAVE is None:
        from ontoresponse.data.audio import read_audio
        x=read_audio(ROWS[i])[:LIMIT]
    else:x=WAVE[i,:int(LENGTH[i])]
    return i,track(np.asarray(x,dtype=np.float32),BACKEND)


def checked(i):
    error=None
    for _ in range(2):
        try:
            index,x=one(i)
            return index,x,None
        except (OSError,RuntimeError,ValueError) as exc:
            error=f'{type(exc).__name__}: {exc}'
    return i,np.empty((0,5),np.float32),error


def write(p,entry):
    temp=p.with_suffix('.tmp');temp.write_text(json.dumps(entry,indent=2,ensure_ascii=False)+'\n');temp.replace(p)


def benchmark(backend):
    import importlib.metadata
    init('fit',backend)
    idx=np.random.default_rng(17).choice(len(LENGTH),64,replace=False).tolist()
    start=time.monotonic()
    _,first=one(idx[0])
    warm=time.monotonic()-start
    start=time.monotonic()
    with ProcessPoolExecutor(WORKERS,initializer=init,initargs=('fit',backend)) as pool:
        data=list(pool.map(one,idx,chunksize=2))
    wall=time.monotonic()-start
    assert len(data)==64 and all(a.shape[1]==5 and not np.isinf(a).any() for _,a in data)
    frames=sum(len(a) for _,a in data)
    version=importlib.metadata.version('librosa' if backend=='pyin' else 'pyworld')
    receipt=dict(backend=backend,version=version,n=64,ids=idx,workers=WORKERS,wall_s=wall,warm_s=warm,frames=frames,
                 valid=[int(sum(np.isfinite(a[:,k]).sum() for _,a in data)) for k in range(4)],
                 hours_full=(25380+24844+2468+253590)*wall/64/3600,
                 seconds_per_clip=wall/64,parameters=dict(sr=SR,frame_length=WIN,hop_length=HOP,
                 center=False,fmin=50,fmax=600),exit_code=0)
    if backend=='pyin':
        import librosa
        receipt['installed_signature']=str(inspect.signature(librosa.pyin))
    write(RUN/'logs'/f'h-{backend}-benchmark.json',receipt)
    print(receipt,flush=True)


def extract(role):
    cfg=json.loads((RUN/'harmonic/config.json').read_text())
    rows=[json.loads(l)['id'] for l in (OLD/'manifests'/f'{role}.jsonl').read_text().splitlines()]
    dest=RUN/'harmonic'/role;dest.mkdir(exist_ok=True)
    if (dest/'done.json').is_file():return
    file=dest/'trajectory.npy'; state=dest/'progress.json'
    arr=np.lib.format.open_memmap(file,mode='r+' if file.exists() else 'w+',dtype='float32',shape=(len(rows),MAX_FRAMES,5))
    previous=json.loads(state.read_text()) if state.exists() else {}
    begin=previous.get('count',0);errors=previous.get('errors',{})
    start=time.time()
    with ProcessPoolExecutor(cfg['workers'],initializer=init,initargs=(role,cfg['backend'])) as pool:
        for off in range(begin,len(rows),512):
            end=min(off+512,len(rows))
            for idx,values,error in pool.map(checked,range(off,end),chunksize=8):
                arr[idx]=np.nan;arr[idx,:len(values)]=values
                if error:errors[rows[idx]]=error
            arr.flush();write(state,dict(count=end,n=len(rows),backend=cfg['backend'],errors=errors))
            if time.time()>json.loads((RUN/'budget.json').read_text())['deadline']-1800 and end<len(rows):return
    np.save(dest/'ids.npy',np.array(rows))
    write(dest/'done.json',dict(n=len(rows),backend=cfg['backend'],seconds=time.time()-start,begin=begin,errors=errors,exit_code=0))



if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['benchmark','extract'])
    p.add_argument('values',nargs='+');args=p.parse_args()
    for value in args.values:
        if args.action=='benchmark':benchmark(value)
        else:extract(value)


def document_layout(role):
    """Persist feature-specific validity and token support on the physical time grid."""
    root=RUN/'harmonic'/role
    if (root/'layout.json').is_file():return
    if not (root/'done.json').is_file():raise ValueError('incomplete H '+role)
    arr=np.load(root/'trajectory.npy',mmap_mode='r')
    centers=(np.arange(MAX_FRAMES)*HOP+(WIN-1)/2)
    np.save(RUN/'harmonic/frame_centers_seconds.npy',centers/SR)
    token=(centers*16/LIMIT).astype(int)
    grid=np.equal.outer(token,np.arange(16)).astype('float32')
    flags=np.lib.format.open_memmap(root/'valid_bits.npy',mode='w+',dtype='uint8',shape=arr.shape[:2])
    support=np.lib.format.open_memmap(root/'support.npy',mode='w+',dtype='float32',shape=(len(arr),16))
    nodes=np.lib.format.open_memmap(root/'valid_tokens.npy',mode='w+',dtype='bool',shape=(len(arr),16))
    for i in range(0,len(arr),256):
        x=arr[i:i+256]
        finite=np.isfinite(x)
        fmask=finite[:,:,:4].any(-1)&finite[:,:,4]
        flags[i:i+len(x)]=(finite.astype('uint8')*np.array([1,2,4,8,16],dtype='uint8')).sum(-1,dtype='uint8')
        denominator=finite[:,:,4].astype('float32')@grid
        nodes[i:i+len(x)]=fmask.astype('float32')@grid>0
        support[i:i+len(x)]=(np.where(fmask,x[:,:,4],0)@grid)/np.maximum(denominator,1)
    for a in (flags,support,nodes):a.flush()
    write(root/'layout.json',dict(n=len(arr),valid_observations_per_token='valid_tokens.npy',
          q='support.npy',per_feature_valid='bits 0..3 H1..H4, bit 4 full measured frame',time='shared frame_centers_seconds.npy'))


def fit_stats():
    from .stages_heads import read
    document_layout('fit')
    root=RUN/'harmonic/fit'
    arr=np.load(root/'trajectory.npy',mmap_mode='r')
    sums=np.zeros(4);sq=np.zeros(4);obs=np.zeros(4,dtype=np.int64)
    for i in range(0,len(arr),128):
        x=arr[i:i+128,:,:4].astype('float64');valid=np.isfinite(x);x[~valid]=0
        obs+=valid.sum((0,1));sums+=x.sum((0,1));sq+=np.square(x).sum((0,1))
    mean=sums/np.maximum(obs,1);std=np.sqrt(np.maximum(0,sq/np.maximum(obs,1)-mean**2))
    support=np.load(root/'support.npy');mask=np.load(root/'valid_tokens.npy')
    qmean=float(support[mask].mean(dtype=np.float64))
    prior=read(Path('reports/ontology-followup/run-20261126-161813/mean_prior.json'))
    assert prior['alpha']==1 and np.all(obs>0) and 0<qmean<=1
    write(RUN/'harmonic/stats.json',dict(mean=mean.tolist(),scale=np.maximum(std,1e-6).tolist(),active=(std>=1e-6).tolist(),
          observation_counts=obs.tolist(),mean_prior=[*prior['values'],qmean],fit=len(arr),valid_nodes_H=int(mask.sum()),
          no_valid_H=int((~mask.any(1)).sum()),token_prior_formula='physical frame centers; valid observation posterior / number of full real frames'))
