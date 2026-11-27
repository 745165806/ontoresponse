"""Freeze the symmetric selection, equal-source cutoffs, and single-utterance evaluation."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import math
import time

import numpy as np
from ontoresponse.common import atomic_json,read_jsonl
from .paired_data import RUN,M,BASE,PARENT,OLD,SIX,read
from .paired_fit import tag
from .followup_eval import manifest,LockedScorer,score_ranges,atomic_npz
from .experiment import setup

AUDIT=('audit_seen','audit_held')


def mix_threshold(a,b):
    a,b=(np.asarray(v,dtype=np.float64) for v in (a,b))
    assert len(a) and len(b) and np.isfinite(a).all() and np.isfinite(b).all()
    cuts=np.unique(np.r_[a,b])
    aa,bb=np.sort(a),np.sort(b)
    def fp(s,t):return len(s)-np.searchsorted(s,t,side='left')
    def numerator(t):return fp(aa,t)*len(b)+fp(bb,t)*len(a)
    invalid=100*numerator(cuts)>2*len(a)*len(b)
    tau=np.nextafter(cuts[invalid][-1],np.float64(np.inf))
    assert 100*numerator(tau)<=2*len(a)*len(b) and 100*numerator(np.nextafter(tau,-np.inf))>2*len(a)*len(b)
    na=int(fp(aa,tau));nb=int(fp(bb,tau))
    return dict(tau=float(tau),threshold_space='raw_logit',score_dtype='float64',comparison='>=',clean19_real=len(a),clean19_fp=na,
                wave_dev_unique_real=len(b),wave_dev_fp=nb,mixture_fpr=.5*(na/len(a)+nb/len(b)))


def get_manifest(role):return M/(role+'.jsonl') if role in AUDIT else manifest(role)


def native_development():
    clean=[r for r in read_jsonl(M/'clean19.jsonl') if r['label']==0]
    with np.load(PARENT/'native/dev19.npz') as z:
        scores=dict(zip(z['ids'],z['margin']))
        a=np.array([scores[r['id']] for r in clean],np.float64)
    with np.load(BASE/'predictions/wavefake/scores.npz') as z:
        col=list(z['tags']).index('S-native')
        scores=dict(zip(z['ids'],z['scores'][:,col]))
        wr=[r['id'] for r in read_jsonl(M/'dev_seen.jsonl') if r['label']==0]
        b=np.array([scores[i] for i in wr],np.float64)
    return a,b


def lock():
    if (RUN/'selected_models.json').exists():return
    decision=read(RUN/'screen.json');protocol=read(RUN/'protocol.json');lam=decision['common_lambda']
    models=[]
    dev={k:read_jsonl(M/(k+'.jsonl')) for k in ('clean19','dev_seen','dev_held')}
    ms={k:np.array([r['label']==0 for r in rows]) for k,rows in dev.items()}
    ids0=[r['id'] for r in dev['dev_seen'] if r['label']==0];ids1=[r['id'] for r in dev['dev_held'] if r['label']==0]
    assert ids0==ids1 and len(set(ids0))==len(ids0)
    for seed in (17,29,43):
        group=[RUN/'checkpoints'/tag(mode,seed,0. if mode=='C' else lam) for mode in ('C','P','W')]
        if not all((f/'result.json').exists() for f in group):continue
        for f in group:
            r=read(f/'result.json');assert r['epochs']==protocol['epochs']
            with np.load(f/'dev.npz') as z:
                assert all(len(z[k])==len(dev[k]) for k in dev)
                assert np.array_equal(z['dev_seen'][ms['dev_seen']],z['dev_held'][ms['dev_held']])
                t=mix_threshold(z['clean19'][ms['clean19']],z['dev_seen'][ms['dev_seen']])
            models.append(dict(r,threshold=t))
    selected_seeds=sorted({r['seed'] for r in models})
    status='NO_SIGNAL_THIS_RECIPE' if decision['no_signal'] else 'COMPLETE' if len(selected_seeds)==3 else 'PARTIAL'
    assert len(models)==3*len(selected_seeds) and 17 in selected_seeds
    path=next(r['checkpoint'] for r in read(BASE/'selected_models.json')['instances'] if r['tag']=='S-native')
    models.append(dict(tag='S-native',mode='S-native',seed=None,checkpoint=path,threshold=mix_threshold(*native_development())))
    atomic_json(RUN/'selected_models.json',dict(locked_at=time.time(),evaluation_started=True,development_status=status,common_lambda=lam,
          seeds=selected_seeds,instances=models,audit_panels=AUDIT,external_panels=SIX if len(selected_seeds)==3 else []))


def score_shard(scope,shard):
    reg=read(RUN/'selected_models.json');roles=reg['audit_panels' if scope=='audit' else 'external_panels']
    if not roles:raise ValueError('this evaluation scope was not admitted')
    cfg,device=setup(OLD)
    models=[dict(r,mode='C',alpha=0.,phase='ft',previous=False) for r in reg['instances'] if r['tag']!='S-native']
    scorer=LockedScorer(device,cfg,models)
    score_ranges(shard,roles,models,scorer,cfg,RUN,read(RUN/'budget.json')['deadline']-600,get_manifest)


def merge(role,instances):
    folder=RUN/'predictions'/role;folder.mkdir(parents=True,exist_ok=True)
    rows=read_jsonl(get_manifest(role));ids=np.array([r['id'] for r in rows]);y=np.array([r['label'] for r in rows])
    tags=[r['tag'] for r in instances];n=len(ids);scores=np.full((n,len(tags)),np.nan)
    assert tags[-1]=='S-native' and len(set(ids))==n
    native_path=BASE/'predictions'/('wavefake' if role in AUDIT else role)/'scores.npz'
    with np.load(native_path) as z:
        index={s:i for i,s in enumerate(z['ids'])}
        idx=[index[s] for s in ids]
        assert np.array_equal(z['labels'][idx],y)
        scores[:,-1]=z['scores'][idx,list(z['tags']).index('S-native')]
    attempted=np.zeros(n,bool);errors={};mid=min(n,16*math.ceil(n/32))
    for shard,lo in ((0,0),(1,mid)):
        part=folder/f'part-{shard}.npz';progress=folder/f'progress-{shard}.json'
        if progress.exists():errors.update(read(progress)['errors'])
        if part.exists():
            with np.load(part) as z:
                v=z['scores'];assert list(z['tags'])==tags[:-1] and np.array_equal(z['ids'],ids[lo:lo+len(v)])
                scores[lo:lo+len(v),:-1]=v;attempted[lo:lo+len(v)]=True
        elif progress.exists():
            p=read(progress);nn=p['count'];assert p['start_index']==lo and p['tags']==tags[:-1]
            scores[lo:lo+nn,:-1]=np.load(folder/f'buffer-{shard}.npy',mmap_mode='r')[:nn];attempted[lo:lo+nn]=True
    good=np.isfinite(scores).all(1)
    atomic_npz(folder/('scores.npz' if attempted.all() else 'partial-scores.npz'),ids=ids,labels=y,tags=np.array(tags),scores=scores)
    info=dict(planned=n,attempted=int(attempted.sum()),unattempted=int((~attempted).sum()),common=int(good.sum()),
         per_instance=dict(zip(tags,np.isfinite(scores).sum(0).tolist())),failed_ids=ids[attempted&~good].tolist(),failures=errors,
         unattempted_ids=ids[~attempted].tolist(),native_reference=str(native_path),selected_at=read(RUN/'selected_models.json')['locked_at'])
    atomic_json(folder/'coverage.json',info)
    return info


def evaluate(child):
    from .paired_schedule import note
    reg=read(RUN/'selected_models.json');protocol=read(RUN/'protocol.json')
    for scope,roles in [('audit',reg['audit_panels']),('external',reg['external_panels'])]:
        if not roles or all((RUN/'predictions'/r/'scores.npz').exists() for r in roles):continue
        def worker(k):
            args=['score','--scope',scope,'--shard',str(k)]
            code=child(args,protocol['devices'][k],f'score-{scope}-{k}')
            if code and time.time()<protocol['deadline']-1800:
                code=child(args,protocol['devices'][k],f'score-{scope}-{k}-retry')
            return code
        with ThreadPoolExecutor(2) as pool:codes=list(pool.map(worker,(0,1)))
        for role in roles:
            r=merge(role,reg['instances']);note(f'{role} 共同有效 {r["common"]}/{r["planned"]}，评分进程退出码 {codes}。')
