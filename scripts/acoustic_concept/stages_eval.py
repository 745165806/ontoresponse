"""Locked common-ID historical score replay and full predictions for new frozen heads."""
import math
from pathlib import Path
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from ontoresponse.common import read_jsonl,atomic_json
from .data import collate
from .dual_train import load_stats
from .experiment import setup,limit_audio_worker_threads
from .frontends import Acoustic,SpeechFrames
from .followup_eval import Inputs,atomic_npz
from .stages_heads import RUN,read,rank4,build,harmonic_inputs,detector_input,score
from .stages_train import with_h
from .dual_inputs import OLD

PREVIOUS=Path('reports/ontology-followup/run-20261126-161813')
HIST=('check_vcc','history19','history21la','history_itw')


def lock():
    file=RUN/'locked_models.json'
    if file.is_file():return
    base=[dict(r,previous=True) for r in read(PREVIOUS/'selected_models.json')['instances']]
    plans=read(RUN/'research-selection.json')
    core=[r for f in (RUN/'checkpoints').glob('*/result.json') if (r:=read(f))['mode'] in plans['locked_families']]
    dev=read_jsonl(OLD/'manifests/dev19.jsonl')
    excluded=set(read(OLD/'manifests/overlap.json')['dev19']['matched_ids'])
    yr=np.array([r['label'] for r in dev]);real=np.array([r['id'] not in excluded for r in dev])&(yr==0)
    assert real.sum()==1505
    for r in sorted(core,key=lambda e:(e['mode'],e['seed'])):
        with np.load(Path(r['checkpoint']).parent/'dev.npz') as z:vals=z['dev19'].astype('float64')[real]
        tau=np.nextafter(np.sort(vals)[len(vals)-int(.01*len(vals))-1],np.float64(np.inf))
        actual=int((vals>=tau).sum())
        assert actual<=15 and np.isfinite(tau)
        base.append(dict(r,previous=False,threshold=dict(tau=float(tau),threshold_space='raw_logit',score_dtype='float64',
             comparison='>=',role='clean dev19 bonafide',dev_n_real=len(vals),fp=actual,actual_dev_fpr=actual/len(vals))))
    assert len({r['tag'] for r in base})==len(base)
    atomic_json(file,dict(instances=base,evaluation_started=True,locked_at=time.time(),historic_only=True))
    atomic_json(RUN/'selected_models.json',dict(source=str(file),instances=base))
    for r in read(file)['instances'][40:]:
        with np.load(Path(r['checkpoint']).parent/'dev.npz') as z:
            assert int((z['dev19'][real].astype('float64')>=np.float64(r['threshold']['tau'])).sum())==r['threshold']['fp']


def score_role(role,shard):
    reg=read(RUN/'locked_models.json')['instances'];items=[r for r in reg if not r['previous']]
    cfg,device=setup(OLD)
    rows=read_jsonl(OLD/'manifests'/f'{role}.jsonl');n=len(rows)
    split=min(n,16*math.ceil(n/32));lo,hi=((0,split),(split,n))[shard]
    root=RUN/'predictions'/role;root.mkdir(exist_ok=True)
    finished=root/f'part-{shard}.npz'
    if finished.is_file():return
    statefile=root/f'progress-{shard}.json'
    pr=read(statefile) if statefile.exists() else dict(count=0,seconds=0,errors={})
    tags=[r['tag'] for r in items]
    path=root/f'buffer-{shard}.npy'
    out=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',shape=(hi-lo,len(items)),dtype='float64')
    ids=np.array([r['id'] for r in rows[lo:hi]]);ranks=rank4(ids)
    dataset=Inputs(rows[lo:hi],cfg['crop'],False)
    stats=load_stats(device);front=Acoustic().to(device)
    encoder=SpeechFrames(cfg['expert'],cfg['crop'],device);encoder.set_adapt(False)
    heads=[]
    for r in items:
        head,_=build(r['mode'],r['seed'],device)
        head.load_state_dict(torch.load(r['checkpoint'],map_location='cpu',weights_only=False)['head'],strict=True)
        heads.append(head.eval())
    hmask=[with_h(r['mode']) for r in items];hs=None
    hfail={}
    if any(hmask):
        hd=RUN/'harmonic'/role
        assert (hd/'layout.json').exists() and np.array_equal(np.load(hd/'ids.npy')[lo:hi],ids)
        hfail=read(hd/'done.json').get('errors',{})
        traj=np.load(hd/'trajectory.npy',mmap_mode='r')
        hstats=read(RUN/'harmonic/stats.json')
        hs={k:torch.tensor(hstats[k],device=device,dtype=torch.bool if k=='active' else torch.float32) for k in ('active','scale','mean')}
    def forward(ix,inp):
        wav,l,rank=(t.to(device) for t in inp)
        h,m,_=encoder.original(wav)
        common=detector_input(wav,l,h.half().float(),m,front,stats)
        extra=harmonic_inputs(torch.from_numpy(traj[lo+ix]).to(device),hs) if hs else None
        rank_h=torch.from_numpy(ranks[ix]).to(device)
        values=torch.stack([score(head,common,rank_h if use else rank,stats,extra if use else None)[0] for head,use in zip(heads,hmask)],1).double().cpu().numpy()
        if hfail:
            failed=np.array([str(ids[i]) in hfail for i in ix])
            values[np.ix_(failed,hmask)]=np.nan
        return values
    start=time.monotonic();begin=pr['count'];errors=pr['errors']
    loader=DataLoader(dataset,batch_size=16,sampler=range(begin,hi-lo),num_workers=2,collate_fn=collate,pin_memory=True,
                      multiprocessing_context='spawn',worker_init_fn=limit_audio_worker_threads)
    with torch.inference_mode():
        for it,(ix,inp,bad) in enumerate(loader):
            a=begin+it*16;b=min(hi-lo,a+16);out[a:b]=np.nan
            if len(ix):
                try:out[ix]=forward(np.asarray(ix),inp)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    for i,k in enumerate(ix):out[k]=forward(np.array([k]),[v[i:i+1] for v in inp])[0]
            for k in a+np.flatnonzero(~np.isfinite(out[a:b]).all(1)):
                ii,v,err=collate([dataset[int(k)]])
                if len(ii):out[k]=forward(np.asarray(ii),v)[0]
                if not np.isfinite(out[k]).all():errors[str(ids[k])]=err.get(int(k)) or bad.get(int(k)) or hfail.get(str(ids[k])) or 'nonfinite score'
            if (it+1)%64==0 or b==hi-lo:
                out.flush()
                atomic_json(statefile,dict(count=b,n=hi-lo,lo=lo,tags=tags,seconds=pr['seconds']+time.monotonic()-start,errors=errors))
                if time.time()>=read(RUN/'budget.json')['deadline']-1800 and b<hi-lo:return
    atomic_npz(finished,ids=ids,tags=np.array(tags),scores=np.asarray(out))
    del out
    path.unlink()


def merge(role,run=RUN,base_run=PREVIOUS,manifest_root=OLD):
    reg=read(run/'locked_models.json')['instances']
    old=[r['tag'] for r in reg if r['previous']];new=[r['tag'] for r in reg if not r['previous']]
    base=base_run/'predictions'/role/'scores.npz';folder=run/'predictions'/role;folder.mkdir(exist_ok=True)
    with np.load(base) as z:
        ids=z['ids'];y=z['labels'];oldtags=list(z['tags'])
        assert oldtags==old
        vals=np.full((len(ids),len(reg)),np.nan,dtype='float64');vals[:,:len(old)]=z['scores']
    manifest_path=manifest_root/'manifests'/f'{role}.jsonl'
    mh=read_jsonl(manifest_path)
    assert np.array_equal([v['id'] for v in mh],ids) and np.array_equal([v['label'] for v in mh],y)
    errors={};attempted=np.zeros(len(ids),bool);mid=min(len(ids),16*math.ceil(len(ids)/32))
    for k,lo in ((0,0),(1,mid)):
        progress=folder/f'progress-{k}.json';part=folder/f'part-{k}.npz'
        if part.exists():
            with np.load(part) as z:
                v=z['scores'];assert list(z['tags'])==new and np.array_equal(ids[lo:lo+len(v)],z['ids'])
                vals[lo:lo+len(v),len(old):]=v;attempted[lo:lo+len(v)]=True
        elif progress.exists():
            pr=read(progress);n=pr['count'];assert pr['tags']==new and pr['lo']==lo
            vals[lo:lo+n,len(old):]=np.load(folder/f'buffer-{k}.npy',mmap_mode='r')[:n];attempted[lo:lo+n]=True
        if progress.exists():errors.update(read(progress)['errors'])
    common=np.isfinite(vals).all(1)
    file=folder/('scores.npz' if attempted.all() else 'partial-scores.npz')
    atomic_npz(file,ids=ids,labels=y,tags=np.array([r['tag'] for r in reg]),scores=vals)
    atomic_json(folder/'coverage.json',dict(planned=len(ids),attempted=int(attempted.sum()),common=int(common.sum()),
             by_model=dict(zip([r['tag'] for r in reg],np.isfinite(vals).sum(0).tolist())),audio_or_score_failures=errors,
             unattempted=int((~attempted).sum()),excluded_ids=ids[~common].tolist(),reused_scores=np.isfinite(vals[:,:len(old)]).sum().item(),
             new_scores=np.isfinite(vals[:,len(old):]).sum().item(),manifest=str(manifest_path)))
