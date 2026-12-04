"""Join packed old measurements by trial ID and infer only missing score cells."""
import argparse
import csv
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from settings import *
import numpy as np
import torch
import yaml
from ontoresponse.data.audio import read_audio
from ontoresponse.evidence.cache import Cache
from ontoresponse.experts.base import AudioInput, FrozenExpert
from ontoresponse.transforms.probes import apply_probe
from scripts.compare_rawnet2_fusion import NEW_EXPERT
from ontoresponse.ontology.registry import OntologyRegistry

COL=[e+'/'+v for e in EXPERTS for v in VIEWS]
CFG=yaml.safe_load((ROOT/'configs/round1-batch.yaml').read_text())
SPECS=[*CFG['experts'][:2],NEW_EXPERT]


def check_identity(identity,j):
    spec=SPECS[j]
    assert identity['id']==spec['id'] and identity['score_direction']=='higher_is_spoof'
    assert Path(identity['checkpoint']['path']).resolve()==Path(spec['checkpoint']).resolve()
    assert identity['crop']==CFG['crop'] and identity['spoof_index']==0


def load_old():
    start=time.monotonic()
    rr=manifest(); out={r['id']:{} for r in rr}
    aud={r['id']:r for r in rr}
    sources=[(ROUND/'development',{r['id'] for r in rr if r['domain']=='clean19'})]
    sources.extend((ROUND/'test_evidence'/s,{r['id'] for r in rr if r['domain']==s}) for s in TESTS)
    profile={}
    for folder,ids in sources:
        loc=defaultdict(set)
        for pos,r in enumerate(rows(folder/'manifest.jsonl')):
            if r['id'] in ids: loc[pos//256].add(r['id'])
        assert sum(map(len,loc.values()))==len(ids)
        for part,wanted in loc.items():
            z=torch.load(folder/'parts'/f'{part:05d}'/'evidence.pt',map_location='cpu',mmap=True,weights_only=False)
            b=z['batch']; pv=['original',*z['probe_ids']]
            assert list(b.identities)[:2]==EXPERTS[:2] and pv==['original',*OntologyRegistry().probe_ids]
            for j in (0,1):check_identity(b.identities[EXPERTS[j]],j)
            index={s:n for n,s in enumerate(b.ids)}
            for i in wanted:
                n=index[i];assert int(b.labels[n])==aud[i]['label'] and b.audit[n]['audio']==aud[i]['audio']
                for j in (0,1):
                    for v in VIEWS:
                        k=pv.index(v);assert b.valid[n,j,k]
                        out[i][EXPERTS[j]+'/'+v]=float(b.scores[n,j,k])
                if not profile and sum(bool(x) for x in out.values())>=128:
                    profile=dict(records=128,seconds=time.monotonic()-start,device='cpu',bytes_numeric=128*6*8)
    rawcache=Cache(PILOT/'cache')
    for r in rows(PILOT/'extraction/extraction-0-of-1.jsonl'):
        if r['id'] not in out: continue
        e=r['experts'][EXPERTS[2]];check_identity(e['identity'],2)
        for v in VIEWS:
            view=next(x for x in r['views'] if x['probe_id']==v)
            m=next(x for x in e['measurements'] if x['probe_id']==v)
            arr,meta=rawcache.get(m['cache_key'])
            assert meta['spec']['expert']==e['identity'] and meta['spec']['artifact_key']==view['artifact_key'] and m['status']=='valid'
            out[r['id']][EXPERTS[2]+'/'+v]=float(arr['margin'][0])
    with np.load(VCC/'evidence_raw.npz') as z:
        check_identity(json.loads(str(z['metadata']))['expert_identities']['ssl_aasist'],1)
        assert z['expert_ids'].tolist()==['ssl_aasist'] and z['probe_ids'].tolist()==['original'] and z['valid'].all()
        assert set(z['ids'])=={r['id'] for r in rr if r['domain'].startswith('vcc')}
        for i,s in zip(z['ids'],z['scores'][:,0,0],strict=True):
            out[i]['ssl_aasist/original']=float(s)
    with (RUN/'S/cached.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['id',*COL]);w.writeheader()
        w.writerows(dict(id=i,**v) for i,v in out.items())
    counts={k:sum(k in d for d in out.values()) for k in COL}
    dump(RUN/'logs/cache.json',dict(counts=counts,profile=profile,seconds=time.monotonic()-start))
    print(counts)


def collected():
    rr=manifest(); tab={r['id']:{} for r in rr}
    with (RUN/'S/cached.csv').open() as f:
        for r in csv.DictReader(f):
            i=r.pop('id');tab[i]={k:float(v) for k,v in r.items() if v}
    add=RUN/'S/new-scores.csv'
    if add.exists():
        with add.open() as f:
            for r in csv.DictReader(f):
                d=tab[r['id']];assert r['column'] not in d;d[r['column']]=float(r['score'])
    return tab


def infer(stage,device):
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    rr=manifest();table=collected()
    if stage=='rest' and not (RUN/'logs/experts-profile.json').exists():raise RuntimeError('profile first')
    if stage=='profile':rr=[r for r in rr if r['domain']=='vcc2018'][:128]
    ops={s['id']:s for s in yaml.safe_load((ROOT/'configs/probes.yaml').read_text())['probes']}
    def prepare(r):
        need={v for e in EXPERTS for v in VIEWS if e+'/'+v not in table[r['id']]}
        if not need:return {}
        wave=read_audio(r['audio'])
        return {v:AudioInput(r['id']+'::'+v,wave if v=='original' else apply_probe(wave,ops[v])[0]) for v in need}
    start=time.monotonic()
    ids=[r for r in rr if len(table[r['id']])<len(COL)]
    if not ids:return
    experts={e:FrozenExpert(spec,CFG['crop'],device=device) for e,spec in zip(EXPERTS,SPECS)
             if any(any(e+'/'+v not in table[r['id']] for v in VIEWS) for r in ids)}
    counts=defaultdict(int); times=defaultdict(float); peaks=defaultdict(int); singles={}; path=RUN/'S/new-scores.csv'
    new=not path.exists()
    with path.open('a',newline='') as f, ThreadPoolExecutor(max_workers=4) as pool:
        w=csv.writer(f)
        if new:w.writerow(['id','column','score'])
        for a in range(0,len(ids),12):
            batch=ids[a:a+12];t=time.monotonic()
            views=list(pool.map(prepare,batch));times['preprocessing']+=time.monotonic()-t
            for e,model in experts.items():
                keys=[(r['id'],v,item[v]) for r,item in zip(batch,views) for v in VIEWS if e+'/'+v not in table[r['id']]]
                if not keys:continue
                t=time.monotonic()
                for i in range(0,len(keys),12):
                    chunk=keys[i:i+12]; inp=[item[2] for item in chunk]
                    result=model.predict_utterances(inp,batch_size=12)
                    assert result.ids==[b.id for b in inp] and result.valid.all()
                    if stage=='profile' and e not in singles:
                        other=model.predict_utterances(inp[:1],batch_size=1)
                        delta=float(abs(result.spoof_margins[0]-other.spoof_margins[0]))
                        if delta>.005:raise ValueError((e,'batch disagreement',delta))
                        singles[e]=delta
                    for (ident,v,_),s in zip(chunk,result.spoof_margins,strict=True):
                        assert np.isfinite(float(s)); w.writerow([ident,e+'/'+v,repr(float(s))]);counts[e]+=1
                    if device.startswith('cuda'):peaks[e]=max(peaks[e],torch.cuda.max_memory_allocated(device))
                times[e]+=time.monotonic()-t
            f.flush()
    t=time.monotonic()-start
    dump(RUN/f'logs/experts-{stage}.json',dict(records=len(ids),new=dict(counts),elapsed=t,profile_type='only missing cells',
         device=device,seconds=dict(times),peak_allocated_bytes=dict(peaks),single_batch_max_abs=singles,
         file_bytes=path.stat().st_size,estimated_seconds_for_2816_if_same_missingness=t*2816/len(ids)))
    print(stage,len(ids),counts,t,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['cache','profile','rest']);p.add_argument('--device',default='cuda:1');a=p.parse_args()
    load_old() if a.stage=='cache' else infer(a.stage,a.device)
