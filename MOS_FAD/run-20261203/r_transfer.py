"""Small real transfer of the four R score-fusion forms, using three other experts."""

import os
import csv
import importlib.util
import time
from settings import *
import numpy as np
import torch
from torch import nn
from scipy.special import expit
from ontoresponse.evidence.cache import Cache
from ontoresponse.evaluation.metrics import _eer
from r_gate import hard,in_filter
from train_s import inputs,write_csv


def train_inputs():
    rr=[r for r in rows(PILOT/'development-audit.jsonl') if r['official_split']=='train']
    want={r['id']:r for r in rr};data={}
    for f in sorted((ROUND/'pilot/parts').glob('*/evidence.pt')):
        batch=torch.load(f,map_location='cpu',mmap=True,weights_only=False)['batch']
        for j,i in enumerate(batch.ids):
            if i in want:
                assert int(batch.labels[j])==want[i]['label'] and batch.valid[j,:2,0].all()
                data[i]=batch.scores[j,:2,0].tolist()
    cache=Cache(PILOT/'cache')
    for r in rows(PILOT/'extraction/extraction-0-of-1.jsonl'):
        if r['id'] not in want:continue
        entry=r['experts']['rawnet2_retrained']
        m=next(m for m in entry['measurements'] if m['probe_id']=='original')
        a,meta=cache.get(m['cache_key']);assert meta['spec']['expert']==entry['identity']
        data[r['id']].append(float(a['margin'][0]))
    with (RUN/'R/transfer-train-mos.csv').open() as f:q={r['id']:float(r['mos_raw']) for r in csv.DictReader(f)}
    return [(r,expit(-np.array(data[r['id']])),q[r['id']]) for r in rr]


class Head(nn.Module):
    def __init__(self,arm):
        super().__init__(); self.arm=arm
        torch.manual_seed(17)
        self.h=nn.Linear(3,3,bias=False,dtype=torch.float64)
        self.out=nn.Linear(3,1,dtype=torch.float64)
        if arm=='concat':self.m=nn.Parameter(torch.zeros(3,dtype=torch.float64))
        if arm=='gate':self.g=nn.Linear(1,3,dtype=torch.float64)
    def forward(self,x,q):
        if self.arm=='gate':x=x*torch.sigmoid(self.g(q[:,None]))
        h=self.h(x)
        if self.arm=='concat':h=h+q[:,None]*self.m
        return self.out(torch.sigmoid(h)).squeeze(1)


def pack(arr):
    return tuple(torch.as_tensor(x,dtype=torch.float64) for x in (np.array([x for r,x,q in arr]),np.array([q for r,x,q in arr]),np.array([1-r['label'] for r,x,q in arr])))


def main():
    torch.set_num_threads(1);start=time.monotonic()
    train=train_inputs()
    rr,z,q=inputs({'fit'})
    dev=[(r,expit(z[i,:3]),q[i]) for i,r in enumerate(rr) if r['domain']=='clean19']
    def counts(arr):
        lab=np.array([r['label'] for r,_,_ in arr]);q=np.array([m for _,_,m in arr])
        return dict(total=len(q),real=int((lab==0).sum()),spoof=int((lab==1).sum()),
            included_real=int((in_filter(q)&(lab==0)).sum()),included_spoof=int((in_filter(q)&(lab==1)).sum()),
            equal3=int((q==3).sum()),equal4=int((q==4).sum()),mos_min=float(q.min()),mos_max=float(q.max()))
    coverage=dict(train=counts(train),dev=counts(dev))
    X,Q,Y=pack([a for a in train if 3<=a[2]<=4])
    vX,vQ,vY=pack([a for a in dev if 3<=a[2]<=4])
    lossfn=nn.BCEWithLogitsLoss(); models={};selection={}
    for arm in ('pure','concat','gate'):
        model=Head(arm); optim=torch.optim.SGD(model.parameters(),lr=.001)
        best=float('inf');rng=torch.Generator().manual_seed(17)
        for epoch in range(1,501):
            for ix in torch.randperm(len(Y),generator=rng).split(16):
                optim.zero_grad();lossfn(model(X[ix],Q[ix]),Y[ix]).backward();optim.step()
            with torch.no_grad():val=float(lossfn(model(vX,vQ),vY))
            if val<best:
                best=val;chosen=epoch;state={k:t.detach().clone() for k,t in model.state_dict().items()}
            elif epoch-chosen>=20:break
        model.load_state_dict(state);models[arm]=model.eval()
        selection[arm]=dict(best_epoch=chosen,epochs=epoch,validation_ce=best,
            parameters={k:t.tolist() for k,t in state.items()})
    dump(RUN/'R/transfer-locked.json',selection)
    rr,z,q=inputs({'fit','select'})
    target=[(r,expit(z[i,:3]),q[i]) for i,r in enumerate(rr) if r['domain'].startswith('vcc')]
    X,Q,Y=pack(target)
    with torch.no_grad():pred={arm:torch.sigmoid(m(X,Q)).numpy() for arm,m in models.items()}
    pred['hard']=hard(Q.numpy(),pred['gate'])
    ledger=[dict(id=r['id'],domain=r['domain'],label=r['label'],mos_raw=m,
                 **{e:float(v) for e,v in zip(EXPERTS,x)},**{k:float(v[i]) for k,v in pred.items()}) for i,(r,x,m) in enumerate(target)]
    write_csv(RUN/'R/transfer-predictions.csv',ledger)
    # Save small train/development data to support independent filter and replay.
    records=[dict(id=r['id'],split=split,label=r['label'],mos_raw=m,
              included=bool(in_filter([m])[0]),**{e:float(v) for e,v in zip(EXPERTS,x)})
             for split,arr in [('fit',train),('dev',dev)] for r,x,m in arr]
    write_csv(RUN/'R/transfer-development.csv',records)
    src=Path(os.environ.get("ONTORESPONSE_DF_METRICS", "../SSL_Anti-spoofing/eval_metrics_DF.py"))
    spec=importlib.util.spec_from_file_location('df_official',src);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    metrics=[]
    for dom in ('vcc2018','vcc2020','combined'):
        ix=np.array([(r['domain']==dom or dom=='combined') for r in ledger]);y=(1-Y.numpy()[ix]).astype(int);m=Q.numpy()[ix]
        coverage[dom]=dict(n=len(m),low_real=int(((m<2.5)&(y==0)).sum()),low_spoof=int(((m<2.5)&(y==1)).sum()),
             high_real=int(((m>4)&(y==0)).sum()),high_spoof=int(((m>4)&(y==1)).sum()),at2p5=int((m==2.5).sum()),at4=int((m==4).sum()))
        for arm,ss in pred.items():
            s=ss[ix];metrics.append(dict(domain=dom,arm=arm,real=int((y==0).sum()),spoof=int((y==1).sum()),
                roc_eer_pct=100*_eer(y,-s),official_det_pct=100*mod.compute_eer(s[y==0],s[y==1])[0],
                tied_zero=int((s==0).sum()),tied_one=int((s==1).sum())))
    write_csv(RUN/'R/transfer-metrics.csv',metrics)
    dump(RUN/'R/transfer-coverage.json',coverage)
    print('three trained heads, four policies',time.monotonic()-start,coverage)
if __name__=='__main__':main()
