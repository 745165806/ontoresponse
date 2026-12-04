"""Same observations, readout, initialization and selection opportunities for C/D/E."""
import argparse
import csv
import sys
import time
from settings import *
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ontoresponse.evaluation.metrics import _eer
sys.path.insert(0,str(RUN.parent))
from mos_group_gate import initial_parameters


class Gate(nn.Module):
    def __init__(self,groups,seed,arm):
        super().__init__()
        p=len(groups)
        if sorted(set(groups))!=list(range(max(groups)+1)):raise ValueError('noncontiguous groups')
        self.register_buffer('group',torch.tensor(groups,dtype=torch.long))
        self.register_buffer('sizes',torch.bincount(self.group).to(torch.float64))
        self.p=p
        self.static=arm=='B'
        init=initial_parameters(p,seed)
        self.theta=nn.Parameter(torch.from_numpy(np.r_[init[2*p:],0.] if self.static else init))
    def forward(self,z,q):
        p=self.p
        if self.static:
            head=self.theta[:-1]
        else:
            z=z*torch.sigmoid(q[:,None]*self.theta[:p]+self.theta[p:2*p])
            head=self.theta[2*p:]
        logits=torch.sigmoid(z@head[:3*p].reshape(p,3))@head[3*p:3*p+3]+head[3*p+3]
        return logits+self.theta[-1]*q if self.static else logits
    def penalty(self):
        slopes=self.theta[:self.p]
        centers=slopes.new_zeros(len(self.sizes)).index_add(0,self.group,slopes)/self.sizes
        return (slopes-centers[self.group]).square().mean()


def inputs(wanted):
    # Materialize only requested roles as labeled data.
    rr=[r for r in manifest() if r['split'] in wanted]; data={r['id']:{} for r in rr}
    with (RUN/'S/cached.csv').open() as f:
        for r in csv.DictReader(f):
            i=r.pop('id')
            if i in data:data[i]={k:float(v) for k,v in r.items() if v}
    with (RUN/'S/new-scores.csv').open() as f:
        for r in csv.DictReader(f):
            i,k=r['id'],r['column']
            if i in data:
                assert k not in data[i];data[i][k]=float(r['score'])
    with (RUN/'S/mos.csv').open() as f:
        mos={}
        for r in csv.DictReader(f):
            if r['id'] in data:
                assert r['id'] not in mos;mos[r['id']]=float(r['mos_raw'])
    assert set(data)==set(mos) and all(len(d)==9 for d in data.values())
    matrix=-np.array([[[data[r['id']][e+'/'+v] for e in EXPERTS] for v in VIEWS] for r in rr],dtype=np.float64)
    matrix[:,1:,:]-=matrix[:,:1,:]
    z=matrix.reshape(len(rr),9)
    q=np.array([mos[r['id']] for r in rr])
    assert np.isfinite(z).all() and np.isfinite(q).all()
    return rr,z,q


def selection(y,s):
    return (float(_eer(y,-s)),float(.5*(np.logaddexp(0,-s[y==0]).mean()+np.logaddexp(0,s[y==1]).mean())))


def threshold(y,bon):
    scores=-np.asarray(bon,dtype=np.float64);g=np.sort(scores[y==0])
    k=int(.01*len(g));tau=float(np.nextafter(g[-1-k],np.inf))
    assert (g>=tau).sum()<=k
    return tau


def fit_candidate(arm,seed,strength,z,q,y,sel,train):
    model=Gate(WRONG if arm=='E' else GROUPS,seed,arm)
    opt=torch.optim.Adam(model.parameters(),lr=.03)
    best=None;epochs=[]
    for epoch in range(1,121):
        opt.zero_grad()
        logits=model(z[train],q[train])
        loss=F.binary_cross_entropy_with_logits(logits,torch.from_numpy(1.-y[train]))
        if strength:loss=loss+strength*model.penalty()
        loss.backward();opt.step()
        with torch.no_grad():
            val=model(z[sel],q[sel]).numpy()
            key=(*selection(y[sel],val),epoch)
            epochs.append([*key,float(loss.detach())])
            if best is None or key<best[0]:
                best=(key,model.theta.detach().numpy().copy())
            if epoch-best[0][2]>=20:break
    return dict(arm=arm,seed=seed,strength=strength,epochs=len(epochs),best_epoch=best[0][2],sel_eer=best[0][0],sel_bce=best[0][1],theta=best[1].tolist()),epochs


def scaled(z,q,stats):
    return torch.from_numpy((z-stats['mean'])/stats['sd']),torch.from_numpy((q-stats['qmean'])/stats['qsd'])


def predict(rec,z,q,stats=None):
    if rec['arm']=='A':return z[:,1].copy()
    m=Gate(WRONG if rec['arm']=='E' else GROUPS,rec['seed'],rec['arm'])
    with torch.no_grad():
        m.theta.copy_(torch.tensor(rec['theta'],dtype=torch.float64))
        return m(*scaled(z,q,stats)).numpy()


def train(profile=False):
    torch.set_num_threads(1)
    rr,z,q=inputs({'fit','select','calibrate'})
    y=np.array([r['label'] for r in rr]); roles=np.array([r['split'] for r in rr])
    domain=np.array([r['domain'] for r in rr]); sel=roles=='select'; cal=roles=='calibrate'
    reg=dict(models=[],normalizers={})
    base=dict(arm='A',seed=0,size=0,strength=0,tag='A')
    base['threshold_spoof']=threshold(y[cal],z[cal,1]);reg['models'].append(base)
    curves=[]; trials=[]; start=time.monotonic()
    for size in (1,2):
        mask=(roles=='fit') & ((domain=='clean19') if size==1 else True)
        if profile:
            mask[:]=False
            for label in (0,1):
                ix=np.flatnonzero((roles=='fit') & (y==label))[:64];mask[ix]=True
        st=dict(mean=z[mask].mean(0).tolist(),sd=np.where(z[mask].std(0)>1e-12,z[mask].std(0),1.).tolist(),
                qmean=float(q[mask].mean()),qsd=float(q[mask].std()),n=int(mask.sum()))
        if st['qsd']<1e-6:raise ValueError('degenerate MOS')
        x,v=scaled(z,q,st);reg['normalizers'][str(size)]=st
        if profile:
            best,ep=fit_candidate('D',17,.1,x,v,y,sel,mask)
            dump(RUN/'logs/fusion-profile.json',dict(records=128,select=int(sel.sum()),epochs=len(ep),elapsed=time.monotonic()-start,
                 device='cpu',peak_gpu_bytes=0,feature_bytes=int(z[mask].nbytes+q[mask].nbytes),num_parameters=len(best['theta'])))
            return
        for seed in (17,29,43):
            candidates={}
            for arm,grid in [('B',[0]),('C',[0]),('D',[.01,.1,1]),('E',[.01,.1,1])]:
                for lam in grid:
                    c,ep=fit_candidate(arm,seed,lam,x,v,y,sel,mask);c['size']=size
                    candidates[(arm,lam)]=c
                    curves.extend([dict(size=size,seed=seed,arm=arm,lam=lam,epoch=a[2],eer=a[0],balanced_bce=a[1],train_objective=a[3]) for a in ep])
                    trials.append({k:val for k,val in c.items() if k!='theta'})
            for arm in 'BCDE':
                pool=[v for (a,l),v in candidates.items() if a==arm or (a=='C' and arm in 'DE')]
                c=dict(min(pool,key=lambda v:(v['sel_eer'],v['sel_bce'],v['best_epoch'],v['strength'])))
                c.update(arm=arm,tag=f'{arm}-g{size}-s{seed}')
                s=predict(c,z[cal],q[cal],st);c['threshold_spoof']=threshold(y[cal],s)
                reg['models'].append(c)
    dump(RUN/'S/locked.json',reg)
    write_csv(RUN/'S/candidates.csv',trials)
    write_csv(RUN/'S/epoch-selection.csv',curves)


def write_csv(path,records):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)


def score():
    reg=json.loads((RUN/'S/locked.json').read_text())
    for roles,name in [({'fit','select','calibrate'},'dev'),({'test'},'test')]:
        rr,z,q=inputs(roles)
        table=[dict(id=r['id'],label=r['label'],split=r['split'],domain=r['domain'],speaker=r['speaker_id'],source_group=r['source_group'],mos_raw=float(q[i])) for i,r in enumerate(rr)]
        for rec in reg['models']:
            s=predict(rec,z,q,reg['normalizers'].get(str(rec['size'])))
            for r,ss in zip(table,s,strict=True):r[rec['tag']]=float(ss)
        write_csv(RUN/f'S/{name}-predictions.csv',table)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['profile','train','score']);a=p.parse_args()
    score() if a.action=='score' else train(profile=a.action=='profile')
