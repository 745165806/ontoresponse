"""Frozen thresholds, operating decisions, and paired cluster intervals."""
import csv
from settings import *
import numpy as np
from sklearn.metrics import roc_curve
from ontoresponse.evaluation.metrics import _eer
from train_s import write_csv

NAMES=['eer_pct','roc_fnr1_pct','fpr_pct','fnr_pct','balanced_error_pct','corrected_fp_pct_real','introduced_fp_pct_real','corrected_fn_pct_spoof','introduced_fn_pct_spoof']


def table(phase):
    with (RUN/f'S/{phase}-predictions.csv').open() as f:return list(csv.DictReader(f))


def point(y,s,tau,a):
    score=-s;pred=score>=tau
    fpr,tpr,_=roc_curve(y,score,drop_intermediate=False)
    real=y==0;fake=y==1
    corrected_fp=int((real&a&~pred).sum());new_fp=int((real&~a&pred).sum())
    corrected_fn=int((fake&~a&pred).sum());new_fn=int((fake&a&~pred).sum())
    fp=int((real&pred).sum());fn=int((fake&~pred).sum())
    return dict(real=int(real.sum()),spoof=int(fake.sum()),n=len(y),fp=fp,fn=fn,corrected_fp=corrected_fp,introduced_fp=new_fp,
                corrected_fn=corrected_fn,introduced_fn=new_fn,eer_pct=100*_eer(y,score),roc_fnr1_pct=100*(1-np.interp(.01,fpr,tpr)),
                fpr_pct=100*fp/real.sum(),fnr_pct=100*fn/fake.sum(),balanced_error_pct=50*(fp/real.sum()+fn/fake.sum()),
                corrected_fp_pct_real=100*corrected_fp/real.sum(),introduced_fp_pct_real=100*new_fp/real.sum(),
                corrected_fn_pct_spoof=100*corrected_fn/fake.sum(),introduced_fn_pct_spoof=100*new_fn/fake.sum())


def bootstrap(y,score,tau,a,weights):
    order=np.argsort(-score,kind='stable')
    start=np.r_[0,1+np.flatnonzero(np.diff(score[order])!=0)]
    real=y==0;fake=y==1; p=score>=tau
    count=lambda mask:weights[:,mask].sum(1)
    br,bf=count(real),count(fake)
    fpr=count(real&p)/br;fnr=count(fake&~p)/bf
    rr=np.add.reduceat((weights*real)[:,order],start,axis=1)
    ff=np.add.reduceat((weights*fake)[:,order],start,axis=1)
    eer=[];fn1=[]
    for real_counts,fake_counts,nr,nf in zip(rr,ff,br,bf):
        keep=(real_counts+fake_counts)>0
        f=np.r_[0,real_counts[keep].cumsum()/nr]; t=np.r_[0,fake_counts[keep].cumsum()/nf]
        eer.append(np.interp(0.,f+t-1,f));fn1.append(1-np.interp(.01,f,t))
    return 100*np.column_stack([eer,fn1,fpr,fnr,(fpr+fnr)/2,count(real&a&~p)/br,count(real&~a&p)/br,count(fake&~a&p)/bf,count(fake&a&~p)/bf])


def main():
    registry=json.loads((RUN/'S/locked.json').read_text())['models']
    meta={r['tag']:r for r in registry}
    per=[];summ=[];diff=[];data=table('test')+table('dev')
    for domain in dict.fromkeys(r['domain'] for r in data):
        for split in sorted({r['split'] for r in data if r['domain']==domain}):
            rows=[r for r in data if (r['domain'],r['split'])==(domain,split)]
            y=np.array([int(r['label']) for r in rows]);speakers,g=np.unique([r['speaker'] for r in rows],return_inverse=True)
            subj=set(r['source_group'] for r in rows)
            s={k:np.array([float(r[k]) for r in rows]) for k in meta}
            a=-s['A']>=meta['A']['threshold_spoof']
            P={};J={}
            if split=='test':
                rng=np.random.default_rng(1717);h=rng.integers(len(speakers),size=(1000,len(speakers)))
                weights=np.array([np.bincount(d,minlength=len(speakers))[g] for d in h])
                keep=(weights[:,y==0].sum(1)>0)&(weights[:,y==1].sum(1)>0);weights=weights[keep]
            for tag,m in meta.items():
                tau=m['threshold_spoof'];v=point(y,s[tag],tau,a)
                per.append(dict(domain=domain,split=split,speakers=len(speakers),source_groups=len(subj),tag=tag,**{k:m.get(k) for k in ['arm','seed','size','strength','best_epoch']},tau_spoof=tau,**v))
                if split=='test':
                    P[tag]=np.array([v[n] for n in NAMES])
                    J[tag]=bootstrap(y,-s[tag],tau,a,weights)
            if split!='test':continue
            for scale in (1,2):
                arms={}
                for arm in 'ABCDE':
                    keys=['A'] if arm=='A' else [f'{arm}-g{scale}-s{x}' for x in (17,29,43)]
                    avg=np.mean([P[k] for k in keys],axis=0);boot=np.mean([J[k] for k in keys],axis=0)
                    arms[arm]=(avg,boot)
                    for j,n in enumerate(NAMES):
                        lo,hi=np.percentile(boot[:,j],[2.5,97.5])
                        summ.append(dict(domain=domain,size=scale,arm=arm,metric=n,value=avg[j],lo=lo,hi=hi,n=len(y),speakers=len(speakers),draws=len(weights)))
                for ref in 'CEA':
                    v,date=arms['D'];w,other=arms[ref]
                    for j,n in enumerate(NAMES):
                        lo,hi=np.percentile((date-other)[:,j],[2.5,97.5])
                        diff.append(dict(domain=domain,size=scale,contrast='D-'+ref,metric=n,delta=v[j]-w[j],lo=lo,hi=hi,n=len(y),speakers=len(speakers),draws=len(weights)))
    write_csv(RUN/'S/per-instance.csv',per);write_csv(RUN/'S/arm-intervals.csv',summ);write_csv(RUN/'S/paired-intervals.csv',diff)


if __name__=='__main__':main()
