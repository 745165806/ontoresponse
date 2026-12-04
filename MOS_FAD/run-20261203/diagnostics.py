import csv
from collections import Counter
from settings import *
import numpy as np
from scipy.special import expit
from train_s import inputs,threshold,write_csv
from replay import roc


def main():
    rr,z,q=inputs({'fit','calibrate','select','test'})
    y=np.array([r['label'] for r in rr]);cal=np.array([r['split']=='calibrate' for r in rr])
    ts=[threshold(y[cal],z[cal,j]) for j in range(3)]
    pred=-z[:,:3]>=np.array(ts)
    summary=[]
    for key in sorted({(r['split'],r['domain']) for r in rr}):
        ix=np.array([(r['split'],r['domain'])==key for r in rr])
        rows1=[r for r,v in zip(rr,ix) if v];u=q[ix]; yy=y[ix];s=pred[ix,1]
        summary.append(dict(split=key[0],domain=key[1],total=int(ix.sum()),real=int((yy==0).sum()),spoof=int((yy==1).sum()),
            groups=len(set(r['source_group'] for r in rows1)),speakers=len(set(r['speaker_id'] for r in rows1)),fp_ssl=int((s&(yy==0)).sum()),
            fn_ssl=int((~s&(yy==1)).sum()),disputed=int((np.ptp(pred[ix].astype(int),axis=1)>0).sum()),
            mos_valid=len(u),mos_min=u.min(),mos_median=np.median(u),mos_max=u.max(),mos_sd=u.std(),mos_below1=int((u<1).sum()),mos_above5=int((u>5).sum())))
    write_csv(RUN/'S/panel-inventory.csv',summary)
    reg=json.loads((RUN/'S/locked.json').read_text())
    obs=[]
    for e in reg['models']:
        if e['arm'] not in 'CDE':continue
        a=np.array(e['theta'][:9]); g=np.array(WRONG if e['arm']=='E' else GROUPS)
        resid=np.array([a[j]-a[g==g[j]].mean() for j in range(9)])
        obs.append(dict(tag=e['tag'],strength=e['strength'],selected_epoch=e['best_epoch'],group_dispersion=np.mean(resid**2)))
    write_csv(RUN/'S/slope-dispersion.csv',obs)
    with (RUN/'R/transfer-predictions.csv').open() as f:tr=list(csv.DictReader(f))
    with (RUN/'R/transfer-development.csv').open() as f:dv=list(csv.DictReader(f))
    sel=json.loads((RUN/'R/transfer-locked.json').read_text());cov=json.loads((RUN/'R/transfer-coverage.json').read_text())
    for split,alias in [('fit','train'),('dev','dev')]:
        keep=[r for r in dv if r['split']==split and 3<=float(r['mos_raw'])<=4];c=Counter(r['label'] for r in keep)
        assert c['0']==cov[alias]['included_real'] and c['1']==cov[alias]['included_spoof']
    x=np.array([[float(r[e]) for e in EXPERTS] for r in tr]);m=np.array([float(r['mos_raw']) for r in tr])
    for arm,best in sel.items():
        p={k:np.array(v) for k,v in best['parameters'].items()};xx=x
        if arm=='gate':xx=x*expit(m[:,None]@p['g.weight'].T+p['g.bias'])
        h=xx@p['h.weight'].T
        if arm=='concat':h+=m[:,None]*p['m']
        got=expit(expit(h)@p['out.weight'].T+p['out.bias']).ravel()
        np.testing.assert_allclose(got,[float(r[arm]) for r in tr],rtol=0,atol=1e-14)
        if arm=='gate':
            np.testing.assert_allclose(np.select([m<2.5,m>4],[0.,1.],got),[float(r['hard']) for r in tr],rtol=0,atol=1e-14)
    with (RUN/'R/transfer-metrics.csv').open() as f:
        for r in csv.DictReader(f):
            part=[x for x in tr if r['domain']=='combined' or r['domain']==x['domain']]
            y=np.array([int(x['label']) for x in part]);s=np.array([float(x[r['arm']]) for x in part])
            np.testing.assert_allclose(roc(y,s)[0],float(r['roc_eer_pct']),atol=1e-12)
            combined=np.r_[s[y==0],s[y==1]]
            label=np.r_[np.ones((y==0).sum(),int),np.zeros((y==1).sum(),int)][np.argsort(combined,kind='stable')]
            frr=np.r_[0,label.cumsum()/(y==0).sum()];far=np.r_[1,1-(1-label).cumsum()/(y==1).sum()]
            j=np.argmin(abs(frr-far))
            np.testing.assert_allclose(50*(far[j]+frr[j]),float(r['official_det_pct']),atol=1e-11)
    dump(RUN/'R/transfer-replay.json',dict(utterances=len(tr),scores=len(tr)*4,scope_tables=12,filtered_partitions=2,passed=True))
if __name__=='__main__':main()
