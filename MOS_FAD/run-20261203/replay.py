"""Recompute outputs and inference statistics independently from real saved rows."""
import csv
import gzip
from collections import Counter, defaultdict
from settings import *
import numpy as np
from scipy.special import expit


def read(name):
    with (RUN/'S'/name).open() as stream:return list(csv.DictReader(stream))


def roc(y, bona):
    # Ascending bona fide scores are successively labeled spoof; ties move as a block.
    _,key=np.unique(bona,return_inverse=True)
    fr=np.r_[0,np.bincount(key,weights=y==0).cumsum()/(y==0).sum()]
    tr=np.r_[0,np.bincount(key,weights=y==1).cumsum()/(y==1).sum()]
    pos=np.nonzero(fr+tr>=1)[0][0]
    below=pos-1
    a=(1-fr[below]-tr[below])/(fr[pos]-fr[below]+tr[pos]-tr[below])
    return 100*(fr[below]+a*(fr[pos]-fr[below])),100*(1-np.interp(.01,fr,tr))


def main():
    items=manifest(); ids=[r['id'] for r in items];assert len(set(ids))==len(ids)
    feature={r['id']:{k:float(v) for k,v in r.items() if k!='id' and v!=''} for r in read('cached.csv')}
    for r in read('new-scores.csv'):
        assert r['column'] not in feature[r['id']]
        feature[r['id']][r['column']]=float(r['score'])
    z=[];qmap={r['id']:float(r['mos_raw']) for r in read('mos.csv')}
    for i in ids:
        row=feature[i]; base=[row[e+'/original'] for e in EXPERTS]
        z.append([-s for s in base]+[b-row[e+'/'+view] for view in VIEWS[1:] for e,b in zip(EXPERTS,base)])
    z=np.array(z);q=np.array([qmap[i] for i in ids])
    saved={r['id']:r for r in read('test-predictions.csv')+read('dev-predictions.csv')}
    assert set(saved)==set(ids) and all(int(saved[i]['label'])==r['label'] for i,r in zip(ids,items))
    reg=json.loads((RUN/'S/locked.json').read_text())
    cal=np.array([r['split']=='calibrate' and r['label']==0 for r in items])
    trials=read('candidates.csv'); log=read('epoch-selection.csv')
    for c in trials:
        hist=[l for l in log if (l['size'],l['seed'],l['arm'],float(l['lam']))==(c['size'],c['seed'],c['arm'],float(c['strength']))]
        best=min(hist,key=lambda l:(float(l['eer']),float(l['balanced_bce']),int(l['epoch'])))
        assert int(best['epoch'])==int(c['best_epoch'])
    for rec in reg['models']:
        arm=rec['arm'];tag=rec['tag']
        if arm=='A': value=z[:,1]
        else:
            st=reg['normalizers'][str(rec['size'])]
            fit=[j for j,r in enumerate(items) if r['split']=='fit' and (rec['size']==2 or r['domain']=='clean19')]
            np.testing.assert_allclose(z[fit].mean(0),st['mean'],atol=1e-13)
            np.testing.assert_allclose(z[fit].std(0),st['sd'],atol=1e-13)
            np.testing.assert_allclose([q[fit].mean(),q[fit].std()],[st['qmean'],st['qsd']],atol=1e-13)
            zz=(z-st['mean'])/st['sd'];qq=(q-st['qmean'])/st['qsd']
            pars=np.array(rec['theta']);p=z.shape[1]
            if arm=='B': b=pars[:-1];add=pars[-1]*qq
            else:
                zz=zz*expit(np.outer(qq,pars[:p])+pars[p:2*p]);b=pars[2*p:];add=0
            value=expit(zz@b[:-4].reshape(p,3))@b[-4:-1]+b[-1]+add
            eligible=[c for c in trials if int(c['seed'])==rec['seed'] and int(c['size'])==rec['size'] and
                      (arm==c['arm'] or (arm in ('D','E') and c['arm']=='C'))]
            win=min(eligible,key=lambda c:(float(c['sel_eer']),float(c['sel_bce']),int(c['best_epoch']),float(c['strength'])))
            assert float(win['strength'])==rec['strength'] and int(win['best_epoch'])==rec['best_epoch']
        stored=np.array([float(saved[i][tag]) for i in ids])
        np.testing.assert_allclose(value,stored,rtol=0,atol=2e-13)
        # Use original serialized scores for exact floating-point threshold boundaries.
        cuts=sorted(-stored[cal],reverse=True); tau=np.nextafter(cuts[len(cuts)//100],np.inf)
        assert tau==rec['threshold_spoof']
    points=read('per-instance.csv')
    tags={m['tag']:m for m in reg['models']}
    for r in points:
        rr=[s for s in saved.values() if (s['domain'],s['split'])==(r['domain'],r['split'])]
        y=np.array([int(s['label']) for s in rr]);s=np.array([float(x[r['tag']]) for x in rr])
        eer,fn1=roc(y,s)
        np.testing.assert_allclose([eer,fn1],[float(r['eer_pct']),float(r['roc_fnr1_pct'])],atol=2e-11)
        pred=(-s>=float(r['tau_spoof']));base=np.array([-float(row['A'])>=tags['A']['threshold_spoof'] for row in rr])
        for key,mask in dict(fp=(y==0)&pred,fn=(y==1)&~pred,corrected_fp=(y==0)&base&~pred,introduced_fp=(y==0)&~base&pred,
                             corrected_fn=(y==1)&~base&pred,introduced_fn=(y==1)&base&~pred).items():
            assert int(mask.sum())==int(r[key])
    diffs=read('paired-intervals.csv');checks=0
    # Re-create paired bootstrap with explicit repeated IDs and an independent ROC construction.
    # Check all main contrasts and the fixed-decision D-A contrast at full fit on all three domains.
    for domain in TESTS:
        rr=[s for s in read('test-predictions.csv') if s['domain']==domain]
        y=np.array([int(s['label']) for s in rr])
        _,g=np.unique([s['speaker'] for s in rr],return_inverse=True)
        bygroup=[np.flatnonzero(g==k) for k in np.unique(g)]
        keys=[k for k in tags if k=='A' or ('-g2-' in k and k[0] in 'CDE')]
        scores={k:np.array([float(s[k]) for s in rr]) for k in keys}
        draws=defaultdict(list);rng=np.random.default_rng(1717)
        for _ in range(1000):
            sample=np.concatenate([bygroup[k] for k in rng.choice(len(bygroup),len(bygroup))])
            yy=y[sample]
            if len(set(yy))<2:continue
            per=defaultdict(list)
            for k in keys:
                ss=scores[k][sample];pred=-ss>=tags[k]['threshold_spoof']
                e,t=roc(yy,ss); fp=100*pred[yy==0].mean();fn=100*(~pred[yy==1]).mean()
                per[k[0]].append([e,t,fp,fn,(fp+fn)/2])
            for k in 'CEA':
                draws[k].append(np.mean(per['D'],0)-np.mean(per[k],0))
        for k in 'CEA':
            ci=np.percentile(draws[k],[2.5,97.5],axis=0)
            for j,m in enumerate(['eer_pct','roc_fnr1_pct','fpr_pct','fnr_pct','balanced_error_pct']):
                r=next(v for v in diffs if v['size']=='2' and v['domain']==domain and v['contrast']=='D-'+k and v['metric']==m)
                np.testing.assert_allclose(ci[:,j],[float(r['lo']),float(r['hi'])],atol=1e-10);checks+=1
    counter=Counter()
    with gzip.open(RUN/'R/manifest.tsv.gz','rt') as f:
        for r in csv.DictReader(f,delimiter='\t'):counter[(r['dataset'],r['official_split'],r['label'])]+=1
    assert sum(v for (ds,_,_),v in counter.items() if ds=='2021_DF')==611829
    assert sum(v for (ds,sub,_),v in counter.items() if (ds,sub)==('2021_DF','eval'))==533928
    dump(RUN/'S/replay.json',dict(trials=len(trials),locked=len(tags),ids=len(ids),scores_checked=len(ids)*len(tags),
         per_instance_panels=len(points),independent_paired_intervals=checks,bootstrap_draws=1000,
         refitted_models=0,source='saved per-recording predictions, feature inputs, weights, development history and manifests',passed=True))
if __name__=='__main__':main()
