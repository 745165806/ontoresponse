"""Paper-score forward protocol; all inputs are raw MOS or bona fide probabilities."""

import os
import importlib.util
import sys
import numpy as np
from scipy.special import expit
from settings import *
sys.path.insert(0,str(RUN.parent))
import mos_group_gate as reference


def in_filter(raw):
    raw=np.asarray(raw,dtype=float)
    if not np.isfinite(raw).all():raise ValueError('nonfinite raw MOS')
    return (raw>=3)&(raw<=4)


def hard(raw, probability):
    raw=np.asarray(raw,dtype=float); prob=np.asarray(probability,dtype=float)
    if raw.shape!=prob.shape or not np.isfinite(raw).all() or not np.isfinite(prob).all() or np.any((prob<0)|(prob>1)):
        raise ValueError('expected raw MOS and bona fide probabilities')
    return np.where(raw<2.5,0.,np.where(raw>4.,1.,prob))


def paper_gate(params, scores, raw):
    if scores.shape[1]!=7 or not np.isfinite(scores).all() or np.any((scores<0)|(scores>1)):
        raise ValueError('seven bona fide probabilities required')
    prob=expit(reference.predict_logits(params,scores,raw))
    return prob,hard(raw,prob)


def verify():
    import torch,csv
    from ontoresponse.evaluation.metrics import _eer
    exact=np.array([2.49,2.5,3.,3.99,4.,4.01])
    np.testing.assert_array_equal(in_filter(exact),[0,0,1,1,1,0])
    np.testing.assert_array_equal(hard(exact,np.full(6,.37)),[0,.37,.37,.37,.37,1])
    np.testing.assert_array_equal(reference._group_penalty(np.array([2.,2.,-3.,-3.]),[0,0,1,1])[0],0.)
    rng=np.random.default_rng(1703); z=rng.uniform(size=(128,7));p=reference.initial_parameters(7);p[:14]=rng.normal(size=14)
    q=rng.uniform(1,5,128);prob,hval=paper_gate(p,z,q)
    expected=np.array([expit(expit((row*expit(m*p[:7]+p[7:14]))@p[14:35].reshape(7,3))@p[35:38]+p[38]) for row,m in zip(z,q)])
    np.testing.assert_allclose(prob,expected,atol=1e-14)
    assert np.all(hval[q>4]==1) and np.all(hval[q<2.5]==0)
    # Check score direction and ties without changing scores in the official DET implementation.
    src=Path(os.environ.get("ONTORESPONSE_DF_METRICS", "../SSL_Anti-spoofing/eval_metrics_DF.py"))
    f=importlib.util.spec_from_file_location('df_official',src);mod=importlib.util.module_from_spec(f);f.loader.exec_module(mod)
    y=np.array([0,0,1,1]);bon=np.array([.9,.9,.1,.1])
    assert mod.compute_eer(bon[y==0],bon[y==1])[0]==_eer(y,-bon)==0
    assert _eer(y,-np.ones(4))==.5
    # Check registered PyTorch partial sharing against the supplied reference on a real feature-width fixture.
    P=9; raw=rng.normal(size=(128,P));target=np.arange(128)%2;par=rng.normal(size=5*P+4)
    maxerr=0.
    for strength in (0.,.1,1.):
        for group in (GROUPS,WRONG):
            from train_s import Gate
            model=Gate(group,17,'C')
            with torch.no_grad():model.theta.copy_(torch.tensor(par))
            zz,qq,yy=map(torch.as_tensor,(raw,q,target.astype(float)))
            pred=model(zz,qq);loss=torch.nn.functional.binary_cross_entropy_with_logits(pred,yy)+strength*model.penalty()
            loss.backward();loss0,grad=reference.loss_and_gradient(par,raw,q,target,group,strength)
            np.testing.assert_allclose(pred.detach(),reference.predict_logits(par,raw,q),atol=1e-12)
            np.testing.assert_allclose(loss.item(),loss0,atol=1e-13)
            maxerr=max(maxerr,float(abs(model.theta.grad.numpy()-grad).max()))
    assert maxerr<1e-12
    dump(RUN/'R/numerics.json',dict(synthetic_rows=128,tested_paper_score_columns=7,hard_rule_boundaries='passed',filter='[3,4]',
        group_invariants='passed',max_torch_reference_gradient_abs=maxerr,official_perfect_eer=0.,official_tied_eer=float(mod.compute_eer(np.ones(2),np.ones(2))[0]),
        interpolated_tied_eer=.5,verified_software_only=True))
if __name__=='__main__':verify()
