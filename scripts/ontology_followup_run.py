"""Two-GPU follow-up to the locked dual-track experiment."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RUN = Path('reports/ontology-followup/run-20261126-161813')
PARENT = Path('reports/ontology-dual-track/run-20261125-night')
OLD = Path('reports/acoustic-concept-full/run-20261125-094936')
SEEDS = (17, 29, 43)
MODES = ('C', 'A-Ont', 'B-ID', 'B-Attr', 'B-Rel')


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    from ontoresponse.common import atomic_json
    atomic_json(path, value)


def training_spec(mode, seed):
    core = read(PARENT / 'core-selected.json')
    src = core[f'{"A-Ont" if mode == "A-Mean" else mode}-{seed}']
    return dict(mode=mode, seed=seed, phase='core' if mode=='A-Mean' else 'ft',
                **{k:src[k] for k in ('lr','alpha','la','lr_rel')})


def gpu_setup():
    import torch
    from acoustic_concept.experiment import setup
    import subprocess
    uuid=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if uuid not in read(RUN/'config.json')['devices']:
        raise RuntimeError('GPU is outside the registered pair')
    end=read(RUN/'budget.json')['deadline']-1800
    while True:
        apps=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
        other=[int(p) for p in apps.split() if p.isdigit() and int(p)!=os.getpid()]
        if not other:break
        if time.time()+30>=end:raise TimeoutError('registered GPU is occupied')
        print('Waiting for registered GPU to be free',uuid,flush=True);time.sleep(30)
    if torch.cuda.device_count()!=1:
        raise RuntimeError('worker requires exactly one preselected visible GPU')
    torch.cuda.set_device(0)
    cfg,device=setup(OLD)
    a=torch.arange(4,device=device)
    assert a.square().sum().item()==14
    torch.cuda.synchronize()
    return cfg,device


def constants():
    import numpy as np
    import torch
    from acoustic_concept.dual_inputs import membership, support
    from acoustic_concept.frontends import Acoustic,HOP,WIN
    from acoustic_concept.dual_train import load_stats
    _, device=gpu_setup()
    stats=load_stats(device)
    front=Acoustic().to(device)
    src=OLD/'cache/fit'
    wave=np.load(src/'wave.npy',mmap_mode='r')
    lengths=np.load(src/'length.npy')
    assert len(lengths)==len(wave)==25380
    alpha=training_spec('A-Mean',17)['alpha']
    assert all(training_spec('A-Mean',s)['alpha']==alpha for s in SEEDS)
    sums=torch.zeros(3,device=device,dtype=torch.float64)
    counts=torch.zeros(3,device=device,dtype=torch.int64)
    with torch.no_grad():
        for i in range(0,len(wave),64):
            obs,masks=front(torch.from_numpy(wave[i:i+64].copy()).to(device),torch.as_tensor(lengths[i:i+64],device=device))
            q=support(obs,masks)
            grid=membership(torch.arange(masks[0].shape[1],device=device)*HOP+(WIN-1)/2)
            valid=torch.stack([(m[:,None]&grid).any(-1) for m in masks],1)
            for j,k in enumerate(('static','dynamic')):
                valid[:,j] &= stats[k]['active'].any()
            counts+=valid.sum((0,2))
            sums+=(q.pow(alpha).double()*valid).sum((0,2))
    val=(sums/counts).tolist()
    assert all(0<x<=1 for x in val)
    save(RUN/'mean_prior.json',dict(role='fit',n=len(wave),alpha=alpha,views=['LFCC','dynamic','phase'],nodes=counts.tolist(),values=val))


def ft_check():
    import numpy as np
    import torch
    from acoustic_concept import dual_train as dt
    from acoustic_concept.frontends import Acoustic,SpeechFrames
    from acoustic_concept.dual_inputs import support
    cfg,device=gpu_setup()
    ssl=SpeechFrames(cfg['expert'],cfg['crop'],device)
    ssl.set_adapt(True)
    d=dt.NativeSplit('fit','ft',device)
    stats=dt.load_stats(device)
    head=dt.new_head('C',17,0.,device)
    parent=read(PARENT/'core-selected.json')['C-17']['checkpoint']
    head.load_state_dict(torch.load(parent,map_location='cpu',weights_only=False)['head'])
    ids=np.r_[np.flatnonzero(d.labels==0)[:8],np.flatnonzero(d.labels==1)[:8]]
    front=Acoustic().to(device)
    obs,masks=front(d.batch(d.wave,ids),d.length[ids])
    h,margin=ssl.suffix(d.batch(d.prefix,ids))
    pars=[next(layer.parameters()) for layer in ssl.last]
    mg=torch.autograd.grad(margin.mean(),pars,retain_graph=True)
    u=(margin-stats['margin']['mean'])/stats['margin']['scale']
    score=head(u,h,d.length[ids],obs,masks,support(obs,masks),d.ranks[ids],stats)[0]
    loss=torch.nn.functional.binary_cross_entropy_with_logits(score,d.target[ids])
    allowed={id(p) for p in ssl.last.parameters()}
    assert all(p.requires_grad==(id(p) in allowed) for p in ssl.model.parameters())
    groups=dt.grouping(head,1e-4,1e-4)+dt.grouping(ssl.last,1e-6,1e-4)
    opt=torch.optim.AdamW(groups)
    monitored=pars+[head.readout[-1].weight]
    before=[p.detach().clone() for p in monitored]
    frozen=[(p,p._version) for p in ssl.model.parameters() if not p.requires_grad]
    loss.backward()
    grads=[float(p.grad.norm()) for p in monitored]
    torch.nn.utils.clip_grad_norm_([p for g in groups for p in g['params']],5,error_if_nonfinite=True)
    opt.step()
    delta=[float((p-b).abs().max()) for p,b in zip(monitored,before)]
    margin_grad=[float(g.norm()) for g in mg]
    assert all(np.isfinite(v) and v>0 for v in grads+delta+margin_grad)
    assert all(p._version==ver and p.grad is None for p,ver in frozen)
    save(RUN/'logs/ft-check.json',dict(gpu=os.environ['CUDA_VISIBLE_DEVICES'],logical=str(device),n=len(ids),margin_gradient=margin_grad,gradient=grads,max_update=delta,frozen_unchanged=len(frozen),formal_steps=0))


def fit(mode,seed):
    from acoustic_concept import dual_train as dt
    gpu_setup()
    if (RUN/'selected_models.json').exists(): raise RuntimeError('registry closed')
    s=training_spec(mode,seed)
    dt.worker_init(s['phase'],0)
    dt.WORK['run']=RUN
    if mode=='A-Mean':
        import torch
        a=dt.new_head(mode,seed,s['alpha'],'cpu')
        ref=dt.new_head('A-Ont',seed,s['alpha'],'cpu')
        assert all(torch.equal(a.state_dict()[k],v) for k,v in ref.state_dict().items())
    dt.fit_safe(s)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['constants','ft-check','fit','train','lock','score','evaluate','report','all'])
    p.add_argument('--mode',choices=('A-Mean',)+MODES)
    p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--shard',type=int,choices=(0,1))
    p.add_argument('--roles',nargs='+')
    args=p.parse_args()
    if args.stage=='fit' and (args.mode is None or args.seed is None):p.error('fit requires --mode and --seed')
    if args.stage=='score' and (args.shard is None or not args.roles):p.error('score requires --shard and --roles')
    now=time.time()
    limits=read(RUN/'budget.json')
    if args.stage in ('constants','ft-check','fit','train','score','evaluate','all') and now>=limits['deadline']-limits['report_seconds']:
        raise SystemExit('Original evaluation window ended. Use report to recompute existing scores.')
    if args.stage in ('fit','train','constants','ft-check') and now>=limits['deadline']-limits['report_seconds']-limits['min_eval_seconds']:
        raise SystemExit('Training window ended; original final evaluation reserve is in effect.')
    if args.stage=='constants': constants()
    elif args.stage=='ft-check': ft_check()
    elif args.stage=='fit': fit(args.mode,args.seed)
    elif args.stage=='score':
        from acoustic_concept.followup_eval import score
        score(args.shard,args.roles)
    else:
        from acoustic_concept.followup_schedule import run
        run(args.stage)
