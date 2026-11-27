"""Lock the paired experiment and admit its prespecified configurations on two isolated GPUs."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
from ontoresponse.common import atomic_json,read_jsonl
from .paired_data import RUN,M,BASE,OLD,STAGES,B2,SIX,prepare,batches,read
from .paired_fit import tag,parents,index_batches,ring_permutation,PANELS
from .followup_eval import manifest

ENTRY='scripts/paired_relation_run.py'
SCREEN=[('C',17,0.),('P',17,.1),('W',17,.1),('P',17,1.),('W',17,1.)]


def note(message):
    now=datetime.now().astimezone().isoformat(timespec='seconds')
    line=now+' '+message
    for p in (RUN/'STATUS.md',Path('STATUS.md')):
        with p.open('a') as f:f.write('\n'+line+'\n')
    print(line,flush=True)


def child(args,uuid=None,label=None):
    start=time.time();name=(label or '-'.join(args))+f'-{int(start)}'
    log=RUN/'logs'/(name+'.log')
    cmd=[sys.executable,'-u',ENTRY,*args]
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    actual=cmd
    if uuid:
        env['CUDA_VISIBLE_DEVICES']=uuid;actual=['env','CUDA_VISIBLE_DEVICES='+uuid,*cmd]
    with log.open('w') as f:code=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
    atomic_json(log.with_suffix('.execution.json'),dict(command=actual,started=start,finished=time.time(),seconds=time.time()-start,exit_code=code,log=str(log)))
    return code


def lock_protocol():
    if (RUN/'protocol.json').exists():return read(RUN/'protocol.json')
    p=read(RUN/'logs/profile.json');b=read(RUN/'budget.json');inv=read(M/'inventory.json')
    external=sum(v['size'] for v in read(M/'known-overlap.json')['sources'].values())
    ndev=inv['panels']['dev_seen']+inv['panels']['dev_held']+inv['source_splits']['dev']
    core=read(Path(read(BASE/'config.json')['parent'])/'smoke.json')
    eval_s=max(10800,1.3*(external+inv['panels']['audit_seen']+inv['panels']['audit_held']+2*inv['source_splits']['audit'])/2*
               (p['real_wave_dev_s']+9*(core['suffix16_s']+core['head16_s'])/16+.002))
    unit=p['full_steps']*(max(p['train_step_s'],p['decode_one_worker_step_s']/3)+.006)+16483*p['asv_cached_dev_s']+ndev*(p['real_wave_dev_s']+.002)+35
    remain=b['deadline']-time.time()
    epochs=5 if 6*5*unit*1.15+eval_s+1800<=remain else 3
    valid=3*epochs*unit*1.15+eval_s+1800<=remain
    original=parents()
    cfg=read(OLD/'config.json')
    pairs=read_jsonl(M/'fit-pairs.jsonl')
    checks=[]
    for seed in (17,29,43):
        for epoch in range(1,epochs+1):
            aa,ww=index_batches(pairs,seed,epoch)
            usable=0
            for i,w in enumerate(ww):
                src=[pairs[k]['source_id'] for k in w]
                assert len(set(src))==len(w) and len({(pairs[k]['generator_id'],pairs[k]['duration_bin'],pairs[k]['speaker']) for k in w})==1
                perm,keep=ring_permutation(len(w),seed,epoch,i)
                assert all(src[j]!=src[perm[j]] for j in np.flatnonzero(keep))
                usable+=int(keep.sum())
            assert len(np.unique(np.concatenate(ww)))==len(pairs) and len(np.unique(np.concatenate(aa)))==25380
            checks.append(dict(seed=seed,epoch=epoch,steps=len(ww),asv_exposures=sum(map(len,aa)),pair_exposures=sum(map(len,ww)),valid=usable))
    atomic_json(RUN/'logs/sampler-check.json',checks)
    protocol=dict(start=b['start'],deadline=b['deadline'],midterm=b['midterm'],locked_at=time.time(),hypothesis='Correct source matching improves utterance detection on the held vocoder versus same data and wrong matching.',
        metadata=str(M/'inventory.json'),pairs=str(M/'pairs.jsonl'),source_splits=str(M/'source-splits.jsonl'),overlap=str(M/'known-overlap.json'),
        source_split_rule='ascending BLAKE2b-64 of UTF8 17:canonical_id, then lexical ID; known parent-gradient LJ IDs forced train',
        family_split_rule='same rule on lowercase ASCII family names without punctuation; first dev, second audit; all MelGAN variants in one family',
        sources=inv['source_splits'],generators=inv['generator_roles'],historical_exposure=inv['exposure'],
        parents={s:dict(path=v,sha256=hashlib.sha256(Path(v).read_bytes()).hexdigest()) for s,v in original.items()},
        baseline_implementation='ordinary Detector(C), parent head plus original trained SSL backbone; all methods tune head + final two transformer blocks',
        expert=cfg['expert'],crop=cfg['crop'],wave_cropping='WaveFake training uses common start 0, min(real length, fake length,64600) then original repeat-padding. Single utterance dev/test uses own length and same start.',
        asv_fit=inv['asv_train'],clean19=inv['clean19'],external={r:str(manifest(r)) for r in SIX},
        shared_stats=[str(OLD/'stats.json'),str(Path(read(BASE/'config.json')['parent'])/'native/fit_stats.json')],
        cached_inputs='Only pre-last-two-block verified ASV prefixes and waveforms. WaveFake reads source audio, computes current SSL outputs online.',
        epochs=epochs,screen_admitted=valid,unit_epoch_estimate_s=unit,final_reserve_s=eval_s,report_reserve_s=1800,
        estimated_11_fit_wall_s=6*(epochs*unit*1.15+30),estimated_5_fit_wall_s=3*(epochs*unit*1.15+30),profile=str(RUN/'logs/profile.json'),
        seed17=SCREEN,confirm_seeds=[29,43],lambda_grid=[.1,1.],devices=read(BASE/'config.json')['devices'],batch=dict(asv=16,pairs=8,max_wave_micro=16),
        optimizer=dict(type='AdamW',head_lr=1e-4,ssl_last_two_lr=1e-6,wd=.0001,clip=5,formal_precision='FP32',head_dropout=.1),
        loss='0.5*mean(w_y*BCE_ASV)+0.5*(0.5*(mean BCE real+mean BCE fake)+lambda*mean valid softplus(real-fake)); w_y=N/(2*N_y), margin 0',
        wrong='fixed-point-free seeded logit permutations inside same WaveFake configuration, speaker and integer-second common-support bin; groups of 2 or 3; singleton has no P/W ranking; same two raw input streams',
        epoch_rule='both streams cover each ID, max batch count, cycle shorter stream in deterministic order',
        select='lowest mean of 3 panel EER in percentage points; ties lower equal-panel balanced BCE, then earlier epoch',
        shared_lambda='minimum (J(P)+J(W))/2 using selected epochs on seed17; exact tie 0.1',
        stop='for both lambdas J(P)>=J(C)-1e-6 and J(P)>=J(W)-1e-6 and dev-held EER(P)>=dev-held EER(C)-1e-6, all in percentage points',
        threshold='lowest feasible finite float64 cutoff, >=, equal-mass genuine clean ASV dev and unique WaveFake dev, mixed empirical FPR<=0.01',
        audit='single input, predeclared audit-held primary; 1000 paired source-level draws, seed17; both panel aggregates and per-generator summaries; no post-audit changes',
        external_scope='six full historical panels only after full 3-seed lock, plus common subset excluding known training LJ source/derivatives; S-native matched development threshold',
        budget=b,shuffling='PCG64 SeedSequence([seed,epoch,11/12]) waves/ASV and [seed,epoch,step,91] W; each group shared inputs and dropout initialization')
    atomic_json(RUN/'protocol.json',protocol)
    note(f'训练协议已锁定，每个配置 {epochs} 轮。实测估计每轮 {unit:.0f} 秒，最终评价预留 {eval_s/3600:.2f} 小时。')
    return protocol


def result(spec):
    f=RUN/'checkpoints'/tag(*spec)/'result.json'
    return read(f) if f.is_file() else None


def fit_block(specs):
    cfg=read(RUN/'protocol.json')
    pending=[s for s in specs if not result(s)]
    if not pending:return
    from queue import Queue,Empty
    q=Queue()
    for s in pending:q.put(s)
    errors=[]
    def worker(device):
        while True:
            try:s=q.get_nowait()
            except Empty:return
            if time.time()>cfg['deadline']-cfg['final_reserve_s']-cfg['report_reserve_s']:errors.append((s,'budget'));return
            mode,seed,lam=s
            code=child(['fit','--mode',mode,'--seed',str(seed),'--lam',str(lam)],device,label='fit-'+tag(*s))
            if code:errors.append((s,code));return
            note(f'{tag(*s)} 完成 {cfg["epochs"]} 轮，开发 J {result(s)["J"]:.5f}%。')
    with ThreadPoolExecutor(2) as pool:list(pool.map(worker,cfg['devices']))
    if errors:raise RuntimeError(f'fit block incomplete: {errors}')


def decide():
    file=RUN/'screen.json'
    if file.exists():return read(file)
    c,pa,wa,pb,wb=[result(s) for s in SCREEN]
    assert all((c,pa,wa,pb,wb))
    qa=(pa['J']+wa['J'])/2;qb=(pb['J']+wb['J'])/2
    lam=.1 if qa<=qb else 1.
    comparisons=[dict(lam=p['lam'],P_minus_C_J=p['J']-c['J'],P_minus_W_J=p['J']-w['J'],P_minus_C_devheld=p['dev_held_eer']-c['dev_held_eer']) for p,w in ((pa,wa),(pb,wb))]
    stop=all(all(v[k]>=-1e-6 for k in ('P_minus_C_J','P_minus_W_J','P_minus_C_devheld')) for v in comparisons)
    selection=dict(common_lambda=lam,Q={'0.1':qa,'1.0':qb},comparisons=comparisons,no_signal=stop,closed=time.time(),screen=[c,pa,wa,pb,wb],
                   P_best=min((pa,pb),key=lambda r:(r['J'],r['lam']))['tag'],W_best=min((wa,wb),key=lambda r:(r['J'],r['lam']))['tag'])
    atomic_json(file,selection);note(f'seed17 对称筛查完成，共同 λ={lam:g}，无信号停止条件={stop}。')
    return selection


def monitor(ended):
    b=read(RUN/'budget.json')
    while not ended.wait(30):
        if time.time()>=b['midterm'] and not (RUN/'MIDTERM.md').exists():
            done=[read(p) for p in (RUN/'checkpoints').glob('*/result.json')]
            (RUN/'MIDTERM.md').write_text('# 12 小时中期记录\n\n完成 '+str(len(done))+' 次拟合。已完成配置为 '+', '.join(r['tag'] for r in done)+'。当前进度见 checkpoints 各目录的 progress.json，原截止保持不变。\n')


def run():
    b=read(RUN/'budget.json')
    with (RUN/'logs/coordinator.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ended=threading.Event();watch=threading.Thread(target=monitor,args=(ended,),daemon=True);watch.start()
        try:
            prepare()
            if not (RUN/'logs/profile.json').exists():
                if child(['profile'],read(BASE/'config.json')['devices'][0]):raise RuntimeError('real-batch profile failed')
            cfg=lock_protocol()
            if not cfg['screen_admitted']:
                note('RESOURCE_BLOCKED：实测三轮基本筛查未满足原窗口。')
                from .paired_report import partial
                partial('RESOURCE_BLOCKED');return
            if not (RUN/'selected_models.json').exists():
                fit_block(SCREEN);decision=decide();lam=decision['common_lambda']
                if not decision['no_signal']:
                    extra=[(m,s,0. if m=='C' else lam) for s in (29,43) for m in ('C','P','W')]
                    pending=[s for s in extra if not result(s)]
                    unit=max(sum(v['seconds'] for v in read(Path(result(s)['history'])))/cfg['epochs'] for s in SCREEN)
                    need=math.ceil(len(pending)/2)*(cfg['epochs']*unit*1.10+45)+cfg['final_reserve_s']+1800
                    if pending and time.time()+need>b['deadline']:
                        note('完整后续种子块未获预算准入。')
                    else:fit_block(extra)
                from .paired_eval import lock
                lock()
            from .paired_eval import evaluate
            evaluate(child)
            if child(['report']):raise RuntimeError('report/replay failed')
        finally:ended.set();watch.join()
