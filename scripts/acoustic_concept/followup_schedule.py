"""Budgeted fresh single-device processes and development-only registry."""
import concurrent.futures
import json
import math
import os
from pathlib import Path
import queue
import shlex
import subprocess
import sys
import time

from ontology_followup_run import RUN, PARENT, OLD, SEEDS, MODES, read, save

ENTRY='scripts/ontology_followup_run.py'


def note(msg):
    (RUN/'STATUS.md').write_text(msg+'\n')
    with Path('STATUS.md').open('a') as f: f.write('\n扩展验证 · '+msg+'\n')
    print(msg,flush=True)


def child(device,name,args):
    out=RUN/'logs'
    cmd=[sys.executable,'-u',ENTRY,*args]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    start=time.time()
    with (out/(name+'.log')).open('a') as f:
        proc=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
    row=dict(command=shlex.join(['env','CUDA_VISIBLE_DEVICES='+device,*cmd]),started=start,seconds=time.time()-start,exit_code=proc.returncode)
    save(out/(name+'.execution.json'),row)
    return row


def run_jobs(jobs,devices):
    q=queue.Queue()
    for item in jobs:q.put(item)
    def worker(dev):
        while True:
            try: name,args=q.get_nowait()
            except queue.Empty:return
            if (RUN/'logs'/(name+'.execution.json')).exists() and read(RUN/'logs'/(name+'.execution.json'))['exit_code']==0:continue
            res=child(dev,name,args)
            if res['exit_code']:
                # Different fresh physical GPU, once; retry after the ordinary jobs finish.
                print(name,'failed',res,flush=True)
    with concurrent.futures.ThreadPoolExecutor(len(devices)) as pool:
        list(pool.map(worker,devices))
    for name,args in jobs:
        rec=read(RUN/'logs'/(name+'.execution.json'))
        if rec['exit_code'] and not (RUN/'logs'/(name+'-retry.execution.json')).exists():
            other=next((d for d in devices if d not in rec['command']),devices[0])
            child(other,name+'-retry',args)


def result_list():
    return [read(p) for p in sorted((RUN/'checkpoints').glob('*/result.json'))]


def admit(seed,devices):
    cfg=read(RUN/'budget.json')
    old=read(PARENT/'smoke.json')
    actual=result_list()
    n=sum(r['phase']=='ft' for r in actual)+5
    core=sum(r['phase']=='core' for r in actual)
    # Split long domains into ID ranges. Native and acoustic front are shared.
    counts=read(RUN/'data_inventory/planning.json')
    new=sum(counts.values())
    def unit(heads,ft):
        return old['original16_s']+(heads+ft)*old['head16_s']+ft*old['suffix16_s']+.02
    eval_sec=(253590*unit(core,n)+new*unit(21+core,n))/(16*len(devices))+180
    prior=[r['seconds']/5 for r in actual if r['phase']=='ft']
    ft_epoch=max(prior) if prior else read(PARENT/'config.json')['ft_epoch_estimate_s']
    train_sec=math.ceil(5/len(devices))*(5*ft_epoch+90)
    now=time.time()
    reserve=max(10800,1.3*eval_sec)
    row=dict(seed=seed,time=now,training_remaining_s=train_sec,eval_s=eval_sec,eval_reserved_s=reserve,report_s=1800,planned_external=counts,
             deadline=cfg['deadline'],admitted=now+1.2*train_sec+reserve+1800<=cfg['deadline'])
    save(RUN/f'admission-{seed}.json',row)
    return row['admitted']


def train():
    if (RUN/'selected_models.json').exists():return
    devs=read(RUN/'config.json')['devices']
    if not (RUN/'mean_prior.json').exists():
        res=child(devs[0],'constants-recover',['constants'])
        if res['exit_code']: raise RuntimeError('A-Mean constants failed')
    def job(mode,s):return (f'{mode}-{s}', ['fit','--mode',mode,'--seed',str(s)])
    run_jobs([job('A-Mean',s) for s in SEEDS],devs)
    note(f'A-Mean 已完成 {len(result_list())} 次拟合。')
    if not (RUN/'logs/ft-check.json').is_file():
        if time.time()<read(RUN/'budget.json')['start']+2700:
            child(devs[0],'ft-check-retry',['ft-check'])
        if not (RUN/'logs/ft-check.json').is_file():
            note('FT BLOCKED：真实 batch 梯度检查失败。');return
    for seed in SEEDS:
        path=RUN/f'admission-{seed}.json'
        if not (read(path)['admitted'] if path.exists() else admit(seed,devs)): break
        run_jobs([job(mode,seed) for mode in MODES],devs)
        note(f'已执行 FT seed {seed} 种子块，当前共有 {len(result_list())} 次完整新增拟合。')


def lock():
    import numpy as np
    from ontoresponse.common import read_jsonl
    from acoustic_concept.training import metrics
    from acoustic_concept.evaluation import threshold
    dest=RUN/'selected_models.json'
    if dest.exists():return
    parent=read(PARENT/'selected_models.json')
    items=[dict(r,previous=True) for r in parent['instances'] if r['tag']!='S-legacy']
    assert len(items)==22
    rows=read_jsonl(OLD/'manifests/dev19.jsonl')
    y=np.array([r['label'] for r in rows])
    vy=np.array([r['label'] for r in read_jsonl(OLD/'manifests/dev_vcc.jsonl')])
    excluded=set(read(OLD/'manifests/overlap.json')['dev19']['matched_ids'])
    keep=np.array([r['id'] not in excluded for r in rows])
    assert keep.sum()==16483 and (keep&(y==0)).sum()==1505
    for r in result_list():
        hist=read(Path(r['history']))
        assert len(hist)==(5 if r['phase']=='ft' else 10) and all(x['unique_fit']==25380 for x in hist)
        assert min(hist,key=lambda x:(x['j'],x['tie_bce'],x['epoch']))['epoch']==r['epoch']
        z=np.load(Path(r['checkpoint']).with_name('dev.npz'))
        s=z['dev19'].astype('float64');v=z['dev_vcc'].astype('float64')
        assert (len(s),len(v))==(24844,2468)
        clean=metrics(y[keep],s[keep]);vcc=metrics(vy,v)
        assert r['j']==.5*(clean['eer']+vcc['eer'])
        t=dict(threshold_space='raw_logit',role='dev19_no_known_overlap',**threshold(s[keep],y[keep]))
        assert t['dev_n_real']==1505 and t['k']==15
        check=json.loads(json.dumps(t))
        assert (s[keep&(y==0)]>=np.float64(check['tau'])).mean()==t['actual_dev_fpr']
        tag=f"{r['mode']}-{r['seed']}"+('-FT' if r['phase']=='ft' else '')
        items.append(dict(**r,tag=tag,previous=False,threshold=t))
    save(dest,dict(instances=items,parent=str(PARENT/'selected_models.json'),locked_at=time.time(),selection=parent['selection'],native_scaling=parent['native_scaling']))


def run(stage):
    if stage in ('train','all'):train()
    if stage in ('lock','all'):lock()
    if stage in ('evaluate','all'):
        from acoustic_concept.followup_eval import evaluate
        evaluate()
    if stage in ('report','all'):
        from acoustic_concept.followup_report import report
        report()
