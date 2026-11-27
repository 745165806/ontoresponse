"""Budgeted family blocks, development-only decisions, and common historical evaluation."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from ontology_research_stages import (RUN,OLD,PREVIOUS,SEEDS,B2,A4,B3,read,save,note,
                                      completed,initialize,admission,run_block,child,gpu_guard)

HIST=('check_vcc','history19','history21la','history_itw')


def checkpoint(mode,seed):
    p=RUN/'checkpoints'/f'{mode}-{seed}'/'result.json'
    return read(p) if p.exists() else None


def midterm(reason='12 小时中期'):
    b=read(RUN/'budget.json');now=time.time()
    done=completed()
    lines=['# 前三步研究中期记录','',f'{reason}。实际已用 {(now-b["start"])/3600:.2f} 小时，剩余 {max(0,b["deadline"]-now)/3600:.2f} 小时。',
           '',f'步骤 1 复用 18 个完整拟合。新完成 {len(done)} 个拟合、{sum(v["epochs"] for v in done)} 个完整 epoch。','',
           '| 组 | 已完成种子 |','|---|---|']
    for mode in dict.fromkeys(['C3-continue',*B2,*A4,*B3]+[r['mode'] for r in done]):
        seeds=[str(r['seed']) for r in done if r['mode']==mode]
        lines.append('| '+mode+' | '+(', '.join(seeds) or '待完成')+' |')
    lines+=['','STOPA 的实际职责和范围见 data_inventory/stopa.json。恢复沿用原预算和当前保存的 epoch。','',
            '```sh','python -u scripts/ontology_research_stages.py all','```']
    (RUN/'MIDTERM.md').write_text('\n'.join(lines)+'\n')
    if now>=b['midterm']:save(RUN/'logs/midterm.execution.json',dict(finished=now,exit_code=0))


def watch(event):
    while not event.wait(30):
        if time.time()>=read(RUN/'budget.json')['midterm'] and not (RUN/'logs/midterm.execution.json').exists():
            midterm()


def decide(record):
    p=RUN/'research_decisions.jsonl'
    old=[json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    if any(v.get('id')==record['id'] for v in old):return next(v for v in old if v['id']==record['id'])
    row=dict(time=time.time(),**record)
    with p.open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    return row


def explore():
    core=['C3-continue',*B2,*A4,*B3]
    locked=[m for m in core if any(checkpoint(m,s) for s in SEEDS)]
    def j(m):return checkpoint(m,17)['j']
    hypotheses=[]
    def screen(key,conditions,candidates,refs,observation,change):
        active=all(checkpoint(x,17) for x in conditions)
        if active:
            evidence,reason=observation()
            hypotheses.append((key,candidates,refs,evidence,reason))
            decide(dict(id=key+'-register',kind='prespecified development response',observation=reason,
                        mechanism=change,main_change=change,direct_controls=refs,candidates=candidates,seed=17,train_epochs=10,
                        parent='same C-best as core, original order and fixed optimizer',screen_fits=len(candidates) if evidence else 0,
                        evaluation_burden_per_promoted_instance=253590,trigger=bool(evidence),
                        stop='No extension unless seed17 J improves against every registered direct benchmark; at most one family extends to 29/43.'))
    def b_observe():
        hist=read(Path(checkpoint('B2-Rel',17)['history']))
        anchors=sum(sum(e['auxiliary_counts'][1]) for e in hist)
        base={'correct J':j('B2-Rel'),'rich J':j('B2-Rich'),'id J':j('B2-ID'),'eligible_anchors':anchors,
              'mean_relation_loss':sum(e['train_losses'][2] for e in hist)/len(hist)}
        return anchors>0 and j('B2-Rel')>min(j('B2-Rich'),j('B2-ID')),base
    def a_observe():
        h=read(RUN/'harmonic/stats.json')
        ev={'H mean valid support':h['mean_prior'][3],'phase_mean_support':h['mean_prior'][2],
            'ontology J':j('A4-Ont'),'plain J':j('C4'),'mean J':j('A4-Mean'),'wrong J':j('A4-Wrong')}
        return min(h['mean_prior'])<.5 and j('A4-Ont')>min(j(m) for m in ('C4','A4-Mean','A4-Wrong')),ev
    screen('A-soft',('A4-Ont','A4-Mean','A4-Wrong','C4'),['A4-Soft','A4-Soft-Mean','A4-Soft-Wrong'],
           ['A4-Ont','C4','A4-Soft-Mean','A4-Soft-Wrong'],a_observe,'One fixed floor of 0.25 on the explicit valid prior; matched mean and wrong priors.')
    screen('B-weak',('B2-Rel','B2-Rich','B2-ID','B2-Shuffle'),['B2-Rel-Weak','B2-Shuffle-Weak'],
           ['B2-Rel','B2-ID','B2-Rich','B2-Shuffle-Weak'],b_observe,'Set relation coefficient to one quarter for both correct and shuffled, sharing the unchanged exact Rich/ID controls.')
    eligible=[]
    for key,candidates,refs,trigger,reason in hypotheses:
        if not trigger:continue
        run_block(key+'-screen',candidates,17)
        if all(checkpoint(m,17) for m in candidates+refs):
            strength=min(j(r)-j(candidates[0]) for r in refs)
            decide(dict(id=key+'-screen-outcome',minimum_paired_J_gain=strength,winner=candidates[0],constraints=refs,passed=strength>0))
            if strength>0:eligible.append((strength,key,candidates))
    if eligible:
        _,key,chosen=max(eligible)
        for s in (29,43):run_block(key+'-'+str(s),chosen,s)
        locked.extend(chosen)
        decide(dict(id='promote',selected=key,rule='Largest positive minimum seed17 development gain; its matched controls accompany all repetitions.'))
    else:decide(dict(id='promote',selected=None,rule='No qualifying matched improvement in development; exploration closed.'))
    save(RUN/'research-selection.json',dict(locked_families=locked,closed=time.time(),basis='fixed clean dev19 and VCC2018 only'))


def cpu_h(roles):
    env=dict(os.environ,NUMBA_CACHE_DIR='/tmp/ontoresponse-stages123-numba',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMBA_NUM_THREADS='1')
    cmd=[sys.executable,'-u','scripts/acoustic_concept/stages_harmonic.py','extract',*roles]
    name='h-'+'-'.join(roles);t=time.time()
    with (RUN/'logs'/(name+'.log')).open('a') as out:code=subprocess.run(cmd,env=env,stdout=out,stderr=subprocess.STDOUT).returncode
    save(RUN/'logs'/(name+'.execution.json'),dict(command=cmd,exit_code=code,started=t,seconds=time.time()-t))
    return code


def train_rest():
    from .stages_harmonic import document_layout,fit_stats
    devices=read(RUN/'config.json')['devices']
    b=read(RUN/'budget.json')
    # The separately launched extraction can finish while B continues. On resume
    # with a stale progress file the same fixed set is resumed in place.
    roles=['fit','dev19','dev_vcc']
    running=(RUN/'harmonic/fit/progress.json')
    last=max([p.stat().st_mtime for p in (RUN/'harmonic').glob('*/progress.json')]+[0])
    hpool=ThreadPoolExecutor(1);hjob=None
    if not all((RUN/'harmonic'/r/'done.json').is_file() for r in roles) and time.time()-last>120:
        hjob=hpool.submit(cpu_h,roles)
    for s in SEEDS:
        run_block(f'C3B2-{s}',('C3-continue',*B2),s)
        if s==17 and (RUN/'data_inventory/stopa.json').is_file() and not (RUN/'stopa-cache/done.json').is_file():
            child(devices[0],['stopa-cache'],'stopa-native')
        if (RUN/'stopa-cache/done.json').is_file():run_block(f'B3-{s}',B3,s)
        if all((RUN/'harmonic'/r/'done.json').is_file() for r in roles):
            if not (RUN/'harmonic/stats.json').exists():fit_stats()
            for r in roles:document_layout(r)
            if not (RUN/'logs/check-A4-Ont.json').exists():
                if child(devices[0],['check','--mode','A4-Ont'],'check-A4')!=0:raise RuntimeError('H validation failed')
            for ss in SEEDS[:SEEDS.index(s)+1]:run_block(f'A4-{ss}',A4,ss)
    while time.time()<b['deadline']-b['min_eval_seconds']-b['report_seconds'] and not all((RUN/'harmonic'/r/'done.json').is_file() for r in roles):
        last=max([p.stat().st_mtime for p in (RUN/'harmonic').glob('*/progress.json')]+[0])
        if hjob is None and time.time()-last>120:hjob=hpool.submit(cpu_h,roles)
        if hjob is not None and hjob.done() and hjob.result():break
        time.sleep(30)
    hpool.shutdown()
    if all((RUN/'harmonic'/r/'done.json').is_file() for r in roles):
        if not (RUN/'harmonic/stats.json').is_file():fit_stats()
        for r in roles:document_layout(r)
        if not (RUN/'logs/check-A4-Ont.json').is_file():
            if child(devices[0],['check','--mode','A4-Ont'],'check-A4')!=0:raise RuntimeError('H validation failed')
        for s in SEEDS:run_block(f'A4-{s}',A4,s)
    if not (RUN/'research-selection.json').exists():explore()


def evaluate():
    from .stages_eval import merge
    from .stages_harmonic import document_layout
    from .stages_train import with_h
    registry=read(RUN/'locked_models.json')['instances']
    needs_h=any(not r['previous'] and with_h(r['mode']) for r in registry)
    devices=read(RUN/'config.json')['devices'];budget=read(RUN/'budget.json')
    pool=ThreadPoolExecutor(1)
    job=pool.submit(cpu_h,list(HIST)) if needs_h and not all((RUN/'harmonic'/r/'done.json').exists() for r in HIST) else None
    for role in HIST:
        folder=RUN/'predictions'/role
        if (folder/'scores.npz').is_file():continue
        if needs_h:
            while not (RUN/'harmonic'/role/'done.json').is_file() and time.time()<budget['deadline']-1800:
                if job and job.done() and job.result()!=0:raise RuntimeError('H historical extraction failed')
                time.sleep(20)
            if not (RUN/'harmonic'/role/'done.json').is_file():continue
            document_layout(role)
        def worker(k):
            args=['score','--role',role,'--shard',str(k)]
            code=child(devices[k],args,f'score-{role}-{k}')
            if code and time.time()<budget['deadline']-1800:child(devices[k],args,f'score-{role}-{k}-retry')
        with ThreadPoolExecutor(2) as gpu_pool:list(gpu_pool.map(worker,(0,1)))
        merge(role);note(f'{role} 共同评分 {read(folder/"coverage.json")["common"]}/{read(folder/"coverage.json")["planned"]}。')
    pool.shutdown()


def dispatch(a):
    from .stages_eval import lock,score_role
    if a.action=='midterm':midterm('执行中阶段记录');return
    if a.action=='score':
        gpu_guard();score_role(a.role,a.shard);return
    if a.action=='lock':lock();return
    if a.action=='evaluate':evaluate();return
    if a.action=='report':
        from .stages_report import report
        report();return
    if a.action!='all':raise ValueError(a.action)
    initialize()
    with (RUN/'logs/coordinator.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ended=threading.Event();monitor=threading.Thread(target=watch,args=(ended,),daemon=True);monitor.start()
        try:
            if not (RUN/'locked_models.json').exists():
                train_rest();lock();note('开发探索结束，已锁定全部候选及阈值。')
                if not (RUN/'MIDTERM.md').exists():midterm('训练完成、开启历史复测时的阶段记录')
            evaluate()
            from .stages_report import report
            report()
        finally:ended.set();monitor.join()
