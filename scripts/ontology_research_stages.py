"""Entries for the sequential stages 1--3 follow-up. The original clock survives resume."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import queue
import shlex
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from acoustic_concept.stages_schema import RUN,PARENT
PREVIOUS=Path('reports/ontology-followup/run-20261126-161813')
OLD=Path('reports/acoustic-concept-full/run-20261125-094936')
ENTRY='scripts/ontology_research_stages.py'
SEEDS=(17,29,43)
B2=('B2-ID','B2-Small','B2-Rich','B2-Rel','B2-Shuffle')
A4=('C4','A4-Ont','A4-Mean','A4-Wrong')
B3=('B3-ID','B3-Attr','B3-Rel','B3-Shuffle')


def read(path):return json.loads(Path(path).read_text())


def save(path,data):
    from ontoresponse.common import atomic_json
    atomic_json(path,data)


def note(message):
    now=datetime.now().astimezone().isoformat(timespec='seconds')
    line=now+' '+message
    for p in (RUN/'STATUS.md',Path('STATUS.md')):
        with p.open('a') as out:out.write('\n'+line+'\n')
    print(line,flush=True)


def completed():return [read(f) for f in sorted((RUN/'checkpoints').glob('*/result.json'))]


def initialize():
    if (RUN/'config.json').is_file():return
    from acoustic_concept.stages_schema import package
    schema=package()
    registry=read(PREVIOUS/'selected_models.json')['instances']
    import csv
    with (PREVIOUS/'fit_runs.csv').open() as fp:fits=list(csv.DictReader(fp))
    assert len(fits)==18 and all(r['status']=='COMPLETE' for r in fits)
    assert len(registry)==40 and all((Path(r['checkpoint']).is_file()) for r in registry)
    for row in fits:
        h=read(row['history']);count=10 if row['mode']=='A-Mean' else 5
        assert len(h)==count and all(x['unique_fit']==25380 and x['domains']['dev19']['n']==24844 and x['domains']['dev_vcc']['n']==2468 for x in h)
    parent=read(PARENT/'core-selected.json')
    assert len(parent)==21 and len(list((PARENT/'checkpoints').glob('core-*/result.json')))==28
    save(RUN/'data_inventory/stage1-reuse.json',dict(instances=registry,fit_runs=str(PREVIOUS/'fit_runs.csv'),
         fits_reused=18,total_epochs=105,original_candidates=28,original_epochs=280,dev_check=str(PREVIOUS/'logs/development-lock-check.json'),
         scores=str(PREVIOUS/'predictions'),compatible=True))
    old=read(PREVIOUS/'config.json')
    counts={'fit':25380,'dev19':24844,'dev_vcc':2468,'check_vcc':2398,'history19':71237,'history21la':148176,'history_itw':31779}
    sources={}
    for role,n in counts.items():
        file=OLD/'manifests'/f'{role}.jsonl'
        with file.open() as f:assert sum(1 for x in f if x.strip())==n
        sources[role]={'manifest':str(file),'n':n,'role':'fit' if role=='fit' else 'development' if role.startswith('dev') else 'historical evaluation'}
    save(RUN/'data_inventory/manifests.json',sources)
    save(RUN/'config.json',dict(devices=old['devices'],crop=old['crop'],expert=read(OLD/'config.json')['expert'],seeds=SEEDS,epochs=10,
         ssl='frozen, no new backbone; upstream pretraining overlap unknown',parent=str(PARENT),stage1=str(PREVIOUS),
         schema=str(RUN/'schemas/schema.json'),lambda_a=schema['lambda_a'],lambda_r=schema['lambda_r'],
         selection='J = mean clean dev19 and VCC2018 EER; ties by mean balanced BCE, then earlier epoch. Fractions internally, percentage points in report.',
         clip=5,weight_decay=.0001,dropout=.1,fit_order='PCG64 SeedSequence([seed,epoch]), full coverage',
         score_space='raw_logit',threshold='float64 nextafter at clean dev19 1% FPR',training_audio='ASVspoof2019 LA train, no external evaluation sources'))
    note('步骤1 COMPLETE，三次 A-Mean 与十五次末两层适配配置、输入和训练曲线匹配，直接复用。')


def admission(label,modes,seeds):
    dst=RUN/'logs'/f'admission-{label}.json'
    if dst.is_file() and read(dst)['admitted']:return True
    budget=read(RUN/'budget.json');done=completed()
    pending=[(m,s) for s in seeds for m in modes if not (RUN/'checkpoints'/f'{m}-{s}'/'result.json').exists()]
    previous=read(PARENT/'core-selected.json')
    epoch=max([previous['B-Rel-17']['seconds']/10]+[r['seconds']/10 for r in done])
    remaining=(10*max(epoch*1.6,20)+35)*((len(pending)+1)//2)
    benchmark=read(RUN/'logs/h-pyin-benchmark.json')
    n_h=0
    for role,n in {'fit':25380,'dev19':24844,'dev_vcc':2468,'check_vcc':2398,'history19':71237,'history21la':148176,'history_itw':31779}.items():
        if any(m.startswith(('C4','A4-')) for m in modes) or any(r['mode'].startswith(('C4','A4-')) for r in done):
            path=RUN/'harmonic'/role/'progress.json'
            n_h+=max(0,n-(read(path)['count'] if path.exists() else 0))
    smoke=read(PARENT/'smoke.json')
    # Input forward plus all heads, both cards partition every historical list.
    group_count=len(done)+len(pending)
    future=300+253590/32*(smoke['original16_s']+group_count*smoke['head16_s']+.02)+n_h*benchmark['seconds_per_clip']
    now=time.time()
    occupied=int(subprocess.check_output(['du','-sb',str(RUN)],text=True).split()[0])
    previous_attempts=len(list((RUN/'logs').glob('fit-*.execution.json')))
    room=previous_attempts+len(pending)<=72
    ok=room and now+1.2*remaining+max(10800,1.3*future)+1800<=budget['deadline'] and occupied<budget['disk_limit'] and shutil.disk_usage(RUN).free>=budget['min_free']
    save(dst,dict(label=label,wall=now,deadline=budget['deadline'],pending=pending,admitted=ok,prior_finished_process_attempts=previous_attempts,formal_attempt_limit=72,
                  remaining_train_seconds=remaining,estimated_all_final_seconds=future,remaining_H_rows=n_h,
                  eval_reserved=max(10800,1.3*future),time_guard=1.2,report_reserved=1800,observed_disk_bytes=occupied))
    return ok


def child(gpu,cmd,name):
    logdir=RUN/'logs'
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMBA_NUM_THREADS='1',
             NUMBA_CACHE_DIR='/tmp/ontoresponse-stages123-numba')
    t=time.time()
    base=name
    i=1
    while (logdir/(name+'.execution.json')).exists():
        i+=1;name=base+f'-attempt{i}'
    argv=[sys.executable,'-u',ENTRY,*cmd]
    with (logdir/(name+'.log')).open('a') as fp:code=subprocess.run(argv,env=env,stdout=fp,stderr=subprocess.STDOUT).returncode
    save(logdir/(name+'.execution.json'),dict(command=shlex.join(['env','CUDA_VISIBLE_DEVICES='+gpu,*argv]),started=t,seconds=time.time()-t,exit_code=code))
    return code


def run_block(label,modes,seed):
    if (RUN/'locked_models.json').exists():raise RuntimeError('evaluation already registered')
    if all((RUN/'checkpoints'/f'{m}-{seed}'/'result.json').exists() for m in modes):return
    if not admission(label,modes,[seed]):
        note(label+' 未获预算准入。');return
    q=queue.Queue()
    for mode in modes:
        if not (RUN/'checkpoints'/f'{mode}-{seed}'/'result.json').is_file():q.put(mode)
    def worker(gpu):
        while not q.empty():
            try:mode=q.get_nowait()
            except queue.Empty:return
            name=f'fit-{mode}-{seed}'
            code=child(gpu,['fit','--mode',mode,'--seed',str(seed)],name)
            if code:print('failed',name,code,flush=True)
    with ThreadPoolExecutor(2) as pool:list(pool.map(worker,read(RUN/'config.json')['devices']))
    n=sum((RUN/'checkpoints'/f'{m}-{seed}'/'result.json').is_file() for m in modes)
    note(f'{label} 完整拟合 {n}/{len(modes)}。')


def gpu_guard():
    cfg=read(RUN/'config.json')
    gpu=os.environ.get('CUDA_VISIBLE_DEVICES')
    if gpu not in cfg['devices']:raise RuntimeError('set exactly one registered GPU UUID')
    while True:
        pids=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
        if not any(s.strip().isdigit() and int(s)!=os.getpid() for s in pids.splitlines()):break
        if time.time()>read(RUN/'budget.json')['deadline']-1800:raise TimeoutError('occupied GPU')
        time.sleep(15)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',nargs='?',choices=['init','fit','check','block','lock','evaluate','report','all','midterm','score','stopa-cache','h-stats'])
    p.add_argument('--stage',choices=['all','step1','attributes','harmonic','component','evaluate','report'])
    p.add_argument('--resume',action='store_true',help='require the registered run and its original budget')
    p.add_argument('--run-dir',type=Path,default=RUN,help='registered output directory for this research run')
    p.add_argument('--time-limit-hours',type=float,help='verify the immutable wall-clock limit on resume')
    p.add_argument('--max-fits',type=int,help='verify the registered formal-attempt ceiling')
    p.add_argument('--role', choices=('history19','history21la','check_vcc','history_itw'))
    p.add_argument('--mode');p.add_argument('--seed',type=int,choices=SEEDS,default=17)
    p.add_argument('--family',choices=['B2','A4','B3','C3','C3B2']);p.add_argument('--shard',type=int,choices=(0,1))
    a=p.parse_args()
    if a.action and a.stage:p.error('select either a positional action or --stage')
    if a.run_dir.resolve()!=RUN.resolve():p.error('use the registered directory '+str(RUN))
    if a.resume and not (RUN/'budget.json').is_file():p.error('registered budget missing')
    budget=read(RUN/'budget.json')
    if a.time_limit_hours is not None and a.time_limit_hours!=(budget['deadline']-budget['start'])/3600:p.error('resume must retain original wall limit')
    if a.max_fits is not None and a.max_fits!=budget.get('max_fits',72):p.error('resume must retain original fit ceiling')
    a.action=a.action or {'step1':'init'}.get(a.stage,a.stage)
    if a.action is None:p.error('choose an action or --stage')
    if a.action in ('attributes','component','harmonic'):
        if (RUN/'locked_models.json').exists():p.error('development stages closed at model lock')
        initialize()
        if a.action=='component':
            from acoustic_concept.stages_stopa import make_pool
            if not (RUN/'data_inventory/stopa.json').exists():make_pool()
            if not (RUN/'stopa-cache/done.json').exists():
                if child(read(RUN/'config.json')['devices'][0],['stopa-cache'],'stopa-native'):raise SystemExit(1)
        if a.action=='harmonic':
            from acoustic_concept.stages_schedule import cpu_h
            from acoustic_concept.stages_harmonic import fit_stats,document_layout
            if cpu_h(['fit','dev19','dev_vcc']):raise SystemExit(1)
            fit_stats()
            for role in ('fit','dev19','dev_vcc'):document_layout(role)
            if child(read(RUN/'config.json')['devices'][0],['check','--mode','A4-Ont'],'check-A4'):raise SystemExit(1)
        modes={'attributes':('C3-continue',*B2),'component':B3,'harmonic':('C3-continue',*A4)}[a.action]
        for seed in SEEDS:run_block(a.action+'-'+str(seed),modes,seed)
    elif a.action=='init':initialize()
    elif a.action in ('fit','check'):
        gpu_guard()
        from acoustic_concept.stages_train import fit
        fit(a.mode,a.seed,a.action=='check')
    elif a.action=='stopa-cache':
        gpu_guard()
        from acoustic_concept.stages_stopa import cache
        cache()
    elif a.action=='h-stats':
        from acoustic_concept.stages_harmonic import fit_stats
        fit_stats()
    elif a.action=='block':
        modes={'B2':B2,'A4':A4,'B3':B3,'C3':('C3-continue',),'C3B2':('C3-continue',*B2)}[a.family]
        run_block(f'{a.family}-{a.seed}',modes,a.seed)
    else:
        from acoustic_concept.stages_schedule import dispatch
        dispatch(a)
