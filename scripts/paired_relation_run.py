"""Single-GPU workers and resumable entry for the source-pair relation experiment."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from acoustic_concept.paired_data import RUN,BASE,read


def isolated():
    uuid=os.environ.get('CUDA_VISIBLE_DEVICES')
    if uuid not in read(BASE/'config.json')['devices']:raise RuntimeError('worker requires a registered single GPU UUID')
    while True:
        pids=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
        if not any(s.strip().isdigit() and int(s)!=os.getpid() for s in pids.splitlines()):break
        if time.time()>read(RUN/'budget.json')['deadline']-1800:raise TimeoutError('registered GPU occupied')
        time.sleep(10)
    import torch
    if torch.cuda.device_count()!=1:raise RuntimeError('worker must see exactly one GPU')
    torch.cuda.set_device(0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','profile','all','fit','score','report'])
    p.add_argument('--resume',action='store_true')
    p.add_argument('--mode',choices=['C','P','W']);p.add_argument('--seed',type=int,choices=[17,29,43])
    p.add_argument('--lam',type=float,choices=[0.,.1,1.]);p.add_argument('--shard',type=int,choices=[0,1])
    p.add_argument('--scope',choices=['audit','external'])
    a=p.parse_args()
    if a.stage=='prepare':
        from acoustic_concept.paired_data import prepare
        prepare()
    elif a.stage=='profile':
        isolated()
        from acoustic_concept.paired_fit import profile
        profile()
    elif a.stage=='fit':
        isolated()
        from acoustic_concept.paired_fit import fit
        fit(a.mode,a.seed,a.lam)
    elif a.stage=='score':
        isolated()
        from acoustic_concept.paired_eval import score_shard
        score_shard(a.scope,a.shard)
    elif a.stage=='report':
        from acoustic_concept.paired_report import report
        report()
    else:
        from acoustic_concept.paired_schedule import run
        run()
