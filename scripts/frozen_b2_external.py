"""Score the registered frozen B2 controls on the three previously evaluated sources."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from ontology_followup_run import RUN as BASE, OLD, read, save
from acoustic_concept.stages_heads import RUN as STAGES, build, detector_input, score
from acoustic_concept.followup_eval import EXTERNAL, manifest, score_ranges
from acoustic_concept.dual_train import load_stats
from acoustic_concept.experiment import setup
from acoustic_concept.frontends import Acoustic, SpeechFrames
from ontoresponse.common import read_jsonl

RUN = Path('reports/frozen-b2-cross-source/run-20261127-095923')
MODES = ('C3-continue', 'B2-ID', 'B2-Rich', 'B2-Rel', 'B2-Shuffle')
SEEDS = (17, 29, 43)
SIZES = dict(cosg=1797, wavefake=121083, tiny=12470)
DIRECT = ('C3-continue', 'B2-Rich', 'B2-Shuffle', 'B2-ID')


def register():
    if (RUN/'locked_models.json').exists():
        if read(RUN/'locked_models.json')['instances'] != read(RUN/'selected_models.json')['instances']:
            raise ValueError('inconsistent local model registries')
        return
    first = read(BASE/'config.json')
    stages = read(STAGES/'config.json')
    assert Path(stages['stage1']) == BASE and first['crop'] == stages['crop'] == read(OLD/'config.json')['crop']
    assert stages['expert'] == read(OLD/'config.json')['expert']
    previous = read(BASE/'selected_models.json')
    full = read(STAGES/'locked_models.json')
    assert full['evaluation_started'] and full['instances'] == read(STAGES/'selected_models.json')['instances']
    old = [dict(r, previous=True) for r in previous['instances']]
    assert old == [r for r in full['instances'] if r['previous']]
    control = [r for r in full['instances'] if r['mode'] in MODES and not r['previous']]
    assert len(old) == 40 and len(control) == 15
    assert {(r['mode'],r['seed']) for r in control} == {(m,s) for m in MODES for s in SEEDS}
    for r in old + control:
        t = r['threshold']
        assert t['comparison'] == '>=' and t['threshold_space'] == 'raw_logit' and t['score_dtype'] == 'float64'
        assert np.isfinite(t['tau']) and Path(r['checkpoint']).is_file()
    for r in control:
        state = torch.load(r['checkpoint'], map_location='cpu', weights_only=False)
        assert (state['mode'],state['seed'],state['parent']) == (r['mode'],r['seed'],r['parent'])
        assert state['best']['epoch'] == r['epoch'] and state['best']['j'] == r['j']
    native = Path(first['parent'])/'native/fit_stats.json'
    assert read(native) == first['margin_stats']
    assert previous['native_scaling'] == {'mean':read(native)['mean'],'scale':read(native)['std']}
    inventory = {}
    for role,n in SIZES.items():
        rows = read_jsonl(manifest(role))
        ids = [r['id'] for r in rows]
        assert len(rows)==len(set(ids))==n, (role,len(rows),len(set(ids)),n)
        prior = BASE/'predictions'/role/'scores.npz'
        with np.load(prior) as z:
            assert np.array_equal(z['ids'],ids) and np.array_equal(z['labels'],[r['label'] for r in rows])
            assert list(z['tags']) == [r['tag'] for r in old] and np.isfinite(z['scores']).all()
            assert z['scores'].dtype == np.float64
        inventory[role] = dict(manifest=str(manifest(role)), n=n, real=sum(r['label']==0 for r in rows),
                               spoof=sum(r['label']==1 for r in rows), existing_scores=str(prior))
    cfg = dict(title='冻结 B2 的扩展跨来源验证', sources=inventory, original_configs=[str(BASE/'config.json'),str(STAGES/'config.json')],
               original_registries=[str(BASE/'selected_models.json'),str(STAGES/'locked_models.json')],
               extractor=stages['expert'], crop=stages['crop'], decoder=first['decoding']['external'],
               stats=dict(acoustic=str(OLD/'stats.json'),acoustic_partition='fit',native_margin=str(native)),
               cache='Only the 40 prior score columns are saved on these sources. SSL frames and required acoustic inputs are not persisted for them.',
               training=0, harmonic_extraction=0, seeds=SEEDS, modes=MODES, sources_viewed_previously=True,
               primary_references=DIRECT[:3], secondary_reference=DIRECT[3], macro='equal sources within seed, then equal seeds',
               direction='higher raw logit means spoof', devices=stages['devices'])
    save(RUN/'config.json',cfg)
    registry=dict(instances=old+control,locked_at=time.time(),selection='All five registered families and all three original seeds; pre-existing development thresholds.')
    save(RUN/'selected_models.json',registry)
    save(RUN/'locked_models.json',registry)
    print('Registered',len(old),'existing and',len(control),'new columns.',SIZES,flush=True)


class FrozenScorer:
    def __init__(self, entries, cfg, device):
        self.device = device
        self.stats = load_stats(device)
        self.encoder = SpeechFrames(cfg['expert'],cfg['crop'],device)
        self.encoder.set_adapt(False)
        self.front = Acoustic().eval().to(device)
        self.heads = {}
        for r in entries:
            head,parent = build(r['mode'],r['seed'],device)
            assert parent == r['parent']
            state = torch.load(r['checkpoint'],map_location='cpu',weights_only=False)
            head.load_state_dict(state['head'],strict=True)
            self.heads[r['tag']] = head.eval()
        self.native_check = None

    @torch.inference_mode()
    def scores(self, inputs, tags):
        wave,length,rank = (v.to(self.device) for v in inputs)
        frames,margin,_ = self.encoder.original(wave)
        if self.native_check is not None:
            path,expected = self.native_check
            self.native_check = None
            if len(margin)==len(expected):
                delta = float(np.abs(margin.double().cpu().numpy()-expected).max())
                save(path,dict(n=len(expected),max_absolute_difference=delta,comparison='same-role original S-native, same contiguous batch',tolerance=1e-4))
                if delta>1e-4:
                    raise ValueError(f'frozen margin differs from archived input protocol: {delta}')
        common = detector_input(wave,length,frames.half().float(),margin,self.front,self.stats)
        outputs = [score(self.heads[tag],common,rank,self.stats)[0] for tag in tags]
        return torch.stack(outputs,1).double().cpu().numpy()


def worker(shard):
    cfg = read(RUN/'config.json')
    uuid = os.environ.get('CUDA_VISIBLE_DEVICES')
    if uuid != cfg['devices'][shard]:
        raise ValueError('set the registered single GPU for this shard')
    other = subprocess.check_output(['nvidia-smi','-i',uuid,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    if any(s.strip().isdigit() and int(s)!=os.getpid() for s in other.splitlines()):
        raise RuntimeError('registered GPU is occupied')
    if torch.cuda.device_count()!=1:
        raise RuntimeError('requires exactly one visible GPU')
    spec,device = setup(OLD)
    reg = read(RUN/'locked_models.json')['instances']
    new = [r for r in reg if not r['previous']]
    scorer = FrozenScorer(new,spec,device)
    for role,n in SIZES.items():
        out = RUN/'predictions'/role
        if (out/f'part-{shard}.npz').exists():
            continue
        with np.load(BASE/'predictions'/role/'scores.npz') as z:
            start = (min(n,16*math.ceil(n/32)) if shard else 0)
            marker = out/f'progress-{shard}.json'
            begin = read(marker)['count'] if marker.exists() else 0
            end = n if shard else min(n,16*math.ceil(n/32))
            a = start+begin
            expected = z['scores'][a:min(a+16,end),list(z['tags']).index('S-native')]
            scorer.native_check = (RUN/'logs'/f'native-{role}-{shard}.json',expected) if len(expected) else None
        score_ranges(shard,[role],new,scorer,spec,RUN)
        print(role,'completed shard',shard,flush=True)


def merge_all():
    from acoustic_concept.stages_eval import merge
    for role in EXTERNAL:
        dest = RUN/'predictions'/role
        if not all((dest/f'part-{k}.npz').exists() for k in (0,1)):
            raise RuntimeError(f'{role}: both complete prediction shards are required')
        merge(role,RUN,BASE,BASE)


def evaluate():
    register()
    logs=RUN/'logs'
    logs.mkdir(exist_ok=True)
    def launch(shard):
        if all((RUN/'predictions'/r/f'part-{shard}.npz').exists() for r in EXTERNAL):
            return 0
        uuid=read(RUN/'config.json')['devices'][shard]
        command=[sys.executable,'-u','scripts/frozen_b2_external.py','score','--shard',str(shard)]
        t=time.time()
        stem=f'score-{shard}-{int(t)}'
        with (logs/(stem+'.log')).open('w') as out:
            result=subprocess.run(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
                                  stdout=out,stderr=subprocess.STDOUT)
        save(logs/(stem+'.execution.json'),dict(command=['env','CUDA_VISIBLE_DEVICES='+uuid,*command],started=t,
                                                seconds=time.time()-t,exit_code=result.returncode))
        return result.returncode
    with (logs/'evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ThreadPoolExecutor(2) as pool: codes=list(pool.map(launch,(0,1)))
        if any(codes):raise RuntimeError(f'shard exit codes: {codes}; see {logs}')
        merge_all()


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['register','score','evaluate','merge','report'])
    p.add_argument('--shard',type=int,choices=(0,1))
    args = p.parse_args()
    if args.stage=='register':
        register()
    elif args.stage=='score':
        if args.shard is None:p.error('score requires --shard')
        (RUN/'logs').mkdir(exist_ok=True,parents=True)
        with (RUN/'logs'/f'worker-{args.shard}.lock').open('a') as fp:
            fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
            worker(args.shard)
    elif args.stage=='evaluate':
        evaluate()
    elif args.stage=='merge':
        merge_all()
    else:
        from acoustic_concept.frozen_b2_report import report
        report()
