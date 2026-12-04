"""Frozen NISQA-TTS naturalness, using original audio and valid segment lengths."""
import argparse
import csv
import inspect
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from settings import *
import numpy as np
import torch
sys.path.insert(0,str(RUN/'upstream'))
import NISQA_lib as upstream


def main(stage,device):
    torch.set_num_threads(2)
    ck=torch.load(RUN/'upstream/nisqa_tts.tar',map_location='cpu',weights_only=True)
    cfg=ck['args']
    model=upstream.NISQA(**{k:v for k,v in cfg.items() if k in inspect.signature(upstream.NISQA).parameters})
    model.load_state_dict(ck['model_state_dict'],strict=True)
    model.to(device).eval().requires_grad_(False)
    def segments(r):
        a=upstream.get_librosa_melspec(r['audio'], sr=cfg['ms_sr'],n_fft=cfg['ms_n_fft'], hop_length=cfg['ms_hop_length'],
            win_length=cfg['ms_win_length'],n_mels=cfg['ms_n_mels'],fmax=cfg['ms_fmax'])
        x,n=upstream.segment_specs(r['audio'],a,cfg['ms_seg_length'],cfg['ms_seg_hop_length'])
        if n>cfg['ms_max_segments']:raise ValueError(r['id'])
        return x
    def predict(clips):
        x=torch.nn.utils.rnn.pad_sequence(clips,batch_first=True).to(device)
        n=torch.tensor([len(c) for c in clips]).to(device)
        return model(x,n).detach().cpu().numpy().ravel()
    allrows=manifest()
    pilot=[r for r in allrows if r['split']=='fit' and r['domain']=='vcc2018'][:128]
    dest=RUN/'S/mos.csv'
    if stage=='extra-r':
        allrows=[r for r in rows(PILOT/'development-audit.jsonl') if r['official_split']=='train']
        dest=RUN/'R/transfer-train-mos.csv'
    old={}
    if dest.exists():
        with dest.open() as f: old={r['id']:float(r['mos_raw']) for r in csv.DictReader(f)}
    if stage=='rest' and not (RUN/'logs/mos-profile.json').is_file():raise RuntimeError("profile first")
    todo=[r for r in (pilot if stage=='profile' else allrows) if r['id'] not in old]
    if not todo:return
    start=time.monotonic()
    batch_error=None
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=3) as pool, dest.open('a',newline='') as f:
        w=csv.writer(f)
        if not old:w.writerow(['id','mos_raw'])
        for lo in range(0,len(todo),6):
            batch=todo[lo:lo+6]; clips=list(pool.map(segments,batch))
            pred=predict(clips)
            if not np.isfinite(pred).all(): raise ValueError("nonfinite MOS")
            if lo==0:
                single=np.array([predict([c])[0] for c in clips])
                batch_error=float(abs(pred-single).max())
                np.testing.assert_allclose(pred,single,atol=3e-5,rtol=0)
            w.writerows((r['id'],repr(float(v))) for r,v in zip(batch,pred,strict=True)); f.flush()
    t=time.monotonic()-start
    info=dict(count=len(todo),elapsed=t,device=device,batch=6,single_max_abs=batch_error,bytes=dest.stat().st_size,
        peak_device_bytes=torch.cuda.max_memory_allocated(device) if device.startswith('cuda') else 0,
        estimate_2816_seconds=t*2816/len(todo),estimate_611829_seconds=t*611829/len(todo),
        model=cfg['name'],checkpoint_bytes=os.stat(RUN/'upstream/nisqa_tts.tar').st_size,ms_sr=cfg['ms_sr'],
        sr_policy='original native sample rate, mono, reflect pad in STFT, entire original, no MOS clipping')
    dump(RUN/f'logs/mos-{stage}.json',info);print(info,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['profile','rest','extra-r']);p.add_argument('--device',default='cpu')
    a=p.parse_args();main(a.stage,a.device)
