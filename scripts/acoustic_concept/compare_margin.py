"""Match archived scores to native batch policies on 16 fixed inputs without labels."""
import argparse
import json
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import torch

from ontoresponse.common import atomic_json, read_jsonl
from ontoresponse.experts.base import FrozenExpert


def compare_prefix(cfg, out):
    from scripts.acoustic_exploration.df_vcc_original import cached_hidden
    from .frontends import SpeechFrames
    root=out/"cache/dev_vcc"
    rows=read_jsonl(out/"manifests/dev_vcc.jsonl")
    prefix=np.load(root/"prefix.npy",mmap_mode="r")
    archive=np.load(root/"margin.npy").astype(np.float64)
    speech=SpeechFrames(cfg["expert"],cfg["crop"],torch.device("cuda",torch.cuda.current_device()))
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    current=[]
    with torch.no_grad():
        for start in range(0,len(rows),16):
            batch=torch.from_numpy(np.array(prefix[start:start+16])).cuda()
            _,score=speech.suffix(batch)
            current.extend(score.cpu().tolist())
        error=np.abs(np.asarray(current)-archive)
        i=int(error.argmax());row=rows[i]
        wave=torch.from_numpy(np.array(np.load(root/"wave.npy",mmap_mode="r")[i])).cuda()
        hidden,w,b,cache=cached_hidden([row],cfg["expert"],cfg["crop"])
        archived_head=None
        if row["id"] in hidden:
            raw=torch.nn.functional.linear(torch.from_numpy(hidden[row["id"]]),w,b)
            archived_head=float(raw[speech.spoof]-raw[speech.real])
        native={}
        for count in [1,3,16]:
            for tf32 in [False,True]:
                torch.backends.cudnn.allow_tf32=tf32
                h,_=speech.expert._run(wave.repeat(count,1))
                raw=torch.nn.functional.linear(h[0].cpu(),w,b)
                native[f'batch{count}_tf32{tf32}']=float(raw[speech.spoof]-raw[speech.real])
    prepared=json.loads((root/"progress.json").read_text())
    if not np.isclose(error.max(),prepared['margin_difference_max'],rtol=0,atol=2e-5):
        raise RuntimeError("Frozen prefix replay failed to reproduce the preparation discrepancy")
    return dict(n=len(rows),quantiles_abs={str(p):float(np.percentile(error,p)) for p in [0,50,90,95,99,100]},
                count_abs_greater={str(t):int((error>t).sum()) for t in [.01,.1,1.]},
                max_case=dict(id=row["id"],archive=float(archive[i]),current=current[i],tta_stored_hidden_readout=archived_head,
                              tta_cache=cache,native=native),scope="development only; numeric replay; no labels, fitting or selection")


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--role",choices=("fit","dev_vcc"),default="fit")
    parser.add_argument("--check-prefix", action="store_true")
    args = parser.parse_args()
    out = args.run
    cfg = json.loads((out/"config.json").read_text())
    if args.check_prefix:
        start=time.monotonic()
        result=compare_prefix(cfg,out)
        atomic_json(out/"execution/dev-vcc-prefix-check.json",dict(result,exit_code=0,elapsed_s=time.monotonic()-start,
                    command=shlex.join([sys.executable,"-m","scripts.acoustic_concept.compare_margin",*sys.argv[1:]])))
        print(result,flush=True)
        return
    rows = read_jsonl(out/"manifests"/(args.role+".jsonl"))[:16]
    root = out/"cache"/args.role
    if json.loads((root/"progress.json").read_text())["count"] < len(rows):
        raise ValueError("Uncommitted fit cache")
    def first(name):
        return np.array(np.load(root/(name+".npy"),mmap_mode="r")[:len(rows)])
    wave=torch.from_numpy(first("wave")).cuda()
    archive=first("margin").astype(np.float64)
    model=FrozenExpert(cfg["expert"],cfg["crop"],torch.device("cuda",torch.cuda.current_device()))
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    results={}
    started=time.monotonic()
    for tf32 in (False,True):
        torch.backends.cudnn.allow_tf32=tf32
        for batch in (1,16):
            values=[]
            for x in wave.split(batch):
                _,raw=model._run(x)
                values.extend((raw[:,model.spec["spoof_index"]]-raw[:,model.spec["bonafide_index"]]).cpu().tolist())
            difference=np.abs(np.asarray(values)-archive)
            results[f"cudnn_tf32_{tf32}_batch_{batch}"]=dict(scores=values,max_abs=float(difference.max()),
                mean_abs=float(difference.mean()),exact=int((difference==0).sum()))
    if args.role=="dev_vcc":
        # The archived TTA bridge forwarded three views per ID, then read view 0
        # with the CPU output head. Repeat the original to check that native
        # batch shape without introducing a new acoustic intervention.
        torch.backends.cudnn.allow_tf32=False
        weights=model.model.out_layer.weight.detach().cpu()
        bias=model.model.out_layer.bias.detach().cpu()
        values=[]
        for row in wave:
            hidden,_=model._run(row.repeat(3,1))
            raw=torch.nn.functional.linear(hidden[0].cpu(),weights,bias)
            values.append(float(raw[model.spec["spoof_index"]]-raw[model.spec["bonafide_index"]]))
        difference=np.abs(np.asarray(values)-archive)
        results["cudnn_tf32_False_batch_3_cpu_head"]=dict(scores=values,max_abs=float(difference.max()),
            mean_abs=float(difference.mean()),exact=int((difference==0).sum()))
    model.close()
    print({key:(r["max_abs"],r["mean_abs"],r["exact"]) for key,r in results.items()},flush=True)
    name="margin-check.json" if args.role=="fit" else "margin-check-"+args.role+".json"
    atomic_json(out/"execution"/name,dict(command=shlex.join([sys.executable,"-m","scripts.acoustic_concept.compare_margin",*sys.argv[1:]]),
        device=torch.cuda.get_device_name(),torch_version=torch.__version__,elapsed_s=time.monotonic()-started,
        ids=[r["id"] for r in rows],archive=archive.tolist(),policies=results,scope=f"first 16 {args.role} IDs; no model selection or update",exit_code=0))


if __name__=="__main__":
    main()
