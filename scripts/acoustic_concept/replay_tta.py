"""Replay one archived development margin in its original TTA worker environment."""
import argparse
import json
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import torch


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    out=args.run
    ref=json.loads((out/"execution/dev-vcc-prefix-check.json").read_text())["max_case"]
    dataset=Path(ref["tta_cache"])
    bundle_dir=dataset.parent/"frozen"
    bundle=json.loads((bundle_dir/"bundle.json").read_text())
    tta_root=bundle_dir.parents[2]
    sys.path.insert(0,str(tta_root/"workers"))
    from baseline_bridge import _apply_numerical_mode
    from author_training import build_author_model,load_audio
    job=json.loads((dataset.with_suffix(".shards")/"shard-00000-of-00001.job.json").read_text())
    _apply_numerical_mode(job["numerical_mode"])
    manifest=out/"manifests/dev_vcc.jsonl"
    i,row=next((i,r) for i,r in enumerate(map(json.loads,manifest.open())) if r["id"]==ref["id"])
    x=load_audio(row["audio"])
    cached=np.load(out/"cache/dev_vcc/wave.npy",mmap_mode="r")[i]
    wave=torch.from_numpy(x).to('cuda')
    started=time.monotonic()
    frozen=torch.load(str(bundle_dir/bundle['detector_state_ref']),map_location='cpu',mmap=True)
    construction=dict(source_job=dict(model_id=bundle["model_id"],initialization=bundle["initialization"]),execution=dict(architecture=frozen["architecture"]))
    adapter,_=build_author_model(construction,torch.device('cuda'))
    adapter.model.load_state_dict(frozen["model_state"],strict=True)
    del frozen
    adapter.model.eval()
    cls=bundle["class_index_map"]
    w=adapter.model.out_layer.weight.detach().cpu()
    b=adapter.model.out_layer.bias.detach().cpu()
    values={}
    with torch.no_grad():
        for n in [1,3,16]:
            hidden,_=adapter.forward(wave.repeat(n,1),freq_aug=False)
            raw=torch.nn.functional.linear(hidden[0].cpu(),w,b)
            values[f'batch{n}']=float(raw[cls['spoof']]-raw[cls['bonafide']])
    result=dict(id=row['id'],checkpoint=bundle['checkpoint_ref'],audio=row['audio'],archive=ref['archive'],
                worker_scores=values,identical_waveform=bool(np.array_equal(x,cached)),max_waveform_difference=float(np.max(np.abs(x-cached))),
                torch_version=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
                scope="one unlabelled development discrepancy; unchanged checkpoint; original waveform repeated; zero updates",
                command=shlex.join([sys.executable,*sys.argv]),exit_code=0,elapsed_s=time.monotonic()-started)
    print(result,flush=True)
    (out/"execution/tta-worker-replay.json").write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=="__main__":
    main()
