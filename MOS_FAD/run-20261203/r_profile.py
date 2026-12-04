"""Resource timing only for one available SSL backbone, no saved detector scores."""

import os
import time
import torch
from transformers import WavLMModel
from settings import *
from ontoresponse.data.audio import read_audio


def run(device):
    torch.set_num_threads(2)
    path=Path(os.environ.get("ONTORESPONSE_WAVLM_ROOT", "../pretrained-model/wavlm"))
    torch.manual_seed(17)
    m=WavLMModel.from_pretrained(path,local_files_only=True).to(device)
    h=torch.nn.Linear(m.config.hidden_size,1).to(device)
    # Whole real segment, at most 64600 samples; use varying length at batch 1 without repeated padding.
    sel=[r for r in manifest() if r['split']=='fit' and r['domain']=='clean19']
    rr=[r for label in (0,1) for r in [x for x in sel if x['label']==label][:64]]
    waves=[torch.from_numpy(read_audio(r['audio'])[:64600]).view(1,-1).to(device) for r in rr]
    report={}
    for mode in ('eval','gradient_cost'):
        m.train(mode=='gradient_cost')
        h.train(mode=='gradient_cost')
        torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device);t=time.monotonic()
        for x,r in zip(waves,rr):
            with torch.set_grad_enabled(mode=='gradient_cost'):
                y=h(m(x).last_hidden_state.mean(1)).squeeze(1)
                if mode=='gradient_cost':
                    loss=torch.nn.functional.binary_cross_entropy_with_logits(y,torch.full_like(y,1-r['label']))
                    loss.backward();m.zero_grad(set_to_none=True);h.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        report[mode]=dict(seconds=time.monotonic()-t,peak_bytes=torch.cuda.max_memory_allocated(device))
    dump(RUN/'R/resource-profile.json',dict(model='local WavLM Base+ generic, no MOS/FAD head available',
         device=device,records=128,unique_ids=len(set(r['id'] for r in rr)),batch_size=1,
         real_samples=sum(x.numel() for x in waves),new_scores_saved=0,updates=0,output_bytes_per_float64_scalar=8,measurements=report))
if __name__=='__main__':
    import sys
    run(sys.argv[1])
