"""Single training batch, one shared forward, pair-only derivatives, no optimizer step."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from acoustic_concept.paired_data import M, RUN, read
from acoustic_concept.paired_fit import (
    PairedWave, index_batches, input_check, live, model, pair_loader, rank_loss,
    read_jsonl, ring_permutation,
)

output = Path(__file__).with_suffix(".json")
if output.exists():
    raise SystemExit("The isolated check already has a result.")
uuid = os.environ["CUDA_VISIBLE_DEVICES"]
assert uuid in read(RUN / "protocol.json")["devices"]
apps = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-compute-apps=pid",
                                "--format=csv,noheader,nounits"], text=True)
assert not any(pid.strip().isdigit() and int(pid) != os.getpid() for pid in apps.splitlines())
assert torch.cuda.device_count() == 1
start = time.time()
seed, epoch, step = 17, 1, 0
head, ssl, optimizer, front, stats, cfg, device = model(seed)
pairs = read_jsonl(M / "fit-pairs.jsonl")
_, batches = index_batches(pairs, seed, epoch)
indices = batches[step]
input_check(pairs, indices)
batch = next(iter(pair_loader(PairedWave(pairs, cfg["crop"]), [indices], workers=0)))
row_index, a, b, lengths = batch
assert np.array_equal(row_index.numpy(), indices)
perm, valid = ring_permutation(len(indices), seed, epoch, step)
assert valid.all() and np.all(perm != np.arange(len(indices)))
groups = [list(head.parameters()), list(ssl.last[0].parameters()), list(ssl.last[1].parameters())]
params = sum(groups, [])
assert {id(p) for p in params} == {id(p) for group in optimizer.param_groups for p in group["params"]}
head.train()
all_params = list(ssl.model.parameters()) + list(head.parameters())
versions = [p._version for p in all_params]
logits = live(torch.cat([a,b]).to(device), torch.cat([lengths,lengths]).to(device), head, ssl, front, stats)
sr, sf = logits.float().chunk(2)
result = {}
for mode in ("P", "W"):
    loss = rank_loss(sr, sf, perm, valid, mode)
    dr, df, *grads = torch.autograd.grad(loss, [sr,sf,*params], retain_graph=mode=="P", allow_unused=True)
    assert (dr>0).all() and (df<0).all()
    norms = {}
    offset = 0
    for name, group in zip(("detection_head", "penultimate_ssl_block", "last_ssl_block"), groups):
        g = [x.detach().norm() for x in grads[offset:offset+len(group)] if x is not None]
        norm = torch.stack(g).norm().item()
        assert np.isfinite(norm) and norm>0
        norms[name] = norm
        offset += len(group)
    result[mode] = dict(loss=loss.item(), parameter_gradient_l2=norms,
                        real_logit_gradient_l2=dr.norm().item(), fake_logit_gradient_l2=df.norm().item())
del grads
assert [p._version for p in all_params] == versions and all(p.grad is None for p in all_params)
record = dict(started=start, finished=time.time(), command=[sys.executable, "-B", __file__], device=uuid,
              input="first seed17 epoch1 fit batch; no dev/audit inputs", pairs=len(indices), forward_calls=1,
              training_batches=1, optimizer_steps=0, written_checkpoints=0, checked_parameter_versions=len(versions),
              seed=seed, shared_valid_mask=valid.tolist(), wrong_real_indices=perm.tolist(), results=result)
output.write_text(json.dumps(record,indent=2)+"\n")
print(json.dumps(result),flush=True)
