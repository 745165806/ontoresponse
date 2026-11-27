"""Match the original TTA worker's input to the shared project waveform before reusing its margin."""
import contextlib
import os
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

TTA = Path(os.environ.get('ONTORESPONSE_TTA_ROOT', '../TTA'))
INTERPRETER = os.environ.get('ONTORESPONSE_TTA_PYTHON', sys.executable)
PILOT = Path('reports/acoustic-response-v2/df-vcc-original-pilot-20261122/coverage.jsonl')
SAMPLES = 64600


def worker(out):
    # The binary pipe carries only waveforms and raw float32 scores. Third-party
    # model loading may print to stdout, so redirect it separately.
    import torch
    sys.path.insert(0, str(TTA / 'workers'))
    from baseline_bridge import _apply_numerical_mode
    from author_training import build_author_model, load_audio
    stream_in, stream_out = sys.stdin.buffer, sys.stdout.buffer
    adapter = None
    with contextlib.redirect_stdout(sys.stderr), torch.no_grad():
        for line in stream_in:
            command, path = json.loads(line)
            if command == 'decode':
                result = load_audio(path).astype('<f4', copy=False)
            elif command == 'score':
                x = np.frombuffer(stream_in.read(SAMPLES * 4), dtype='<f4').copy()
                if x.size != SAMPLES:
                    raise EOFError('Incomplete corrected waveform')
                if adapter is None:
                    root = TTA / 'outputs_v2/ssl_aasist'
                    bundle = json.loads((root/'frozen/bundle.json').read_text())
                    assert Path(bundle['checkpoint_ref']).samefile(json.loads((out/'config.json').read_text())['expert']['checkpoint'])
                    job = json.loads((root/'cache-target-asv2021_df_eval.shards/shard-00000-of-00001.job.json').read_text())
                    _apply_numerical_mode(job['numerical_mode'])
                    state = torch.load(str(root/'frozen'/bundle['detector_state_ref']), map_location='cpu', mmap=True)
                    spec = dict(source_job=dict(model_id=bundle['model_id'], initialization=bundle['initialization']), execution=dict(architecture=state['architecture']))
                    adapter, _ = build_author_model(spec, torch.device('cuda'))
                    adapter.model.load_state_dict(state['model_state'], strict=True)
                    del state
                    adapter.model.eval()
                    cls = bundle['class_index_map']
                    w, b = adapter.model.out_layer.weight.cpu(), adapter.model.out_layer.bias.cpu()
                h, _ = adapter.forward(torch.from_numpy(x).cuda().repeat(3, 1), freq_aug=False)
                raw = torch.nn.functional.linear(h[0].cpu(), w, b)
                result = (raw[cls['spoof']] - raw[cls['bonafide']]).cpu().numpy().astype('<f4')
            else:
                raise ValueError(command)
            stream_out.write(result.tobytes())
            stream_out.flush()


def verify(cfg, out, role):
    from ontoresponse.common import atomic_json, read_jsonl
    from ontoresponse.data.audio import crops, read_audio
    from .data import archive_margin
    if role not in ('dev_vcc','check_vcc') or (role == 'check_vcc' and not (out/'selected_models.json').exists()):
        raise ValueError('VCC evaluation inputs require a completed model lock')
    folder = out / 'common-input'
    folder.mkdir(exist_ok=True)
    dest = folder / (role + '.json')
    if dest.exists():
        return json.loads(dest.read_text())
    rows = read_jsonl(out/'manifests'/f'{role}.jsonl')
    observed = {r['id']:r['ssl_source'] for r in read_jsonl(Path(cfg['source_run'])/'observations/df_selection/records.jsonl')}
    pilot = {r['id']:r['status'] for r in read_jsonl(PILOT)}
    archive = archive_margin(cfg,role,rows)
    cached = np.load(out/'cache/dev_vcc/wave.npy',mmap_mode='r') if role == 'dev_vcc' else None
    changed = []
    eligible = 0
    cmd = [INTERPRETER, str(Path(__file__).resolve()), str(out)]
    started = time.monotonic()
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            for i, row in enumerate(rows):
                ident = row['id']
                source = observed[ident]
                if source == 'df_pilot_original' and pilot[ident] == 'inferred':
                    # The pilot's project-native fallback already scored this input.
                    continue
                if source != 'verified_tta_original_head' and not (source == 'df_pilot_original' and pilot[ident] == 'cached'):
                    raise ValueError(f'Unresolved SSL provenance for {ident}')
                eligible += 1
                child.stdin.write((json.dumps(['decode', row['audio']])+'\n').encode())
                child.stdin.flush()
                legacy = np.frombuffer(child.stdout.read(SAMPLES*4),dtype='<f4')
                if legacy.shape != (SAMPLES,):
                    raise RuntimeError('Original TTA worker failed to return its full input')
                wave = cached[i] if cached is not None else crops(read_audio(row['audio']),cfg['crop'])[0].numpy()
                diff = np.flatnonzero(wave != legacy)
                if len(diff):
                    child.stdin.write(b'["score", null]\n')
                    child.stdin.write(wave.astype('<f4', copy=False).tobytes())
                    child.stdin.flush()
                    margin = float(np.frombuffer(child.stdout.read(4),dtype='<f4').item())
                    if not np.isfinite(margin):
                        raise ValueError(f'Invalid canonical score for {ident}')
                    first = int(diff[0])
                    changed.append(dict(index=i,id=ident,different_input_samples=len(diff),first_sample_zero_based=first,
                                        first_old=float(legacy[first]),first_shared=float(wave[first]),archive=float(archive[i]),common=margin))
        finally:
            child.stdin.close()
        if child.wait() != 0:
            raise RuntimeError('Original TTA decoder/score worker failed')
    result = dict(role=role,total=len(rows),original_worker_compared=eligible,already_project_native=len(rows)-eligible,
                  changed=changed,worker_command=cmd,worker_exit_code=0,elapsed_s=time.monotonic()-started,
                  policy='Exact equality of the complete 64600 input samples; corrected scores use original TTA float32 batch-three worker and CPU output head on the shared project waveform.')
    atomic_json(dest,result)
    print(role,'original inputs compared',eligible,'corrected',len(changed),flush=True)
    return result


def common_margin(out, role, ids, archive):
    if role not in ('dev_vcc','check_vcc'):
        return archive
    record = json.loads((out/'common-input'/f'{role}.json').read_text())
    if record['role'] != role or record['total'] != len(ids):
        raise ValueError(f'Wrong common-input manifest for {role}')
    scores = np.array(archive,copy=True)
    for item in record['changed']:
        i = item['index']
        if ids[i] != item['id'] or scores[i] != item['archive'] or not np.isfinite(item['common']):
            raise ValueError(f'Cannot align canonical input for {item["id"]}')
        scores[i] = item['common']
    return scores


if __name__ == '__main__':
    worker(Path(sys.argv[1]))
