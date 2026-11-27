"""Author RawNet2 Mel: official train -> dev selection -> frozen eval.

User-authorized full training. Inference receives waveforms only. Project labels
are 0=bonafide, 1=spoof; author output columns are 0=spoof, 1=bonafide.
"""
import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import random
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset
import yaml

from ontoresponse.evaluation.metrics import metrics


def save_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def save_torch(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def protocol(cfg, split):
    root = Path(cfg['data_root'])
    suffix = 'trn' if split == 'train' else 'trl'
    path = root/'ASVspoof2019_LA_cm_protocols'/f'ASVspoof2019.LA.cm.{split}.{suffix}.txt'
    rows = []
    for line in path.read_text().splitlines():
        speaker, uid, _, attack, label = line.split()
        if label not in ('bonafide', 'spoof'):
            raise ValueError(label)
        rows.append(dict(id=uid, speaker=speaker, attack=attack,
                         label=int(label == 'spoof'),
                         path=str(root/f'ASVspoof2019_LA_{split}'/'flac'/f'{uid}.flac')))
    expected = dict(train=25380, dev=24844, eval=71237)[split]
    if len(rows) != expected or len({r['id'] for r in rows}) != expected:
        raise ValueError(f'Protocol count/duplicate error: {split}')
    return rows


def read_crop(row, samples):
    x, sr = sf.read(row['path'], dtype='float32')
    if sr != 16000 or x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError(f'Invalid input audio: {row["id"]}')
    if len(x) < samples:
        x = np.tile(x, (samples + len(x) - 1)//len(x))
    return x[:samples]


def prepare(cfg, split, rows):
    root = Path(cfg['cache'])
    root.mkdir(parents=True, exist_ok=True)
    path = root/f'{split}.npy'
    meta = root/f'{split}.json'
    signature = dict(data_root=cfg['data_root'], samples=cfg['samples'],
                     ids=[r['id'] for r in rows], dtype='float32', crop='first_repeat')
    if path.exists() and meta.exists() and json.loads(meta.read_text()) == signature:
        array = np.load(path, mmap_mode='r')
        if array.shape == (len(rows), cfg['samples']) and array.dtype == np.float32:
            return path
    temp = root/f'{split}.partial.npy'
    arr = np.lib.format.open_memmap(temp, mode='w+', dtype='float32',
                                  shape=(len(rows), cfg['samples']))
    with ThreadPoolExecutor(max_workers=cfg['workers']) as pool:
        for i, x in enumerate(pool.map(lambda r: read_crop(r, cfg['samples']), rows)):
            arr[i] = x
            if (i+1) % 2048 == 0:
                print(f'CACHE {split} {i+1}/{len(rows)}', flush=True)
    arr.flush()
    del arr
    temp.replace(path)
    save_json(meta, signature)
    return path


class AudioCache(Dataset):
    def __init__(self, path, rows):
        self.path, self.rows = str(path), rows
        self.array = np.load(path, mmap_mode='r')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return torch.from_numpy(self.array[i].copy()), self.rows[i]['label']


def loader(cfg, split, rows, batch):
    return DataLoader(AudioCache(prepare(cfg, split, rows), rows), batch_size=batch,
                      shuffle=(split == 'train'), num_workers=cfg['workers'],
                      pin_memory=True, persistent_workers=cfg['workers'] > 0,
                      drop_last=False)


def new_model(cfg, device):
    spec = yaml.safe_load(Path(cfg['model_config']).read_text())['model']
    return module(cfg['model_source'], 'rawnet2_author').RawNet(copy.deepcopy(spec), device).to(device)


def official_eer(cfg, labels, bona_scores):
    y = np.asarray(labels)
    scorer = module(cfg['official_metric'], 'rawnet2_official_metric')
    return float(scorer.compute_eer(bona_scores[y == 0], bona_scores[y == 1])[0])


@torch.inference_mode()
def evaluate(cfg, model, batches, device, rows, output=None):
    model.eval()
    margins, bona, labels = [], [], []
    ce_num, ce_den = 0., 0.
    weights = torch.tensor(cfg['class_weights'], device=device)
    for x, y in batches:
        logits = model(x.to(device, non_blocking=True))
        if not torch.isfinite(logits).all():
            raise ValueError('Nonfinite inference')
        target = (1-y).to(device)
        ce_num += torch.nn.functional.cross_entropy(logits, target, weight=weights, reduction='sum').item()
        ce_den += weights[target].sum().item()
        margins.extend((logits[:, 0]-logits[:, 1]).cpu().tolist())
        bona.extend(logits.softmax(1)[:, 1].cpu().tolist())
        labels.extend(y.tolist())
    if len(labels) != len(rows) or labels != [r['label'] for r in rows]:
        raise ValueError('Incomplete or misordered evaluation')
    result = metrics(labels, margins)
    result.update(loss=ce_num/ce_den, failed=0,
                  official_eer=official_eer(cfg, labels, np.asarray(bona)),
                  official_margin_eer=official_eer(cfg, labels, -np.asarray(margins)))
    if output:
        tmp = Path(str(output)+'.tmp')
        with tmp.open('w') as f:
            for row, score, b in zip(rows, margins, bona):
                f.write(json.dumps({k:row[k] for k in ('id','speaker','attack','label')} | dict(spoof_margin=score, bonafide_probability=b))+'\n')
        tmp.replace(output)
    return result


def plot_history(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    history = [json.loads(x) for x in (root/'history.jsonl').read_text().splitlines()]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ep = [x['epoch'] for x in history]
    axes[0].plot(ep, [x['train_loss'] for x in history], label='train WCE')
    axes[0].plot(ep, [x['dev']['loss'] for x in history], label='dev WCE')
    axes[0].set_yscale('log'); axes[0].legend()
    axes[1].plot(ep, [100*x['dev']['official_eer'] for x in history], label='dev official EER (%)')
    axes[1].legend()
    for ax in axes: ax.set_xlabel('Epoch'); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(root/'curves.png', dpi=150); plt.close(fig)


def profile(cfg, device):
    rows = protocol(cfg, 'train')
    batch_max = max(cfg['batch_candidates'])
    audio = torch.from_numpy(np.stack([read_crop(r, cfg['samples']) for r in rows[:batch_max]])).to(device)
    y = torch.tensor([1-r['label'] for r in rows[:batch_max]], device=device)
    results = []
    for batch in cfg['batch_candidates']:
        seed_all(cfg['seed'])
        model = new_model(cfg, device).train()
        optim = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
        weights = torch.tensor(cfg['class_weights'], device=device)
        try:
            torch.cuda.reset_peak_memory_stats()
            durations = []
            for step in range(5):
                torch.cuda.synchronize(); start = time.perf_counter()
                optim.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(model(audio[:batch]), y[:batch], weight=weights)
                loss.backward(); optim.step(); torch.cuda.synchronize()
                if not torch.isfinite(loss): raise ValueError('Nonfinite loss in profiling')
                if step >= 2: durations.append(time.perf_counter()-start)
            results.append(dict(batch=batch, samples_per_second=batch/np.median(durations),
                                peak_gib=torch.cuda.max_memory_allocated()/2**30, status='passed'))
        except torch.cuda.OutOfMemoryError:
            results.append(dict(batch=batch, status='oom'))
        finally:
            del model, optim
            torch.cuda.empty_cache()
        print('PROFILE', results[-1], flush=True)
    passed = [x for x in results if x['status']=='passed' and x['peak_gib'] < 40]
    if not passed: raise RuntimeError('No safe training batch')
    best = max(passed, key=lambda x:x['samples_per_second'])
    save_json(Path(cfg['output'])/'batch-profile.json', dict(results=results, selected=best['batch'], data='train-only real audio', precision='fp32'))


def train(cfg, device):
    root = Path(cfg['output'])
    checkpoints = root/'checkpoints'
    checkpoints.mkdir(parents=True, exist_ok=True)
    policy = root/'batch-profile.json'
    if policy.exists(): cfg['batch_size'] = json.loads(policy.read_text())['selected']
    if (root/'result.json').exists():
        print('Already completed; refusing test re-selection', flush=True); return
    effective = root/'execution_config.json'
    if effective.exists() and json.loads(effective.read_text()) != cfg:
        raise ValueError('Resume config changed')
    save_json(effective, cfg)
    train_rows, dev_rows = protocol(cfg, 'train'), protocol(cfg, 'dev')
    if {r['id'] for r in train_rows} & {r['id'] for r in dev_rows}: raise ValueError('Train/dev ID overlap')
    save_json(root/'data.json', dict(train=len(train_rows), dev=len(dev_rows), training='official train only', selection='minimum full dev official EER; tie dev WCE', project_labels={'bonafide':0,'spoof':1}, author_columns={'spoof':0,'bonafide':1}))
    save_json(root/'progress.json', dict(stage='audio_cache', pid=os.getpid()))
    tr = loader(cfg, 'train', train_rows, cfg['batch_size'])
    dv = loader(cfg, 'dev', dev_rows, cfg['eval_batch_size'])
    seed_all(cfg['seed'])
    model = new_model(cfg, device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    weights = torch.tensor(cfg['class_weights'], device=device)
    start_epoch, best_key, best_epoch = 1, (float('inf'), float('inf')), None
    if (root/'last.pt').exists():
        ck = torch.load(root/'last.pt', map_location=device, weights_only=False)
        model.load_state_dict(ck['model_state']); opt.load_state_dict(ck['optimizer_state'])
        start_epoch, best_key, best_epoch = ck['epoch']+1, tuple(ck['best_key']), ck['best_epoch']
        torch.set_rng_state(ck['rng_cpu'].cpu()); torch.cuda.set_rng_state_all([x.cpu() for x in ck['rng_cuda']])
        random.setstate(ck['rng_python']); np.random.set_state(ck['rng_numpy'])
        # A checkpoint is the epoch commit point; discard an uncommitted log row on resume.
        if (root/'history.jsonl').exists():
            committed=[x for x in (root/'history.jsonl').read_text().splitlines() if json.loads(x)['epoch']<start_epoch]
            (root/'history.jsonl').write_text('\n'.join(committed)+'\n')
    for epoch in range(start_epoch, cfg['epochs']+1):
        model.train(); total, denom = 0., 0.; started = time.time()
        for step, (x, y) in enumerate(tr, 1):
            target = (1-y).to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(x.to(device, non_blocking=True))
            loss = torch.nn.functional.cross_entropy(logits, target, weight=weights)
            if not torch.isfinite(loss): raise ValueError('Nonfinite training loss')
            loss.backward(); opt.step()
            w = weights[target].sum().item(); total += loss.item()*w; denom += w
            if step % 50 == 0 or step == len(tr):
                save_json(root/'progress.json', dict(stage='training', epoch=epoch, epochs=cfg['epochs'], step=step, steps=len(tr), train_loss=total/denom, batch_size=cfg['batch_size'], pid=os.getpid(), updated=time.time()))
                print(f'TRAIN epoch={epoch} step={step}/{len(tr)} loss={total/denom:.6f}', flush=True)
        save_json(root/'progress.json', dict(stage='dev_validation', epoch=epoch, pid=os.getpid()))
        dev = evaluate(cfg, model, dv, device, dev_rows)
        key = (dev['official_eer'], dev['loss'])
        if key < best_key:
            best_key, best_epoch = key, epoch
            save_torch(root/'best.pt', dict(model_state=model.state_dict(), epoch=epoch, config=cfg, dev=dev, selection='full official dev only'))
        row = dict(epoch=epoch, train_loss=total/denom, dev=dev, seconds=time.time()-started, best_epoch=best_epoch)
        with (root/'history.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
        epoch_state = dict(model_state=model.state_dict(), optimizer_state=opt.state_dict(),
                           epoch=epoch, best_key=best_key, best_epoch=best_epoch,
                           rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all(),
                           rng_python=random.getstate(), rng_numpy=np.random.get_state())
        # Keep every committed epoch for later learning-curve and checkpoint studies.
        save_torch(root/'last.pt', epoch_state)
        save_torch(checkpoints/f'epoch_{epoch:03d}.pt', epoch_state)
        plot_history(root)
        print('EPOCH', json.dumps(row), flush=True)
    ck = torch.load(root/'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(ck['model_state'])
    save_json(root/'selection.json', dict(epoch=ck['epoch'], dev=ck['dev'], selection='dev EER only', test_used=False))
    evaluate(cfg, model, dv, device, dev_rows, root/'dev_predictions.jsonl')
    save_json(root/'progress.json', dict(stage='eval_frozen_checkpoint', selected_epoch=ck['epoch'], pid=os.getpid()))
    eval_rows = protocol(cfg, 'eval')
    ev = loader(cfg, 'eval', eval_rows, cfg['eval_batch_size'])
    result = evaluate(cfg, model, ev, device, eval_rows, root/'eval_predictions.jsonl')
    result.update(selected_epoch=ck['epoch'], dev=ck['dev'], paper_eer_percent=cfg['paper_reference_eer_percent'], delta_paper_percentage_points=100*result['official_eer']-cfg['paper_reference_eer_percent'], exact_reproduction=False, limitations=['Paper trains on official train plus 90% dev; this run uses train only.', 'Training batch selected for measured throughput; paper batch=32.', 'The author YAML says 64000 samples, while its executable main.py pads to 64600; this run follows main.py.', 'This run selects the checkpoint by full official-dev EER; the public author entry point saves every epoch and does not implement this selection.', 'Single seed; matching an EER does not prove equivalent generalization.'])
    save_json(root/'result.json', result)
    (root/'REPORT.md').write_text(f'# RawNet2 单专家训练结果\n\n状态：completed\n\n官方train训练25380条，dev验证24844条；dev选定epoch {ck["epoch"]}。官方eval全量{result["n"]}条，失败0。\n\n- 本轮eval官方EER：{100*result["official_eer"]:.6f}%\n- margin ROC插值EER：{100*result["eer"]:.6f}%\n- 原论文Mel单模型参考：5.64%\n- 本轮训练batch：{cfg["batch_size"]}；100 epochs，FP32\n- 裁剪：64600点（跟随作者main.py实际pad默认值；作者YAML的nb_samp写64000）\n\n论文训练使用train+90%dev，本轮遵照用户要求只用train；因此报告为受控设置复现比较，不能声称严格复现。训练曲线见curves.png，逐epoch记录history.jsonl，实际配置execution_config.json。\n\n论文：{cfg["paper_url"]}\n作者代码：{cfg["author_code_url"]}\n')
    save_json(root/'progress.json', dict(stage='completed', result=result, updated=time.time()))
    print('COMPLETED', json.dumps(result), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/rawnet2-single-20261117.yaml')
    p.add_argument('--profile', action='store_true')
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    root = Path(cfg['output']); root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg['threads'])
    if not torch.cuda.is_available(): raise RuntimeError('GPU required; CPU fallback disabled')
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda:0')
    try:
        if args.profile: profile(cfg, device)
        else: train(cfg, device)
    except Exception as e:
        save_json(root/('profile-error.json' if args.profile else 'error.json'), dict(type=type(e).__name__, message=str(e), traceback=traceback.format_exc(), pid=os.getpid()))
        raise


if __name__ == '__main__':
    main()
