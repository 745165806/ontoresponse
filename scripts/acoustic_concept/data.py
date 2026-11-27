"""Aligned real waveforms, legacy 16A and bounded, resumable fixed-prefix arrays."""
from pathlib import Path

import numpy as np
import torch

from ontoresponse.common import read_jsonl
from ontoresponse.data.audio import crops, read_audio
from scripts.acoustic_exploration.acoustic_features import extract_features, NAMES

from .frontends import SAMPLES
from .heads import shuffle_ranks


def old_a16():
    sources = Path("reports/acoustic-response-v2")
    cached = {}
    for folder in ("pilot", "df-vcc-original-pilot-20261122"):
        root = sources/folder
        with np.load(root/"acoustic.npz", allow_pickle=False) as pack:
            names = list(pack['names'])
            ix = [names.index(k) for k in NAMES[:16]]
            manifest = root / ("fold0.jsonl" if folder == "pilot" else "manifest.jsonl")
            metadata = {r['id']:r for r in read_jsonl(manifest)}
            for ident, v, m in zip(pack['ids'],pack['values'][:,ix],pack['valid'][:,ix]):
                ident = str(ident)
                cached[(ident,metadata[ident]['audio'])] = (v,m)
    return cached


def audio_input(ident, path, crop, old):
    x = read_audio(path)
    length = min(SAMPLES,len(x))
    pair = old.get((ident,path))
    if pair is None:
        try:
            val, mask, _ = extract_features(x, include_periodicity=False)
        except ValueError as exc:
            if str(exc) not in ("Fewer than 400 real samples","Silent measured segment"):
                raise
            val, mask = np.zeros(16,np.float32), np.zeros(16,bool)
    else:
        val, mask = pair
    return crops(x,crop)[0].numpy(), length, val, mask, shuffle_ranks(ident)


class PhysicalInputs(torch.utils.data.Dataset):
    def __init__(self, rows, crop, old):
        self.rows, self.crop, self.old = rows,crop,old

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        try:
            features = audio_input(row["id"],row["audio"],self.crop,self.old)
        except (RuntimeError,OSError,ValueError) as exc:
            return i, None, str(exc)
        return i,features,None


def collate(items):
    errors = {i:e for i,_,e in items if e is not None}
    good = [(i,f) for i,f,e in items if e is None]
    indices = np.array([i for i,_ in good],dtype=np.int64)
    if not good:
        return indices, None, errors
    inputs = [torch.from_numpy(np.stack(x)) for x in zip(*(f for _,f in good))]
    return indices,inputs,errors


def cache_layout(roles, runtime, budget):
    """Reserve space for all three roles before deciding to store the FT prefix."""
    frame_shape = tuple(runtime['fixed_output_shape'][1:])
    prefix_shape = tuple(runtime['prefix_shape'][1:])
    fields = {
        'wave': ('f4', (SAMPLES,)), 'length': ('i4', ()), 'a16': ('f4', (16,)),
        'valid16': ('?', (16,)), 'ranks': ('u1', (4, 16)), 'margin': ('f4', ()),
        'frames': ('f2', frame_shape), 'prefix': ('f4', prefix_shape),
    }
    sizes = [roles[name][1] for name in ('fit', 'dev19', 'dev_vcc')]
    def bytes_for(columns):
        return sum(count * int(np.prod(dims)) * np.dtype(dt).itemsize + 256
                   for count in sizes for dt, dims in columns.values())
    if bytes_for(fields) > budget:
        del fields['prefix']
    required = bytes_for(fields)
    if required > budget:
        raise ValueError(f"Waveforms and frozen frames need {required} bytes; allowance is {budget}")
    return fields, required


def archive_margin(cfg, role, rows):
    name,_ = cfg['roles'][role]
    path = Path(cfg['source_run'])/'observations'/name/'records.jsonl'
    expected = {r['id']:i for i,r in enumerate(rows)}
    result = np.full(len(rows),np.nan,dtype=np.float32)
    import json
    with path.open() as handle:
        for line in handle:
            r=json.loads(line)
            if r['id'] in expected and r['ssl_raw'] is not None:
                i=expected[r['id']]
                if np.isfinite(result[i]):
                    raise ValueError("Duplicate archived SSL margin")
                result[i]=r['ssl_raw']
    if not np.isfinite(result).all():
        raise ValueError(f"Incomplete archived fixed SSL in {role}")
    return result


class Cache:
    def __init__(self, folder, writable=False):
        self.folder=folder
        self.data={f.stem:np.load(f,mmap_mode="r+" if writable else "r") for f in folder.glob("*.npy")}

    @classmethod
    def create(cls, folder, shape, budget, existing_bytes):
        folder.mkdir(parents=True,exist_ok=True)
        new_bytes=sum(np.prod(dims,dtype=np.int64)*np.dtype(dtype).itemsize+256 for name,(dtype,dims) in shape.items() if not (folder/(name+'.npy')).exists())
        if existing_bytes+new_bytes>budget:
            raise RuntimeError(f"Requested arrays exceed locked cache allowance {budget}")
        for name,(dtype,dims) in shape.items():
            path=folder/(name+'.npy')
            if not path.exists():
                arr=np.lib.format.open_memmap(path,mode='w+',dtype=dtype,shape=dims)
                arr.flush()
                del arr
            else:
                arr=np.load(path,mmap_mode='r')
                if arr.shape!=dims or arr.dtype!=dtype:
                    raise ValueError(f"Incompatible resumable cache {path}")
        return cls(folder,True)

    def flush(self, upto, progress):
        from ontoresponse.common import atomic_json
        for arr in self.data.values():
            arr.flush()
        atomic_json(self.folder/'progress.json',dict(count=upto,**progress))


class Moments:
    def __init__(self, width, device):
        self.n=torch.zeros(width,dtype=torch.float64,device=device)
        self.total=torch.zeros_like(self.n)
        self.squares=torch.zeros_like(self.n)

    def add(self,x,mask):
        x=x.reshape(-1,x.shape[-1]).double()
        mask=mask.expand_as(x) if mask.shape==x.shape else mask.reshape(-1,mask.shape[-1]).expand_as(x)
        x=torch.where(mask,x,0.)
        self.n+=mask.sum(0)
        self.total+=x.sum(0)
        self.squares+=x.square().sum(0)

    def result(self):
        n=self.n.clamp_min(1)
        mu=self.total/n
        sd=(self.squares/n-mu.square()).clamp_min(0).sqrt()
        return dict(n=self.n.long().tolist(),mean=mu.tolist(),scale=torch.where(sd>1e-8,sd,1.).tolist(),active=(self.n>0).tolist(),small_scale=(sd<=1e-8).tolist())


def tensors(stats,device):
    return {name:{k:torch.as_tensor(rec[k],device=device,dtype=torch.bool if k=='active' else torch.float32) for k in ('mean','scale','active')} for name,rec in stats.items() if 'mean' in rec}
