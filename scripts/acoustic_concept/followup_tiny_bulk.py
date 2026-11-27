"""Recover English audio via same-revision hosted Parquet row groups, with exact-ID fallback.

Read the path column first. Fetch only whole row groups whose every basename is
exclusive to the English inventory. Use unique original filename and byte length
to match original WAV bytes; ambiguous records stay on the original file route.
"""
from collections import defaultdict
from pathlib import Path
import os
import signal
import sys
import time

import pyarrow.parquet as pq
import requests
from huggingface_hub import HfFileSystem
from followup_data import TINY_REPO,TINY_REV,RUN,DATA,INV,tree,read,save

CONVERT='1f9241c24a3d226967cce00b5afec4ab9e3bff2d'


def deliver(first_shard=0):
    spec=read(INV/'tiny-files.json')
    target=defaultdict(list);en=set()
    for name,size in spec['files']:
        if name.endswith('.wav'):
            target[(Path(name).name,size)].append(name)
            en.add(Path(name).name)
    s=requests.Session()
    de={Path(row['path']).name for d in ('fake/de','original/de') for row in tree(s,d) if row['path'].endswith('.wav')}
    english_only=en-de
    assert english_only
    resp=s.get('https://datasets-server.huggingface.co/parquet',params={'dataset':TINY_REPO},timeout=20)
    resp.raise_for_status()
    if resp.headers.get('x-revision')!=TINY_REV:raise ValueError('conversion revision mismatch')
    fs=HfFileSystem()
    base=f'datasets/{TINY_REPO}@{CONVERT}/default/train'
    base_out=DATA/'MLAAD-tiny'
    fetched=groups=written=0
    stop=read(RUN/'budget.json')['data_deadline']
    paths=sorted(p['name'] for p in fs.ls(base) if p['name'].endswith('.parquet'))
    for path in paths[first_shard:]:
        with fs.open(path,'rb',block_size=65536,cache_type='none') as f:
            part=pq.ParquetFile(f,pre_buffer=False)
            for i in range(part.num_row_groups):
                if time.time()>=stop:raise TimeoutError('four hour data deadline')
                names=[v['audio']['path'] for v in part.read_row_group(i,columns=['audio.path'],use_threads=False).to_pylist()]
                if not all(n in english_only for n in names):continue
                records=part.read_row_group(i,columns=['audio.bytes'],use_threads=False).to_pylist()
                for name,row in zip(names,records,strict=True):
                    blob=row['audio']['bytes'];fetched+=len(blob)
                    if blob[:4]!=b'RIFF':raise ValueError('conversion does not preserve raw WAV payload')
                    choices=target.get((name,len(blob)),[])
                    if len(choices)!=1:continue
                    p=base_out/choices[0]
                    if p.exists():
                        if p.read_bytes()!=blob:raise ValueError('stored original differs from converted WAV')
                    else:
                        p.parent.mkdir(exist_ok=True,parents=True)
                        tmp=p.with_suffix('.bulk')
                        tmp.write_bytes(blob);tmp.replace(p);written+=1
                groups+=1
        print(path.rsplit('/',1)[-1],groups,written,fetched,flush=True)
        save(INV/'tiny-bulk-progress.json',dict(next_shard=paths.index(path)+1,groups_in_attempt=groups,files_written_in_attempt=written))
    save(INV/'tiny-bulk.json',dict(original_revision=TINY_REV,conversion_revision=CONVERT,english_only_groups=groups,unique_files_written=written,
        wav_bytes_transported=fetched,scope='English-exclusive names with unique author-published basename and byte length. Remaining paths individually from release.'))


if __name__=='__main__':
    if sys.argv[1]=='direct':
        deliver(int(sys.argv[2]) if len(sys.argv)>2 else 0);sys.exit(0)
    pid=int(sys.argv[1])
    cmd=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    if cmd[1:4]!=[b'-u',b'scripts/acoustic_concept/followup_data.py',b'tiny']:raise ValueError('unrelated process')
    # The main-source transfer owns the first slot. Switch the second slot only once LJSpeech is done.
    while (DATA/'LJSpeech-1.1.tar.bz2').stat().st_size!=2748572632:time.sleep(5)
    time.sleep(8)
    os.kill(pid,signal.SIGSTOP)
    try:deliver(int(sys.argv[2]) if len(sys.argv)>2 else 0)
    finally:
        if Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')==cmd:os.kill(pid,signal.SIGCONT)
