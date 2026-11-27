"""Resume the two interrupted contiguous portions of the registered Zenodo file."""
import concurrent.futures
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import requests
from followup_data import RUN,INV,DATA,read,save
from followup_wave import ZIP,ZIP_BYTES,materialize

URL='https://zenodo.org/api/records/5642694/files/generated_audio.zip/content'
ENTRY=Path('scripts/acoustic_concept')


def fetch(path,base,end):
    session=requests.Session()
    deadline=read(RUN/'budget.json')['data_deadline']
    offset=base+path.stat().st_size
    if not base<=offset<=end:raise ValueError('invalid persisted byte count')
    failures=0;started=time.time()
    while offset<end:
        stop=min(offset+64*2**20,end)-1
        if time.time()>=deadline:raise TimeoutError('four-hour data deadline')
        try:
            with session.get(URL,headers={'Range':f'bytes={offset}-{stop}','Accept-Encoding':'identity'},stream=True,timeout=(12,40)) as r:
                r.raise_for_status()
                if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {offset}-{stop}/{ZIP_BYTES}':
                    raise ValueError('server returned a different range')
                with path.open('ab') as out:
                    for chunk in r.iter_content(256*1024):
                        if time.time()>deadline:raise TimeoutError('four-hour data deadline')
                        out.write(chunk)
            offset=base+path.stat().st_size
            if offset!=stop+1:raise IOError('incomplete bounded range')
            failures=0
        except (requests.RequestException,IOError) as exc:
            offset=base+path.stat().st_size
            failures+=1
            print(path.name,'retry',failures,'at',offset,type(exc).__name__,flush=True)
            if failures>=4 or time.time()>=deadline:raise
            time.sleep(5*failures)
    return dict(start=base,end=end,completed=end-base,seconds=time.time()-started)


def tiny_after():
    f=RUN/'logs/tiny-bulk.log'
    done=[int(l.split('.')[0]) for l in f.read_text().splitlines() if l[:4].isdigit() and '.parquet ' in l]
    next_shard=max(done,default=-1)+1
    progress=INV/'tiny-bulk-progress.json'
    if progress.exists():next_shard=max(next_shard,read(progress)['next_shard'])
    cmds=[[sys.executable,'-u',str(ENTRY/'followup_tiny_bulk.py'),'direct',str(next_shard)],
          [sys.executable,'-u',str(ENTRY/'followup_data.py'),'tiny'],
          [sys.executable,'-u',str(ENTRY/'followup_data.py'),'verify-tiny']]
    for k,cmd in enumerate(cmds):
        if time.time()>=read(RUN/'budget.json')['data_deadline']:return
        t=time.time()
        with (RUN/'logs'/f'tiny-recovery-{k}.log').open('a') as f:r=subprocess.run(cmd,stdout=f,stderr=f)
        save(RUN/'logs'/f'tiny-recovery-{k}.execution.json',dict(command=cmd,exit_code=r.returncode,seconds=time.time()-t))
        if k==1 and r.returncode:return


def main():
    mid=read(INV/'wavefake-transfer.json')['middle'];tail=DATA/'zenodo-tail.part'
    start=time.time()
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        futures=[pool.submit(fetch,ZIP,0,mid),pool.submit(fetch,tail,mid,ZIP_BYTES)]
        # Once the first transfer releases its slot, run the optional corpus on that slot.
        done,_=concurrent.futures.wait(futures,return_when=concurrent.futures.FIRST_COMPLETED)
        optional=pool.submit(tiny_after)
        try:
            segments=[f.result() for f in futures]
            assert ZIP.stat().st_size==mid and tail.stat().st_size==ZIP_BYTES-mid
            import shutil
            with tail.open('rb') as f,ZIP.open('ab') as dest:shutil.copyfileobj(f,dest,2**22)
            assert ZIP.stat().st_size==ZIP_BYTES and zipfile.is_zipfile(ZIP)
            materialize()
            if read(INV/'wavefake.json')['status']=='READY':tail.unlink()
            save(RUN/'logs/wavefake-final.execution.json',dict(command=[sys.executable,*sys.argv],exit_code=0,segments=segments,seconds=time.time()-start))
        except Exception as exc:
            save(INV/'wavefake.json',dict(status='NOT_READY',reason=type(exc).__name__,zip_bytes=ZIP.stat().st_size,tail_bytes=tail.stat().st_size if tail.exists() else 0))
            raise
        finally:optional.result()

if __name__=='__main__':main()
