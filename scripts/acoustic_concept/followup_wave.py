"""Acquire the official WaveFake archive and pair its English groups with LJSpeech."""
from collections import Counter
import io
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
import soundfile as sf
from followup_data import DATA,INV,RUN,publish,read,save

URL='https://zenodo.org/records/5642694/files/generated_audio.zip?download=1'
LJ_BYTES=2748572632
ZIP_BYTES=28918626084
LJ=DATA/'LJSpeech-1.1.tar.bz2'
ZIP=DATA/'generated_audio.zip'


def wait_lj(deadline):
    while (not LJ.exists() or LJ.stat().st_size<LJ_BYTES) and time.time()<deadline:time.sleep(5)
    return LJ.exists() and LJ.stat().st_size==LJ_BYTES


def source_dir(name):
    # Repository release directory names are validated against all eight groups below.
    name=name.lower()
    if 'jsut' in name:return None
    if name.startswith('common_voices_prompts_from_conformer_') and name.endswith('pwg_ljspeech'):return 'Conformer_PWG'
    canonical={'ljspeech_melgan':'MelGAN','ljspeech_melgan_large':'MelGAN-L','ljspeech_full_band_melgan':'Full-Band-MelGAN',
               'ljspeech_multi_band_melgan':'Multi-Band-MelGAN','ljspeech_hifigan':'HiFi-GAN','ljspeech_waveglow':'WaveGlow',
               'ljspeech_parallel_wavegan':'Parallel-WaveGAN'}
    if name not in canonical:raise ValueError('unmapped actual archive directory '+name)
    return canonical[name]


def materialize_real():
    realdir=DATA/'LJSpeech-1.1'/'wavs'
    realdir.mkdir(parents=True,exist_ok=True)
    rows=[]
    saved=INV/'ljspeech-files.json'
    if saved.exists():
        paths=read(saved)
        if len(paths)==13100 and all(Path(p).is_file() for p in paths):
            return [dict(id='LJSpeech-1.1/'+Path(p).name,audio=p,label=0,generator='LJSpeech',kind='real') for p in paths]
    with tarfile.open(LJ,'r|bz2') as t:
        for m in t:
            path=Path(m.name)
            if not m.isfile() or path.parts[:2]!=('LJSpeech-1.1','wavs') or path.suffix.lower()!='.wav':continue
            dest=realdir/path.name
            if not (dest.exists() and dest.stat().st_size==m.size):
                with t.extractfile(m) as inp,dest.open('wb') as out:shutil.copyfileobj(inp,out)
            rows.append(dict(id='LJSpeech-1.1/'+dest.name,audio=str(dest.resolve()),label=0,generator='LJSpeech',kind='real'))
    if len(rows)!=13100:raise ValueError('incomplete official LJSpeech')
    save(saved,[r['audio'] for r in rows])
    return rows


def materialize():
    rows=[];groups=Counter()
    with zipfile.ZipFile(ZIP) as z:
        members=[x for x in z.infolist() if x.filename.lower().endswith('.wav') and '__MACOSX' not in x.filename and not Path(x.filename).name.startswith('._')]
        paths={m.filename:m for m in members}
        duplicates=0
        canonical=[]
        for m in members:
            p=Path(m.filename)
            if p.parent.name=='generated' and 'common_voices_prompts_from_conformer_' in p.parent.parent.name:
                peer=paths[str(p.parent.parent/p.name)]
                if (m.file_size,m.CRC)!=(peer.file_size,peer.CRC):raise ValueError('nonidentical Conformer same-ID entries')
                duplicates+=1
            else:canonical.append(m)
        actual=Counter(str(Path(m.filename).parent) for m in members)
        save(INV/'wavefake-archive-dirs.json',dict(actual=actual,entries=len(members),duplicate_tts_members=duplicates,bytes=ZIP_BYTES))
        for m in canonical:
            p=Path(m.filename)
            label=source_dir(p.parent.name)
            if label is None:continue
            rows.append(dict(id='WaveFake/'+p.parent.name+'/'+p.name,audio=str(ZIP.resolve()),member=m.filename,
                             label=1,generator=label,kind='tts' if label=='Conformer_PWG' else 'vocoder'))
            groups[label]+=1
    assert len(groups)==8
    rows+=materialize_real()
    assert sum(r['label']==0 for r in rows)==13100
    failures={}
    with zipfile.ZipFile(ZIP) as audio:
        for r in rows:
            try:
                source=io.BytesIO(audio.read(r['member'])) if 'member' in r else r['audio']
                samples,rate=sf.read(source,dtype='float32',always_2d=True)
                if rate<=0 or len(samples)==0:raise ValueError('empty WAV')
            except (RuntimeError,ValueError,OSError,zipfile.BadZipFile) as e:failures[r['id']]=repr(e)
    publish('wavefake',rows,decodable=len(rows)-len(failures),decode_failures=failures,tts_duplicate_paths=duplicates,version='Zenodo 5642694 v1.2.0; LJSpeech 1.1',downloaded_bytes=LJ_BYTES+ZIP_BYTES,
            genuine='all LJSpeech 1.1, single speaker with MP3 provenance',groups=groups,actual_directories=actual,
            project_use='OntoResponse has no exact WaveFake evaluation in prior selection records. Related TTA project previously used a 4096-waveform subset of a third-party repack for development; external independence is limited.')


def parallel_finish(prefix_pid,optional_pids):
    """Add one ordinary contiguous tail transfer; the original stream supplies the prefix."""
    import requests
    expected={
        'prefix':b'scripts/acoustic_concept/followup_wave.py',
        'bulk':b'scripts/acoustic_concept/followup_tiny_bulk.py',
        'tiny':b'scripts/acoustic_concept/followup_data.py',
    }
    def command(pid):
        try:return Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        except FileNotFoundError:return []
    original=command(prefix_pid)
    if original[1:3]!=[b'-u',expected['prefix']] or original[3]:raise ValueError('unexpected source worker')
    limit=read(RUN/'budget.json')
    # The main source needs both transfer slots if a single official stream would miss its deadline.
    while time.time()<limit['start']+2520 and not (INV/'tiny.json').exists():time.sleep(5)
    active=[]
    for pid in optional_pids:
        cmd=command(pid)
        if not cmd:continue
        if len(cmd)<3 or cmd[2] not in (expected['bulk'],expected['tiny']):raise ValueError('unexpected optional worker')
        state=Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1][0]
        if state not in ('T','t'):
            os.kill(pid,signal.SIGSTOP);active.append((pid,cmd))
    def release():
        while active:
            pid,cmd=active.pop()
            if command(pid)==cmd:os.kill(pid,signal.SIGCONT)
    tail=DATA/'zenodo-tail.part';mark=INV/'wavefake-transfer.json'
    if mark.exists():middle=read(mark)['middle']
    else:
        middle=(ZIP_BYTES+ZIP.stat().st_size)//2
        save(mark,dict(middle=middle,full=ZIP_BYTES,source='official Zenodo content',format='two contiguous ranges of the same complete ZIP'))
    url='https://zenodo.org/api/records/5642694/files/generated_audio.zip/content'
    error=[]
    def fetch_tail():
        try:
            for retry in range(3):
                offset=tail.stat().st_size if tail.exists() else 0
                start=middle+offset
                if start==ZIP_BYTES:return
                try:
                    with requests.get(url,stream=True,headers={'Range':f'bytes={start}-'},timeout=(15,45)) as r:
                        r.raise_for_status()
                        if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{ZIP_BYTES-1}/{ZIP_BYTES}':raise ValueError('tail range mismatch')
                        with tail.open('ab') as f:
                            for chunk in r.iter_content(2**20):
                                if time.time()>limit['data_deadline']:raise TimeoutError('original data cutoff')
                                f.write(chunk)
                    if tail.stat().st_size!=ZIP_BYTES-middle:raise IOError('tail incomplete')
                    return
                except requests.RequestException:
                    if retry==2:raise
                    time.sleep(5*(retry+1))
        except Exception as exc:error.append(exc)
    thread=threading.Thread(target=fetch_tail);thread.start()
    paused=False
    try:
        while thread.is_alive() or ZIP.stat().st_size<middle:
            if ZIP.stat().st_size>=middle and not paused:
                if command(prefix_pid)!=original:raise RuntimeError('official prefix worker stopped')
                os.kill(prefix_pid,signal.SIGSTOP);paused=True;release()
            if not thread.is_alive():
                release()
                if error:raise error[0]
            if time.time()>limit['data_deadline']:raise TimeoutError('data time budget')
            time.sleep(3)
        thread.join()
        if error:raise error[0]
        if not paused:
            os.kill(prefix_pid,signal.SIGSTOP);paused=True
        release()
        stop_at=ZIP.stat().st_size
        if not middle<=stop_at<=ZIP_BYTES:raise ValueError('invalid prefix count')
        if tail.stat().st_size!=ZIP_BYTES-middle:raise ValueError('incomplete tail')
        # The stopped stream is this run's verified downloader. Stop it permanently
        # before publishing the completed file; all bytes up to its offset are kept.
        if command(prefix_pid)!=original:raise RuntimeError('prefix process changed')
        os.kill(prefix_pid,signal.SIGTERM);os.kill(prefix_pid,signal.SIGCONT);paused=False
        with tail.open('rb') as src,ZIP.open('ab') as dst:
            src.seek(stop_at-middle);shutil.copyfileobj(src,dst,2**22)
        if ZIP.stat().st_size!=ZIP_BYTES or not zipfile.is_zipfile(ZIP):raise ValueError('archive incomplete')
        materialize()
        if read(INV/'wavefake.json')['status']=='READY':tail.unlink()
        save(RUN/'logs/wavefake-final.execution.json',dict(command=[sys.executable,*sys.argv],exit_code=0,completed=time.time(),total_zip_bytes=ZIP_BYTES))
    finally:
        release()
        if paused and command(prefix_pid)==original:os.kill(prefix_pid,signal.SIGCONT)


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--defer-tiny-pid',type=int);p.add_argument('--prepare-real',action='store_true');p.add_argument('--finish-archive',action='store_true')
    p.add_argument('--parallel-finish',type=int,metavar='PREFIX_PID');p.add_argument('--optional-pids',type=int,nargs='*',default=[])
    arg=p.parse_args()
    if arg.parallel_finish:
        parallel_finish(arg.parallel_finish,arg.optional_pids);return
    if arg.finish_archive:
        if (ZIP.with_suffix('.zip.aria2')).exists() or ZIP.stat().st_size!=ZIP_BYTES or not zipfile.is_zipfile(ZIP):raise ValueError('incomplete official archive')
        materialize();return
    if arg.prepare_real:
        if LJ.stat().st_size!=LJ_BYTES:raise ValueError('incomplete LJSpeech archive')
        materialize_real();return
    stop=read(RUN/'budget.json')['data_deadline']
    if arg.defer_tiny_pid:
        pid=arg.defer_tiny_pid
        cmd=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        if cmd[1:4]!=[b'-u',b'scripts/acoustic_concept/followup_data.py',b'tiny']:raise ValueError('unrelated process')
        os.kill(pid,signal.SIGSTOP)
        def release():
            try:wait_lj(stop)
            finally:
                try:
                    if Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')==cmd:os.kill(pid,signal.SIGCONT)
                except FileNotFoundError:pass
        threading.Thread(target=release,daemon=False).start()
    start=time.time()
    try:
        if not ZIP.exists() or ZIP.stat().st_size!=ZIP_BYTES:
            if shutil.disk_usage(DATA).free<(100+10)*2**30:raise RuntimeError('insufficient free disk')
            if time.time()>=stop:raise TimeoutError('data deadline')
            import requests
            content='https://zenodo.org/api/records/5642694/files/generated_audio.zip/content'
            for attempt in range(3):
                offset=ZIP.stat().st_size if ZIP.exists() else 0
                try:
                    with requests.get(content,headers={'Range':f'bytes={offset}-'} if offset else {},stream=True,timeout=(15,60)) as resp:
                        resp.raise_for_status()
                        if offset and (resp.status_code!=206 or not resp.headers.get('Content-Range','').startswith(f'bytes {offset}-')):
                            raise ValueError('server did not confirm resume offset')
                        if int(resp.headers.get('Content-Length',ZIP_BYTES-offset))!=ZIP_BYTES-offset:raise ValueError('incorrect archive length')
                        with ZIP.open('ab' if offset else 'wb') as out:
                            for chunk in resp.iter_content(2**20):
                                if time.time()>=stop:raise TimeoutError('four hour data deadline')
                                out.write(chunk)
                    if ZIP.stat().st_size!=ZIP_BYTES:raise IOError('incomplete transfer')
                    break
                except requests.RequestException as e:
                    print('official content request',attempt+1,repr(e),flush=True)
                    if attempt==2:raise
                    time.sleep(10*(attempt+1))
            save(RUN/'logs/wavefake-content.execution.json',dict(command=[sys.executable,*sys.argv],url=content,exit_code=0,seconds=time.time()-start,bytes=ZIP_BYTES))
        if ZIP.stat().st_size!=ZIP_BYTES or not wait_lj(stop):raise ValueError('incomplete official archives')
        materialize()
    except Exception as e:
        save(INV/'wavefake.json',dict(status='NOT_READY',official_url=URL,error=repr(e),official_zip_expected=ZIP_BYTES,
             zip_bytes=ZIP.stat().st_size if ZIP.exists() else 0,lj_bytes=LJ.stat().st_size if LJ.exists() else 0))
        raise

if __name__=='__main__':main()
