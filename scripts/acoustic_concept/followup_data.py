"""Prepare only the prespecified evaluation corpora. Never reads detector scores."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys
import time
from urllib.parse import quote

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from ontology_followup_run import RUN,read,save

INV=RUN/'data_inventory'
DATA=RUN/'downloads'
TINY_REV='9143e5ea709575ebab6bec52840a1043aada7bb1'
TINY_REPO='mueller91/MLAAD-tiny'
TINY_HOST='https://huggingface.co'
COSG=Path(os.environ.get('ONTORESPONSE_COSG_ROOT', 'data/CodecFake_Plus_Dataset'))


def publish(role,rows,**facts):
    ids=[r['id'] for r in rows]
    if len(set(ids))!=len(ids):raise ValueError('duplicate IDs '+role)
    if not all(Path(r['audio']).is_file() for r in rows):raise ValueError('missing files '+role)
    dest=RUN/'manifests'/f'{role}.jsonl'
    tmp=dest.with_suffix('.tmp')
    with tmp.open('w') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    tmp.replace(dest)
    save(INV/(role+'.json'),dict(status='READY',scope_fixed_before_scoring=True,manifest=str(dest),n=len(rows),
        bonafide=sum(r['label']==0 for r in rows),spoof=sum(r['label']==1 for r in rows),ssl_pretraining_overlap='unknown',**facts))


def cosg():
    import soundfile as sf
    label=COSG/'CoSG_labels.txt'
    meta=COSG/'.cache/huggingface/download'
    revs=[(meta/(name+'.metadata')).read_text().splitlines()[0] for name in (label.name,'CodecFake_plus_CoSG.tar.xz')]
    assert len(set(revs))==1
    rows=[]
    for line in label.read_text().splitlines():
        model,clip,qua,aux,dec,truth=line.split()
        y={'bonafide':0,'spoof':1}[truth.lower()]
        path=COSG/'CodecFake_plus_CoSG/CoSG'/(clip+'.wav')
        info=sf.info(path)
        assert info.samplerate==16000 and info.frames>0
        rows.append(dict(id='CoSG/'+clip,audio=str(path),label=y,generator=model,quantizer=qua,auxiliary=aux,decoder=dec))
    assert {Path(r['audio']).name for r in rows}=={p.name for p in (COSG/'CodecFake_plus_CoSG/CoSG').glob('*.wav')}
    publish('cosg',rows,version=revs[0],upstream_current_at_start='a8869b658e87a3162bbdc9b96015e20ee648b841',downloaded_bytes=0,
            genuine='official model-specific speaker prompts',groups=dict(Counter(r['generator'] for r in rows)),
            project_use='No CoSG selection entry located in OntoResponse. Older Codecfake candidate inventory concerned a different task.')


def tree(s,path):
    url=f'{TINY_HOST}/api/datasets/{TINY_REPO}/tree/{TINY_REV}/'+path
    params={'recursive':'true','limit':1000}
    while url:
        r=s.get(url,params=params,timeout=(8,50));r.raise_for_status()
        yield from r.json()
        url=r.links.get('next',{}).get('url');params=None


def tiny():
    import requests
    session=requests.Session()
    inventory=INV/'tiny-files.json'
    if not inventory.exists():
        files=[(r['path'],r['size']) for prefix in ('original/en','fake/en') for r in tree(session,prefix) if r['type']=='file']
        files.extend((r['path'],r['size']) for r in tree(session,'') if '/' not in r['path'] and r['path'] in ('LICENSE','README.md','NOTICE_NO_COMMERCIAL_USE.txt'))
        assert len(files)==len(dict(files))
        save(inventory,dict(version=TINY_REV,files=files,total_bytes=sum(n for _,n in files)))
    spec=read(inventory)
    base=DATA/'MLAAD-tiny'
    budget=read(RUN/'budget.json')
    assert spec['total_bytes']+2748572632+30000000000<budget['download_bytes_limit']
    files=[(n,b) for n,b in spec['files'] if Path(n).suffix.lower() in ('.wav','.flac','.ogg','.mp3','.csv') or n in ('README.md','LICENSE','NOTICE_NO_COMMERCIAL_USE.txt')]
    print('MLAAD-tiny snapshot',TINY_REV,len(files),spec['total_bytes'],flush=True)
    from concurrent.futures import ThreadPoolExecutor
    import threading
    local=threading.local()
    audio_suffixes=('.wav','.flac','.mp3','.ogg')
    def obtain(item):
        name,size=item
        dest=base/name
        if dest.is_file() and dest.stat().st_size==size:return
        dest.parent.mkdir(parents=True,exist_ok=True)
        part=dest.with_suffix(dest.suffix+'.part')
        if not hasattr(local,'session'):local.session=requests.Session()
        for attempt in range(3):
            remaining=budget['data_deadline']-time.time()
            if remaining<=0:raise TimeoutError('original four-hour data deadline')
            text_file=dest.suffix.lower() not in audio_suffixes
            action='raw' if text_file and attempt!=1 else 'resolve'
            url=f'{TINY_HOST}/datasets/{TINY_REPO}/{action}/{TINY_REV}/'+quote(name,safe='/')
            offset=part.stat().st_size if part.exists() and not text_file else 0
            if offset>=size:offset=0
            headers={'Accept-Encoding':'identity'}
            if offset:headers['Range']=f'bytes={offset}-'
            try:
                with local.session.get(url,stream=True,headers=headers,timeout=(min(7,remaining),min(15,remaining))) as response:
                    response.raise_for_status()
                    append=offset and response.status_code==206
                    if response.status_code==206 and response.headers.get('Content-Range')!=f'bytes {offset}-{size-1}/{size}':
                        raise ValueError('unexpected original file range')
                    with part.open('ab' if append else 'wb') as f:
                        for chunk in response.iter_content(2**18):
                            if time.time()>=budget['data_deadline']:raise TimeoutError('original four-hour data deadline')
                            f.write(chunk)
                if part.stat().st_size!=size:raise ValueError('incorrect file length')
                part.replace(dest)
                return
            except (requests.RequestException,ValueError) as err:
                print('retry',attempt+1,name,type(err).__name__,flush=True)
                if attempt==2:raise
    required=[*files,('original/LICENSE',1535)]
    missing=[(name,size) for name,size in required if not (base/name).is_file() or (base/name).stat().st_size!=size]
    # The second transfer slot is free after the final English shard and principal source finish.
    workers=2 if (INV/'tiny-last-shard.json').is_file() and (DATA/'generated_audio.zip').is_file() and (DATA/'generated_audio.zip').stat().st_size==28918626084 else 1
    print('remaining official files',len(missing),'transfer slots',workers,flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(obtain,missing):pass
    rows=[]
    for name,size in files:
        if Path(name).suffix.lower() in audio_suffixes:
            parts=Path(name).parts
            y=int(parts[0]=='fake')
            rows.append(dict(id='MLAAD-tiny/'+name,label=y,audio=str((base/name).resolve()),generator=parts[2] if y else 'original'))
    publish('tiny',rows,version=TINY_REV,genuine='author original/en',downloaded_bytes=sum(b for _,b in files),
            groups=dict(Counter(r['generator'] for r in rows)),project_use='No exact tiny snapshot prior use found in project stage records; upstream overlap unknown.')


def prefetch_tiny_metadata():
    """Use the main source's slot only after its last requested byte range finishes."""
    import requests
    budget=read(RUN/'budget.json')
    mid=read(INV/'wavefake-transfer.json')['middle']
    while (DATA/'generated_audio.zip').stat().st_size<mid and time.time()<budget['data_deadline']:time.sleep(5)
    if time.time()>=budget['data_deadline']:raise TimeoutError('original data cutoff')
    base=DATA/'MLAAD-tiny';s=requests.Session()
    files=read(INV/'tiny-files.json')['files']
    targets=[(n,b) for n,b in files if n.endswith('.csv') or n in ('README.md','LICENSE','NOTICE_NO_COMMERCIAL_USE.txt')
             or (n.startswith('fake/en/') and n.endswith('.wav') and not (base/n).exists())]
    targets.append(('original/LICENSE',1535))
    written=0
    for name,size in targets:
        p=base/name
        if p.is_file() and p.stat().st_size==size:continue
        if time.time()>=budget['data_deadline']:raise TimeoutError('original data cutoff')
        r=s.get(f'{TINY_HOST}/datasets/{TINY_REPO}/resolve/{TINY_REV}/'+quote(name,safe='/'),timeout=(8,22))
        r.raise_for_status()
        if len(r.content)!=size:raise ValueError('official file length mismatch')
        p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.preparing');tmp.write_bytes(r.content);tmp.replace(p)
        written+=1
    print('metadata and residual fake files',written,flush=True)


def verify_tiny_metadata():
    import csv
    import soundfile as sf
    inv=read(INV/'tiny.json')
    if inv['status']!='READY':return
    if inv.get('language_checked'):return
    base=DATA/'MLAAD-tiny'
    rows=[json.loads(line) for line in (RUN/'manifests/tiny.jsonl').read_text().splitlines()]
    expected={r['generator']+'/'+Path(r['audio']).name for r in rows if r['label']}
    verified={}; unknown=Counter(); bad=[]
    licence=base/'original/LICENSE'
    if not licence.exists():
        if time.time()>read(RUN/'budget.json')['data_deadline']:raise TimeoutError('original license acquisition cutoff')
        import requests
        rep=requests.get(f'{TINY_HOST}/datasets/{TINY_REPO}/resolve/{TINY_REV}/original/LICENSE',timeout=(10,30))
        rep.raise_for_status()
        if len(rep.content)!=1535:raise ValueError('unexpected original audio license length')
        licence.write_bytes(rep.content)
    for path in sorted((base/'fake/en').glob('*/meta.csv')):
        with path.open(encoding='utf-8-sig',newline='') as f:
            first=f.readline();f.seek(0)
            try:sep=csv.Sniffer().sniff(first,delimiters='|,;\t').delimiter
            except csv.Error:sep='|'
            for r in csv.DictReader(f,delimiter=sep):
                raw=(r.get('path') or '').replace('\\','/')
                if not raw:continue
                key=path.parent.name+'/'+Path(raw).name
                if key not in expected:continue
                language=(r.get('language') or '').strip().lower()
                if language and language not in ('en','eng','english','en-us','en_us','en-gb','en_gb'):bad.append((key,language))
                verified[key]=language
    for r in rows:
        if r['label']:
            key=r['generator']+'/'+Path(r['audio']).name
            if not verified.get(key):unknown[r['generator']]+=1
    if bad:
        inv.update(status='NOT_READY',error='Author language mismatch in predeclared English scope',mismatches=bad[:20])
        save(INV/'tiny.json',inv);return
    failures={}
    for r in rows:
        try:
            audio,sr=sf.read(r['audio'],dtype='float32')
            if sr<=0 or len(audio)==0:raise ValueError('empty WAV')
        except (OSError,RuntimeError,ValueError) as e:failures[r['id']]=repr(e)
    inv.update(language_checked=True,original_audio_license=str(licence),downloaded_bytes=inv['downloaded_bytes']+licence.stat().st_size,missing_language_metadata_by_generator=dict(unknown),
               language_basis='All English directory IDs retained; per-file fake language checked where supplied; author original/en for reference.',
               decodable=len(rows)-len(failures),decode_failures=failures)
    save(INV/'tiny.json',inv)

def main():
    p=argparse.ArgumentParser();p.add_argument('role',choices=('cosg','tiny','verify-tiny','prefetch-tiny'))
    arg=p.parse_args().role
    start=time.time()
    try:
        if arg=='verify-tiny':
            limit=read(RUN/'budget.json')['data_deadline']
            while not (INV/'tiny.json').exists() and time.time()<limit:time.sleep(15)
            if (INV/'tiny.json').exists():verify_tiny_metadata()
            else:raise TimeoutError('tiny scope not ready by original data deadline')
        else:{'cosg':cosg,'tiny':tiny,'prefetch-tiny':prefetch_tiny_metadata}[arg]()
    except Exception as e:
        save(INV/(arg+'.json'),dict(status='NOT_READY',error=repr(e)))
        raise
    finally:
        save(RUN/'logs'/f'{arg}-prepare.execution.json',dict(command=[sys.executable,*sys.argv],seconds=time.time()-start,exit_code=int(sys.exc_info()[0] is not None)))


if __name__=='__main__':main()
