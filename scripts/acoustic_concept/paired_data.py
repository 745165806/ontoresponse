"""Fixed LJSpeech source split, vocoder family split, and equal-exposure pair batches."""
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import wave
import zipfile

import numpy as np
from ontoresponse.common import atomic_json, read_jsonl, write_jsonl
from ontology_followup_run import OLD, PARENT, RUN as BASE, read
from .followup_eval import external_audio, manifest
from .frontends import SAMPLES

RUN=Path('reports/paired-generation-relations/run-20261127-141042')
M=RUN/'manifests'
B2=Path('reports/frozen-b2-cross-source/run-20261127-095923')
STAGES=Path('reports/ontology-research-stages123/run-20261126-205010')
SIX=('check_vcc','history19','history21la','history_itw','cosg','tiny')
FAMILY={'MelGAN':'melgan','MelGAN-L':'melgan','Full-Band-MelGAN':'melgan','Multi-Band-MelGAN':'melgan',
        'HiFi-GAN':'hifigan','WaveGlow':'waveglow','Parallel-WaveGAN':'parallelwavegan'}
LINK='https://zenodo.org/records/5642694'
LJ=re.compile(r'(?<![a-z0-9])LJ(\d{3})[-_](\d{4})(?!\d)',re.I)


def stable(value):
    return hashlib.blake2b(('17:'+value).encode(),digest_size=8).digest(),value


def source_ids(value):
    return {'LJ'+a+'-'+b for a,b in LJ.findall(str(value))}


def size_info(obj):
    with wave.open(obj,'rb') as w:
        n,sr=w.getnframes(),w.getframerate()
        assert n>0 and w.getnchannels()==1 and sr>0
        return n,sr


def overlap(train_sources):
    tiny_meta={}
    for p in (BASE/'downloads/MLAAD-tiny/fake/en').glob('*/meta.csv'):
        with p.open(encoding='utf-8-sig') as f:
            first=f.readline();f.seek(0)
            sep=csv.Sniffer().sniff(first,delimiters='|,;\t').delimiter
            for r in csv.DictReader(f,delimiter=sep):
                tiny_meta[(p.parent.name,Path(r.get('path','')).name)]=[r.get(k,'') for k in ('original_file','reference_file','reference_speaker')]
    result={}
    for role in SIX:
        rows=read_jsonl(manifest(role));excluded=[];known_hash_fields=set();meta_count=0
        for r in rows:
            parts=[v for k,v in r.items() if k in ('id','audio','origin_id','acoustic_source','base_recording_id','source_ids','source_group','source_id','original_file','original_path','reference_file')]
            if role=='tiny':
                meta=tiny_meta.get((r['generator'],Path(r['audio']).name))
                if meta:parts+=meta;meta_count+=1
            known_hash_fields.update(k for k in r if 'hash' in k or 'sha' in k)
            hit=source_ids(parts)&train_sources
            if hit:excluded.append({'id':r['id'],'LJSpeech_source_ids':sorted(hit)})
        result[role]=dict(manifest=str(manifest(role)),size=len(rows),excluded=excluded,shared_hash_fields=sorted(known_hash_fields),author_tiny_metadata_joined=meta_count)
    atomic_json(M/'known-overlap.json',dict(sources=result,scope='Published source fields and canonical LJ IDs, tiny original_file and reference fields. No common pre-existing waveform hashes in these manifests. Missing provenance remains unknown; shared speaker/text alone is not a match.'))
    return result


def prepare():
    if (M/'inventory.json').exists():return
    inventory=read(BASE/'data_inventory/wavefake.json')
    assert inventory['status']=='READY' and not inventory['decode_failures'] and inventory['n']==inventory['decodable']
    rows=read_jsonl(manifest('wavefake'));real={};fakes=[];excluded=[]
    for r in rows:
        if r['kind']=='tts':
            excluded.append(dict(id=r['id'],reason='complete TTS out of pairing scope'));continue
        sid,=source_ids(Path(r['id']).name)
        if r['label']==0:
            assert sid not in real
            n,sr=size_info(r['audio']);real[sid]=(r,n/sr)
        else:
            assert r['kind']=='vocoder' and r['generator'] in FAMILY
            fakes.append((sid,r))
    assert len(real)==13100
    asv=read_jsonl(OLD/'manifests/fit.jsonl'); assert len(asv)==25380
    mandatory=set.union(set(),*(source_ids([r.get('acoustic_source'),r['id'],r['audio']]) for r in asv)) & real.keys()
    ordered=sorted(set(real)-mandatory,key=stable);n=len(real);cut=round(.7*n);nd=round(.15*n)
    assert len(mandatory)<=cut
    ordered=sorted(mandatory)+ordered
    splits={s:'train' if i<cut else 'dev' if i<cut+nd else 'audit' for i,s in enumerate(ordered)}
    families=sorted(set(FAMILY.values()),key=stable)
    assert len(families)>=4
    genrole={g:('dev-held' if f==families[0] else 'audit-held' if f==families[1] else 'seen') for g,f in FAMILY.items()}
    pairs=[];keyset=set();stats=defaultdict(list)
    with zipfile.ZipFile(fakes[0][1]['audio']) as z:
        for sid,r in fakes:
            g=r['generator'];assert sid in real and (sid,g) not in keyset
            keyset.add((sid,g));rr,rd=real[sid]
            with z.open(r['member']) as fp:n,sr=size_info(fp)
            fd=n/sr;stats[g].append(fd-rd)
            split=splits[sid];role=genrole[g]
            panels={'train':{'seen':'fit'},'dev':{'seen':'dev_seen','dev-held':'dev_held'},'audit':{'seen':'audit_seen','audit-held':'audit_held'}}
            panel=panels[split].get(role,'unused')
            pairs.append(dict(source_id=sid,real_id=rr['id'],fake_id=r['id'],real_path=rr['audio'],fake_path=r['audio'],member=r['member'],
                              generator_id=g,generator_family=FAMILY[g],relation_source='WaveFake v1.2.0 original Mel resynthesis; author archive LJ stem',
                              real_duration=rd,fake_duration=fd,split=split,generator_role=role,panel=panel,
                              duration_bin=int(min(rd,fd,SAMPLES/16000)),speaker='LJSpeech/Linda Johnson'))
    write_jsonl(M/'pairs.jsonl',pairs);write_jsonl(M/'excluded.jsonl',excluded)
    write_jsonl(M/'source-splits.jsonl',[dict(source_id=s,split=splits[s],versions=sum((s,g) in keyset for g in FAMILY)) for s in ordered])
    by=defaultdict(list)
    for r in pairs:by[r['panel']].append(r)
    for panel in ('fit','dev_seen','dev_held','audit_seen','audit_held'):
        ppl=by[panel];write_jsonl(M/(panel+'-pairs.jsonl'),ppl)
        rs={r['real_id']:dict(id=r['real_id'],audio=r['real_path'],source_id=r['source_id'],label=0,generator='LJSpeech') for r in ppl}
        fs=[dict(id=r['fake_id'],audio=r['fake_path'],member=r['member'],source_id=r['source_id'],label=1,generator=r['generator_id']) for r in ppl]
        if panel!='fit':write_jsonl(M/(panel+'.jsonl'),[rs[k] for k in sorted(rs)]+sorted(fs,key=lambda r:r['id']))
    spot={}
    for g in FAMILY:
        candidates=sorted([r for r in pairs if r['generator_id']==g],key=lambda r:stable(r['source_id']))[:3]
        spot[g]=[]
        for r in candidates:
            a=external_audio(r['real_path']);b=external_audio(r['fake_path'],r['member'])
            length=min(len(a),len(b))//320*320
            envelopes=[np.sqrt((x[:length].reshape(-1,320)**2).mean(1)) for x in (a,b)]
            spot[g].append(dict(source_id=r['source_id'],real_id=r['real_id'],fake_id=r['fake_id'],duration_diff_s=r['fake_duration']-r['real_duration'],
                                energy_envelope_correlation=float(np.corrcoef(*envelopes)[0,1])))
    bounds={g:[float(min(v)),float(np.median(v)),float(max(v))] for g,v in stats.items()}
    # Differences exceeding 100 ms require investigation, never automatic score-based exclusions.
    unusual=[dict(source_id=r['source_id'],generator=r['generator_id'],delta=r['fake_duration']-r['real_duration']) for r in pairs if abs(r['fake_duration']-r['real_duration'])>.1]
    write_jsonl(M/'duration-review.jsonl',unusual)
    train_ids={s for s,v in splits.items() if v=='train'}
    overlap(train_ids)
    dev=read_jsonl(OLD/'manifests/dev19.jsonl');bad=set(read(OLD/'manifests/overlap.json')['dev19']['matched_ids'])
    clean=[r for r in dev if r['id'] not in bad]
    assert len(clean)==16483 and len({r['source_id'] for r in by['fit']} & {r['source_id'] for r in by['audit_held']})==0
    write_jsonl(M/'clean19.jsonl',clean)
    atomic_json(M/'inventory.json',dict(archive_source=LINK,release='WaveFake 1.2.0 / official LJSpeech 1.1',families=FAMILY,generator_roles=genrole,
         family_order=families,source_splits=dict(Counter(splits.values())),known_parent_gradient_or_stats_LJ_ids=sorted(mandatory),complete_pairs=len(pairs),
         panels={k:len(v) for k,v in by.items()},excluded_tts=len(excluded),duration_differences_min_median_max_seconds=bounds,
         unusual_duration_count=len(unusual),spot=spot,per_source_versions=dict(Counter(sum((s,g) in keyset for g in FAMILY) for s in real)),
         asv_train=str(OLD/'manifests/fit.jsonl'),clean19=str(M/'clean19.jsonl'),old_stage_configs=[str(r/'config.json') for r in (BASE,STAGES,B2)],
         exposure='C and SSL detector trained on ASV19, documented fit-only statistics. Third-party TTA development used 4096 WaveFake clips. Full official English WaveFake previously scored, not blind. SSL pretraining and all historical exposure incompletely known.',
         no_training_on_held=True))
    print('Locked metadata',len(pairs),genrole,{k:len(v) for k,v in by.items()},'duration differences',bounds,flush=True)


def batches(pairs,seed,epoch):
    rng=np.random.default_rng(np.random.SeedSequence([seed,epoch,11]))
    groups=defaultdict(list)
    for i,r in enumerate(pairs):groups[r['generator_id'],r['duration_bin']].append(i)
    seq=[]
    for key in sorted(groups):
        order=rng.permutation(groups[key])
        for a in range(0,len(order),8):seq.append(order[a:a+8])
    rng.shuffle(seq)
    av=np.random.default_rng(np.random.SeedSequence([seed,epoch,12])).permutation(25380)
    return [av[a:a+16] for a in range(0,len(av),16)],seq


if __name__=='__main__':
    prepare()
