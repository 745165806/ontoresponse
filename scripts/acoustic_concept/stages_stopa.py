"""Author-defined STOPA training scope, traceable parents, and frozen native inputs."""
from collections import Counter,defaultdict
import csv
import itertools
import json
import os
from pathlib import Path
import re
import time

import numpy as np
from .stages_schema import RUN,PARENT
OLD=Path('reports/acoustic-concept-full/run-20261125-094936')
STOPA=Path(os.environ.get('ONTORESPONSE_STOPA_ROOT', 'data/STOPA/extracted/STOPA'))
SYSTEMS=['AA11','AA12','AA13']


def read(p):return json.loads(Path(p).read_text())


def make_pool():
    from ontoresponse.common import atomic_json,read_jsonl
    import soundfile as sf
    attacks=read(STOPA/'metadata/attacks.json')
    components={s:attacks[s] for s in SYSTEMS}
    dataset=RUN/'data_inventory'
    no_source=set();forbidden_targets=set()
    for role in ('dev19','history19','history21la','dev_vcc','check_vcc','history_itw'):
        rows=read_jsonl(OLD/'manifests'/f'{role}.jsonl')
        for r in rows:
            if r.get('acoustic_source'):no_source.add(r['acoustic_source'])
            if (r.get('speaker_id') or '').startswith('vctk:'):forbidden_targets.add(r['speaker_id'][5:])
    fit=read_jsonl(OLD/'manifests/fit.jsonl')
    train_speakers={r['speaker_id'][5:] for r in fit if r['speaker_id'].startswith('vctk:')}
    excluded_reference_speakers={s.split('_')[0] for s in no_source}
    by_system=defaultdict(list);summary={};rejected=Counter()
    for system in sorted(attacks):
        path=STOPA/'metadata/metadata_protocols'/f'{system}_metadata.txt'
        with path.open() as h:original={r['Filename'] for r in csv.DictReader(h,delimiter='\t') if r['Set']=='trn'}
        protocol=STOPA/'EET/protocols'/f'{system}_EET.txt'
        with protocol.open() if protocol.is_file() else open('/dev/null') as h:
            eet={r['Filename']:r for r in csv.DictReader(h,delimiter=' ')}
        existing=[n for n in original if (STOPA/'EET/wav'/n).is_file()]
        summary[system]=dict(metadata_original_trn=len(original),EET_protocol=len(eet),present_original_trn_in_EET=len(existing))
        for name in sorted(existing):
            if system not in SYSTEMS or name not in eet:continue
            record=eet[name]
            if record['IsCorrupted']!='False' or record['Label']!='spoof':rejected['author_flag']+=1;continue
            parts=Path(name).stem.split('_')
            target=parts[3]
            if not target in train_speakers or target in forbidden_targets:rejected['target_role']+=1;continue
            if system in ('AA11','AA13') and target in excluded_reference_speakers:
                rejected['target_reference_might_overlap']+=1;continue
            if system=='AA11':
                assert re.fullmatch('[sc][0-9]+',parts[4]) and len(parts)==5
                source='stopa-tts:'+target+'/'+parts[4];source_spk=None
            else:
                assert len(parts)==6 and re.fullmatch('p[0-9]+',parts[4]) and parts[5].isdigit()
                source=parts[4]+'_'+parts[5];source_spk=parts[4]
                if source in no_source:rejected['known_held_out_waveform']+=1;continue
            by_system[system].append(dict(id='STOPA/'+name,audio=str(STOPA/'EET/wav'/name),label=1,attack=system,
                speaker=target,official_speaker=record['SpkID'],source=source,source_speaker=source_spk,
                reference_speaker=target if system in ('AA11','AA13') else None,
                original_split='trn',release_role='EET',acoustic_model=attacks[system]['acoustic_model_id'],
                vocoder=attacks[system]['vocoder_model_id']))
    rng=np.random.default_rng(1701);selected=[]
    # Visit every eligible origin in randomized rounds before picking another derivative.
    for i,k in enumerate(SYSTEMS):
        grouped=defaultdict(list)
        for r in by_system[k]:grouped[r['source']].append(r)
        keys=sorted(grouped);rng.shuffle(keys)
        for key in keys:rng.shuffle(grouped[key])
        quota=8192//len(SYSTEMS)+int(i<8192%len(SYSTEMS))
        picked=[]
        while len(picked)<quota:
            before=len(picked)
            for key in keys:
                if grouped[key]:picked.append(grouped[key].pop())
                if len(picked)==quota:break
            if len(picked)==before:break
        selected.extend(picked)
    assert len(selected)==8192 and len({x['id'] for x in selected})==8192
    for r in selected:
        info=sf.info(r['audio'])
        if info.samplerate!=16000 or info.frames<160:raise ValueError(r['id'])
    with (dataset/'stopa-fit.jsonl').open('w') as out:
        for r in selected:out.write(json.dumps(r)+'\n')
    receipt=dict(status='READY',mode='AUX_ONLY',version='STOPA Zenodo 15606628, local official EET/metadata and README, CC BY 4.0',
                 official='https://zenodo.org/records/15606628',methods='https://arxiv.org/html/2505.19644v1',
                 local=str(STOPA),bytes_downloaded=0,archive='complete local distributed roles EET/TEE/Trials; scanned original trn and EET protocols',
                 published=summary,eligible={k:len(v) for k,v in by_system.items()},excluded=dict(rejected),
                 systems={k:sum(r['attack']==k for r in selected) for k in SYSTEMS},components=components,source_audio_exclusion_count=len(no_source),
                 selected=len(selected),unique_direct_VC_waveforms=len({r['source'] for r in selected if r['source_speaker']}),
                 distinct_TTS_target_prompt_groups=len({r['source'] for r in selected if not r['source_speaker']}),
                 distinct_target_reference_speakers=len({r['reference_speaker'] for r in selected if r['reference_speaker']}),
                 true_reference='Author releases spoof only. A matched VCTK collection with the same released VAD postprocessing and gains was not available. MAIN not admitted.',
                 overlap='VC source from published filename; compare exact VCTK waveform to original dev/history mappings. For AA11/AA13, secondary longest target reference is bounded by speaker; any target with a held-out source waveform is removed. Text alone never joins independent speakers.',
                 training='ASV only for detection BCE; identical selected STOPA audio for auxiliary supervision of every B3 arm. No cross-domain positive anchors. Components namespaced separately.',
                 mapping='Author local attacks.json, acoustic_models.json, vocoder_models.json; Table 1 and section 3.2 of STOPA paper. AA11 TTS, AA12 and AA13 VC.')
    atomic_json(dataset/'stopa.json',receipt)
    schema=read(RUN/'schemas/schema.json')
    schema['attacks']=[f'A{i:02}' for i in range(1,7)]+SYSTEMS
    for key in (*schema['rich'],'input'):
        schema['correct'][key].extend([-1]*3);schema['wrong'][key].extend([-1]*3)
    for key,pub in [('stopa_acoustic_model','acoustic_model_id'),('stopa_vocoder','vocoder_model_id')]:
        names=sorted({attacks[s][pub] for s in SYSTEMS})
        vals=np.array([names.index(attacks[s][pub]) for s in SYSTEMS])
        variants=sorted(set(itertools.permutations(vals)))
        scores=[np.count_nonzero(np.equal.outer(v,v)!=np.equal.outer(vals,vals)) for v in variants]
        which=int(np.argmax(scores))
        schema['rich'].append(key);schema['correct'][key]=[-1]*6+vals.tolist();schema['wrong'][key]=[-1]*6+list(map(int,variants[which]))
        schema['fields'][key]=dict(vocabulary=names,changed_ordered_pairs=int(scores[which]),source=str(STOPA/'metadata/attacks.json'))
    # Only task has an explicitly equivalent definition across corpora.
    task=schema['fields']['task']['vocabulary']
    schema['correct']['task'][-3:]=[task.index(v) for v in ('TTS','VC','VC')]
    schema['wrong']['task'][-3:]=[task.index(v) for v in ('VC','TTS','VC')]
    atomic_json(RUN/'schemas/b3.json',schema)
    document_component_keys()
    cfg=read(RUN/'config.json');cfg['stopa_mode']='AUX_ONLY';atomic_json(RUN/'config.json',cfg)
    print('selected',receipt['systems'],receipt['excluded'],flush=True)


def document_component_keys():
    directory=RUN/'schemas'
    schema=read(directory/'b3.json')
    with (directory/'system-keys.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['training_index','qualified_id','source_attack_id'])
        for idx,name in enumerate(schema['attacks']):
            w.writerow([idx,('ASV19:' if idx<6 else 'STOPA:')+name,name])
    components=read(STOPA/'metadata/attacks.json')
    with (directory/'stopa-attribute-sources.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['attack_id','attribute','value','status','source_url_or_path','locator'])
        for system in SYSTEMS:
            for name,key in [('stopa_acoustic_model','acoustic_model_id'),('stopa_vocoder','vocoder_model_id')]:
                w.writerow(['STOPA:'+system,name,'STOPA:'+components[system][key],'known',str(STOPA/'metadata/attacks.json'),system+'.'+key])
            w.writerow(['STOPA:'+system,'task','TTS' if system=='AA11' else 'VC','known','https://arxiv.org/html/2505.19644v1','Table 1, corresponding synthesis system'])
            for name in ('conversion','waveform_generator','input_processor','duration','speaker_representation','conversion_output'):
                w.writerow(['STOPA:'+system,name,'','unknown',str(STOPA/'metadata/attacks.json'),'No verified equivalence to this ASV19 attribute vocabulary'])

def cache():
    import torch
    from torch.utils.data import DataLoader
    from ontoresponse.common import read_jsonl,atomic_json
    from .data import collate
    from .experiment import setup,limit_audio_worker_threads
    from .frontends import SpeechFrames
    from .followup_eval import Inputs
    rows=read_jsonl(RUN/'data_inventory/stopa-fit.jsonl')
    cfg,device=setup(OLD);speech=SpeechFrames(cfg['expert'],cfg['crop'],device);speech.set_adapt(False)
    ds=Inputs(rows,cfg['crop'],False);dest=RUN/'stopa-cache'
    dest.mkdir(exist_ok=True);n=len(rows);then=time.time()
    if (dest/'done.json').exists():return
    marker=dest/'progress.json';begin=read(marker)['count'] if marker.exists() else 0
    def array(name,shape,dtype):
        path=dest/(name+'.npy')
        return np.lib.format.open_memmap(path,mode='r+' if path.is_file() else 'w+',shape=shape,dtype=dtype)
    wave=array('wave',(n,64600),'float32');length=array('length',(n,),'int64');margin=array('margin',(n,),'float32')
    frames=None
    loader=DataLoader(ds,batch_size=16,sampler=range(begin,n),num_workers=2,multiprocessing_context='spawn',
                      worker_init_fn=limit_audio_worker_threads,collate_fn=collate)
    with torch.inference_mode():
        for ix,inputs,bad in loader:
            if bad:raise ValueError(bad)
            wav,l,_=inputs
            h,m,_=speech.original(wav.to(device))
            if frames is None:frames=array('frames',(n,*h.shape[1:]),'float16')
            wave[ix]=wav.numpy();length[ix]=l.numpy();margin[ix]=m.cpu().numpy();frames[ix]=h.half().cpu().numpy()
            end=int(ix[-1])+1
            if end%1024==0 or end==n:
                for a in (wave,length,frames,margin):a.flush()
                atomic_json(marker,dict(count=end,n=n))
    np.save(dest/'ids.npy',np.array([r['id'] for r in rows]))
    atomic_json(dest/'done.json',dict(n=n,seconds=time.time()-then,train_only=True,base_checkpoint=cfg['expert'],exit_code=0))


def auxiliary_pool(device):
    import torch
    from .training import Split
    from ontoresponse.common import read_jsonl
    dest=RUN/'stopa-cache';rows=read_jsonl(RUN/'data_inventory/stopa-fit.jsonl')
    assert read(dest/'done.json')['n']==len(rows)
    d=Split.__new__(Split);d.device=device
    d.ids=np.load(dest/'ids.npy')
    assert np.array_equal(d.ids,[r['id'] for r in rows])
    d.frames=np.load(dest/'frames.npy',mmap_mode='r')
    d.wave=np.load(dest/'wave.npy',mmap_mode='r')
    d.raw=torch.from_numpy(np.load(dest/'margin.npy')).to(device)
    d.length=torch.from_numpy(np.load(dest/'length.npy')).to(device)
    d.attack=torch.tensor([6+SYSTEMS.index(r['attack']) for r in rows],device=device)
    d.target=torch.ones(len(rows),device=device)
    # The unconditional C detector has no use for a wrong-condition ordering.
    d.ranks=torch.arange(48,device=device,dtype=torch.uint8).expand(len(rows),48)
    origins={s:i for i,s in enumerate(sorted({r['source'] for r in rows}))}
    speakers=sorted({x for r in rows for x in (r['source_speaker'],r['reference_speaker']) if x})
    spks={s:i for i,s in enumerate(speakers)}
    d.origin=torch.tensor([[origins[r['source']],spks.get(r['source_speaker'],-1),spks.get(r['reference_speaker'],-1)] for r in rows],device=device)
    d.preload(['frames','wave'])
    return d
