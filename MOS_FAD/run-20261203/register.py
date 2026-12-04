import csv
import gzip
import random
from collections import Counter
from settings import *
import yaml


def register_s():
    data = []
    excluded = set(json.loads((OLD/"manifests/overlap.json").read_text())["dev19"]["matched_ids"])
    dev = [r for r in rows(OLD/"manifests/dev19.jsonl") if r["id"] not in excluded]
    assert len(dev)==16483
    rng=random.Random(1703)
    for component,role in [("vctk-component:p229","fit"),("vctk-component:p241","calibrate")]:
        for label in (0,1):
            pool=sorted([r for r in dev if r["source_group"]==component and r["label"]==label],key=lambda r:r["id"])
            data.extend(dict(r,split=role,domain="clean19") for r in rng.sample(pool,256))
    for r in rows(VCC/"manifest.jsonl"):
        data.append(dict(r,split={"vcc2018":"fit","vcc2020":"select"}[r["source"]],domain=r["source"]))
    for role in TESTS:
        data.extend(dict(r,split="test",domain=role) for r in rows(PILOT/f"{role}-audit.jsonl"))
    ids={r["id"] for r in data}
    assert len(data)==len(ids)==2816
    assert len({r['audio'] for r in data})==len(data)
    groups={}
    for r in data:
        assert Path(r["audio"]).is_file()
        assert groups.setdefault(r["source_group"],r["split"])==r["split"]
    with (RUN/"S/manifest.jsonl").open("w") as f:
        for r in data: f.write(json.dumps(r,sort_keys=True)+"\n")
    ops={s['id']:s for s in yaml.safe_load((ROOT/"configs/probes.yaml").read_text())['probes']}
    desc=[]
    for i,v in enumerate(VIEWS):
        for j,e in enumerate(EXPERTS):
            k=3*i+j
            desc.append(dict(index=k,detector=e,view=v,operation=ops.get(v,dict(operation="identity")),
                             representation="bonafide - spoof logit" if i==0 else "view minus original in bonafide margin",
                             input_version="round1 FP32 complete waveform probe, then 16 kHz start 0, repeat to 64600",
                             correct_group=GROUPS[k],wrong_group=WRONG[k]))
    dump(RUN/"S/features.json",desc)
    dump(RUN/"S/protocol.json",dict(primary="inthewild 256 historical fixed sample, ROC interpolated EER D-C in percentage points",
        contrasts=["D-C","D-E","D-A"],secondary=TESTS[1:],seeds=[17,29,43],conditional="NISQA_TTS_v1 original audio, unrounded; no truncation or clipping",
        fit="whole clean19 p229 (256 per class deterministic using seed 1703), and all 512 VCC2018 benchmark",
        selection="VCC2020 whole original 512-record benchmark, minimum EER then balanced BCE then earlier epoch then smaller lambda",
        calibration="clean19 p241 256 real, 256 spoof. Negate bona logit; spoof if >= nextafter at genuine boundary, <=1% empirical FPR",
        exposure="2019 dev seen by original checkpoint selection; known train/dev cross-source removed. VCC is DF historical development. All 3 test panels previously exposed, 2019/2021 LA can share underlying sources",
        curves="whole components, ceil(f*N) in fixed order clean19-p229 then VCC2018. 25 and 50% coincide at one component. No resplitting VCC.",
        groups=GROUPS,wrong_groups=WRONG,standardization="per fit size only, population sd; constant z gets unit scale; MOS sd <1e-6 aborts",
        training="CPU float64 full batch Adam lr 0.03; natural-frequency mean BCE; max 120 epochs, patience 20 lexicographic selection; each grid includes epoch 1",
        grid=[0,.01,.1,1],initialization="mos_group_gate initial_parameters(seed); B readout copied, additive MOS coefficient zero; C/D/E no additive MOS",
        uncertainty="paired speaker-cluster percentile bootstrap 1000 draws seed 1717; paired mean of 3 fixed seeds per draw. Report each domain separately, no iid seed pooling",
        R="No alternative MOS may filter for the exact R reproduction; endpoints included at 3 and 4; true probability override only for raw MOS strictly below 2.5 or above 4.",
        test_policy="fixed pre-existing pilot panels, all rows; only open test outcomes after fitting and thresholds locked"))
    print('S role and class counts',Counter((r['split'],r['domain'],r['label']) for r in data))


def register_r():
    counts={}
    with gzip.open(RUN/"R/manifest.tsv.gz","wt") as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['id','dataset','official_split','role','label','audio_relative_to_LA'])
        for part,kind in [('train','trn'),('dev','trl'),('eval','trl')]:
            cf=Counter(); seen=set(); protocol=LA/f'ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{part}.{kind}.txt'
            for l in protocol.open():
                _,i,_,_,y=l.split()
                p=Path(f'ASVspoof2019_LA_{part}/flac/{i}.flac')
                assert i not in seen and (LA/p).is_file()
                seen.add(i);cf[y]+=1
                w.writerow([i,'2019_LA',part,{'train':'fit_after_filter','dev':'early_stop_after_filter','eval':'inventory_only'}[part],y,p])
            counts['2019_'+part]=cf
        audio={}
        for dr in (LA/'ASVspoof2021_DF_eval').glob('*/ASVspoof2021_DF_eval/flac'):
            for p in dr.glob('*.flac'):
                if p.stem in audio: raise ValueError(p)
                audio[p.stem]=p.relative_to(LA)
        key=LA/'ASVspoof2021_DF_keys_full/DF/CM/trial_metadata.txt'; found=set()
        for line in key.open():
            a=line.split();i,y,subset=a[1],a[5],a[7]
            assert i not in found and y in ['bonafide','spoof']
            found.add(i);counts.setdefault('DF_'+subset,Counter())[y]+=1
            w.writerow([i,'2021_DF',subset,'official_eval_and_inventory' if subset=='eval' else 'inventory',y,audio.get(i,'MISSING')])
    counts['DF_inventory']=dict(keys=len(found),audio=len(audio),missing_audio=len(found-audio.keys()),extra_audio=len(audio.keys()-found))
    dump(RUN/"R/coverage.json",counts)
    print(counts)
if __name__=='__main__':
    register_s()
    register_r()
