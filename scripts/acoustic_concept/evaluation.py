"""Development-only model/threshold lock and streamed common-list evaluation."""
import csv
from pathlib import Path
import time

import numpy as np
import torch

from ontoresponse.common import atomic_json,read_jsonl
from scripts.artifact_relational.residual_regularization import save_predictions
from .data import archive_margin,old_a16,tensors
from .frontends import Acoustic,SpeechFrames
from .heads import Head,normalized
from .training import policy,read,metrics

ROLES=('check_vcc','history19','history21la','history_itw')


def threshold(scores, y):
    bona=np.sort(np.asarray(scores,dtype=np.float64)[y==0])
    if len(bona)==0 or not np.isfinite(bona).all():
        raise ValueError("Missing finite genuine development scores")
    k=int(np.floor(.01*len(bona)))
    tau=float(np.nextafter(bona[len(bona)-k-1], np.inf))
    return dict(tau=tau,k=k,dev_n_real=len(bona),actual_dev_fpr=float((bona>=tau).mean()),comparison='>=',score_dtype='float64')


def lock(cfg,out):
    rules=policy(out)
    role=rules['threshold_role']
    dataset='dev19' if role.startswith('dev19') else role
    rows=read_jsonl(out/'manifests'/f'{dataset}.jsonl')
    y=np.array([r['label'] for r in rows])
    excluded=set(read(out/'manifests/overlap.json')[dataset]['matched_ids'])
    keep=np.asarray([r['id'] not in excluded for r in rows]) if role.endswith('_no_known_overlap') else np.ones(len(y),bool)
    if int(keep.sum()) != rules['expected_dev19_selected'] or int((keep & (y==0)).sum()) != rules['expected_dev19_selected_real']:
        raise ValueError("Operating threshold population differs from the user-confirmed development policy")
    choices=[dict(tag='S',model='S',phase='fixed',seed=None,count=0,checkpoint=cfg['expert']['checkpoint'])]
    choices.append(dict(tag='A16-L',**read(out/'selected-linear.json')))
    for phase in ('frozen','adapt'):
        for tag,item in read(out/f'selected-{phase}.json').items():
            choices.append(dict(tag=tag+('-FT' if phase=='adapt' else ''),**item))
    if len(set(i['tag'] for i in choices))!=32:
        raise ValueError("Missing unique selected models")
    from .decoder_repair import common_margin
    vcc_rows=read_jsonl(out/'manifests/dev_vcc.jsonl')
    vcc_y=np.array([r['label'] for r in vcc_rows])
    for item in choices:
        if item['tag']=='S':
            scores=archive_margin(cfg,dataset,rows)
            vcc=common_margin(out,'dev_vcc',[r['id'] for r in vcc_rows],archive_margin(cfg,'dev_vcc',vcc_rows))
        else:
            with np.load(Path(item['checkpoint']).with_name('dev.npz')) as z:
                scores=z[dataset]
                vcc=z['dev_vcc']
        full=metrics(y,scores)
        clean=metrics(y[keep],scores[keep])
        vcc_metrics=metrics(vcc_y,vcc)
        j=.5*(clean['eer']+vcc_metrics['eer'])
        tie=.5*(clean['balanced_bce']+vcc_metrics['balanced_bce'])
        if item['tag']!='S' and (item['j']!=j or item['tie_bce']!=tie):
            raise ValueError(f"Saved development scores disagree with the selected checkpoint for {item['tag']}")
        item['development_metrics']=dict(dev19=full,dev19_no_known_overlap=clean,dev_vcc=vcc_metrics,j=j,tie_bce=tie)
        item['threshold']=dict(role=role,space='spoof_margin' if item['tag']=='S' else 'spoof_logit',**threshold(scores[keep],y[keep]))
        if item['threshold']['k'] != 15 or item['threshold']['actual_dev_fpr'] > .01:
            raise ValueError(f"Invalid 1% development operating point for {item['tag']}")
    development_input=read(out/'common-input/dev_vcc.json')
    atomic_json(out/'selected_models.json',dict(instances=choices,scope=list(ROLES),selection=rules,historical_exposure=True,
                fixed_ssl_input_policy=development_input['policy'],development_input_changes=len(development_input['changed']),
                development_input_details='common-input/dev_vcc.json'))
    return dict(selected=len(choices),threshold_role=role)


def write_evidence(out,row,role,wave,length,acoustic,masks,ref,scores,instances,changes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.signal.windows import hann
    name=row['id'].replace('/','_')
    folder=out/'evidence'/role
    folder.mkdir(parents=True,exist_ok=True)
    val=[a.detach().cpu().numpy() for a in acoustic]
    masks=[a.cpu().numpy() for a in masks]
    samples=wave.detach().cpu().numpy()[:length]
    frames=np.lib.stride_tricks.sliding_window_view(samples,400)[::160] if length>=400 else np.empty((0,400))
    stft=np.fft.rfft(frames*hann(400,sym=False),n=512,axis=1)
    ac_time=(np.arange(len(val[0]))*160+199.5)/16000
    limit=64600/16000
    fig,axes=plt.subplots(5,1,figsize=(10,8),sharex=True,layout='constrained')
    axes[0].plot(np.arange(length)/16000,samples,lw=.35);axes[0].set_ylabel('Amplitude (FS)')
    def draw(ax,matrix,mask,label,unit,limits=None,high=None):
        im=np.ma.masked_invalid(matrix.T)
        im=np.ma.masked_array(im,mask=np.broadcast_to(~mask,im.shape)|np.ma.getmaskarray(im))
        end=(len(matrix)*160+119.5)/16000
        if len(matrix):
            artist=ax.imshow(im,aspect='auto',origin='lower',interpolation='nearest',extent=[119.5/16000,end,0,high or matrix.shape[-1]],
                             vmin=limits[0] if limits else None,vmax=limits[1] if limits else None)
            fig.colorbar(artist,ax=ax,pad=.01,label=unit)
        ax.set_ylabel(label)
    draw(axes[1],10*np.log10(np.maximum(np.abs(stft)**2/400**2,1e-12)),np.ones(len(stft),bool),'Frequency (Hz)','dB re FS²',(-95,-5),8000)
    draw(axes[2],val[0],masks[0],'LFCC c0–19','LFCC')
    draw(axes[3],val[1],masks[1],'Δ / Δ² index','LFCC differences')
    phase=val[2]
    phase_mask=phase[:,510:]>0
    angle=np.where(phase_mask,np.arctan2(phase[:,255:510],phase[:,:255]),np.nan)
    draw(axes[4],angle,masks[2],'Phase Δ (bins)','radians',(-np.pi,np.pi))
    for ax in axes:
        ax.axvspan(length/16000,limit,color='grey',alpha=.18);ax.set_xlim(0,limit)
    axes[-1].set_xlabel('Seconds from input start (grey = outside real audio)')
    focus=['S','R-17','R-17-FT']
    table={q['tag']:(float(s),q['threshold']['tau']) for q,s in zip(instances,scores)}
    fig.suptitle(f"{role} / {row['id']}   valid {length/16000:.3f} s\n"+
                 '    '.join(f'{k} {table[k][0]:.3f} (τ {table[k][1]:.3f})' for k in focus))
    fig.savefig(folder/(name+'.png'),dpi=110)
    plt.close(fig)
    records=[]
    for w in range(16):
        t0,t1=w*limit/16,(w+1)*limit/16
        at=(ac_time>=t0)&(ac_time<t1)
        for concept,values,mask,refname,unit in [
            ('envelope_c0',val[0][:,0],masks[0],'static','orthonormal LFCC c0'),
            ('dynamics_delta_c0',val[1][:,0],masks[1],'dynamic','two-frame regression difference of c0'),
            ('phase_cosine',phase[:,:255],phase_mask,'phase_cos_sin','mean real part of unit cross-spectrum on valid bins')]:
            sel=mask & (at if mask.ndim==1 else at[:,None])
            records.append(dict(sample_id=row['id'],concept=concept,t_start=t0,t_end=t1,measurement=float(values[sel].mean()) if sel.any() else None,
                                unit_or_definition=unit,valid=bool(sel.any()),train_reference=dict(fit_genuine_mean=ref[refname]['mean'][0],n=ref[refname]['n'][0])))
    atomic_json(folder/(name+'.json'),dict(id=row['id'],role=role,label=row['label'],valid_samples=length,records=records,figure=name+'.png',
                                          scores={k:dict(score=v[0],tau=v[1],pred=int(v[0]>=v[1])) for k,v in table.items()},sensitivity=changes))


def evaluate(_,out):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    from .decoder_repair import verify
    from .training import idle_training_devices
    cfg=read(out/'config.json')
    if len(read(out/'selected_models.json')['instances'])!=32:
        raise ValueError('All instances must be locked before the evaluation')
    verify(cfg,out,'check_vcc')
    devices=idle_training_devices(torch.device('cuda',torch.cuda.current_device()))[:len(ROLES)]
    loads={i:0 for i in devices}
    assignments={i:[] for i in devices}
    for role in sorted(ROLES,key=lambda r:-cfg['roles'][r][1]):
        index=min(loads,key=loads.get)
        assignments[index].append(role)
        loads[index]+=cfg['roles'][role][1]
    for roles in assignments.values():
        roles.sort(key=ROLES.index)
    print('evaluate GPU allocations',assignments,flush=True)
    workers=max(1,4//len(devices))
    if len(devices)==1:
        return evaluate_roles(out,devices[0],assignments[devices[0]],workers)
    with ProcessPoolExecutor(len(devices),mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(evaluate_roles,out,i,roles,workers) for i,roles in assignments.items()]
        return {k:v for job in futures for k,v in job.result().items()}


def evaluate_roles(out,index,roles,workers):
    from .experiment import setup,loader
    from .decoder_repair import common_margin
    torch.cuda.set_device(index)
    cfg,device=setup(out)
    selected=read(out/'selected_models.json')['instances']
    speech=SpeechFrames(cfg['expert'],cfg['crop'],device)
    speech.set_adapt(False)
    front=Acoustic().to(device)
    moments=read(out/'stats.json')
    stats=tensors(moments['fit'],device)
    heads={};blocks={}
    for rec in selected:
        if rec['phase'] not in ('frozen','adapt'):continue
        model=Head(rec['model'],speech.dimension).to(device).eval()
        saved=torch.load(rec['checkpoint'],map_location='cpu',weights_only=False)
        model.load_state_dict(saved['head'])
        heads[rec['tag']]=model
        if rec['phase']=='adapt':
            blocks[rec['tag']]={k:v.to(device) for k,v in saved['blocks'].items()}
        del saved
    baseline={k:v.detach().clone() for k,v in speech.last.state_dict().items()}
    legacy=old_a16()
    cases={(r['role'],r['id']) for r in read_jsonl(out/'evidence/cases.jsonl')}
    result={}
    for role in roles:
        rows=read_jsonl(out/'manifests'/f'{role}.jsonl')
        archive=archive_margin(cfg,role,rows)
        ids=np.asarray([r['id'] for r in rows])
        if role=='check_vcc':
            archive=common_margin(out,role,ids,archive)
        labels=np.asarray([r['label'] for r in rows])
        folder=out/'predictions'/role
        folder.mkdir(parents=True,exist_ok=True)
        final=folder/'scores.npz'
        n=len(rows);tags=[r['tag'] for r in selected]
        if final.exists():
            with np.load(final) as z:
                if z['scores'].shape!=(n,32) or not np.array_equal(z['ids'],ids) or list(z['tags'])!=tags:
                    raise ValueError("Completed score archive differs from lock")
            result[role]=read(folder/'coverage.json'); continue
        scorefile=folder/'working.npy'
        mark=folder/'progress.json'
        saved=read(mark) if mark.exists() else dict(count=0,failures={},seconds=0)
        if scorefile.exists():
            values=np.lib.format.open_memmap(scorefile,mode='r+')
        else:
            if saved['count']:raise FileNotFoundError(scorefile)
            values=np.lib.format.open_memmap(scorefile,mode='w+',shape=(n,len(tags)),dtype=np.float64)
        start=saved['count']
        failures=saved['failures'];fallbacks=saved.get('node_fallbacks',{});started=time.monotonic()
        scale=stats['margin']['scale'];mu=stats['margin']['mean']
        bsize=16
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            for idx,inputs,errors in loader(rows,cfg['crop'],legacy,indices=range(start,n),batch=bsize,workers=workers):
                for i,reason in errors.items():
                    failures[rows[i]['id']]=reason
                    values[i,:]=np.nan
                    values[i,tags.index('S')]=archive[i]
                if len(idx):
                    wave,length,a16,avail,ranks=[x.to(device) for x in inputs]
                    a16=torch.cat((normalized(a16,avail,stats['a16']),(avail & stats['a16']['active']).float()),-1)
                    acoustic,masks=front(wave,length)
                    speech.last.load_state_dict(baseline)
                    h,_,p=speech.original(wave)
                    original=h.half().float()
                    real_mask=speech.valid(length)
                    ssl_active=real_mask.any(1)
                    acoustic_active=torch.stack([m.any(1) for m in masks]).any(0)
                    for j in torch.where(~ssl_active | ~acoustic_active)[0].tolist():
                        fallbacks[rows[idx[j]]['id']]=dict(no_real_ssl_frame=not bool(ssl_active[j]),
                                                          no_real_acoustic_node=not bool(acoustic_active[j]))
                    centers=speech.starts+(speech.field-1)/2
                    base_margin=torch.as_tensor(archive[idx],device=device)
                    local=[j for j,i in enumerate(idx) if (role,rows[i]['id']) in cases]
                    changes={j:{} for j in local}
                    for col, rec in enumerate(selected):
                        tag=rec['tag'];h,margin=original,base_margin
                        if tag=='S':
                            s=margin
                        elif tag=='A16-L':
                            u=(margin-mu)/scale
                            design=torch.cat((u[:,None],torch.ones_like(u[:,None]),a16),-1)
                            s=design.double()@torch.tensor(rec['weights'],device=device,dtype=torch.float64)
                        else:
                            if tag in blocks:
                                speech.last.load_state_dict(blocks[tag])
                                h,margin=speech.suffix(p)
                            head=heads[tag]
                            u=(margin-mu)/scale
                            s=head(u,h,real_mask,centers,acoustic,masks,stats,a16,ranks)
                            if local and tag in ('R-17','R-17-FT'):
                                for drop in ('envelope','dynamics','phase','relations'):
                                    pert=head(u[local],h[local],real_mask[local],centers,[a[local] for a in acoustic],[v[local] for v in masks],
                                              stats,a16[local],ranks[local],disable=drop)
                                    for ix,j in enumerate(local):
                                        changes[j].setdefault(tag,{})[drop]=float(pert[ix]-s[j])
                        if not torch.isfinite(s).all():
                            raise FloatingPointError(f"Nonfinite {role} {tag} scores")
                        values[idx,col]=s.cpu().double().numpy()
                    for j in local:
                        i=idx[j]
                        write_evidence(out,rows[i],role,wave[j],int(length[j]),[a[j] for a in acoustic],[v[j] for v in masks],
                                       moments['genuine_reference'],values[i],selected,changes[j])
                stop=max([*idx,*errors])+1
                if stop%1024==0 or stop==n:
                    values.flush()
                    atomic_json(mark,dict(count=int(stop),failures=failures,node_fallbacks=fallbacks,seconds=saved['seconds']+time.monotonic()-started))
        summary=dict(requested=n,finite_model_scores=int(np.isfinite(values).sum()),decode_failures=failures,node_fallbacks=fallbacks,
                     seconds=read(mark)['seconds'],peak_gpu_bytes=torch.cuda.max_memory_allocated(device),device=str(device),gpu=torch.cuda.get_device_name(device))
        atomic_json(folder/'coverage.json',summary)
        save_predictions(final,dict(ids=ids,labels=labels,tags=np.array(tags),scores=np.asarray(values)))
        result[role]=summary
    return result
