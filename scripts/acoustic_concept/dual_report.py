"""Independent checks, paired results and full per-source descriptive metrics."""
import json
import time
from collections import defaultdict,Counter
from pathlib import Path

import numpy as np

from ontoresponse.common import atomic_json,read_jsonl
from scripts.artifact_relational.experiment import benchmark_groups
from .dual_inputs import OLD,OUT,ATTR,ATTR_NAMES
from .evaluation import ROLES
from .reporting import measures,table
from .training import read

PAIRS=[('A-Ont','C'),('A-Ont','A-Wrong'),('B-Attr','C'),('B-ID','C'),('B-Attr','B-ID'),
       ('B-Rel','B-Attr'),('B-Rel','B-Shuffle'),('A-Ont-FT','C-FT'),('B-Rel-FT','B-Attr-FT')]


def independent(y,s,t):
    ok=np.isfinite(s);s=s[ok];y=y[ok]
    a=np.sort(s[y==0]);b=np.sort(s[y==1])
    fp=len(a)-np.searchsorted(a,t,side='left')
    fn=np.searchsorted(b,t,side='left')
    cuts=np.r_[np.inf,np.unique(s)[::-1]]
    fpr=(len(a)-np.searchsorted(a,cuts,'left'))/len(a)
    fnr=np.searchsorted(b,cuts,'left')/len(b)
    diff=fpr-fnr
    j=np.flatnonzero(diff>=0)[0]
    frac=-diff[j-1]/(diff[j]-diff[j-1])
    return fpr[j-1]+frac*(fpr[j]-fpr[j-1]),fp,fn


def groups(role,rows,y,config):
    if role=='check_vcc':
        indexed={}
        for key in ('source','attack_id','vocoder','codec','speaker_id'):
            by=defaultdict(list)
            for i,row in enumerate(rows): by[row.get(key) or 'unknown'].append(i)
            indexed[key]=by
            if key=='attack_id':
                genuine=np.flatnonzero(y==0).tolist()
                indexed['attack_id_with_common_genuine']={k:genuine+[i for i in indices if y[i]==1]
                            for k,indices in by.items() if any(y[i]==1 for i in indices)}
    else:
        indexed=benchmark_groups(config['roles'][role][0],rows,y)
    if role=='history19':
        for j,r in enumerate(rows):
            expected='bonafide' if y[j]==0 else 'known_A16_A19' if r['attack'] in {'A16','A19'} else 'unseen'
            assert r['algorithm_exposure']==expected
    overlap=set(read(OLD/'manifests/overlap.json')[role]['matched_ids'])
    if overlap:
        indexed['overlap']={'excluding_known_direct_derivatives':[j for j,r in enumerate(rows) if r['id'] not in overlap]}
    cleaned={}
    for key,by in indexed.items():
        merged=defaultdict(list)
        for name,idx in by.items():
            merged[name if name not in (None,'') else 'unknown'].extend(idx)
        cleaned[key]={name:np.asarray(idx,dtype=int) for name,idx in merged.items()}
    return cleaned


def write_fit_tables():
    out=OUT/'metrics'
    trials=[]; aux=[]; curves=[]
    for p in sorted((OUT/'checkpoints').glob('*/result.json')):
        r=read(p); history=read(Path(r['history']))
        assert len(history)==r['epochs'] and [row['epoch'] for row in history]==list(range(1,len(history)+1))
        assert all(row['unique_fit']==25380 and row['domains']['dev19']['n']==24844 and
                   row['domains']['dev19_no_known_overlap']['n']==16483 and row['domains']['dev_vcc']['n']==2468 for row in history)
        trials.append(dict(status='completed',**r))
        for row in history:
            curves.append(dict(trial=p.parent.name,epoch=row['epoch'],j=row['j'],tie_bce=row['tie_bce'],seconds=row['seconds'],
                               **{f'{key}_{m}':v[m] for key,v in row['domains'].items() for m in ('eer','balanced_bce','n')}))
        if not r['mode'].startswith('B-'): continue
        best=history[r['epoch']-1]
        for role,stat in [('fit_at_selected_epoch',best['train_aux']),*best['dev_aux'].items(),
                          ('fit_all_epochs',np.sum([row['train_aux'] for row in history],axis=0))]:
            den=int(stat[0]); is_id=r['mode']=='B-ID'
            for k in range(1 if is_id else 3):
                aux.append(dict(trial=p.parent.name,role=role,attribute=('attack_id' if is_id else ('task','conversion','generator')[k]),
                                accuracy=stat[1+k]/den if den else None,correct=int(stat[1+k]),known_spoof=den,
                                anchors=int(stat[4+k]),eligible_anchor_fraction=stat[4+k]/den if den and r['mode'] in ('B-Rel','B-Shuffle') else None,positive_pairs=int(stat[7+k]),negative_pairs=int(stat[10+k]),denominator_pairs=int(stat[13+k]),
                                batches=int(stat[17]),zero_relation_batches=int(stat[16])))
    ledger=list(trials)
    # A worker-pool initialization failure can precede creation of any trial directory.
    admissions=read_jsonl(OUT/'admissions.jsonl')
    core=read(OUT/'core-selected.json')
    for seed in (17,29,43):
        if not any(r['stage']==f'FT seed{seed} four-model block' and r['admitted'] for r in admissions):
            continue
        for mode in ('C','A-Ont','B-Attr','B-Rel'):
            if any(r['phase']=='ft' and r['mode']==mode and r['seed']==seed for r in trials):
                continue
            if list((OUT/'checkpoints').glob(f'ft-{mode}-{seed}-*/latest.pt')):
                raise ValueError('Unreported partial FT checkpoint')
            ledger.append(dict(status='admitted_group_interrupted_before_first_epoch',mode=mode,phase='ft',
                               seed=seed,epochs=0,parent=core[f'{mode}-{seed}']['checkpoint']))
    table(OUT/'fit_runs.csv',ledger); table(out/'development-epochs.csv',curves);table(out/'auxiliary.csv',aux)
    return trials


def report():
    out=OUT/'metrics'
    instances=read(OUT/'selected_models.json')['instances']
    source_cfg=read(OLD/'config.json')
    write_fit_tables()
    all_tags=[r['tag'] for r in instances]
    families=defaultdict(dict)
    for i,r in enumerate(instances):
        name=r['mode']+('-FT' if r['phase']=='ft' else '')
        families[name][r['seed']]=i
    pairs=PAIRS+[(f,s) for f in families if f not in ('S-native','S-legacy') for s in ('S-native','S-legacy')]
    rows_out=[];group_rows=[];deltas=[];pair_mean=[];means=[];gate=[];coverage={}
    for role in ROLES:
        records=read_jsonl(OLD/'manifests'/f'{role}.jsonl')
        folder=OUT/'predictions'/role
        with np.load(folder/'scores.npz') as z:
            ids,y,mat=z['ids'],z['labels'],z['scores']
            assert ids.tolist()==[r['id'] for r in records] and y.tolist()==[r['label'] for r in records]
            assert list(z['tags'])==all_tags and mat.shape==(len(y),len(instances)) and len(set(ids))==len(ids)
        common=np.isfinite(mat).all(1)
        indexed=groups(role,records,y,source_cfg)
        coverage[role]=read(folder/'coverage.json')
        cov=coverage[role]
        assert cov['requested']==len(y) and cov['common']==int(common.sum())
        assert cov['new_expected']==(len(instances)-1)*len(y)
        assert cov['scored_new']==int(np.isfinite(mat[:,1:]).sum())
        with np.load(OLD/'predictions'/role/'scores.npz') as legacy:
            assert np.array_equal(legacy['ids'],ids) and np.array_equal(legacy['labels'],y)
            historical=legacy['scores'][:,list(legacy['tags']).index('S')]
            assert np.array_equal(historical,mat[:,all_tags.index('S-legacy')],equal_nan=True)
        items=[]; matched=[]
        for i,r in enumerate(instances):
            tau=r['threshold']['tau'];s=mat[:,i]
            metric=measures(y,s,tau)
            eer,fp,fn=independent(y,s,tau)
            assert abs(eer-metric['eer'])<1e-12 and fp==metric['fp'] and fn==metric['fn']
            rows_out.append(dict(role=role,tag=r['tag'],seed=r['seed'],threshold=tau,**metric))
            items.append(metric)
            matched.append(metric if common.all() else measures(y[common],s[common],tau))
            for key,by in indexed.items():
                for value,ix in by.items():
                    group_rows.append(dict(role=role,tag=r['tag'],group=key,value=value,**measures(y[ix],s[ix],tau)))
        for name,by in families.items():
            block=[items[i] for i in by.values()]
            for key in ('eer','auroc','balanced_bce','fpr','fnr','roc_fnr_at_0.005','roc_fnr_at_0.01','roc_fnr_at_0.02','roc_fnr_at_0.05'):
                values=[r[key] for r in block]
                means.append(dict(role=role,family=name,metric=key,instances=len(values),mean=float(np.mean(values)),
                                  sample_sd=float(np.std(values,ddof=1)) if len(values)>1 else None))
        for a,b in pairs:
            if a not in families or b not in families: continue
            block=[]
            for seed,i in families[a].items():
                j=families[b].get(seed,families[b].get(None))
                if j is None: continue
                diff={k:100*(matched[i][k]-matched[j][k]) for k in ('eer','auroc','fpr','fnr','roc_fnr_at_0.005',
                                                                  'roc_fnr_at_0.01','roc_fnr_at_0.02','roc_fnr_at_0.05')}
                block.append(diff)
                deltas.append(dict(role=role,left=a,right=b,seed=seed,n_common=int(common.sum()),
                                   delta_fp=matched[i]['fp']-matched[j]['fp'],delta_fn=matched[i]['fn']-matched[j]['fn'],
                                   delta_balanced_bce=matched[i]['balanced_bce']-matched[j]['balanced_bce'],
                                   **{k+'_pp':v for k,v in diff.items()}))
            if block:
                pair_mean.append(dict(role=role,left=a,right=b,seeds=len(block),eer_mean_pp=float(np.mean([d['eer'] for d in block])),
                             eer_sd_pp=float(np.std([d['eer'] for d in block],ddof=1)) if len(block)>1 else None,
                             improved_eer=sum(d['eer']<0 for d in block),fpr_mean_pp=float(np.mean([d['fpr'] for d in block])),
                             fnr_mean_pp=float(np.mean([d['fnr'] for d in block]))))
        for tag,d in read(folder/'progress.json')['diag'].items():
            gate.append(dict(role=role,tag=tag,gate_E=d[0]/max(d[3],1),gate_D=d[1]/max(d[4],1),gate_P=d[2]/max(d[5],1),
                            valid_E=int(d[3]),valid_D=int(d[4]),valid_P=int(d[5]),message_norm=d[6]/max(d[7],1),valid_ssl=int(d[7]),
                            mean_abs_score_minus_zero_gate=d[8]/max(d[9],1),recordings=int(d[9]),shuffled_changed_node_fraction=d[10]/max(d[11],1)))
        print('Verified all score columns and strata',role,flush=True)
    assert sum(c['requested'] for c in coverage.values())==253590
    for name,rows in [('per-instance',rows_out),('groups',group_rows),('paired-by-seed',deltas),('paired-summary',pair_mean),
                      ('seed-summary',means),('gate',gate)]:
        table(out/(name+'.csv'),rows)
    atomic_json(out/'coverage.json',coverage)
    table(out/'final-coverage.csv',[dict(domain=role,manifest=v['metadata'],requested_trials=v['requested'],
          new_instances=len(instances)-1,expected_new_scores=v['new_expected'],available_new_scores=v['scored_new'],
          status='complete' if v['scored_new']==v['new_expected'] else 'scored_with_failures') for role,v in coverage.items()])
    fit_rows=read_jsonl(OLD/'manifests/fit.jsonl')
    known=Counter(r.get('attack') for r in fit_rows if r['label']==1)
    atomic_json(out/'fit-frequencies.json',dict(labels=dict(Counter(r['label'] for r in fit_rows)),attacks=dict(known),
              attributes={name:{value:sum(known[f'A{j+1:02}'] for j,a in enumerate(ATTR) if a[k]==v)
                                for v,value in enumerate(ATTR_NAMES[k])} for k,name in enumerate(('task','conversion','generator'))}))
    print('Score and fit tables verified',flush=True)


def append_tables(path):
    """Emit the reproducible numeric appendix of the concise research report."""
    import csv
    def rows(name):
        with (OUT/'metrics'/name).open() as f: return list(csv.DictReader(f))
    summary=rows('seed-summary.csv'); pair=rows('paired-summary.csv');cov=read(OUT/'metrics/coverage.json')
    groups=rows('groups.csv'); gate=rows('gate.csv')
    seeds=read(OUT/'selected_models.json')['instances']
    def family(r): return r['mode']+('-FT' if r['phase']=='ft' else '')
    families=list(dict.fromkeys(family(r) for r in seeds))
    bytag={r['tag']:family(r) for r in seeds}
    means={(r['role'],r['family'],r['metric']):r for r in summary}
    def cells(values): return '| '+' | '.join(str(v) for v in values)+' |'
    headers=['VCC2020','2019 LA','2021 LA','In-the-Wild']
    lines=['','## 四域整句鉴伪','',
           '每格为 EER，单位 %。多个种子给出均值和样本标准差。固定参照只有一个实例。','',
           cells(['模型',*headers]),cells(['---']+['---:']*4)]
    for fam in families:
        vals=[]
        for role in ROLES:
            r=means[role,fam,'eer']
            val=f"{100*float(r['mean']):.4f}"
            if r['sample_sd']: val+=f" ± {100*float(r['sample_sd']):.4f}"
            vals.append(val)
        lines.append(cells([fam,*vals]))
    lines+=['','## 同种子主要配对','',
            '每格为左侧减右侧的平均 EER 百分点，括号内为 EER 下降的种子数／配对种子数。','',
            cells(['配对',*headers]),cells(['---']+['---:']*4)]
    for a,b in PAIRS:
        match={r['role']:r for r in pair if (r['left'],r['right'])==(a,b)}
        if match:
            lines.append(cells([a+' − '+b,*[f"{float(match[d]['eer_mean_pp']):+.4f} ({match[d]['improved_eer']}/{match[d]['seeds']})" for d in ROLES]]))
    lines+=['','## 锁定工作点的误报和漏报','',
            '每格为 FPR / FNR（%），按配对种子分别求平均。每个实例各自沿用 clean dev19 上的 1% 误报阈值。原始 FP/FN、真实与伪造分母、AUROC、未再校准的类别平衡 BCE，以及四个回顾性 ROC 工作点见 [逐实例指标](metrics/per-instance.csv)。','',
            cells(['模型',*headers]),cells(['---']+['---:']*4)]
    for fam in families:
        lines.append(cells([fam,*[f"{100*float(means[d,fam,'fpr']['mean']):.2f} / {100*float(means[d,fam,'fnr']['mean']):.2f}" for d in ROLES]]))
    lines+=['','## 2019 LA 已知与未知算法','',
            '按训练中是否出现同一算法分层。两组均保留全部 7,355 条真实录音作为参照。A16/A19 属已知算法，其余 11 个系统属未知完整算法。EER 单位 %。','',
            cells(['模型','已知 A16/A19','未知 11 个算法']),cells(['---','---:','---:'])]
    for fam in families:
        vals=[]
        for name in ('known_A16_A19','unseen'):
            values=[float(r['eer']) for r in groups if r['role']=='history19' and r['group']=='algorithm_exposure' and r['value']==name and bytag[r['tag']]==fam]
            vals.append(f'{100*np.mean(values):.4f}')
        lines.append(cells([fam,*vals]))
    lines+=['','## 数据、方法与选择','','梯度训练只用 2019 LA train 的 25,380 条录音。每轮评分全部 dev19 的 24,844 条和 VCC2018 的 2,468 条；选择 J 为剔除已知跨界后的 16,483 条 dev19 与 VCC2018 的等权 EER，平局依次比较平衡 BCE、较早 epoch 和原候选列表顺序。阈值取 clean dev19 的 1,505 条真实录音，用 float64 原分数与阈值作 ≥ 比较。四域均有历史研究使用记录，本轮是预先指定的历史复测。','',
            '每条录音使用起点 0、上限 64,600 采样点的共同输入。SSL 短录音按原策略补齐；声学帧只使用真实支持。C 以 SSL 查询三个局部声学视图，gate 作用在投影后的 value 上。各组共享对应 seed 的旧 F 投影及三支声学编码器、公共随机初始化和数据顺序。A-Ont 将三类物理支持度施加到相应节点，A-Wrong 对每条录音的有效节点稳定置乱。所有 gate 的输入均含真实支持度。','',
            'B-ID 使用攻击 ID 辅助 CE；B-Attr 将 CE 分到三种属性；B-Rel/B-Shuffle 保留真实属性 CE，分别使用真实和固定错误的跨攻击共享属性。仅已知伪造样本参加辅助损失，已确认同一原语音的样本对从关系分母排除。属性和来源不进入打分前向。B-ID 与 B-Attr 的输出层参数数目不同。预定 FT 方案需额外训练 5 个 epoch；实际完成数量见执行记录。','',
            '逐实例模型、阈值与选点在 [模型登记](selected_models.json)。完整开发曲线见 [开发统计](metrics/development-epochs.csv)。[逐种子配对](metrics/paired-by-seed.csv) 包含所有新模型相对 S-native 和 S-legacy 的差值。[分组指标](metrics/groups.csv) 保留预定来源、条件和单类组分母。[辅助任务结果](metrics/auxiliary.csv) 给出各属性的标签数、准确数和有效关系样本对。[门控诊断](metrics/gate.csv) 给出实际 gate、消息范数和将 gate 置零的分数敏感度。','',
            '## 逐条预测与覆盖','','四个目录的 scores.npz 共享 ids、labels、tags 与 float64 scores 矩阵。各目录 coverage.json 指向同序的分组元数据，并记录失败原因。S-legacy 复用上轮修正共同输入后的原分数。其余列来自本轮锁定模型。','',
            cells(['评价域','完整清单','共同有效','新分数实得／应得']),cells(['---','---:','---:','---:'])]
    for role,label in zip(ROLES,headers):
        r=cov[role]
        lines.append(cells([f'[{label}](predictions/{role}/scores.npz)',r['requested'],r['common'],f"{r['scored_new']:,} / {r['new_expected']:,}"]))
    path.write_text(path.read_text()+'\n'.join(lines)+'\n',encoding='utf-8')


def development_report():
    """Assemble already-scored development predictions, including an interrupted run."""
    from .decoder_repair import common_margin
    from .evaluation import threshold
    from .training import policy
    selected=read(OUT/'core-selected.json')
    assert len(selected)==21 and len(write_fit_tables())==28
    names=['S-legacy','S-native',*selected]
    fields={'S-legacy':('S-legacy',None),'S-native':('S-native',None)}
    fields.update({tag:(rec['mode'],rec['seed']) for tag,rec in selected.items()})
    excluded=set(read(OLD/'manifests/overlap.json')['dev19']['matched_ids'])
    rows=[]; taus={}; results={}
    for role in ('dev19','dev_vcc'):
        manifest=read_jsonl(OLD/'manifests'/f'{role}.jsonl')
        ids=np.asarray([r['id'] for r in manifest]); y=np.asarray([r['label'] for r in manifest])
        assert len(set(ids))==len(ids)
        clean=np.array([v not in excluded for v in ids]) if role=='dev19' else np.ones(len(ids),bool)
        with np.load(OUT/'native'/f'{role}.npz') as z:
            assert np.array_equal(z['ids'],ids)
            native=z['margin']
        legacy=common_margin(OLD,role,ids,np.load(OLD/'cache'/role/'margin.npy'))
        columns=[legacy,native]
        for tag,rec in selected.items():
            with np.load(Path(rec['checkpoint']).with_name('dev.npz')) as z:
                columns.append(z[role])
        mat=np.column_stack(columns).astype(np.float64)
        assert mat.shape==(len(ids),len(names)) and np.isfinite(mat).all()
        folder=OUT/'predictions'/'development'
        folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/f'{role}.npz',ids=ids,labels=y,tags=names,scores=mat,selection_mask=clean)
        cohorts={'dev19_full':np.ones(len(ids),bool),'dev19_clean':clean} if role=='dev19' else {'VCC2018':clean}
        for i,tag in enumerate(names):
            s=mat[:,i];family,seed=fields[tag]
            if role=='dev19':
                assert clean.sum()==16483 and (clean&(y==0)).sum()==1505
                taus[tag]=threshold(s[clean],y[clean])
            t=taus[tag]['tau']
            for cohort,k in cohorts.items():
                m=measures(y[k],s[k],t)
                eer,fp,fn=independent(y[k],s[k],t)
                assert abs(eer-m['eer'])<1e-12 and (fp,fn)==(m['fp'],m['fn'])
                results[tag,cohort]=m
                rows.append(dict(cohort=cohort,tag=tag,family=family,seed=seed,threshold=t,**m))
    table(OUT/'metrics/development-per-instance.csv',rows)
    for tag in names:
        clean=results[tag,'dev19_clean'];vcc=results[tag,'VCC2018']
        j=(clean['eer']+vcc['eer'])/2
        results[tag,'J']={'eer':j}
        if tag in selected:
            assert j==selected[tag]['j'] and (clean['balanced_bce']+vcc['balanced_bce'])/2==selected[tag]['tie_bce']
    tags={v:k for k,v in fields.items()}
    modes=list(dict.fromkeys(v[0] for v in fields.values() if v[1] is not None))
    pairs=PAIRS[:7]+[(f,b) for f in modes for b in ('S-native','S-legacy')]
    raw=[]; averages=[]
    for a,b in pairs:
        for cohort in ('dev19_clean','VCC2018','J'):
            values=[]
            for seed in (17,29,43):
                left=tags[a,seed];right=tags[b,None if b.startswith('S-') else seed]
                delta=100*(results[left,cohort]['eer']-results[right,cohort]['eer'])
                values.append(delta)
                raw.append(dict(left=a,right=b,seed=seed,cohort=cohort,eer_delta_pp=delta))
            averages.append(dict(left=a,right=b,cohort=cohort,mean_delta_pp=float(np.mean(values)),
                                 sample_sd_pp=float(np.std(values,ddof=1)),improved_seeds=sum(d<0 for d in values),seeds=len(values)))
    table(OUT/'metrics/development-paired-by-seed.csv',raw)
    table(OUT/'metrics/development-paired-summary.csv',averages)
    registry=[]
    for tag in names:
        r=selected[tag] if tag in selected else dict(mode=tag,phase='fixed',seed=None,checkpoint=read(OLD/'config.json')['expert']['checkpoint'])
        registry.append(dict(tag=tag,**r,threshold=dict(**taus[tag],space='raw_logit',role='dev19_no_known_overlap'),
                             development_metrics={cohort:results[tag,cohort] for cohort in ('dev19_full','dev19_clean','VCC2018','J')}))
    historical=next(r for r in read(OLD/'selected_models.json')['instances'] if r['tag']=='S')
    assert taus['S-legacy']['tau']==historical['threshold']['tau']
    atomic_json(OUT/'metrics/development-models.json',dict(selection=policy(OLD),instances=registry,
                cutoff=read(OUT/'budget.json')['deadline'],scope='available development scores only'))
    print('Verified all 28 fits, 280 full epochs, 21 selected heads and both fixed references from saved development scores.',flush=True)
