"""Compare on common valid IDs and independently reconstruct EER and operating decisions."""
import csv
from collections import defaultdict
from pathlib import Path
import statistics
import time

import numpy as np
from ontoresponse.common import read_jsonl
from ontology_followup_run import RUN, PARENT, OLD, SEEDS, MODES, read, save
from .dual_report import independent,groups
from .followup_eval import HIST,EXTERNAL,manifest
from .followup_schedule import result_list
from .reporting import measures

PAIRS=[('A-Ont','C'),('A-Ont','A-Wrong'),('A-Ont','A-Mean'),('B-Attr','B-ID'),('B-Rel','B-Attr'),('B-Rel','B-ID'),('B-Rel','B-Shuffle'),
       ('A-Ont-FT','C-FT'),('B-Attr-FT','B-ID-FT'),('B-Rel-FT','B-Attr-FT'),('B-Rel-FT','B-ID-FT')]
FIELDS=('eer','roc_fnr_at_0.005','roc_fnr_at_0.01','roc_fnr_at_0.02','roc_fnr_at_0.05','auroc','balanced_bce','fp','fn','fpr','fnr')
NAMES={'history19':'2019 LA','history21la':'2021 LA','history_itw':'In-the-Wild','check_vcc':'VCC2020','cosg':'CoSG','wavefake':'WaveFake 英语','tiny':'MLAAD-tiny 英语'}


def write_csv(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    tmp.replace(path)


def scopes(role,rows,y):
    yield 'all','all',np.arange(len(y))
    if role in HIST:
        by=groups(role,rows,y,read(OLD/'config.json'))
        for field,indices in by.items():
            for name,ix in indices.items():yield field,name,ix
    else:
        gen=np.array([r['generator'] for r in rows])
        if role=='cosg':
            for name,mask in [('MaskGCT-E2',gen=='MASKGCT'),('other_16',gen!='MASKGCT')]:
                yield 'system_pool',name,np.flatnonzero(mask)
            for name in sorted(set(gen)):yield 'system_prompts',name,np.flatnonzero(gen==name)
        else:
            if role=='wavefake':
                kind=np.array([r['kind'] for r in rows])
                for name in ('tts','vocoder'):yield 'task',name,np.flatnonzero((y==0)|(kind==name))
            for name in sorted(set(gen[y==1])):yield 'generator_with_common_genuine',name,np.flatnonzero((y==0)|(gen==name))


def fit_ledger():
    completed=result_list()
    by={(r['mode'],r['seed']):r for r in completed}
    rows=[];anchors=[]
    for seed in SEEDS:
        for mode in ('A-Mean',*MODES):
            r=by.get((mode,seed))
            if r:
                rows.append(dict(status='COMPLETE',actual_head_lr=.0001 if r['phase']=='ft' else r['lr'],actual_ssl_lr=.000001 if r['phase']=='ft' else 0,**r))
                if r['mode']=='B-Rel':
                    for h in read(Path(r['history'])):
                        a=h['train_aux']
                        for i,k in enumerate(('task','conversion','generator')):
                            anchors.append(dict(seed=seed,epoch=h['epoch'],micro=h['micro'],attribute=k,known_spoof=int(a[0]),eligible=int(a[4+i]),
                                                fraction=a[4+i]/a[0] if a[0] else None,positive_pairs=int(a[7+i]),negative_pairs=int(a[10+i])))
            else:
                hist=next(iter((RUN/'checkpoints').glob(f'*-{mode}-{seed}-*/history.json')),None)
                ep=len(read(hist)) if hist else 0
                admission=RUN/f'admission-{seed}.json'
                checked=(RUN/'logs/ft-check.json').exists()
                status='PARTIAL' if ep else 'BLOCKED'
                why='runtime failure' if mode=='A-Mean' or (checked and admission.exists() and read(admission)['admitted']) else ('CUDA check' if not checked else 'seed block not admitted under budget')
                rows.append(dict(status=status,mode=mode,seed=seed,epochs=ep,reason=why))
    write_csv(RUN/'fit_runs.csv',rows)
    if anchors:write_csv(RUN/'metrics/relation-anchors.csv',anchors)
    return completed


def compile_metrics(run=RUN,roles=(*HIST,*EXTERNAL),comparisons=None,include_legacy=True,reuse_roles=HIST):
    registry=read(run/'selected_models.json')['instances']
    coverage={};overall=[];grouped=[];paired=[];stats=[];pair_summary=[]
    family=lambda r:r['mode']+('-FT' if r['phase']=='ft' else '')
    pairs=(PAIRS if comparisons is None else comparisons)+[(f,'S-native') for f in sorted({family(r) for r in registry}-{'S-native'})]
    for role in roles:
        p=run/'predictions'/role/'scores.npz'
        if not p.exists():p=p.with_name('partial-scores.npz')
        if not p.exists():continue
        rows=read_jsonl(manifest(role));z=np.load(p)
        y=z['labels'];s=z['scores'];tags=list(z['tags'])
        assert tags==[r['tag'] for r in registry] and s.dtype==np.float64
        assert np.array_equal(z['ids'],[r['id'] for r in rows]) and np.array_equal(y,[r['label'] for r in rows])
        common=np.isfinite(s).all(1)
        coverage[role]=dict(planned=len(y),common=int(common.sum()),new=int(np.isfinite(s[:,[j for j,r in enumerate(registry) if role not in reuse_roles or not r['previous']]]).sum()),
                            reused=int(np.isfinite(s[:,[j for j,r in enumerate(registry) if role in reuse_roles and r['previous']]]).sum()))
        for field,name,idx in scopes(role,rows,y):
            usable=idx[common[idx]]
            records=defaultdict(dict)
            for j,r in enumerate(registry):
                t=np.float64(r['threshold']['tau']);ys=y[usable];ss=s[usable,j]
                m=measures(ys,ss,t)
                if m['eer'] is not None:
                    eer,fp,fn=independent(ys,ss,t)
                    if abs(eer-m['eer'])>1e-10 or (fp,fn)!=(m['fp'],m['fn']):raise ArithmeticError((role,r['tag'],name))
                else:
                    assert (int((ss[ys==0]>=t).sum()),int((ss[ys==1]<t).sum()))==(m['fp'],m['fn'])
                data=dict(role=role,group_type=field,group=name,model=family(r),seed=r['seed'],tag=r['tag'],planned=len(idx),
                          planned_real=int((y[idx]==0).sum()),planned_spoof=int((y[idx]==1).sum()),model_valid=int(np.isfinite(s[idx,j]).sum()),common=len(usable),raw_threshold=float(t),eer_pct=100*m['eer'] if m['eer'] is not None else None,**m)
                (overall if field=='all' else grouped).append(data)
                records[family(r)][r['seed']]=data
            for model,vals in records.items():
                out=dict(role=role,group_type=field,group=name,model=model,seeds=len(vals))
                for metric in FIELDS:
                    v=[x[metric] for x in vals.values() if x[metric] is not None]
                    out[metric+'_mean']=statistics.mean(v) if v else None
                    out[metric+'_sample_sd']=statistics.stdev(v) if len(v)>1 else None
                stats.append(out)
            for a,b in pairs:
                if a not in records or b not in records:continue
                matched=[]
                for seed,av in records[a].items():
                    bv=records[b].get(seed,records[b].get(None))
                    if bv is None:continue
                    delta={k:av[k]-bv[k] if av[k] is not None and bv[k] is not None else None for k in FIELDS}
                    row=dict(role=role,group_type=field,group=name,model=a,reference=b,seed=seed,common=len(usable),**delta)
                    paired.append(row);matched.append(row)
                summary=dict(role=role,group_type=field,group=name,model=a,reference=b,seeds=len(matched))
                for k in FIELDS:
                    vs=[v[k] for v in matched if v[k] is not None]
                    summary[k+'_delta']=statistics.mean(vs) if vs else None
                    summary[k+'_wins']=sum(v>0 if k=='auroc' else v<0 for v in vs)
                    summary[k+'_sd']=statistics.stdev(vs) if len(vs)>1 else None
                pair_summary.append(summary)
    for name,rows in [('per-model',overall),('groups',grouped),('means',stats),('paired',paired),('paired-summary',pair_summary)]:write_csv(run/'metrics'/f'{name}.csv',rows)
    if not include_legacy:
        save(run/'metrics/coverage.json',coverage)
        return coverage,overall,pair_summary
    legacy=next(r for r in read(PARENT/'selected_models.json')['instances'] if r['tag']=='S-legacy')
    historical_reference=[]
    for role in HIST:
        with np.load(PARENT/'predictions'/role/'scores.npz') as z:
            y=z['labels'];ss=z['scores'][:,list(z['tags']).index('S-legacy')].astype('float64')
            m=measures(y,ss,np.float64(legacy['threshold']['tau']))
            if m['eer'] is not None:
                e,fp,fn=independent(y,ss,np.float64(legacy['threshold']['tau']))
                assert abs(e-m['eer'])<1e-10 and (fp,fn)==(m['fp'],m['fn'])
            historical_reference.append(dict(role=role,tag='S-legacy',source=str(PARENT/'predictions'/role/'scores.npz'),**m))
    write_csv(RUN/'metrics/legacy-historical-reference.csv',historical_reference)
    save(run/'metrics/coverage.json',coverage)
    return coverage,overall,pair_summary


def report():
    completed=fit_ledger()
    coverage,rows,pairs=compile_metrics()
    cfg=read(RUN/'budget.json')
    by={(r['role'],r['model'],r['reference']):r for r in pairs if r['group_type']=='all'}
    lines=['# 本体条件融合与关系监督的扩展验证','', '## 科学判断','']
    def paired_sentence(a,b):
        rr=[(NAMES[r],by[r,a,b]) for r in NAMES if (r,a,b) in by and by[r,a,b]['eer_delta'] is not None]
        if not rr:return f'{a} 与 {b} 缺少可评价的共同种子。'
        better=[n for n,d in rr if d['eer_delta']<0 and d['roc_fnr_at_0.01_delta']<0]
        stable=[n for n,d in rr if d['seeds']>=2 and d['eer_wins']==d['roc_fnr_at_0.01_wins']==d['seeds']]
        return f'{a} 相对 {b}，平均 EER 和 FNR@1% 同时下降的域为 '+('、'.join(better) or '无')+'；两个指标每个配对种子都下降的域为 '+('、'.join(stable) or '无')+'。'
    joint=[NAMES[r] for r in NAMES if all((r,'A-Ont',b) in by and by[r,'A-Ont',b]['eer_delta'] is not None and by[r,'A-Ont',b]['eer_delta']<0 and by[r,'A-Ont',b]['roc_fnr_at_0.01_delta']<0 for b in ('C','A-Mean'))]
    lines+=['完整冻结条件相对普通融合与训练均值衰减两项参照，在两项预定指标上同时有正增量的域为 '+('、'.join(joint) or '无')+'。', '',
            paired_sentence('A-Ont','A-Wrong'),'',paired_sentence('A-Ont-FT','C-FT'),'',
            paired_sentence('B-Rel-FT','B-Attr-FT')+' '+paired_sentence('B-Rel-FT','B-ID-FT'), '',
            '下表给出主要对照的配对差值，单位为百分点。负值表示误差下降。括号内依次为 EER 与 FNR@1% 改善的种子数。','',
            '| 来源 | 方法相对参照 | ΔEER | ΔFNR@1% | Δ固定阈值 FPR | Δ固定阈值 FNR | 改善种子数 / 配对数 |','|---|---|---:|---:|---:|---:|---|']
    for role in NAMES:
        for a,b in PAIRS:
            r=by.get((role,a,b))
            if r and r['eer_delta'] is not None:
                lines.append(f"| {NAMES[role]} | {a} / {b} | {100*r['eer_delta']:+.3f} | {100*r['roc_fnr_at_0.01_delta']:+.3f} | {100*r['fpr_delta']:+.3f} | {100*r['fnr_delta']:+.3f} | {r['eer_wins']}, {r['roc_fnr_at_0.01_wins']} / {r['seeds']} |")
    group_path=RUN/'metrics/groups.csv'
    if group_path.exists():
        with group_path.open() as f:
            sizes={(v['role'],v['group_type'],v['group']):(v['bonafide'],v['spoof']) for v in csv.DictReader(f) if v['model']=='S-native'}
        subset=[r for r in pairs if (r['group_type'] in ('system_pool','task','algorithm_exposure') and r['role'] in ('cosg','wavefake','history19'))
                and (r['model'],r['reference']) in (('A-Ont','A-Mean'),('A-Ont-FT','C-FT'),('B-Rel-FT','B-ID-FT'),('B-Rel-FT','B-Attr-FT'))]
        if subset:
            lines+=['','## 预定系统分层','', '各声码器和各生成系统的完整结果见 groups.csv。下表的对照使用同一分层的共同有效 ID。','',
                    '| 来源与分层 | 真 / 假 | 对照 | ΔEER（百分点） | ΔFNR@1%（百分点） |','|---|---:|---|---:|---:|']
            for r in subset:
                if r['eer_delta'] is None:continue
                n=sizes[(r['role'],r['group_type'],r['group'])]
                lines.append(f"| {NAMES[r['role']]} · {r['group']} | {n[0]} / {n[1]} | {r['model']} / {r['reference']} | {100*r['eer_delta']:+.3f} | {100*r['roc_fnr_at_0.01_delta']:+.3f} |")
    lines+=['','## 新增来源的绝对误差','',
            'EER 与 FNR@1% 只使用该域排序。最后两列将各实例在开发集锁定的原始阈值直接用于该域，再按种子取均值。各实例的 FP/FN 和分母保存在 per-model.csv。','',
            '| 来源 | 方法 | EER | FNR@1% | 开发阈值 FPR | 开发阈值 FNR |','|---|---|---:|---:|---:|---:|']
    for role in EXTERNAL:
        for family in ('S-native','C','A-Mean','A-Ont','C-FT','A-Ont-FT','B-ID-FT','B-Attr-FT','B-Rel-FT'):
            rr=[v for v in rows if v['role']==role and v['model']==family and v['eer'] is not None]
            if rr:
                values=[100*statistics.mean(v[k] for v in rr) for k in ('eer','roc_fnr_at_0.01','fpr','fnr')]
                lines.append('| '+NAMES[role]+' | '+family+' | '+' | '.join(f'{x:.3f}%' for x in values)+' |')
    lines+=['','## 开发阈值迁移与评分覆盖','',
            '阈值取各实例在 clean dev19 的 1,505 条真实语音上的经验 1% FPR。下表列 S-native 的迁移误差。每个实例和分组的原始计数、分母及 ROC 工作点见 metrics。','',
            '| 域 | 共同有效 / 计划 | S-native EER | FNR@1% | FP / 真 | FN / 假 |','|---|---:|---:|---:|---:|---:|']
    def percent(x):return '未定义' if x is None else f'{100*x:.3f}%'
    for r in rows:
        if r['model']!='S-native':continue
        lines.append(f"| {NAMES[r['role']]} | {r['common']} / {r['planned']} | {percent(r['eer'])} | {percent(r['roc_fnr_at_0.01'])} | {r['fp']} / {r['bonafide']} | {r['fn']} / {r['spoof']} |")
    lines+=['','分组按各域固定清单。CoSG 的每个系统使用作者对应真实 prompts，小系统的低误报分辨率有限。WaveFake 的分组共用同一批 LJSpeech，整体只计一次。LJSpeech 来自一位说话人并有 MP3 历史。MLAAD-tiny 的结论只适用于实际完整英语范围。基础 SSL 预训练语料重叠未知。历史四域已经在研究中使用。','',
            'A-Mean 匹配三个视图在 train 有效节点上的平均先验衰减。FT 的追加 epoch、学习率和末两层共同变化。该阶段缺少 A-Mean-FT 与 B-Shuffle-FT。三个种子反映训练变动，不能当作三个独立语料。','',
            '## 执行和复算','',f'完成新增拟合 {len(completed)} / 18，共 {sum(c["epochs"] for c in completed)} 个完整 epoch。四历史域合计复用 {sum(c["reused"] for c in coverage.values()):,} 个分数，各域合计新生成 {sum(c["new"] for c in coverage.values()):,} 个有限分数。S-legacy 的四域历史参考单列在 legacy-historical-reference.csv，另有 253,590 个既有分数。保存分数重载后，使用独立排序计数复算 EER、FP、FN。']
    reuse=RUN/'logs/historical-reuse-check.json'
    if reuse.exists():
        n_reused=sum(v['identical_score_values'] for v in read(reuse)['data'].values())
        lines+=['',f'逐域比对父实验和本轮落盘的 ID、标签与原始分数，{n_reused:,} 个复用分数逐项相同。']
    if (RUN/'logs/wavefake-final.execution.json').exists():
        lines+=['','WaveFake 的官方连接曾中断。两个连续字节段续传、拼接并通过全部英语录音解码后进入评分。同版本 tiny 英语的最后一个分片由第二传输进程完成；前一进程释放重复的分片读取，退出码为 −15。逐文件补齐、作者语言核验和完整解码均有独立退出记录。']
    if (RUN/'logs/ft-check.json').exists():
        check=read(RUN/'logs/ft-check.json')
        lines+=['',f'上一轮 FT 首次置入统计张量时出现 CUDA busy/unavailable。本轮将每个拟合放进按 UUID 绑定的全新单卡进程。真实 batch 中，margin 对末两层的梯度范数分别为 {check["margin_gradient"][0]:.4g} 与 {check["margin_gradient"][1]:.4g}，{check["frozen_unchanged"]} 个冻结参数未更新。正式训练随后重新初始化。FT 头部实际学习率为 1e-4，末两层为 1e-6。FT 文件名的 lr 字段沿用父核心设置，逐次实际学习率见 fit_runs.csv。']

    anchor_file=RUN/'metrics/relation-anchors.csv'
    if anchor_file.exists():
        with anchor_file.open() as f: anchors=list(csv.DictReader(f))
        values=[float(r['fraction']) for r in anchors if r['fraction']]
        if values:
            lines+=['',f'B-Rel-FT 各完整 epoch 和属性的有效关系锚点占已知训练伪造的 {100*min(values):.2f}% 至 {100*max(values):.2f}%。实际 microbatch 见 fit_runs.csv。']
            if not any(values):lines+=['全部关系锚点为零，关系假设没有得到有效检验。']
    eval_receipts=[read(p) for p in (RUN/'logs').glob('eval-*.execution.json')]
    train_receipts=[read(p) for p in (RUN/'logs').glob('*.execution.json') if p.name.split('-',1)[0] in ('A','B','C')]
    first_receipt=RUN/'logs/report.execution.json'
    original_finish=read(first_receipt)['finished'] if first_receipt.exists() else time.time()
    elapsed=original_finish-cfg['start']
    peak=max((r['peak_bytes'] for r in completed),default=0)/2**30
    lines+=['',f'自本轮固定起点至复算耗时 {elapsed/3600:.2f} 小时。训练子进程累计 {sum(r["seconds"] for r in train_receipts)/3600:.2f} 小时，评分子进程累计 {sum(r["seconds"] for r in eval_receipts)/3600:.2f} 小时。单次拟合的峰值 GPU 已分配显存为 {peak:.2f} GiB。']
    for role in EXTERNAL:
        p=RUN/'data_inventory'/f'{role}.json'
        i=read(p) if p.exists() else {}
        lines+=['',f"{NAMES[role]} · 数据 {i.get('status','NOT_READY')} · 评价 "+(('COMPLETE' if coverage[role]['common']==coverage[role]['planned'] else 'PARTIAL') if role in coverage else 'BLOCKED')+'。'+str(i.get('error',''))]
    lines+=['','范围核查中，OntoResponse 既有阶段记录未见本次 CoSG 或该固定 tiny 英语快照参与选点。相关 TTA 项目以前用第三方 WaveFake 重打包中的 4,096 条波形作开发，因此 WaveFake 的独立性有此限制。可查 [TTA 的既有记录](../TTA/experiments/capacity_audit/WAVEFAKE_COMPATIBILITY_CONTRACT.md)。']
    lines+=['','WaveFake 发布页记为 104,885 条，论文终稿记为 117,985 条。官方 ZIP 中有 134,266 个 WAV 路径；16,283 个 Conformer 录音各有一个同内容重复路径。去重后英日合计 117,983 个生成录音，英语含 91,700 个声码器重合成和 16,283 个完整 TTS。清单以归档为准。[Zenodo v1.2.0](https://zenodo.org/records/5642694) · [NeurIPS 终稿第 3 节](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/file/c74d97b01eae257e44aa9d5bade97baf-Paper-round2.pdf)']
    lines+=['','完整 MLAAD 英语及配套完整 M-AILABS 为 NOT_READY。本机核实的三个版本目录只包含合成语音。','',
            '每次命令、设备、退出码和时间见 logs。fit_runs.csv 记录实际选择 epoch 与父 checkpoint。固定起点、开发划分、阈值口径和准入计算见 config.json、selected_models.json 与 admission 文件。','',
            '复算已有分数的命令为','', '```sh','python scripts/ontology_followup_run.py report','```','',
            '在原截止时间内恢复已登记工作使用','', '```sh','python -u scripts/ontology_followup_run.py all','```']
    lines+=['','数据准备中断时，仍在原四小时准备窗口内可按需执行对应命令。完整官方 ZIP 已在磁盘时使用 --finish-archive；网络续传使用不带该参数的相同入口。','',
            '```sh','python scripts/acoustic_concept/followup_data.py cosg',
            'python scripts/acoustic_concept/followup_wave.py --finish-archive',
            'python scripts/acoustic_concept/followup_data.py tiny','```']
    import subprocess
    disk=int(subprocess.check_output(['du','-sb',str(RUN)],text=True).split()[0])
    by_source={}
    for role in EXTERNAL:
        info=RUN/'data_inventory'/f'{role}.json'
        if info.is_file():
            src=read(info)
            by_source[role]=src.get('downloaded_bytes')
    probe=RUN/'logs/wavefake-secondary-transfer.json'
    probe_bytes=read(probe)['bytes'] if probe.exists() else 0
    import json
    monitor=RUN/'logs/resources.jsonl'
    disk_observations=[int(json.loads(l)['run_bytes']) for l in monitor.read_text().splitlines() if l.strip()] if monitor.exists() else []
    peak_disk=max([disk,*disk_observations])
    assets=sum(n for n in by_source.values() if n is not None)
    lines+=['',f'登记的完整来源新增资产合计 {assets/2**30:.2f} GiB，另有 {probe_bytes/2**20:.0f} MiB 镜像测速流量。归档拼接期间及报告阶段实测的最高目录占用为 {peak_disk/2**30:.2f} GiB，报告阶段为 {disk/2**30:.2f} GiB。资产与分段续传的实际网络流量分别登记，缺少链路级传输总量计数。']
    (RUN/'REPORT.md').write_text('\n'.join(lines)+'\n')
    save(RUN/'data_inventory/resource-summary.json',dict(full_source_unique_bytes=by_source,observed_peak_disk_logical_bytes=peak_disk,
         verified_mirror_speed_probe_bytes=probe_bytes,source_plus_probe_bytes=sum(n for n in by_source.values() if n is not None)+probe_bytes,
         additional_bytes_limit=cfg['download_bytes_limit'],run_disk_logical_bytes=disk,run_disk_limit=cfg['disk_bytes_limit'],
         wall_from_start_seconds=elapsed,base_cache_and_parent_models_reused=True))
    final='COMPLETE' if len(completed)==18 and all(r in coverage and coverage[r]['common']==coverage[r]['planned'] for r in (*HIST,'cosg','wavefake')) else 'PARTIAL'
    if 'tiny' not in coverage or coverage['tiny']['common']!=coverage['tiny']['planned']:final='PARTIAL'
    status=f'{final} · 正式拟合 {len(completed)}/18 · 完成评价域 {len(coverage)} · 报告与逐条分数已保存。'
    from .followup_schedule import note
    note(status)
    receipt=first_receipt if not first_receipt.exists() else RUN/'logs'/f'report-recompute-{int(time.time())}.execution.json'
    save(receipt,dict(command='scripts/ontology_followup_run.py report (or all)',exit_code=0,finished=original_finish if receipt==first_receipt else time.time(),wall_from_start_s=elapsed))
