"""Recompute all figures of merit from locked, per-utterance score columns."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from ontoresponse.common import atomic_json,read_jsonl
from ontoresponse.evaluation.metrics import _eer
from scripts.artifact_relational.experiment import benchmark_groups
from scripts.artifact_relational.fusion import balanced_bce
from scripts.artifact_relational.residual_regularization import low_fpr_points
from .evaluation import ROLES
from .training import read

PAIRS=[('F','S-feat'),('R','F'),('R','S'),('F-FT','S-feat-FT'),('R-FT','F-FT'),
       ('A16-N','A16-L'),('F','G'),('R','R-shared'),('R','R-shuffle')]


def measures(y,s,tau):
    finite=np.isfinite(s)
    n=len(y);y=y[finite];s=s[finite]
    r=(y==0);f=(y==1)
    pred=s>=tau
    fp=int(pred[r].sum());fn=int((~pred[f]).sum())
    both=r.any() and f.any()
    return dict(requested=n,scored=len(y),failed=n-len(y),bonafide=int(r.sum()),spoof=int(f.sum()),
                eer=float(_eer(y,s)) if both else None,auroc=float(roc_auc_score(y,s)) if both else None,
                balanced_bce=balanced_bce(y,s) if both else None,fp=fp,fn=fn,
                fpr=fp/int(r.sum()) if r.any() else None,fnr=fn/int(f.sum()) if f.any() else None,
                **{'roc_fnr_at_'+p:v for p,v in low_fpr_points(y,s).items()})


def table(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


def family(rec):
    return rec['model']+('-FT' if rec['phase']=='adapt' else '')


def report(cfg,out):
    selected=read(out/'selected_models.json')['instances']
    tags=[r['tag'] for r in selected]
    cand=[read(f) for f in (out/'checkpoints').glob('*/result.json')]
    success={p:sum(c['phase']==p for c in cand) for p in ('linear','frozen','adapt')}
    if success!={'linear':2,'frozen':28,'adapt':12}:raise ValueError(success)
    fit_count=cfg['roles']['fit'][1]
    epochs=[];peak=0;train_seconds=0.
    for c in cand:
        if c['phase']=='linear':
            if c['n']!=fit_count: raise ValueError(c)
            continue
        logs=read(Path(c['history']))
        if [l['epoch'] for l in logs]!=list(range(1,cfg[c['phase']]['epochs']+1)) or any(l['unique_fit_ids']!=fit_count or l['domains']['dev19']['n']!=24844 or l['domains']['dev19_no_known_overlap']['n']!=16483 or l['domains']['dev_vcc']['n']!=2468 for l in logs):
            raise ValueError(c['history'])
        for entry in logs:
            dev=entry['domains']
            for name, statistic in [('j','eer'),('tie_bce','balanced_bce')]:
                expected=.5*(dev['dev19_no_known_overlap'][statistic]+dev['dev_vcc'][statistic])
                if entry[name]!=expected:
                    raise ValueError(f"Incorrect selection metric in {c['history']}")
        best=min(logs,key=lambda e:(e['j'],e['tie_bce'],e['epoch'],e['lr']))
        if c['epoch']!=best['epoch'] or c['j']!=best['j']:
            raise ValueError(f"Epoch selection mismatch in {c['history']}")
        if not logs[0]['tracked_max_updates'] or min(logs[0]['tracked_max_updates'])<=0:raise ValueError('No parameter update')
        peak=max(peak,max(l['peak_gpu_bytes'] for l in logs))
        train_seconds+=sum(l['seconds'] for l in logs)
        if c['phase']=='frozen' and c['seed']==17 and c['model'] in ('F','R'):
            for l in logs: epochs.append(dict(model=c['model'],lr=c['lr'],epoch=l['epoch'],j=l['j'],tie_bce=l['tie_bce'],best_epoch=c['epoch']))
    table(out/'metrics/seed17-common-lr.csv',epochs)
    locked_checkpoints={r['checkpoint'] for r in selected}
    ledger=[]
    for planned in read(out/'runs.json'):
        matches=[c for c in cand if all(c.get(key)==planned.get(key) for key in ('phase','model','seed','l2'))
                 and planned.get('lr') in (c.get('lr'),'development_winner')]
        if len(matches)!=1:
            raise ValueError(f'Expected exactly one fitted result for {planned}')
        c=matches[0]
        if planned.get('lr')=='development_winner':
            winner=min((v for v in cand if (v['model'],v['phase'],v['seed'])==(c['model'],c['phase'],17)),
                       key=lambda v:(v['j'],v['tie_bce'],v['epoch'],v['lr']))
            if c['lr']!=winner['lr']:
                raise ValueError(f'Unexpected seed-17 learning-rate selection for {planned}')
        neural=c['phase']!='linear'
        ledger.append(dict(phase=c['phase'],model=c['model'],seed=c['seed'],planned_lr=planned.get('lr'),actual_lr=c.get('lr'),l2=c.get('l2'),
                           status='completed',fit_ids=fit_count,complete_epochs=c.get('completed_epochs'),dev19_scored=24844,dev19_selection=16483,
                           dev_vcc_scored=2468,selected_epoch=c.get('epoch'),optimizer_updates=read(Path(c['history']))[-1]['updates'] if neural else None,
                           linear_iterations=c.get('iterations'),parameters=c['count'],selected_for_evaluation=c['checkpoint'] in locked_checkpoints,
                           checkpoint=c['checkpoint']))
    if len(ledger)!=42 or len({row['checkpoint'] for row in ledger})!=42:
        raise ValueError('Incomplete or duplicate fitted run ledger')
    table(out/'metrics/fit-runs.csv',ledger)
    rows_out=[]; strata=[];pairs=[]; summaries=[]
    groups=defaultdict(list)
    for i,r in enumerate(selected):
        groups[family(r)].append(i)
    states=read(out/'manifests/overlap.json')
    total=0; coverage=[]
    for role in ROLES:
        records=read_jsonl(out/'manifests'/f'{role}.jsonl')
        with np.load(out/'predictions'/role/'scores.npz',allow_pickle=False) as arc:
            ids,y,scores=arc['ids'],arc['labels'],arc['scores']
            if ids.tolist()!=[r['id'] for r in records] or y.tolist()!=[r['label'] for r in records] or arc['tags'].tolist()!=tags or scores.shape!=(len(records),32):
                raise ValueError(role)
        common=np.isfinite(scores).all(axis=1)
        total+=int(np.isfinite(scores).sum())
        coverage.append(dict(role=role,requested=len(y),common_valid=int(common.sum()),scores=int(np.isfinite(scores).sum())))
        if role=='check_vcc':
            indexed={}
            for key in ('attack_id','vocoder','codec','speaker_id'):
                by=defaultdict(list)
                for i,r in enumerate(records):by[r.get(key,'unknown')].append(i)
                indexed[key]=by
        else: indexed=benchmark_groups(cfg['roles'][role][0],records,y)
        if states[role]['matched_ids']:
            remove=set(states[role]['matched_ids'])
            indexed['overlap']={'excluding_known_direct_derivatives':[i for i,r in enumerate(records) if r['id'] not in remove]}
        met=[]
        for i,r in enumerate(selected):
            tau=r['threshold']['tau']
            item=measures(y,scores[:,i],tau)
            rows_out.append(dict(role=role,tag=r['tag'],family=family(r),seed=r['seed'],**item))
            met.append(measures(y[common],scores[common,i],tau))
            for key,values in indexed.items():
                for value,ids0 in values.items():
                    ids0=np.asarray(ids0,dtype=int)
                    item_g=measures(y[ids0],scores[ids0,i],tau)
                    strata.append(dict(role=role,tag=r['tag'],group_field=key,group_value=value,**item_g))
        for name,ii in groups.items():
            ev=np.array([met[i]['eer'] for i in ii])*100
            summaries.append(dict(role=role,model=name,n_seeds=len(ii),eer_percent=float(ev.mean()),sd_pp=float(ev.std(ddof=1)) if len(ii)>1 else None))
        for a,b in PAIRS:
            for i in groups[a]:
                ref=next(j for j in groups[b] if selected[j]['seed'] in (selected[i]['seed'],None))
                diff={k:100*(met[i][k]-met[ref][k]) for k in ('eer','fpr','fnr','roc_fnr_at_0.005','roc_fnr_at_0.01','roc_fnr_at_0.02','roc_fnr_at_0.05')}
                pairs.append(dict(role=role,new=a,reference=b,seed=selected[i]['seed'],common=int(common.sum()),**diff))
    for name,rows in [('per-instance',rows_out),('groups',strata),('paired-pp',pairs),('seed-summary',summaries)]:
        table(out/'metrics'/f'{name}.csv',rows)
    case_list=read_jsonl(out/'evidence/cases.jsonl')
    evidence=[]
    for r in case_list:
        folder=out/'evidence'/r['role']
        stem=r['id'].replace('/','_')
        record=folder/(stem+'.json')
        figure=folder/(stem+'.png')
        if not record.is_file():
            reason=read(out/'predictions'/r['role']/'coverage.json')['decode_failures'][r['id']]
            evidence.append(dict(role=r['role'],id=r['id'],figure=None,reason=reason));continue
        obj=read(record)
        if obj['id']!=r['id'] or len(obj['scores'])!=32 or set(obj['sensitivity'])!={'R-17','R-17-FT'} or not figure.is_file():
            raise ValueError(r['id'])
        evidence.append(dict(role=r['role'],id=r['id'],figure=str(figure.relative_to(out)),reason=None))
    table(out/'evidence/index.csv',evidence)
    if len(evidence)!=64:raise ValueError('Case list count')
    atomic_json(out/'metrics/coverage.json',dict(domains=coverage,model_scores=total,fit_runs=success,training_gpu_wall_seconds=train_seconds,peak_training_cuda_bytes=peak))
    preparation=read(out/'execution/prepare.json')
    prep=preparation['detail']
    evaluations=[read(out/'predictions'/role/'coverage.json') for role in ROLES]
    eval_seconds=sum(rec['seconds'] for rec in evaluations)
    eval_peak=max(rec['peak_gpu_bytes'] for rec in evaluations)
    lines=['# 局部声学概念与关系融合全量 GPU 实验','',
           '以下是本轮预先锁定的开发检查与历史复测。每条录音取起点 0，至多 64,600 个真实采样点。声学统计仅使用真实区间。短音频的重复部分参与 SSL 全局上下文。','',
           '模式 A 每轮完整评分 24,844 条官方 dev，从中剔除与 fit 共享原语音的 8,361 条后，将剩余 16,483 条与 VCC2018 等权选点。固定阈值取自该子集的 1,505 条真实录音，目标 1% FPR 允许至多 15 次误报。','',
           f'正式拟合 42 次，最终实例 32 个，完整请求 253,590 条，保存有效模型分数 {total:,} 个。','',
           '| 模型 | 本轮拟合参数量 | VCC2020 | 2019 LA | 2021 LA | ITW |','|---|---:|---:|---:|---:|---:|']
    def cell(v):
        return f"{v['eer_percent']:.4f}"+(f" ± {v['sd_pp']:.4f}" if v['sd_pp'] is not None else '')
    for model in groups:
        cells=[cell(next(q for q in summaries if q['model']==model and q['role']==r)) for r in ROLES]
        counts={selected[i]['count'] for i in groups[model]}
        if len(counts)!=1:
            raise ValueError(f'Parameter count differs between seeds for {model}')
        lines.append('| '+' | '.join([model,f'{counts.pop():,}',*cells])+' |')
    lines.extend(['','表中 EER 单位为 %，离散度为三个训练种子的样本标准差。确定性模型只列一次。','','## H1–H4 的配对结果','',
                  '数值为同一清单上新模型减参照的平均 EER 百分点。负值表示排序改善。括号列出 EER 下降的种子数及配对种子总数。','',
                  '| 问题与对照 | VCC2020 | 2019 LA | 2021 LA | ITW |','|---|---:|---:|---:|---:|'])
    for a,b in PAIRS:
        delta=[float(np.mean([p['eer'] for p in pairs if p['role']==r and (p['new'],p['reference'])==(a,b)])) for r in ROLES]
        h='H1' if a=='A16-N' else 'H4' if a.endswith('-FT') else 'H2' if a=='F' else 'H3'
        improvements=[r for r,v in zip(ROLES,delta) if v<0]
        label='四域均改善' if len(improvements)==4 else '改善域 '+', '.join(improvements) if improvements else '四域均未改善'
        cells=[]
        for role,value in zip(ROLES,delta):
            individual=[p['eer'] for p in pairs if p['role']==role and (p['new'],p['reference'])==(a,b)]
            cells.append(f'{value:+.4f}（{sum(v<0 for v in individual)}/{len(individual)}）')
        lines.append('| '+' | '.join([f'{h} {a} − {b}（{label}）',*cells])+' |')
    lines.extend(['','下表为每组配对在三个 seed 上的平均差值，单位为百分点。回顾性低误报排序取 ROC 上 FPR 为 1% 的 FNR；迁移 FPR、FNR 均使用各模型在开发集锁定的阈值。','',
                  '| 对照 | 域 | 回顾性 ΔFNR@1% | 迁移 ΔFPR | 迁移 ΔFNR |','|---|---|---:|---:|---:|'])
    for a,b in PAIRS:
        for role in ROLES:
            matched=[v for v in pairs if (v['new'],v['reference'],v['role'])==(a,b,role)]
            deltas=[np.mean([v[key] for v in matched]) for key in ('roc_fnr_at_0.01','fpr','fnr')]
            lines.append('| '+' | '.join([f'{a} − {b}',role,*[f'{v:+.4f}' for v in deltas]])+' |')
    lines.extend(['','H4 的增量变化按同一 seed 和同一域计算，各项均为追加适配后的模型差值减去冻结阶段的模型差值，单位为 EER 百分点。','',
                  '| 增量变化 | VCC2020 | 2019 LA | 2021 LA | ITW |','|---|---:|---:|---:|---:|'])
    for a,b in [('F','S-feat'),('R','F')]:
        changes=[]
        for role in ROLES:
            def values(left,right):
                return {m['seed']:m['eer'] for m in pairs if (m['role'],m['new'],m['reference'])==(role,left,right)}
            before,after=values(a,b),values(a+'-FT',b+'-FT')
            changes.append(np.mean([after[s]-before[s] for s in before]))
        lines.append('| '+' | '.join([f'{a} 相对 {b}',*[f'{v:+.4f}' for v in changes]])+' |')
    lines.extend(['','## 执行规模与资源','',
                  '| 项目 | 计划 | 实际 |','|---|---:|---:|',
                  f'| 冻结头 / 线性 / 末两层拟合 | 28 / 2 / 12 | {success["frozen"]} / {success["linear"]} / {success["adapt"]} |',
                  f'| 最终模型 | 32 | {len(selected)} |',
                  f'| 评价条目 | 253,590 | {sum(r["requested"] for r in coverage):,} |',
                  f'| 有效模型分数 | 8,114,880 | {total:,} |',
                  f'| 新可重建缓存 | ≤80 GiB | {prep["bytes"]/2**30:.2f} GiB |',
                  f'| 训练及逐轮开发进程墙钟累计 | 实测 | {train_seconds/3600:.2f} 小时 |',
                  f'| 训练峰值 CUDA 分配 | 实测 | {peak/2**30:.2f} GiB |',
                  f'| 三份训练/开发输入准备（GPU 阶段墙钟） | 实测 | {preparation["elapsed_s"]/3600:.2f} 小时 |',
                  f'| 四域评价（各域 GPU 进程墙钟相加） | 实测 | {eval_seconds/3600:.2f} 小时 |',
                  f'| 评价峰值 CUDA 分配 | 实测 | {eval_peak/2**30:.2f} GiB |','',
                  '固定 S 保留原 float32 推断定义。对使用旧 TTA 存档的 VCC 录音，逐条比较 64,600 个输入样本，波形有差异时以相同旧环境、权重、批形和读出重算共同输入的 margin。其余录音沿用存档。新帧和 FT 通过本轮原生 GPU 路径计算。全量准备时，新前向与修正前存档 margin 的最大绝对差值分别为 '+
                  '、'.join(f'{k} {v["archive_vs_current_max_abs"]:.6f}' for k,v in prep['roles'].items())+'。'])
    from .data import archive_margin
    from .decoder_repair import PILOT,common_margin
    pilot_ids={r['id'] for r in read_jsonl(PILOT)}
    lines.extend(['','| 固定 SSL 的输入核对 | 全部录音 | 复核旧 TTA 波形 | 重算分数 | 其中原 1,024 条内 | 存档 EER (%) | 共同输入 EER (%) |','|---|---:|---:|---:|---:|---:|---:|'])
    for role in ('dev_vcc','check_vcc'):
        rows=read_jsonl(out/'manifests'/f'{role}.jsonl')
        archive=archive_margin(cfg,role,rows)
        ids=[r['id'] for r in rows]
        y=np.array([r['label'] for r in rows])
        corrected=common_margin(out,role,ids,archive)
        detail=read(out/'common-input'/f'{role}.json')
        if role=='check_vcc':
            with np.load(out/'predictions'/role/'scores.npz') as pack:
                np.testing.assert_array_equal(pack['scores'][:,tags.index('S')],corrected)
        pilot_changed=sum(r["id"] in pilot_ids for r in detail["changed"])
        lines.append(f'| {role} | {len(rows)} | {detail["original_worker_compared"]} | {len(detail["changed"])} | {pilot_changed} | {100*_eer(y,archive):.5f} | {100*_eer(y,corrected):.5f} |')
    lines.extend(['','上表比较同一固定权重在两种解码输入上的表现。三套历史库的 S 均沿用项目 round1 分数。开发修正前已有的 16 个冻结候选尝试、共 299 个已提交 epoch，保存在 superseded-development-scoring/。两个线性候选沿用其原拟合系数，重新计算开发分数。'])
    edges=read(out/'fit-edge-comparison.json')
    lines.append('在 fit 的有效节点上，四类真实关系与置乱关系的无向边数（真实/置乱）依次为 '+
                 '、'.join(f'{edges[f"r{i}_true_edges"]:,}/{edges[f"r{i}_shuffled_edges"]:,}' for i in range(1,5))+
                 '。逐节点度数绝对差之和依次为 '+ '、'.join(f'{edges[f"r{i}_degree_abs_difference"]:,}' for i in range(1,5))+'。')
    check_path=out/'execution/margin-check.json'
    if check_path.is_file():
        check=read(check_path)
        old=check['policies']['cudnn_tf32_True_batch_1']
        current=check['policies']['cudnn_tf32_False_batch_16']
        lines.append(f'同一批 fit 波形上，历史单条/cuDNN TF32 设置精确复现了 {old["exact"]}/{len(check["ids"])} 个存档分数。本轮原生 batch16 的最大绝对差为 {current["max_abs"]:.6f}。该对照覆盖清单开头的 16 条训练录音。')
    lines.extend(['','锁定工作点的 FP、FN、FPR、FNR 与回顾性四个低 FPR 操作点见 metrics/per-instance.csv。两种比较均用原始分数，BCE 未做独立后校准。各对照、各域和各 seed 的同清单差值见 metrics/paired-pp.csv。42 个预定候选的实际完成状态、覆盖和选点见 metrics/fit-runs.csv。','',
                  'F 对 S-feat 的差异包含声学输入和新分支容量。FT 增加十轮头部训练，改变学习率，并使用当前 SSL 同次前向的原生 margin。跨阶段的变化包含这些因素。阶段内的三个 FT 架构均遵守同一输入与预算。遮挡结果只描述模型分数敏感性。VCC 每个来源为单一关联组，无法估计跨来源置信区间。其他域只核实了清单分组，未确认所有组相互独立。','',
                  '历史攻击分组在有该攻击伪造时加入该库全部真实录音，2019 已知/未见攻击亦使用共同真实录音。DF 单类组的 EER/AUROC 留空。来源映射未知者保留在完整口径。','',
                  f'训练加逐轮开发的 GPU 进程墙钟合计 {train_seconds/3600:.2f} 小时，训练峰值分配 {peak/2**30:.2f} GiB。各阶段命令及实际退出码在 execution/，恢复使用相同输出目录和 --stage all --resume。',''])
    (out/'REPORT.md').write_text('\n'.join(lines))
    return dict(verified_fits=success,scored=total,cases=len(evidence))
