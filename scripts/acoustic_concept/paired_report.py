"""Read the locked score matrices, reconstruct endpoints, and resample original utterances."""
from collections import Counter,defaultdict
import csv
from datetime import datetime
import json
from pathlib import Path
import shlex
import statistics
import sys
import time

import numpy as np
from ontoresponse.common import atomic_json,read_jsonl
from .paired_data import RUN,M,BASE,SIX,read
from .paired_eval import get_manifest,AUDIT,native_development
from .paired_fit import tag,PANELS
from .followup_report import write_csv,NAMES
from .reporting import measures
from .dual_report import independent

MET=RUN/'metrics'
LOW='roc_fnr_at_0.01'
KEYS=('eer',LOW,'fp','fn','fpr','fnr')
DISPLAY={**NAMES,'audit_seen':'内部已见家族','audit_held':'内部留出 Parallel WaveGAN'}


def commands():
    lines=['# 执行与恢复','','工作目录为 项目根目录。恢复沿用同一 protocol.json、最新完整 epoch、开发选择和截止时间。','',
           '```sh',sys.executable+' -u scripts/paired_relation_run.py all --resume',sys.executable+' -u scripts/paired_relation_run.py report','```','',
           '| 记录 | 实际命令 | 退出码 | 秒 |','|---|---|---:|---:|']
    for f in sorted((RUN/'logs').glob('*.execution.json')):
        r=read(f);cmd=r['command'];cmd=shlex.join(cmd) if isinstance(cmd,list) else cmd
        duration=format(r['seconds'],'.2f') if 'seconds' in r else '未单列'
        lines.append(f"| {f.name} | `{cmd}` | {r['exit_code']} | {duration} |")
    (RUN/'COMMANDS.md').write_text('\n'.join(lines)+'\n')


def ledger():
    protocol=read(RUN/'protocol.json');rows=[];curves=[]
    labels={k:np.array([r['label'] for r in read_jsonl(M/(k+'.jsonl'))]) for k in PANELS}
    sampler={(r['seed'],r['epoch']):r for r in read(RUN/'logs/sampler-check.json')}
    for f in sorted((RUN/'logs').glob('fit-*.execution.json')):
        rec=read(f);cmd=rec['command'];mode=cmd[cmd.index('--mode')+1];seed=int(cmd[cmd.index('--seed')+1]);lam=float(cmd[cmd.index('--lam')+1])
        t=tag(mode,seed,lam);folder=RUN/'checkpoints'/t
        completed=(folder/'result.json').is_file() and rec['exit_code']==0
        data=read(folder/'result.json') if completed else {}
        history=read(folder/'history.json') if completed else []
        for v in history:
            expected=sampler[seed,v['epoch']]
            assert v['asv_unique']==25380 and v['steps']==expected['steps'] and v['pair_exposures']==expected['pair_exposures'] and v['valid_pairs']==expected['valid']
            assert v['asv_exposures']==expected['asv_exposures'] and v['panels']['clean19']['n']==16483
            assert abs(v['J']-statistics.mean(v['panels'][s]['eer_pct'] for s in PANELS))<1e-9
            curves.append(dict(tag=t,mode=mode,seed=seed,lam=lam,**{k:x for k,x in v.items() if k not in ('panels','generators')},
                               **{k+'_eer_pct':v['panels'][k]['eer_pct'] for k in PANELS},generator_metrics=v['generators']))
        if completed:
            assert [v['epoch'] for v in history]==list(range(1,protocol['epochs']+1))
            best=min(history,key=lambda v:(v['J'],v['tie_bce'],v['epoch']))
            assert best['epoch']==data['epoch'] and best['J']==data['J']
            with np.load(folder/'dev.npz',allow_pickle=False) as z:
                for panel,y in labels.items():
                    s=z[panel]
                    assert s.dtype==np.float64 and len(s)==len(y) and np.isfinite(s).all()
                    eer,_,_=independent(y,s,0.)
                    bce=.5*(np.logaddexp(0.,s[y==0]).mean()+np.logaddexp(0.,-s[y==1]).mean())
                    assert abs(100*eer-best['panels'][panel]['eer_pct'])<1e-8
                    assert abs(bce-best['panels'][panel]['bce'])<1e-10
        rows.append(dict(tag=t,mode=mode,seed=seed,lam=lam,parent=protocol['parents'][str(seed)]['path'],started=datetime.fromtimestamp(rec['started']).astimezone().isoformat(),
                         finished=datetime.fromtimestamp(rec['finished']).astimezone().isoformat(),process_seconds=rec['seconds'],exit_code=rec['exit_code'],
                         epochs=len(history),steps=sum(v['steps'] for v in history),peak_bytes=data.get('peak_bytes'),best_epoch=data.get('epoch'),J_pct=data.get('J'),
                         dev_held_eer_pct=data.get('dev_held_eer'),checkpoint=data.get('checkpoint'),history=data.get('history'),log=rec['log']))
    write_csv(RUN/'fit_runs.csv',rows);write_csv(MET/'training-curves.csv',curves)
    return rows,curves


def thresholds(reg):
    checks=[]
    yc=np.array([r['label'] for r in read_jsonl(M/'clean19.jsonl')]);yw=np.array([r['label'] for r in read_jsonl(M/'dev_seen.jsonl')])
    for r in reg['instances']:
        if r['mode']=='S-native':a,b=native_development()
        else:
            with np.load(Path(r['checkpoint']).parent/'dev.npz') as z:a=z['clean19'][yc==0];b=z['dev_seen'][yw==0]
        t=r['threshold'];tau=np.float64(t['tau']);assert t['threshold_space']=='raw_logit' and t['comparison']=='>='
        mixed=lambda x:.5*((a>=x).mean()+(b>=x).mean())
        assert mixed(tau)<=.01 and mixed(np.nextafter(tau,-np.inf))>.01
        assert t['clean19_fp']==int((a>=tau).sum()) and t['wave_dev_fp']==int((b>=tau).sum())
        checks.append(dict(tag=r['tag'],tau=float(tau),**{k:v for k,v in t.items() if k!='tau'},previous_float_mixture_fpr=mixed(np.nextafter(tau,-np.inf))))
    write_csv(MET/'threshold-replay.csv',checks)


def bootstrap(y,s,source,tags,reg):
    # A bootstrap draw resamples complete source clusters and is shared by all models and seeds.
    sources,inv=np.unique(source,return_inverse=True);n=len(sources);rng=np.random.default_rng(17)
    weights=np.stack([np.bincount(rng.integers(0,n,n),minlength=n) for _ in range(1000)])
    draws={};seeds=reg['seeds']
    for j,name in enumerate(tags):
        if name=='S-native':continue
        order=np.argsort(-s[:,j],kind='stable')
        cuts=np.r_[np.flatnonzero(np.diff(s[order,j])!=0),len(y)-1]
        values=[]
        for chunk in np.array_split(weights,20):
            w=chunk[:,inv[order]]
            fps=np.cumsum(w*(y[order]==0),axis=1)[:,cuts]
            tps=np.cumsum(w*(y[order]==1),axis=1)[:,cuts]
            fpr=np.column_stack([np.zeros(len(w)),fps/fps[:,-1,None]])
            fnr=np.column_stack([np.ones(len(w)),1-tps/tps[:,-1,None]])
            diff=fpr-fnr;hi=np.argmax(diff>=0,axis=1);lo=hi-1;ix=np.arange(len(w))
            frac=-diff[ix,lo]/(diff[ix,hi]-diff[ix,lo])
            values.extend(100*(fpr[ix,lo]+frac*(fpr[ix,hi]-fpr[ix,lo])))
        draws[name]=np.array(values)
        # Check the first draw by materializing its utterances for the existing independently sorted EER.
        repeated=np.repeat(np.arange(len(y)),weights[0,inv])
        e,_,_=independent(y[repeated],s[repeated,j],0.)
        assert abs(100*e-values[0])<1e-8
    results=[]
    for mode in ('C','W'):
        per=[]
        for seed in seeds:
            lam=reg['common_lambda'];a=tag('P',seed,lam);b=tag(mode,seed,0 if mode=='C' else lam)
            delta=draws[a]-draws[b];per.append(delta)
            ci=np.percentile(delta,[2.5,97.5])
            results.append(dict(reference=mode,seed=seed,source_clusters=n,draws=1000,lower_pp=ci[0],upper_pp=ci[1]))
        ci=np.percentile(np.mean(per,axis=0),[2.5,97.5])
        results.append(dict(reference=mode,seed='paired-seed-mean',source_clusters=n,draws=1000,lower_pp=ci[0],upper_pp=ci[1]))
    write_csv(MET/'audit-held-cluster-bootstrap.csv',results)
    return results


def replay(reg):
    allrows=[];pair=[];summ=[];coverage={};ci=[];roledata={}
    exclusions=read(M/'known-overlap.json')['sources']
    for role in [*reg['audit_panels'],*reg['external_panels']]:
        folder=RUN/'predictions'/role
        path=folder/'scores.npz'
        if not path.exists():path=folder/'partial-scores.npz'
        if not path.exists():continue
        rows=read_jsonl(get_manifest(role))
        with np.load(path) as z:s=z['scores'];y=z['labels'];ids=z['ids'];tags=z['tags'].tolist()
        assert s.dtype==np.float64 and tags==[r['tag'] for r in reg['instances']] and len(set(ids))==len(rows)
        assert np.array_equal(ids,[r['id'] for r in rows]) and np.array_equal(y,[r['label'] for r in rows])
        common=np.isfinite(s).all(1);c=read(folder/'coverage.json')
        assert c['common']==int(common.sum()) and c['planned']==len(rows)
        assert c['per_instance']==dict(zip(tags,np.isfinite(s).sum(0).tolist()))
        known={r['id'] for r in exclusions[role]['excluded']} if role in exclusions else set()
        clean=np.array([i not in known for i in ids]);coverage[role]=dict(cross_source_excluded=len(known),common_without_known_training_overlap=int((common&clean).sum()),**c)
        scopes={'full':np.ones(len(y),bool)}
        if role in SIX:scopes['no_known_training_overlap']=clean
        if role in AUDIT:
            gen=np.array([r['generator'] for r in rows])
            for g in sorted(set(gen[y==1])):scopes['generator/'+g]=(y==0)|(gen==g)
        for scope,eligible in scopes.items():
            ix=eligible&common
            if not ix.any():continue
            measures_for={}
            for j,r in enumerate(reg['instances']):
                t=np.float64(r['threshold']['tau']);ss=s[ix,j];yy=y[ix]
                stats=measures(yy,ss,t)
                if stats['eer'] is not None:
                    e,fp,fn=independent(yy,ss,t)
                    assert abs(e-stats['eer'])<1e-10 and (fp,fn)==(stats['fp'],stats['fn'])
                rec=dict(role=role,scope=scope,tag=r['tag'],mode=r['mode'],seed=r['seed'],tau=float(t),planned=int(eligible.sum()),model_valid=int((eligible&np.isfinite(s[:,j])).sum()),common=len(ss),**stats)
                allrows.append(rec);measures_for[r['tag']]=rec
            for ref in ('C','W'):
                paired=[]
                for seed in reg['seeds']:
                    lam=reg['common_lambda'];a=measures_for[tag('P',seed,lam)];b=measures_for[tag(ref,seed,0. if ref=='C' else lam)]
                    delta={k:(a[k]-b[k]) if a[k] is not None and b[k] is not None else None for k in KEYS}
                    paired.append(delta);pair.append(dict(role=role,scope=scope,reference=ref,seed=seed,**delta,
                            relative_eer_reduction=(b['eer']-a['eer'])/b['eer'] if b['eer'] else None))
                summary=dict(role=role,scope=scope,reference=ref,seeds=len(paired))
                for k in KEYS:
                    vals=[v[k] for v in paired if v[k] is not None]
                    summary.update({k+'_mean_delta':statistics.mean(vals) if vals else None,k+'_sample_sd':statistics.stdev(vals) if len(vals)>1 else None,k+'_wins':sum(x<0 for x in vals)})
                summ.append(summary)
        if role=='audit_held' and common.any():
            ci=bootstrap(y[common],s[common],np.array([r['source_id'] for r in rows])[common],tags,reg)
    write_csv(MET/'per-instance.csv',allrows);write_csv(MET/'paired.csv',pair);write_csv(MET/'paired-summary.csv',summ)
    return allrows,summ,coverage,ci


def partial(reason):
    b=read(RUN/'budget.json')
    (RUN/'REPORT.md').write_text('# 来源配对排序监督\n\n'+reason+'。当前没有足够锁定结果回答 P-C、P-W 和外部迁移。\n\n原截止 '+datetime.fromtimestamp(b['deadline']).astimezone().isoformat()+'。详见 logs 与 COMMANDS.md。\n')
    commands()


def report():
    if not (RUN/'selected_models.json').exists():
        partial('PARTIAL');return
    reg=read(RUN/'selected_models.json');thresholds(reg);fits,curves=ledger()
    rows,sums,coverage,ci=replay(reg)
    p=read(RUN/'protocol.json');screen=read(RUN/'screen.json');inv=read(M/'inventory.json')
    planned=[*reg['audit_panels'],*reg['external_panels']]
    full=all(k in coverage and coverage[k]['common']==coverage[k]['planned'] for k in planned)
    status=reg['development_status'] if full else 'PARTIAL'
    focus={ (v['role'],v['reference']):v for v in sums if v['scope']==('no_known_training_overlap' if v['role'] in SIX else 'full')}
    def value(v):return '未定义' if v is None else f'{100*v:.3f}'
    def delta(v):return '未定义' if v is None else f'{100*v:+.3f}'
    def conclusion(ref):
        v=focus.get(('audit_held',ref))
        if not v or v['eer_mean_delta'] is None:return '内部留出审计未完成。'
        phrase='降低' if v['eer_mean_delta']<0 else '升高' if v['eer_mean_delta']>0 else '持平'
        interval=next(r for r in ci if r['reference']==ref and r['seed']=='paired-seed-mean')
        reference_eer=statistics.mean(r['eer'] for r in rows if r['role']=='audit_held' and r['scope']=='full' and r['mode']==ref)
        relative=f'，相对降幅为 {-100*v["eer_mean_delta"]/reference_eer:+.2f}%' if reference_eer else '，参照 EER 为零，相对降幅无定义'
        return f'在本轮留出的 Parallel WaveGAN 上，P 相对 {ref} 的平均 EER {phrase} {100*abs(v["eer_mean_delta"]):.3f} 个百分点{relative}，{v["eer_wins"]}/{v["seeds"]} 个种子改善，来源配对 bootstrap 的 95% 差值区间为 [{interval["lower_pp"]:+.3f}, {interval["upper_pp"]:+.3f}] 个百分点。'
    screen_by_tag={r['tag']:r for r in screen['screen']}
    selected_p=screen_by_tag[tag('P',17,reg['common_lambda'])]
    selected_w=screen_by_tag[tag('W',17,reg['common_lambda'])]
    best_p=screen_by_tag[screen['P_best']]
    best_w=screen_by_tag[screen['W_best']]
    common_gap=selected_p['J']-selected_w['J']
    best_gap=best_p['J']-best_w['J']
    same_direction=np.sign(best_gap)==np.sign(common_gap)
    wins_ext=[NAMES[k] for k in SIX if all((k,ref) in focus and focus[k,ref]['eer_mean_delta']<0 for ref in ('C','W'))]
    worse_fpr=[DISPLAY[k] for k in planned if (k,'C') in focus and focus[k,'C']['eer_mean_delta'] is not None and focus[k,'C']['eer_mean_delta']<0 and focus[k,'C']['fpr_mean_delta']>0]
    worse_fnr=[DISPLAY[k] for k in planned if (k,'C') in focus and focus[k,'C']['eer_mean_delta'] is not None and focus[k,'C']['eer_mean_delta']<0 and focus[k,'C']['fnr_mean_delta']>0]
    lines=['# 来源对应关系监督的检测实验','',conclusion('C'),'',conclusion('W')+f' 对称规则选择 λ={reg["common_lambda"]:g}。seed17 在开发集上各自的最优配置为 {screen["P_best"]} 与 {screen["W_best"]}，两种强度的完整结果列于下表。','',
           (('在 EER 均值上同时超过 C 和 W 的历史来源为 '+('、'.join(wins_ext) or '无')+'。') if reg['external_panels'] else '本轮未准入六来源外扫，外部迁移尚未检验。')+
           '相对 C，EER 下降时固定误报率却上升的面板为 '+('、'.join(worse_fpr) or '无')+'，固定漏报率上升的面板为 '+('、'.join(worse_fnr) or '无')+'。','',
           '## 开发筛查','', '| 配置 | 最佳 epoch | 开发 J (%) | dev-held EER (%) |','|---|---:|---:|---:|']
    for r in screen['screen']:lines.append(f"| {r['tag']} | {r['epoch']} | {r['J']:.4f} | {r['dev_held_eer']:.4f} |")
    lines+=['',f'Q(0.1)={screen["Q"]["0.1"]:.5f}%，Q(1.0)={screen["Q"]["1.0"]:.5f}%。Q 对 P/W 等权。无信号停止条件为 {screen["no_signal"]}。','',
            f'seed17 固定共同强度时，开发 J 的 P−W 差值为 {common_gap:+.5f} 个百分点。若两组各用自己的最佳强度，差值为 {best_gap:+.5f} 个百分点，相对次序{"保持一致" if same_direction else "发生改变"}。固定共同强度的 P 对最佳 W 的差值为 {selected_p["J"]-best_w["J"]:+.5f} 个百分点。此补充比较仅使用开发集。','',
            '## 全量评分与直接对照','', 'EER 按同 seed 实例求均值。差值为百分点，负值表示误差降低。FNR@1% 对每个来源的 ROC 做线性插值，固定 FP/FN 使用开发阶段锁定的阈值。历史主表剔除已知训练源的派生项，完整旧清单另存 full 分层。','',
            '| 面板 | 有效 / 计划 | 固定 SSL EER | C EER | P EER | W EER | ΔEER P-C / P-W | ΔFNR@1% P-C / P-W | Δ固定 FPR / FNR 对 C | Δ固定 FPR / FNR 对 W | EER 改善种子数 对 C / W |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for role in planned:
        if (role,'C') not in focus:continue
        sc='no_known_training_overlap' if role in SIX else 'full'
        g=[v for v in rows if v['role']==role and v['scope']==sc]
        means={m:statistics.mean(v['eer'] for v in g if v['mode']==m) for m in ('S-native','C','P','W')}
        c,w=focus[role,'C'],focus[role,'W']
        lines.append('| '+' | '.join([DISPLAY[role],f"{g[0]['common']:,} / {g[0]['planned']:,}",*(value(means[m]) for m in ('S-native','C','P','W')),
            delta(c['eer_mean_delta'])+' / '+delta(w['eer_mean_delta']),delta(c[LOW+'_mean_delta'])+' / '+delta(w[LOW+'_mean_delta']),
            delta(c['fpr_mean_delta'])+' / '+delta(c['fnr_mean_delta']),delta(w['fpr_mean_delta'])+' / '+delta(w['fnr_mean_delta']),
            str(c['eer_wins'])+' / '+str(w['eer_wins'])+'（各 '+str(c['seeds'])+'）'])+' |')
    held={r['tag']:r for r in rows if r['role']=='audit_held' and r['scope']=='full'}
    if held:
        lines+=['','### 留出 Parallel WaveGAN 的逐种子结果','',
                '| seed | 方法 | EER (%) | FNR@1% (%) | 固定阈值 FP / 真 | 固定阈值 FN / 假 |','|---:|---|---:|---:|---:|---:|']
        for seed in reg['seeds']:
            for mode in ('C','P','W'):
                v=held[tag(mode,seed,0 if mode=='C' else reg['common_lambda'])]
                lines.append(f'| {seed} | {mode} | {value(v["eer"])} | {value(v[LOW])} | {v["fp"]} / {v["bonafide"]} | {v["fn"]} / {v["spoof"]} |')
    audit_ids=[{r['id'] for r in read_jsonl(get_manifest(role))} for role in reg['audit_panels']]
    lines+=['',f'两个内部面板的计划分母合计 {sum(map(len,audit_ids)):,} 个面板条目，共涉及 {len(set.union(*audit_ids)):,} 个不同录音 ID。两个面板共享 {len(set.intersection(*audit_ids)):,} 条真实语音。']
    lines+=['','各面板、生成器、seed 和固定 SSL 的 EER、目标 ROC 漏报、原始阈值、FP/FN 与真假分母见 [逐实例表](metrics/per-instance.csv)。种子间差异衡量训练变化。内部主审计用 1,000 次同源组重采样，每次对所有种子和模型重用相同来源抽样。内部留出面板的区间见 [bootstrap 表](metrics/audit-held-cluster-bootstrap.csv)。','',
            '## 数据、监督与解释边界','',
            f'已核实 {inv["complete_pairs"]:,} 个英语声码器配对。原语音按 train/dev/audit 分为 {inv["source_splits"]}。训练两种生成器共 {inv["panels"]["fit"]:,} 对，完整 TTS 的 {inv["excluded_tts"]:,} 条单列排除。源 ID 及生成器划分先于正式训练。作者由原录音的 Mel 谱重合成，固定抽检记录、全部时长与作者依据见 manifests。 [WaveFake 数据发布与生成流程](https://zenodo.org/records/5642694)','',
            '训练使用 HiFi-GAN、WaveGlow，四种 MelGAN 配置合为一个开发留出家族，Parallel WaveGAN 是内部审计留出家族。真实语音在每个评价面板计一次。WaveFake 已转为本轮训练和开发资源，完整库先前已被本项目查看，相关 TTA 项目还曾使用第三方 4,096 条波形作开发。已知的父 C、专家梯度训练和当前训练统计来自 ASV19；SSL 通用预训练和更早暴露不完全可知。LJSpeech 是单说话人语料且有 MP3 处理历史。','',
            '用公布元数据和标准化 LJ ID 检查六个来源，其中 MLAAD-tiny 逐行联结作者 original_file 和可用参考字段。缺少统一的可复用波形散列和部分 CoSG 提示来源，未确认身份不能作独立性证明。各域完整分母和已知交叉数见 metrics/replay.json。','',
            'C/P/W 共享同种子的 C-best、冻结骨干前缀、末两层在线训练、头和优化器。原始检测分数为训练集标准化后的当前 SSL 伪造减真实 margin 乘以正系数，加偏置和普通 C 的融合读出。每步至多 16 条 ASV19 与 8 对 WaveFake，尾批按实际输入数归一化，较短数据流循环。W 仅在同批同生成器、同处理和时长桶内置换真实 logits。训练曲线逐轮记录真假损失、排序损失、真假 logit 均值与标准差、分差、有效率、排序导数及总梯度。','']
    if curves:
        first=curves[0];profile=read(RUN/'logs/profile.json')
        lines.extend([f'每轮实际包含 {first["asv_unique_real"]:,} 条不同的 ASV19 真语音和 {first["asv_unique_fake"]:,} 条伪造语音，循环较短的 ASV19 数据流后共有 {first["asv_exposures"]:,} 次曝光。WaveFake 每轮包含 {first["pairs_unique"]:,} 个不同配对，{first["wave_real_unique"]:,} 条原语音各对应两个训练版本，全部配对均进入真假监督。每轮完成 {first["steps"]:,} 次优化更新。','',
                      f'每个实例训练 {profile["head_parameters"]:,} 个检测头参数和 {profile["two_block_parameters"]:,} 个 SSL 参数，总模型有 {profile["full_parameters"]:,} 个参数。真实 batch 的试更新后重新加载父权重。','',
                      '相对 EER 降幅按参照的种子均值计算。5% 为预先登记的研究投入参考幅度，推断不确定性另见按原语音重采样的区间。',''])
    for m in ('P','W'):
        rr=[v for v in curves if v['mode']==m and v['lam']==reg['common_lambda']]
        if rr:
            lines.append(f'{m} 在选定强度下，每轮实际有效配对比例为 {min(v["valid_fraction"] for v in rr):.5f}–{max(v["valid_fraction"] for v in rr):.5f}，平均绝对排序导数为 {min(v["ranking_gradient_magnitude"] for v in rr):.5g}–{max(v["ranking_gradient_magnitude"] for v in rr):.5g}，分差大于 5 的比例为 {100*min(v["fraction_gap_gt_5"] for v in rr):.1f}%–{100*max(v["fraction_gap_gt_5"] for v in rr):.1f}%。');lines.append('')
            final=[v for v in rr if v['epoch']==p['epochs']]
            lines+=[f'{m} 的最后一个训练 epoch 中，各种子有 {100*min(v["fraction_gap_gt_5"] for v in final):.3f}%–{100*max(v["fraction_gap_gt_5"] for v in final):.3f}% 的有效配对分差超过 5，平均排序导数绝对值为 {min(v["ranking_gradient_magnitude"] for v in final):.2g}–{max(v["ranking_gradient_magnitude"] for v in final):.2g}。','']
    if ('audit_held','C') in focus and ('audit_held','W') in focus:
        c=focus['audit_held','C'];w=focus['audit_held','W']
        if c['eer_mean_delta']<0 and w['eer_mean_delta']>=0:
            lines+=['在预定的留出家族指标上，加入排序项的 P 改善了普通训练的平均 EER。错误配对 W 的平均 EER 至少同样低。当前证据不足以把这项改善归因于正确的原语音身份，也不足以支持据此扩展到第二骨干或复杂关系模型。','']
    logs=[(f.name,read(f)) for f in (RUN/'logs').glob('*.execution.json')]
    training=[r for name,r in logs if name.startswith('fit-')]
    scoring=[r for name,r in logs if name.startswith('score-') and 'started' in r and 'score' in r['command']]
    assert all(p['locked_at']<=r['started']<=r['finished']<=reg['locked_at'] for r in training)
    assert all(reg['locked_at']<=r['started']<=r['finished'] for r in scoring)
    data_bytes=sum(f.stat().st_size for f in RUN.rglob('*') if f.is_file())
    train_s=sum(r['seconds'] for r in training);score_s=sum(r['seconds'] for r in scoring)
    replay_path=MET/'replay.json';prior=read(replay_path) if replay_path.exists() else {}
    finished=prior.get('finished') if prior.get('status')==status else None
    finished=finished or time.time()
    elapsed=finished-p['start']
    lines+=['## 执行与复算','',
            f'状态 {status}。完成 {sum(v["exit_code"]==0 for v in fits)} 个正式拟合，共 {sum(v["epochs"] for v in fits)} 个完整 epoch，最终锁定 {len(reg["instances"])-1} 个关系实验实例及 1 个固定 SSL 参照。6 来源的外扫只在三种子全部结束后开放。未使用 ASVspoof 5，新增语料下载量为零。','',
            f'从固定起点至首次复算用时 {elapsed/3600:.2f} 小时。训练子进程累计 {train_s/3600:.2f} 小时，最终评分子进程累计 {score_s/3600:.2f} 小时，两卡并行时分别计时。当前目录文件合计 {data_bytes/2**30:.2f} GiB，预算为 40 GiB。','',
            'S-native 使用相同等源开发阈值规则。所有实例均重新验证所选阈值与紧邻的更小 float64 值。最终分数原样保存，独立按两类排序复算 EER 和固定 FP/FN。','',
            '改动文件为 scripts/paired_relation_run.py、scripts/acoustic_concept/paired_data.py、paired_fit.py、paired_schedule.py、paired_eval.py、paired_report.py，以及复用的 followup_eval.py（允许指定已登记清单）。已更新 PLANS.md 和 STATUS.md。','',
            '真实命令、进程退出码及可恢复入口见 [COMMANDS.md](COMMANDS.md)。开发筛查和三面板完整曲线见 [fit_runs.csv](fit_runs.csv) 与 [training-curves.csv](metrics/training-curves.csv)。']
    (RUN/'REPORT.md').write_text('\n'.join(lines)+'\n')
    atomic_json(replay_path,dict(status=status,finished=finished,roles=coverage,locked_at=reg['locked_at'],instances=len(reg['instances']),
                elapsed_s=elapsed,training_process_s=train_s,scoring_process_s=score_s,output_bytes=data_bytes,
                verified=['all score IDs, orientation and float64','per-epoch choice and exposure','best development scores, EER and balanced BCE','model lock before final scoring','mixed threshold and immediate predecessor','independent EER and FP/FN','1000 source-cluster paired draws'],bootstrap_rows=len(ci),fit_processes=len(fits)))
    commands()
    if prior.get('status')!=status:
        from .paired_schedule import note
        note(f'{status} · 完成 {len(fits)} 次拟合进程，总共同评价 {sum(c["common"] for c in coverage.values()):,} 条，已从分数复算。')
    print(status,flush=True)
