"""Scientific comparisons, operating counts, and an independent replay from locked scores."""
import csv
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
import numpy as np
from ontology_research_stages import RUN,PREVIOUS,SEEDS,B2,B3,A4,completed,read,save,note
from .followup_report import compile_metrics,write_csv,PAIRS,NAMES
from .stages_eval import HIST


def comparisons():
    pairs=[*PAIRS,('C3-continue','C'),('B2-Rich','B2-Small'),('B2-Rel','B2-Rich'),('B2-Rel','B2-ID'),('B2-Rel','B2-Shuffle'),
           ('C4','C3-continue'),('A4-Ont','C4'),('A4-Ont','A4-Mean'),('A4-Ont','A4-Wrong'),
           ('B3-Rel','B3-Attr'),('B3-Rel','B3-ID'),('B3-Rel','B3-Shuffle')]
    pairs += [(m+'-FT',m) for m in ('C','A-Ont','B-ID','B-Attr','B-Rel')]
    pairs += [(m,'C3-continue') for m in (*B2,'A4-Ont','A4-Mean','A4-Wrong',*B3)]
    pairs += [('A4-Soft',ref) for ref in ('C4','A4-Ont','A4-Soft-Mean','A4-Soft-Wrong')]
    pairs += [('B2-Rel-Weak',ref) for ref in ('B2-Rich','B2-ID','B2-Rel','B2-Shuffle-Weak')]
    return list(dict.fromkeys(pairs))


def ledger():
    done=completed();rows=[];development=[];anchors=[]
    for r in done:
        h=read(Path(r['history']))
        assert len(h)==10 and [v['epoch'] for v in h]==list(range(1,11))
        best=min(h,key=lambda row:(row['j'],row['tie_bce'],row['epoch']))
        assert best['epoch']==r['epoch'] and best['j']==r['j']
        for v in h:
            assert v['unique_fit']==25380 and v['domains']['dev19']['n']==24844 and v['domains']['dev19_no_known_overlap']['n']==16483 and v['domains']['dev_vcc']['n']==2468
            assert abs(v['j']-.5*(v['domains']['dev19_no_known_overlap']['eer']+v['domains']['dev_vcc']['eer']))<1e-12
            development.append(dict(mode=r['mode'],seed=r['seed'],epoch=v['epoch'],selected=v['epoch']==best['epoch'],J_pp=100*v['j'],
                clean19_EER_pct=100*v['domains']['dev19_no_known_overlap']['eer'],vcc18_EER_pct=100*v['domains']['dev_vcc']['eer'],
                dev19_full_EER_pct=100*v['domains']['dev19']['eer'],tie_BCE=v['tie_bce'],input_ids=v['unique_fit'],stopa_ids=v['new_unique'],
                asv_exposures=v['asv_exposures'],stopa_exposures=v['new_exposures'],optimizer_steps=v['steps'],seconds=v['seconds'],peak_bytes=v['peak_bytes']))
            if not any(x in r['mode'] for x in ('Rel','Shuffle')):continue
            for domain,key in [('ASV19','auxiliary_counts'),('STOPA','extra_auxiliary_counts')]:
                if domain=='STOPA' and not v['new_unique']:continue
                for i,k in enumerate(r['fields']):
                    vk,va,vp,vn=(int(col[i]) for col in v[key])
                    anchors.append(dict(mode=r['mode'],seed=r['seed'],epoch=v['epoch'],domain=domain,attribute=k,
                            known=vk,eligible=va,positive_pairs=vp,negative_pairs=vn,eligible_rate=va/vk if vk else None))
    by={(r['mode'],r['seed']):r for r in done}
    receipts=[(p,read(p)) for p in sorted((RUN/'logs').glob('fit-*.execution.json'))]
    for f,v in receipts:
        argv=v['command'].split();mode=argv[argv.index('--mode')+1];seed=int(argv[argv.index('--seed')+1])
        r=by.get((mode,seed),{}) if v['exit_code']==0 else {}
        history=Path(r['history']) if r.get('history') else None
        rows.append(dict(receipt=f.name,process_status='COMPLETE' if v['exit_code']==0 and r else 'FAILED',
             mode=mode,seed=seed,exit_code=v['exit_code'],process_seconds=v['seconds'],command=v['command'],
             failure_reason='' if v['exit_code']==0 else (f.with_name(f.name.replace('.execution.json','.log')).read_text().splitlines() or ['unknown'])[-1],
             **{k:v0 for k,v0 in r.items() if k not in ('mode','seed','status')}))
    for v in rows:
        if v['exit_code'] and v['failure_reason']=='RuntimeError: Could not infer dtype of slice':
            log=RUN/'logs'/v['receipt'].replace('.execution.json','.log')
            if 'parts.append(batch(split,ids,' in log.read_text():
                v.update(epochs=0,persisted_optimizer_updates=0,completed_ASV_training_passes_before_error=1,
                         inferred_unsaved_optimizer_steps=(25380+63)//64,
                         step_evidence='traceback in first development scoring, after the complete 64-row training loop')
    with (PREVIOUS/'fit_runs.csv').open() as f:
        reused=[]
        for prior in csv.DictReader(f):
            mode=prior['mode']+('-FT' if prior['phase']=='ft' else '')
            reused.append(dict(process_status='REUSED',mode=mode,seed=prior['seed'],epochs=prior['epochs'],
                checkpoint=prior['checkpoint'],parent=prior['parent'],history=prior['history'],epoch=prior['epoch'],
                j=prior['j'],selection_J_pp=100*float(prior['j']),current_fit_cost=0,original_seconds=prior['seconds']))
    for v in rows:
        if v.get('j') is not None:v['selection_J_pp']=100*v['j']
    write_csv(RUN/'fit_runs.csv',[*reused,*rows])
    from .stages_heads import build
    capacities=[]
    for mode in sorted({r['mode'] for r in done}):
        example=next(r for r in done if r['mode']==mode)
        head,_=build(mode,example['seed'],'cpu')
        total=sum(p.numel() for p in head.parameters())
        training_only=sum(p.numel() for key,p in head.named_parameters() if key.startswith(('projections.','classifiers.')))
        assert total==example['parameters']
        capacities.append(dict(mode=mode,detector_parameters=total-training_only,auxiliary_parameters=training_only,
                               total_trainable_parameters=total,frozen_ssl_parameters_in_count=False))
    write_csv(RUN/'metrics/parameter-counts.csv',capacities)
    write_csv(RUN/'metrics/development.csv',development)
    write_csv(RUN/'metrics/relationship-anchors.csv',anchors)
    return rows,done,anchors


def report():
    coverage,rows,pairs=compile_metrics(RUN,HIST,comparisons(),False)
    identical_reused={}
    for role,counts in coverage.items():
        current=RUN/'predictions'/role/'scores.npz'
        if not current.exists():current=current.with_name('partial-scores.npz')
        with np.load(current) as now_scores,np.load(PREVIOUS/'predictions'/role/'scores.npz') as parent:
            old=parent['scores'];tags=parent['tags']
            assert all(np.array_equal(now_scores[k],parent[k]) for k in ('ids','labels'))
            assert np.array_equal(now_scores['tags'][:len(tags)],tags)
            copied=now_scores['scores'][:,:len(tags)]
            assert old.dtype==copied.dtype==np.float64 and np.array_equal(old.view('uint64'),copied.view('uint64'))
            identical_reused[role]=int(np.isfinite(old).sum())
            assert identical_reused[role]==counts['reused']
    attempts,done,anchors=ledger()
    budget=read(RUN/'budget.json')
    replay_path=RUN/'metrics/replay.json'
    previous_replay=read(replay_path) if replay_path.exists() else {}
    lookup={(v['role'],v['model'],v['reference']):v for v in pairs if v['group_type']=='all'}
    g=lambda v: v is not None and v['eer_delta'] is not None and v['roc_fnr_at_0.01_delta'] is not None
    def improvement(a,refs,stable=False):
        out=[]
        for role in HIST:
            direct=[lookup.get((role,a,b)) for b in refs]
            if all(g(v) and v['eer_delta']<0 and v['roc_fnr_at_0.01_delta']<0 and
                   (not stable or v['seeds']>=3 and v['eer_wins']==v['roc_fnr_at_0.01_wins']==v['seeds']) for v in direct):out.append(NAMES[role])
        return out
    def statement(a,refs):
        if not any((role,a,b) in lookup for role in HIST for b in refs):return '缺少可评价的锁定对照。'
        domains=improvement(a,refs);consistent=improvement(a,refs,True)
        avg='、'.join(domains) if domains else '无'
        every='、'.join(consistent) if consistent else '无'
        return f'相对 {"、".join(refs)}，EER 和 FNR@1% 两项均值同时下降的历史域为 {avg}。两项对全部直接参照均获 3/3 配对改善的域为 {every}。'
    lines=['# 条件声学融合与生成属性关系学习','', '## 五个研究问题','',
      '**平均通道衰减。** '+statement('A-Ont',['C','A-Mean'])+' 正确对应相对 A-Wrong 的结果列在配对表。','',
      '**末两层适配。** A-Ont-FT '+statement('A-Ont-FT',['C-FT'])+' B-Rel-FT '+statement('B-Rel-FT',['B-ID-FT','B-Attr-FT'])+' 这五组获得相同的五个追加 epoch。','',
      '**原音频上的属性补全。** B2-Rich '+statement('B2-Rich',['B2-Small'])+' B2-Rel '+statement('B2-Rel',['B2-Rich','B2-ID','B2-Shuffle']),'',
      '**局部周期证据。** C4 '+statement('C4',['C3-continue'])+' 这一差值包含新增分支的容量。A4-Ont '+statement('A4-Ont',['C4','A4-Mean','A4-Wrong']),'',
      '**额外的组件训练来源。** B3-Rel '+statement('B3-Rel',['B3-Attr','B3-ID','B3-Shuffle'])+' 四个 B3 对照均只在 ASV19 上计算真假损失，均获得相同的 STOPA 辅助录音。','']
    lines+=['**额外优化。** C3-continue 从原 C-best 继续相同的检测训练。'+statement('C3-continue',['C'])+' 这项差值单列，C4 和 B2 的核心结果均与同样继续训练的参照比较。各 FT 对父模型的差值同时包含继续训练、末两层适配及优化器设置变化。','']
    tests=[('A4-Ont',['C4','A4-Mean','A4-Wrong']),('B2-Rel',['B2-Rich','B2-ID','B2-Shuffle']),('B3-Rel',['B3-Attr','B3-ID','B3-Shuffle'])]
    strong=[(a,improvement(a,refs,True)) for a,refs in tests if improvement(a,refs,True)]
    if strong:lines+=['有完整三种子直接证据的局部候选为 '+ '，'.join(a+'（'+'、'.join(d)+'）' for a,d in strong)+'。跨新来源的证据需要另一次预先锁定的评价。']
    else:
        signals=[(a,improvement(a,refs)) for a,refs in tests if improvement(a,refs)]
        lines+=['各新方法尚无同时跨过所有匹配参照、两个指标及三种子的历史域。'+('两项指标均值方向一致的局部候选为 '+ '，'.join(a+'（'+'、'.join(d)+'）' for a,d in signals)+'。' if signals else '没有一项新知识约束在任一历史域同时改善全部直接参照的两个均值。')+'新来源的独立确认仍待后续。']
    lines+=['','下表给出三个种子的均值。C3-continue 是从同一旧模型继续训练相同轮数的普通融合参照。B2-Rel 的 FNR@1% 取该域 ROC，固定阈值误报率则把各实例在开发集选定的阈值直接用于历史域。','',
            '| 历史域 | C3-continue EER | B2-ID EER | B2-Rel EER | B2-Rel FNR@1% | B2-Rel 固定阈值误报率 |',
            '|---|---:|---:|---:|---:|']
    for role in HIST:
        def average(model,metric):
            values=[v[metric] for v in rows if v['role']==role and v['model']==model and v[metric] is not None]
            return f'{100*statistics.mean(values):.4f}%' if values else '未定义'
        cells=[average(method,'eer') for method in ('C3-continue','B2-ID','B2-Rel')]
        cells.extend(average('B2-Rel',metric) for metric in ('roc_fnr_at_0.01','fpr'))
        lines.append('| '+' | '.join([NAMES[role],*cells])+' |')
    lines+=['','## 主要同种子配对','',
            '差值单位为百分点。负值表示误差下降。FNR@1% 来自该域 ROC。最后两列在各实例固定开发阈值下计算，负值分别表示误报率或漏报率下降。','',
            '| 域 | 方法 / 参照 | ΔEER | ΔFNR@1% | 两项改善种子 / 配对数 | Δ固定 FPR | Δ固定 FNR |','|---|---|---:|---:|---|---:|---:|']
    main=[('A-Ont','A-Mean'),('A-Ont-FT','C-FT'),('B-Rel-FT','B-ID-FT'),('C3-continue','C'),('B2-Rich','B2-Small'),
          ('B2-Rel','B2-Rich'),('B2-Rel','B2-ID'),('B2-Rel','B2-Shuffle'),('C4','C3-continue'),('A4-Ont','C4'),
          ('A4-Ont','A4-Mean'),('A4-Ont','A4-Wrong'),('B3-Rel','B3-Attr'),('B3-Rel','B3-ID'),('B3-Rel','B3-Shuffle')]
    for model,refs in [('A4-Soft',('C4','A4-Soft-Mean','A4-Soft-Wrong','A4-Ont')),('B2-Rel-Weak',('B2-Rich','B2-ID','B2-Shuffle-Weak','B2-Rel'))]:
        if any((r,model,refs[0]) in lookup for r in HIST):main.extend((model,b) for b in refs)
    for role in HIST:
        for a,b in main:
            v=lookup.get((role,a,b))
            if g(v):lines.append(f"| {NAMES[role]} | {a} / {b} | {100*v['eer_delta']:+.3f} | {100*v['roc_fnr_at_0.01_delta']:+.3f} | {v['eer_wins']}, {v['roc_fnr_at_0.01_wins']} / {v['seeds']} | {100*v['fpr_delta']:+.3f} | {100*v['fnr_delta']:+.3f} |")
    lines+=['','## 阈值、分母与分层','',
            '固定阈值源于 clean dev19 的 1,505 条真实录音。每个模型的阈值均保留 float64。下表给出原始 SSL 的绝对值。全部实例的 EER、AUROC、类别平衡 BCE、四个低误报区 FNR、固定阈值下 FP/FN 和分母见 metrics/per-model.csv。','',
            '| 历史域 | 共同有效 / 计划 | S-native EER | FNR@1% | 固定阈值 FP / 真 | 固定阈值 FN / 假 |','|---|---:|---:|---:|---:|---:|']
    for v in rows:
        if v['model']=='S-native' and v['eer'] is not None:
            lines.append(f"| {NAMES[v['role']]} | {v['common']}/{v['planned']} | {100*v['eer']:.3f}% | {100*v['roc_fnr_at_0.01']:.3f}% | {v['fp']}/{v['bonafide']} | {v['fn']}/{v['spoof']} |")
    lines+=['','2019 LA 的 A16/A19 与其余 11 种完整算法分别见 metrics/groups.csv 的 algorithm_exposure 分层。各实例的共同分母见 predictions 下各域的 coverage.json。逐种子差值、样本标准差与改善种子数分别见 metrics/paired.csv、means.csv 和 paired-summary.csv。三个种子衡量训练变化，同源录音可能重复使用。','',
            '## 方法、来源与代价','',
            '步骤 1 完整复用上轮锁定的 18 次拟合。全部新增核心从同一种子旧 C-best 继续 10 个完整 epoch。25,380 条 ASV19 训练录音每轮完整访问。每轮评分 24,844 条 dev19 和 2,468 条 VCC2018，选点仅用去除已知跨界的 16,483 条 dev19 和 VCC2018 的等权 EER。平局依次按类别平衡 BCE 和较早 epoch 选择。','',
            'ASV19 丰富监督保留三个原字段，新增输入处理、时长、说话人表示与转换输出。在 A01–A06 上，输入类型与原任务类型一一对应，保留表中映射、共用监督。A04 的时长说明存在分歧，已标未知。每个有效属性或关系先在其有效样本或锚点内平均。ID 辅助 CE 同样乘 0.1。各组的检测参数和训练专用辅助参数量见 metrics/parameter-counts.csv。源表列出每个单元格的依据。[ASVspoof 2019 Table 1](https://arxiv.org/pdf/1911.01601) · [属性论文 Table 4](https://arxiv.org/html/2502.04049v3)','']
    exposure=[v for v in pairs if v['role']=='history19' and v['group_type']=='algorithm_exposure' and
              (v['model'],v['reference']) in (('B2-Rich','B2-Small'),('B2-Rel','B2-Rich'),('A4-Ont','A4-Mean'),('B3-Rel','B3-Attr')) and g(v)]
    if exposure:
        with (RUN/'metrics/groups.csv').open() as f:
            den={v['group']:(v['bonafide'],v['spoof']) for v in csv.DictReader(f) if v['role']=='history19' and v['group_type']=='algorithm_exposure' and v['model']=='S-native'}
        lines+=['**2019 LA 预定算法分层**','',
                '| 完整算法组 | 真 / 假 | 直接对照 | ΔEER | ΔFNR@1%（百分点） |','|---|---:|---|---:|---:|']
        for v in exposure:
            n=den[v['group']]
            group={'known_A16_A19':'已知 A16/A19','unseen':'其余 11 个算法'}.get(v['group'],v['group'])
            lines.append(f"| {group} | {n[0]} / {n[1]} | {v['model']} / {v['reference']} | {100*v['eer_delta']:+.3f} | {100*v['roc_fnr_at_0.01_delta']:+.3f} |")
        lines+=['','两个分层使用同一批真实参照；组内均值的变化不能推及该组的每个算法或组件。','']
    if (RUN/'harmonic/stats.json').exists():
        h=read(RUN/'harmonic/stats.json');speed=read(RUN/'logs/h-pyin-benchmark.json')
        lines += [f'H 使用 librosa {speed["version"]} 的 pYIN，在 16 kHz、1,024 点窗和 320 点步长上测量。标准化只用 train。四项有效观测数为 {h["observation_counts"]}，训练有效 H 节点平均支持为 {h["mean_prior"][3]:.4f}。{h["no_valid_H"]} 条训练录音没有有效 H 节点，均保留。H4 是局部归一化自相关。','']
        historic_h=[read(RUN/'harmonic'/role/'done.json') for role in HIST if (RUN/'harmonic'/role/'done.json').is_file()]
        if historic_h:
            lines+=[f'已完成的历史清单共 {sum(v["n"] for v in historic_h):,} 条。八进程 CPU 提取 H 的各域墙钟合计 {sum(v["seconds"] for v in historic_h)/3600:.2f} 小时，读取或提取失败 {sum(len(v.get("errors",{})) for v in historic_h)} 条。各域提取与前一域的 GPU 打分可重叠。','']
    wrong=next((x for x in done if x['mode']=='A4-Wrong'),None)
    if wrong:
        diag=read(Path(wrong['history']))[0].get('assigned_prior_changes')
        if diag:
            lines+=['在全部训练录音上，四分支有效节点中实际改变显式支持值的比例分别为 '+'、'.join(f'{100*n/d:.2f}%（{n:,}/{d:,}）' for n,d in zip(*diag) if d)+'。三个种子使用相同的逐录音错误对应。','']
    if (RUN/'data_inventory/stopa.json').exists():
        d=read(RUN/'data_inventory/stopa.json')
        lines+=[f'官方 STOPA 的 EET/train 中锁定 {d["selected"]:,} 条，系统分布为 {d["systems"]}。排除 {d["excluded"].get("known_held_out_waveform",0):,} 个与开发或历史源波形交叉的候选派生条目。入选的 VC 语音涉及 {d["unique_direct_VC_waveforms"]} 个不同原始波形，另有 {d["distinct_TTS_target_prompt_groups"]} 个 TTS 目标说话人/提示组和 {d["distinct_target_reference_speakers"]} 个参考说话人。可区分的共享组件是 AA11/AA12 的 Parallel WaveGAN 和 AA13 的 HiFi-GAN。STOPA 发布仅含伪造语音；缺少经同一处理验证的成对 VCTK 真语音，模式为 AUX_ONLY。无额外等步数数据替换对照，不能单独估计扩大数据量的作用。','',
                'ASV19 与 STOPA 分别统计关系锚点，跨域锚点为零。分域、属性、seed、epoch 的准确数目在 metrics/relationship-anchors.csv。 [STOPA 作者](https://github.com/Manasi2001/STOPA) · [STOPA 论文 §3](https://arxiv.org/html/2505.19644v1)','']
    decisions=[json.loads(x) for x in (RUN/'research_decisions.jsonl').read_text().splitlines() if x.strip()]
    lines+=['## 有界开发探索','']
    dev_results={(r['mode'],r['seed']):r for r in done}
    for registration in [r for r in decisions if r.get('kind')=='prespecified development response']:
        key=registration['id'].removesuffix('-register')
        if not registration['trigger']:
            lines.append(f'{key} 未触发开发筛查。训练和开发依据保存在决策台账。');lines.append('');continue
        fam=registration['candidates'][0]
        result=dev_results.get((fam,17))
        if result:
            diffs=[]
            for ctrl in registration['direct_controls']:
                other=dev_results.get((ctrl,17))
                if other:diffs.append(f'{ctrl} {100*(result["j"]-other["j"]):+.3f}')
            lines+=[f'{key} 的 seed17 完整 10 轮筛查中，{fam} 的选定开发 J 为 {100*result["j"]:.3f}%。相对直接对照的 J 差值（百分点）为 '+ '，'.join(diffs)+'。单种子结果仅作筛查。','']
    summary=[r for r in decisions if r['id']=='promote']
    lines+=['开发小改登记见 research_decisions.jsonl。'+('晋级的假设为 '+str(summary[-1]['selected'])+'。' if summary and summary[-1]['selected'] else '本轮没有额外小改达到预登记的晋级条件。'),
            '', '## 执行与复算','']
    new=sum(v['new'] for v in coverage.values());reused=sum(v['reused'] for v in coverage.values())
    counts=Counter(r['mode'] for r in done)
    nlocked=len(read(RUN/'locked_models.json')['instances'])
    full=all(role in coverage and coverage[role]['common']==coverage[role]['planned'] for role in HIST)
    exact=all(counts[m]==3 for m in ('C3-continue',*A4,*B2,*B3))
    status='COMPLETE' if full and exact else 'PARTIAL'
    finished=(previous_replay.get('finished') if status==previous_replay.get('status')=='COMPLETE' else None) or time.time()
    elapsed=finished-budget['start']
    failed=sum(r['exit_code']!=0 for r in attempts)
    scored=sum(v['common'] for v in coverage.values())
    disk=int(subprocess.check_output(['du','-sb',str(RUN)],text=True).split()[0])
    receipts=[read(p) for p in (RUN/'logs').glob('score-*.execution.json')]
    peak=max((r['peak_bytes'] for r in done),default=0)
    lines += [f'状态 {status}。新增完成 {len(done)} 次拟合、{sum(r["epochs"] for r in done)} 个完整 epoch。另有 {failed} 个失败训练进程，均保留日志。原始的 18 次匹配拟合计入复用。锁定 {nlocked} 个实例，四域共同有效 {scored:,} 条，新算 {new:,} 个分数，复用 {reused:,} 个分数。逐一重载落盘分数并用独立排序计数重算 EER 和 FP/FN。','',
              f'本轮用时 {elapsed/3600:.2f} 小时，训练进程累计 {sum(r["process_seconds"] for r in attempts)/3600:.2f} 小时，最终评分进程累计 {sum(r["seconds"] for r in receipts)/3600:.2f} 小时。训练峰值已分配显存 {peak/2**30:.2f} GiB，当前本轮目录占用 {disk/2**30:.2f} GiB。正式语料新增下载量为零。','',
              '初次六个进程在第一轮训练遍历后的开发评分处失败，尚未保存完整 epoch；按批次边界可推得各执行了 397 次未保存的更新。切片索引无法用于驻留 GPU 的缓存。按同一批次边界改用整数索引，从相同 C-best 重启相同配置。失败进程记录不参与模型比较。四域均为已使用的历史数据，新增域只在上轮评价。','',
              '所有实际运行命令和恢复入口见 COMMANDS.md。只重放逐条分数时运行','',
              '```sh','python scripts/ontology_research_stages.py report','```']
    lines+=['',f'再次读取父实验与本轮的逐条分数后，各域录音 ID、标签和复用模型列顺序一致。{sum(identical_reused.values()):,} 个复用分数的 float64 数值逐位相同。']
    if finished<budget['midterm'] and (RUN/'MIDTERM.md').exists():
        lines+=['','本轮在 12 小时中期时点之前结束。MIDTERM.md 是训练结束、历史评分开始时实际生成的阶段报告。']
    if (RUN/'logs/schema-and-initialization.json').exists():
        lines+=['','初始化逐键核验以及真实输入上的辅助表扰动检查见 logs。STOPA 三个系统的声学模型各不相同；新增声码器可提供跨系统正负例，不能据此宣称所有组件都得到了检验。']
    (RUN/'REPORT.md').write_text('\n'.join(lines)+'\n')
    save(replay_path,dict(status=status,checked_on_disk=True,independent=['EER','FP','FN'],
          coverage=coverage,identical_reused=identical_reused,completed_fits=len(done),failed_execution_attempts=failed,formal_attempts_including_failures=len(attempts),
          core={k:counts[k] for k in ('C3-continue',*A4,*B2,*B3)},locked=nlocked,finished=finished,seconds=elapsed,
          run_logical_bytes=disk,free_bytes=shutil.disk_usage(RUN).free,added_audio_download_bytes=0,exit_code=0))
    commands()
    stage_status=['','## 各阶段最终状态','',
        '| 阶段或组 | 状态 | 完成种子 / 每种子 epoch |','|---|---|---|',
        '| A-Mean（复用） | COMPLETE | 17、29、43 / 10 |',
        '| 五组 FT（复用） | COMPLETE | 各组 17、29、43 / 5 |']
    for m in ('C3-continue',*B2,*A4,*B3):
        seeds=sorted(r['seed'] for r in done if r['mode']==m)
        label='COMPLETE' if len(seeds)==3 else 'PARTIAL' if seeds else 'BLOCKED'
        stage_status.append(f"| {m} | {label} | {', '.join(map(str,seeds)) or '无'} / 10 |")
    stage_status+=['',f'最终共同有效 {scored:,} 条，复算 {status}。完成时剩余预算 {max(0,budget["deadline"]-finished)/3600:.2f} 小时。原截止 {datetime.fromtimestamp(budget["deadline"]).astimezone().isoformat(timespec="seconds")}。',
                   '初次六个 seed17 进程在开发索引处失败，原配置恢复后的完整拟合已单列。各 GPU 命令及剩余工作的恢复入口见 COMMANDS.md。']
    status_path=RUN/'STATUS.md'
    existing=status_path.read_text().split('\n## 各阶段最终状态')[0].rstrip()
    status_path.write_text(existing+'\n'+'\n'.join(stage_status)+'\n')
    if previous_replay.get('status')!=status:
        note(f'{status} · 本轮新增成功拟合 {len(done)}，{nlocked} 个锁定实例，四域共同有效 {scored:,} 条，完成独立复算。')


def commands():
    lines=['# 实际运行与恢复','', '项目目录为 项目根目录。all 自动识别已完成拟合、模型锁定和评分分片，沿用 budget.json 的原截止时间。','',
           '```sh','python -u scripts/ontology_research_stages.py all','python scripts/ontology_research_stages.py report','```','',
           '| 执行记录 | 命令 | 退出码 | 秒 |','|---|---|---:|---:|']
    for p in sorted((RUN/'logs').glob('*.execution.json')):
        r=read(p);cmd=r.get('command')
        if not cmd:continue
        if isinstance(cmd,list):
            import shlex
            cmd=shlex.join(cmd)
        duration=f"{r['seconds']:.1f}" if r.get('seconds') is not None else '未记录'
        lines.append(f"| {p.name} | `{cmd}` | {r['exit_code']} | {duration} |")
    (RUN/'COMMANDS.md').write_text('\n'.join(lines)+'\n')
