"""Replay frozen-score comparisons on the registered sources and give each source equal weight."""
import csv
from statistics import mean, stdev

import numpy as np

from frozen_b2_external import BASE, DIRECT, MODES, RUN, SEEDS, SIZES, read, save
from .followup_report import compile_metrics, NAMES, write_csv

LOW = 'roc_fnr_at_0.01'
FIELDS = ('eer', LOW, 'fp', 'fn', 'fpr', 'fnr')
PAIRS = [('B2-Rel', ref) for ref in DIRECT] + [('A-Ont', ref) for ref in ('C','A-Mean','A-Wrong')]
METRICS = RUN/'metrics'


def macro(rows):
    records = {(r['model'],r['seed'],r['role']):r for r in rows}
    absolute, paired, summary = [], [], []
    for model,seed in dict.fromkeys((r['model'],r['seed']) for r in rows):
        by_source = [records[model,seed,role] for role in SIZES]
        absolute.append(dict(model=model,seed=seed,**{k:mean(r[k] for r in by_source) for k in FIELDS}))
    by_seed = {(r['model'],r['seed']):r for r in absolute}
    for model,ref in PAIRS:
        per_seed = []
        for seed in SEEDS:
            a,b = by_seed[model,seed],by_seed[ref,seed]
            delta = {k:a[k]-b[k] for k in FIELDS}
            paired.append(dict(model=model,reference=ref,seed=seed,**delta))
            per_seed.append(delta)
        result = dict(model=model,reference=ref,seeds=len(SEEDS))
        for k in FIELDS:
            values = [v[k] for v in per_seed]
            result.update({k+'_delta':mean(values),k+'_sd':stdev(values),k+'_wins':sum(x<0 for x in values)})
        summary.append(result)
    for name,table in [('macro-per-seed',absolute),('macro-paired',paired),('macro-paired-summary',summary)]:
        write_csv(METRICS/(name+'.csv'),table)
    return absolute,summary


def verify(rows,coverage):
    models = read(RUN/'locked_models.json')['instances']
    lookup = {(r['role'],r['tag']):r for r in rows}
    report = {}
    for role,n in SIZES.items():
        path = RUN/'predictions'/role
        c = read(path/'coverage.json')
        with np.load(path/'scores.npz') as z,np.load(BASE/'predictions'/role/'scores.npz') as old:
            tags,y,s = list(z['tags']),z['labels'],z['scores']
            old_tags,p = list(old['tags']),old['scores']
            assert tags==[r['tag'] for r in models] and tags[:len(old_tags)]==old_tags
            assert len(y)==n and np.array_equal(z['ids'],old['ids']) and np.array_equal(y,old['labels'])
            assert np.array_equal(s[:,:len(old_tags)].view('uint64'),p.view('uint64'))
            good = np.isfinite(s).all(1)
            assert good.sum()==c['common']==coverage[role]['common'] and c['planned']==n and c['attempted']==n
            assert coverage[role]['new']==c['new_scores'] and coverage[role]['reused']==c['reused_scores']
            assert set(z['ids'][~good])==set(c['excluded_ids'])
            assert not (set(c['excluded_ids'])-set(c['audio_or_score_failures']))
            for j in range(len(old_tags),len(tags)):
                ss,yv = s[good,j],y[good]
                a,b = np.sort(ss[yv==0]),np.sort(ss[yv==1])
                if not len(a) or not len(b):raise ValueError(f'{role} has no two-class common set')
                cuts = np.r_[np.inf,np.unique(ss)[::-1]]
                # Use integer counts before division, as the original ROC does.
                fpr = (len(a)-np.searchsorted(a,cuts,'left'))/len(a)
                tpr = (len(b)-np.searchsorted(b,cuts,'left'))/len(b)
                fnr = 1.-np.interp(.01,fpr,tpr)
                assert abs(fnr-lookup[role,tags[j]][LOW])<1e-10
        report[role]=dict(**coverage[role],original_columns_bitwise_equal=True,new_column_count=len(tags)-len(old_tags),
                          failures=c['audio_or_score_failures'],excluded=c['excluded_ids'])
    save(METRICS/'replay.json',dict(sources=report,independent=['EER','FP','FN','FNR@1% for all 15 new scores'],
                                    macro='one third per source within each seed; then mean across paired seeds'))
    return report


def names(roles):
    return '、'.join(NAMES[r] for r in roles) or '无'


def report():
    coverage,rows,pairs = compile_metrics(RUN,tuple(SIZES),PAIRS,include_legacy=False,reuse_roles=tuple(SIZES))
    if set(coverage)!=set(SIZES):
        raise RuntimeError('wait for all three registered sources before compiling the final report')
    checked = verify(rows,coverage)
    macro_rows,macro_pairs = macro(rows)
    by = {(v['role'],v['model'],v['reference']):v for v in pairs if v['group_type']=='all'}
    for v in macro_pairs:by['macro',v['model'],v['reference']]=v
    def signed(value):return f'{100*value:+.3f}'
    def delta(role,ref,k):return by[role,'B2-Rel',ref][k+'_delta']
    def lowers(ref,k):return names(r for r in SIZES if delta(r,ref,k)<0)
    lines=['# 冻结 B2 的扩展跨来源验证','',
           'CoSG、WaveFake 英语和 MLAAD-tiny 英语均已被项目查看过。本次使用原清单、原开发阈值和锁定权重。三个来源分别评价，宏平均对来源等权。','',
           '## 研究判断','',
           f'**同预算普通融合。** 相对 C3-continue，B2-Rel 的三来源等权平均 EER 差值为 {signed(delta("macro","C3-continue","eer"))} 个百分点，FNR@1% 差值为 {signed(delta("macro","C3-continue",LOW))} 个百分点。EER 降低的来源为 {lowers("C3-continue","eer")}。FNR@1% 降低的来源为 {lowers("C3-continue",LOW)}。','',
           f"相对 C3-continue，B2-Rel 在三个种子的宏 EER 上有 {by['macro','B2-Rel','C3-continue']['eer_wins']}/3 次改善，宏 FNR@1% 有 {by['macro','B2-Rel','C3-continue'][LOW+'_wins']}/3 次改善。现有证据不足以用 B2-Rel 替换普通融合。",'',
           f"**关系知识。** 相对 B2-Rich，B2-Rel 的等权宏 EER / FNR@1% 差值为 {signed(delta('macro','B2-Rich','eer'))} / {signed(delta('macro','B2-Rich',LOW))} 个百分点。相对 B2-Shuffle 为 {signed(delta('macro','B2-Shuffle','eer'))} / {signed(delta('macro','B2-Shuffle',LOW))} 个百分点。三个来源中，没有一个同时在两个排序指标上胜过这两个参照。",'',
           f"**来源退化。** MLAAD-tiny 英语上，三个种子的 EER 都高于普通融合，平均差 {signed(delta('tiny','C3-continue','eer'))} 个百分点。虽然在这批录音上平均 FNR@1% 低于普通融合，但比错误关系高 {100*delta('tiny','B2-Shuffle',LOW):.3f} 个百分点。WaveFake 对普通融合的 EER 改善出现在声码器重合成子组，完整 TTS 子组的 EER 略升，两个子组的 FNR@1% 都上升。",'',
           '**固定工作点。** 直接沿用各实例的开发阈值时，相对 C3-continue，B2-Rel 的误报率降低的来源为 '+lowers('C3-continue','fpr')+'，漏报率降低的来源为 '+lowers('C3-continue','fnr')+'。两率同时降低的来源为 '+names(r for r in SIZES if all(delta(r,'C3-continue',k)<0 for k in ('fpr','fnr')))+'。','',
           f"**与 A 路线相比。** A-Ont 相对 A-Wrong 的等权宏 EER / FNR@1% 差值为 {signed(by['macro','A-Ont','A-Wrong']['eer_delta'])} / {signed(by['macro','A-Ont','A-Wrong'][LOW+'_delta'])} 个百分点。下一步最值得验证的是正确对应能否在低误报区持续优于错误对应。可在项目尚未查看的来源预先锁定 A-Ont、A-Mean、A-Wrong 和 B2-Rel、B2-Rich、B2-Shuffle，分别使用同预算 C 与 C3-continue 对照，检验 FNR@1% 及开发阈值下 FP/FN。跨路线绝对值包含训练预算差异。本轮在冻结评分后结束。",'',
           '## 全部冻结候选、强基线和既有适配结果' ,'',
           '每格依次列 EER / FNR@1%，单位为 %。S-native 是单一固定 SSL 专家，其他行是三个预定种子的均值。FNR@1% 沿用各域的经验 ROC 线性插值。宏平均先在各 seed 内对三个来源等权，再对种子求均值。','',
           '| 方法 | CoSG | WaveFake 英语 | MLAAD-tiny 英语 | 三来源宏平均 |','|---|---:|---:|---:|---:|']
    modes=['S-native','C','A-Ont','A-Mean','A-Wrong','B-ID','B-Attr','B-Rel','B-Shuffle',
           'C-FT','A-Ont-FT','B-ID-FT','B-Attr-FT','B-Rel-FT',*MODES]
    assert set(modes)=={r['model'] for r in rows}
    for model in modes:
        cells=[]
        for role in (*SIZES,'macro'):
            subset=[v for v in (macro_rows if role=='macro' else rows) if v['model']==model and (role=='macro' or v['role']==role)]
            cells.append(' / '.join(f'{100*mean(v[k] for v in subset):.3f}' for k in ('eer',LOW)))
        lines.append('| '+ ' | '.join([model,*cells])+' |')
    lines+=['','## B2-Rel 的直接配对差值','',
            '负值表示误差下降。两项排序指标均给出三个种子配对差的均值 ± 样本标准差及改善种子数。后两列是原开发阈值下误报率和漏报率的平均差，单位均为百分点。三个种子描述训练变动，不能用全胜次数代替显著性检验。','',
            '| 来源 | 参照 | ΔEER ± SD · 改善数 | ΔFNR@1% ± SD · 改善数 | Δ固定 FPR | Δ固定 FNR |','|---|---|---:|---:|---:|---:|']
    for role in (*SIZES,'macro'):
        for ref in DIRECT:
            v=by[role,'B2-Rel',ref]
            cells=[f'{signed(v[k+"_delta"])} ± {100*v[k+"_sd"]:.3f} · {v[k+"_wins"]}/3' for k in ('eer',LOW)]
            lines.append('| '+' | '.join([NAMES.get(role,'三来源等权'),ref,*cells,signed(v['fpr_delta']),signed(v['fnr_delta'])])+' |')
    lines+=['','## 开发阈值迁移','',
            'B2-Rel 的三个实例各自沿用 clean dev19 的阈值。下列 FP/FN 为真实计数，括号内为对应比率。所有 55 个实例的浮点阈值、原始计数及分母见 metrics/per-model.csv。','',
            '| 来源 | seed | FP / 真（FPR） | FN / 假（FNR） |','|---|---:|---:|---:|']
    for v in rows:
        if v['model']=='B2-Rel':
            lines.append(f"| {NAMES[v['role']]} | {v['seed']} | {v['fp']:,} / {v['bonafide']:,}（{100*v['fpr']:.2f}%） | {v['fn']:,} / {v['spoof']:,}（{100*v['fnr']:.2f}%） |")
    lines+=['','## 既定分组','',
            'WaveFake 的两个子组均使用完整 LJSpeech 1.1 的同一批真实录音。CoSG 的 17 个生成系统各用作者配套真实提示，MLAAD-tiny 英语各生成系统使用同一份真实参照。全部预定生成系统和两种任务的分母、B2-Rel 均值及相对四个参照的差值见[分组汇总](metrics/generator-summary.csv)。逐种子结果在 metrics/groups.csv，配对标准差和改善种子数在 metrics/paired-summary.csv。','',
            '| WaveFake 子组 | 真 / 假 | B2-Rel EER / FNR@1% | 对 C3 的 ΔEER / ΔFNR@1% | 对 Shuffle 的 ΔEER / ΔFNR@1% |','|---|---:|---:|---:|---:|']
    with (METRICS/'groups.csv').open() as f:
        group_types={'cosg':'system_prompts','tiny':'generator_with_common_genuine','wavefake':'task'}
        selected_groups={}
        for v in csv.DictReader(f):
            if v['model']=='B2-Rel' and v['group_type']==group_types[v['role']]:
                selected_groups.setdefault((v['role'],v['group']),[]).append(v)
    grouped_deltas={(v['role'],v['group'],v['reference']):v for v in pairs
                    if v['model']=='B2-Rel' and v['group_type']==group_types[v['role']]}
    system_rows=[]
    for (role,name),rr in selected_groups.items():
        summary=dict(role=role,group=name,group_type=group_types[role],real=int(rr[0]['bonafide']),spoof=int(rr[0]['spoof']))
        for k in FIELDS:
            summary[k+'_B2_Rel_mean']=mean(float(v[k]) for v in rr if v[k]) if any(v[k] for v in rr) else None
        for ref in DIRECT:
            pair=grouped_deltas[role,name,ref]
            for k in ('eer',LOW):
                summary[k+'_delta_vs_'+ref]=pair[k+'_delta']
        system_rows.append(summary)
    write_csv(METRICS/'generator-summary.csv',system_rows)
    for g,title in [('tts','完整 TTS'),('vocoder','声码器重合成')]:
        rr=selected_groups['wavefake',g]
        vals=[f'{100*mean(float(v[k]) for v in rr):.3f}%' for k in ('eer',LOW)]
        ps=[v for v in pairs if v['role']=='wavefake' and v['group_type']=='task' and v['group']==g and v['model']=='B2-Rel']
        px={v['reference']:v for v in ps}
        vs=[' / '.join(signed(px[ref][k+'_delta']) for k in ('eer',LOW)) for ref in ('C3-continue','B2-Shuffle')]
        lines.append(f"| {title} | {rr[0]['bonafide']} / {rr[0]['spoof']} | {' / '.join(vals)} | {' | '.join(vs)} |")
    lines+=['','## 执行与复算','',
            '| 来源 | 共同有效 / 计划 | 新评分 | 复用评分 | 失败录音 |','|---|---:|---:|---:|---:|']
    for role,c in checked.items():
        lines.append(f"| {NAMES[role]} | {c['common']:,} / {c['planned']:,} | {c['new']:,} | {c['reused']:,} | {len(c['excluded'])} |")
    lines+=['','两张 A6000 共用同一冻结专家协议。每条录音的原始声学观测和 SSL 帧在一个分片内供所有 15 个新评分实例使用。新增训练、H 周期特征提取、ASVspoof 5 评价均为零。解码、单声道平均、16 kHz 重采样、起点 0 和 64,600 采样点裁剪沿用上轮。原训练集的声学统计及 margin 统计记录在 config.json。','',
            'predictions 各域的 scores.npz 保留原始 float64 分数、ID、标签与模型列名。上轮 40 个实例的分数逐位核对相同。每域每组独立重算 EER、FP 与 FN，三个来源所有新增列另按两类排序计数独立复算 FNR@1%。覆盖、未处理 ID 与失败原因见各域 coverage.json。逐种子配对、样本标准差和等权宏平均见 metrics。宏平均表中的 FP/FN 为每来源平均计数，实际错误数按域读取。','',
            '前向只使用波形及其可计算观测。官方标签和生成器名仅用于清单核对、分组和评价。训练用属性头随 checkpoint 严格加载，判别前向不读取官方属性。本轮只使用作者 MLAAD-tiny 的完整英语范围。此前相关 TTA 项目在第三方 WaveFake 打包中使用过 4,096 条波形作开发。模型、分组与阈值在评分前已登记。','',
            '在仓库根目录运行以下命令可以恢复缺少的评分分片、或只从保存分数复算。','',
            '```sh','python -u scripts/frozen_b2_external.py evaluate',
            'python scripts/frozen_b2_external.py report','```']
    (RUN/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('Saved',len(rows),'whole-source seed/model metric rows.',flush=True)
