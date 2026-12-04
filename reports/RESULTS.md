# OntoResponse 实验结果

截至 2026 年 12 月 4 日。表中 EER 越低越好。不同轮次的训练数据、骨干适配和开发阈值各有约定，方法增量按同轮、同种子直接对照判断。


## MOS 门控和探针家族分组：完整清单复测

锁定 S 模型的 25 个实例覆盖三个完整历史域，共 **251,192 / 251,192** 条录音。固定 SSL+AASIST 的 EER 在 In-the-Wild、2019 LA eval、2021 LA eval 分别为 **9.521%、0.612%、5.887%**，均低于正确分组门控 D。D 在两个 LA 域优于自由门控 C，但错分组 E 的 EER 又更低；In-the-Wild 的 D−C、D−E 配对区间均跨零。现有结果未支持探针家族正确分组的独有收益。[完整报告](../MOS_FAD/full-20261203/REPORT.md) · [单专家指标](../MOS_FAD/full-20261203/single-experts.csv) · [In-the-Wild 配对区间](../MOS_FAD/full-20261203/inthewild-paired.csv)

R 三专家迁移系统覆盖 DF 全库存 **611,829 / 611,829** 条，其中官方 eval 为 **533,928 / 533,928**。官方 DET EER：连续 MOS 门控 **3.3895%**，加硬规则 **7.7408%**；pure、concat 分别为 61.4164%、62.5462%。首轮唯一严格解码失败的录音经 PCM 对照后补齐，其余 611,828 条预测逐项不变。这是 NISQA-TTS 与三个既有专家的迁移系统；京都七模型原样复现因完整作者权重缺失仍为 BLOCKED。[最终分区指标](../MOS_FAD/full-20261203/df-final/df-metrics.csv) · [八条官方命令回执](../MOS_FAD/full-20261203/df-final/df-official-cli.json) · [覆盖核对](../MOS_FAD/full-20261203/df-final/verification.json)

子集实验、源码、锁定参数、训练选择记录和公开范围另列，全部保留历史数据暴露及样本内堆叠限制。[MOS-FAD 入口](../MOS_FAD/README.md) · [子集报告](../MOS_FAD/run-20261203/REPORT.md) · [发布范围](../MOS_FAD/PUBLICATION.md)


## 固定 SSL 的错误能通过第二个检测器的反对票多找出来吗？

In-the-Wild 的 31,779 条录音中，两种规则各复核 3,177 条。只按 SSL 阈值距离排序和优先复核两个冻结模型的分歧，都找出 2,707 个原判错误。每百条净增 0.000 个，按说话人重采样的 95% 区间为 [0.000, 0.0105]，低于预登记的 0.5 个实用门槛。ASVspoof2019 LA 的 71,237 条中净多找到 2 个。此次停止该优先规则。两个域均已有研究暴露。[研究报告](single-recording-review/run-20261202/REPORT.md) · [预登记与对照](single-recording-review/run-20261202/DESIGN.md) · [独立复算](single-recording-review/run-20261202/replay.json)

较早的 VCC 开发复盘在 1,024 条录音中有 74 个工作点错误，其中 37 个在该清单中仍无异类逆序，另 37 个同时有逆序。[VCC 复盘及分组计数](acoustic-response-v2/ssl-error-review-20261122/REPORT.md)

## 正确来源配对有无额外收益？

内部留出的 Parallel WaveGAN 含 1,965 条真实录音和 1,965 条伪造录音。普通训练 C、正确配对 P、同批错配 W 使用相同训练录音和优化预算，P/W 共用开发集锁定的 λ=1。三种子的平均 EER 分别为 **1.4249%、1.0687%、1.0178%**。

| 同种子对照 | 平均 EER 差（百分点） | 按原语音重采样的 95% 区间 | EER 改善种子数 |
|---|---:|---:|---:|
| P − C | −0.356 | [−0.560, −0.136] | 3/3 |
| P − W | +0.051 | [−0.119, +0.221] | 2/3 |

加入排序项改善了相对普通训练的留出 EER，但正确来源身份的额外收益尚未得到证实。在同一留出面板上，P 相对 C 的固定开发阈值误报率上升 0.221 个百分点，漏报率下降 0.271 个百分点。六个历史来源共 267,857 条录音完成评分，P 的平均 EER 在 ASVspoof2019 LA 和 In-the-Wild 上同时低于 C、W。WaveFake 在本轮用于训练和开发。[实验报告](paired-generation-relations/run-20261127-141042/REPORT.md) · [55 轮开发曲线及梯度检查](paired-generation-relations/run-20261127-141042/STATUS-20261202.md) · [逐种子差值](paired-generation-relations/run-20261127-141042/metrics/paired.csv) · [阈值与实际 FP/FN](paired-generation-relations/run-20261127-141042/metrics/per-instance.csv)

## 已归档的对照与基线

| 实验 | 结果与适用范围 |
|---|---|
| [冻结 B2 跨来源验证](frozen-b2-cross-source/run-20261127-095923/REPORT.md) | 相对同预算普通融合 C3-continue，B2-Rel 的三来源等权平均 EER 高 0.635 个百分点；CoSG、WaveFake 英语、MLAAD-tiny 英语分别报告。 |
| [11 月 26 日扩展验证](ontology-followup/run-20261126-161813/REPORT.md) | 18 个新增拟合、40 个锁定实例、七个域。在 In-the-Wild 与 WaveFake 英语上，A-Ont 相对 C、A-Mean 的 EER 和 FNR@1% 均值同时下降，跨种子一致性随域而异。 |
| [11 月 26 日前三步研究](ontology-research-stages123/run-20261126-205010/REPORT.md) | 44 个新增成功拟合、82 个锁定实例、四历史域。B2-Rel 相对 ID、丰富属性和错关系对照在三个域改善两项均值，2021 LA 出现退化。 |
| [双路线四域复测](ontology-dual-track/run-20261125-night/REPORT.md) | 条件融合、属性监督和错误对应对照的原始四域结果与开发选点。 |
| [局部声学概念与类型关系](acoustic-concept-full/run-20261125-094936/REPORT.md) | 四域上，冻结阶段的置乱关系模型平均 EER 均低于正确类型关系模型。 |
| [16A 直接入模](acoustic-response-v2/df-vcc-score-acoustic-control-20261122-verified/REPORT.md) | 已使用开发数据上的 1,024 条双向对照。加入 16A 后两个方向的 EER 均上升，该路线已结束。 |
| [RawNet2 官方 2019 LA 全量评价](rawnet2-full-asv2019-20261120/REPORT.md) | 71,237 条，重训单专家官方 nearest-DET EER 为 6.360809%，项目 ROC 插值 EER 为 6.358599%。 |
| [三专家与融合的三域全量评价](rawnet2-three-domain-20261120/REPORT.md) | AASIST、SSL+AASIST、重训 RawNet2、普通融合与本体融合。融合头使用 256 条开发录音训练，按三个种子报告。 |

11 月 26 日两份任务书均以 COMPLETE 归档。配对实验的 12 月 2 日补查使用一个训练小批、一次共享前向、零次参数更新。各阶段的完整逐条分数、音频、权重与缓存由本地实验目录保管。公开表支持核对分母、同种子差值及固定工作点，独立从录音分数重算 EER 需使用本地逐条分数。

[2026-12-04 · MOS-FAD 专家响应正确对应与错接的全量验证](../MOS_FAD/expert-relation-20261204/REPORT.md)
