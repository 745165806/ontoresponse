# 全量外推复测登记

沿用 run-20261203 已锁定的模型、预处理、拟合尺度和开发阈值。S 的主域为完整 In-the-Wild 31,779 条，附完整 ASV2019 LA eval 71,237 条及官方 ASV2021 LA eval 148,176 条。主检验采用两个训练关联组的全部种子；计算同批 D−C、D−E、D−A 的 EER 差、FNR@1%、固定阈值 FP/FN、平衡错误率，按说话人重采样。每个完整面板包含此前的 pilot，属于已暴露的历史复测。

R 的三专家迁移路线沿用锁定的三头及硬规则，完整 DF 有 611,829 条，分别统计 eval/progress/hidden 及全量；与京都原版七检测器分栏。原始分数按 ID 与协议匹配。逐条失败记录原因，有限重试后在共同有效 ID 上复算，分别给计划分母和实际分母。不得凭子集代推完整指标。

2026-12-03，在计算 DF 融合指标之前完成了输入核验。TTA 的两个 DF 缓存与当前 checkpoint 的参数逐项相等、音频路径匹配，缓存的第一个视图为原始录音。与既有 1,024 个 VCC 重叠 ID 对照后，AASIST 和 SSL+AASIST 的真实向 sigmoid 分数最大绝对差分别为 0.999991 和 0.980221。在 AASIST 分歧最大的三条音频上，当前正式适配器从原音频重算，方向与旧 VCC 观测一致。原因尚未定位到某个单一环节。DF 全清单改为从原音频运行三个锁定专家。该决定适用于每一条录音与全部四种融合读出。历史 TTA 缓存及报告保留在原处。[分数差异](df-cache-overlap.json) · [原音频复查](df-direct-check.json)

2026-12-04，首轮唯一的严格解码失败为 DF_E_2101080。SoX 从已登记的本地 FLAC 读出 28,672 个采样点，与公开镜像同 ID 的单声道 16 kHz PCM 逐点相等。将本地 PCM 无损转存后，沿用相同冻结专家、MOS 预测器及四个读出补算。保留首轮文件，最终分数另存于 df-final/。全量清单中的 ID、标签及分区已逐项与官方 key 对齐。[镜像数据来源](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/ASVspoof2021_DF) · [单条恢复记录](df-final/recovery.json) · [清单核对](df-final/verification.json)
