# 重训版 RawNet2 的三专家三域全量测试

单位为 ROC 插值 EER。融合报告三个 seed 的均值 ± 样本标准差。每条请求均成功评分。

| 模型 | ASVspoof2019 LA eval（71,237 条） | ASVspoof2021 LA eval（148,176 条） | In-the-Wild（31,779 条） |
|---|---:|---:|---:|
| AASIST | 2.0802% | 9.0578% | 39.2025% |
| SSL+AASIST | 0.6118% | 5.8871% | 9.5210% |
| 重训版 RawNet2 | 6.3586% | 10.7654% | 47.0270% |
| 普通融合 · response_mlp | 2.3839 ± 0.2853% | 10.1186 ± 0.1448% | 43.4307 ± 0.7336% |
| 本体融合 · typed_response | 0.5076 ± 0.0157% | 6.5672 ± 0.2519% | 29.6311 ± 0.6634% |

## 融合各 seed EER

| 测试域 | 模型 | seed 17 | seed 29 | seed 43 |
|---|---|---:|---:|---:|
| ASVspoof2019 LA eval | response_mlp | 2.284160% | 2.161795% | 2.705642% |
| ASVspoof2019 LA eval | typed_response | 0.489463% | 0.516655% | 0.516655% |
| ASVspoof2021 LA eval | response_mlp | 10.270696% | 10.102729% | 9.982451% |
| ASVspoof2021 LA eval | typed_response | 6.276998% | 6.695464% | 6.729212% |
| In-the-Wild | response_mlp | 44.251866% | 43.199920% | 42.840217% |
| In-the-Wild | typed_response | 29.168963% | 29.333108% | 30.391224% |

- 两个融合方法使用完全相同的三专家观测、256 条开发录音、三个固定 seed 和优化步数。普通融合宽 56、223,217 参数，本体融合宽 64、224,385 参数。
- AASIST 与 SSL+AASIST 复用首轮观测，并与存档逐句分数逐项核对。重训版 RawNet2 使用作者版第 21 个 epoch 的冻结权重，所有视图使用相同裁剪和 FP32 推断。
- ASVspoof2021 LA 仅包含官方 eval 阶段。全量评估包含此前 pilot 测过的子集。两个 LA 测试集存在已知声学来源重叠。
- 各目录的 nearest-DET EER 由同一份 ASV2019 作者度量脚本复算。

逐域的完整指标和预测

- ASVspoof2019 LA eval [指标](asv2019_eval/result.json) · 逐句预测（本地留存） · GPU 日志（本地留存）
- ASVspoof2021 LA eval [指标](asv2021_la/result.json) · 逐句预测（本地留存） · GPU 日志（本地留存）
- In-the-Wild [指标](inthewild/result.json) · 逐句预测（本地留存） · GPU 日志（本地留存）
