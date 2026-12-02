# 重训版 RawNet2 在 ASVspoof2019 LA eval 的全量测试

官方 eval 共 71,237 条，真实 7,355 条、伪造 63,882 条，全部完成评分。

| 模型 | ROC 插值 EER | 官方 nearest-DET EER | AUROC |
|---|---:|---:|---:|
| 重训版 RawNet2（单专家） | 6.358599% | 6.360809% | 0.976893 |
| typed_response · seed 17 | 0.489463% | 0.489714% | 0.999767 |
| typed_response · seed 29 | 0.516655% | 0.516616% | 0.999729 |
| typed_response · seed 43 | 0.516655% | 0.516616% | 0.999743 |

三个固定融合 seed 的平均 ROC EER 为 **0.507591%**，seed 样本标准差为 0.015700 个百分点。

- AASIST 和 SSL+AASIST 使用首轮保存的完整证据。重训版 RawNet2 使用第 21 个 epoch 的冻结权重，在两张 RTX A6000 上按 batch 32、FP32 及同一裁剪策略重测原始录音和六个探针。
- 融合 checkpoint 来自配对 pilot，分别用 seed 17、29、43 在 256 条开发录音上训练。全量测试评估该冻结配置。全量清单包含此前已评估的 256 条子集。
- 官方 EER 使用上游 nearest-DET 在反向 spoof margin 或反向融合 logit 上计算。项目默认 ROC EER 使用原始 spoof 分数的并列分组和线性插值。

评价配置（本地留存） · [机器可读结果](result.json) · 逐句预测（本地留存） · [复算日志](verification.log) · 运行日志（本地留存）
