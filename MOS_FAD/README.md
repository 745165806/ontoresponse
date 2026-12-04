# MOS-FAD

| 入口 | 内容 |
| --- | --- |
| [mos_group_gate.py](mos_group_gate.py) | NumPy/SciPy 实现的门控、分组约束、解析梯度和数值自检 |
| [run-20261203/train_s.py](run-20261203/train_s.py) | 三种子的 A–E 对照、训练、开发选择与模型锁定 |
| [run-20261203/r_gate.py](run-20261203/r_gate.py) · [r_transfer.py](run-20261203/r_transfer.py) | 七分数门控公式、硬阈值规则与三专家迁移实现 |
| [full-20261203/prepare_full.py](full-20261203/prepare_full.py) · [score_full.py](full-20261203/score_full.py) | 完整清单、历史分数核对及缺失观测的 GPU 推断 |
| [full-20261203/evaluate_full.py](full-20261203/evaluate_full.py) · [intervals.py](full-20261203/intervals.py) | 从逐句分数复算整域指标、固定开发阈值和说话人配对区间 |
| [complete_df.py](full-20261203/complete_df.py) | 从本地原件恢复唯一严格解码失败的录音，核对 PCM，补齐 DF 并调用官方评分程序 |
| [author_mos.py](full-20261203/author_mos.py) · [mosnet_infer.py](full-20261203/mosnet_infer.py) | 分别运行原论文引用的 LDNet、MOSNet 作者权重，输出单句预测 MOS |

已有模型与阈值保存在 [S 锁定文件](run-20261203/S/locked.json) 和 [R 迁移锁定文件](run-20261203/R/transfer-locked.json)。全量复测复用这两份文件和项目既有专家接口。每域 256 条的上一轮结果及完整清单复测分开保存。[子集报告](run-20261203/REPORT.md) · [全量协议](full-20261203/PROTOCOL.md)

完整清单结果包括 S 的三个历史域和 R 三专家迁移的 ASVspoof2021 DF。[全量结论](full-20261203/REPORT.md) · [DF 官方评分回执](full-20261203/df-final/df-official-cli.json)

[2026-12-04 · MOS-FAD 专家响应正确对应与错接的全量验证](expert-relation-20261204/REPORT.md)
