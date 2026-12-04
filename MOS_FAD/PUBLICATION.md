# MOS-FAD 公开内容与复算条件

本次发布当前研究代码、NISQA 上游实现及许可证、两轮协议与报告、小型指标表、配对区间、锁定融合参数、逐轮开发选点和既有复算回执。项目主接口采用 0=bonafide、1=spoof；MOS 门控研究模块明确使用支持真实的 logit，内部二元目标为 1=bonafide，评价入口转换方向。阅读代码时须沿用各入口的约定。

每个公开文件不超过 1 MiB。音频、专家及 MOS 权重、完整清单、NPZ 缓存、完整逐句预测和分块工件保存在本地。S 的部分小型逐句分数已公开；完整 dev-predictions.csv 和 manifest.jsonl 超过发布上限。完整 EER 和区间从逐句分数独立重算需要这些本地工件，公开汇总与回执不替代完整输入。报告内“本地留存”链接表示这些文件未发布。

在安装 NumPy、SciPy 的环境中，从仓库根目录运行 `python MOS_FAD/mos_group_gate.py --self-test` 可验证解析梯度、分组重命名、实际错分组、零惩罚及合成拟合。这只验证实现，不代表真实鉴伪效果。`run-20261203/replay.py`、`full-20261203/evaluate_full.py` 和 `intervals.py` 复用已保存真实工件；详见各轮 COMMANDS.md。训练或全量推断入口需要显式准备音频、权重、原有 reports 目录及受控预算。

公开副本用 `ONTORESPONSE_ASV_LA_ROOT` 指定 ASV 数据（默认 data/asvspoof2019/LA），`ONTORESPONSE_DF_EVALUATOR` 指定官方 evaluate_2021_DF.py，`ONTORESPONSE_DF_METRICS` 指定 eval_metrics_DF.py，`ONTORESPONSE_WAVLM_ROOT` 指定 WavLM 资产。其余记录中的 ${DATA_ROOT}、${EXPERT_ROOT}、${PROJECT_ROOT}、${USER_HOME} 和 ${TMPDIR} 是本地路径模板。代码与实际运行版本仅有这些路径配置适配。

NISQA 代码和模型各有上游许可，许可证保存在 run-20261203/upstream/。LDNet、MOSNet 和 SSL-MOS 的来源与部署记录见 full-20261203/TOOLS.md；工具下载目录、运行时依赖包和所有权重未重新分发。京都七模型原版复现仍为 BLOCKED；迁移系统结果保留单独名称和限制。测试域均已有历史研究暴露。
