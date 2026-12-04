# 三专家两种融合的三域全量测试 — 2026-11-20

使用 GPU 0、1、2 依次运行 In-the-Wild、ASVspoof2019 LA eval 与 ASVspoof2021 LA eval，逐域输出到 `reports/rawnet2-three-domain-20261120`。每个域用 `python -u -m scripts.evaluate_rawnet2_full --dataset DATASET --fusion-models response_mlp typed_response --include-fixed-experts --devices cuda:0 cuda:1 cuda:2 --audio-workers 12 --official-metric ${EXPERT_ROOT}/aasist/evaluation.py --output reports/rawnet2-three-domain-20261120/DATASET`。两种融合分别加载 pilot 的三个固定 seed。首轮的 AASIST 和 SSL+AASIST 观测直接复用，重训版 RawNet2 按七个视图流式推断。Ruff 通过，CLI 支持逐域断点继续。

16:54 完成 In-the-Wild 的 31,779 条评分，失败 0，逐句复算退出 0。单专家 ROC EER 为 AASIST 39.2025%、SSL+AASIST 9.5210%、重训版 RawNet2 47.0270%，普通融合均值为 43.4307%，本体融合均值为 29.6311%。运行与复算日志见 `reports/rawnet2-three-domain-20261120/inthewild`。2019 LA eval 接续运行。

17:14 完成 2019 LA eval 的 71,237 条评分，失败 0，逐句复算退出 0。单专家 ROC EER 为 AASIST 2.0802%、SSL+AASIST 0.6118%、重训版 RawNet2 6.3586%，普通融合均值为 2.3839%，本体融合均值为 0.5076%。记录见 `reports/rawnet2-three-domain-20261120/asv2019_eval`。2021 LA 官方 eval 接续运行。

17:58 完成 2021 LA 官方 eval 的 148,176 条评分，失败 0。单专家 ROC EER 为 AASIST 9.0578%、SSL+AASIST 5.8871%、重训版 RawNet2 10.7654%，普通融合均值为 10.1186%，本体融合均值为 6.5672%。三套 GPU 评测进程退出 0，逐句 CPU 复算 `python ${TMPDIR}/ontoresponse-rawnet2-three-domain-verify-20261120.py` 退出 0。共完成 251,192 条请求，复算覆盖全部标签、逐句库存专家分数、ROC EER、nearest-DET EER、AUROC 和 AUPRC。两种融合训练使用 256 条开发录音的 pilot checkpoint。两个 LA 测试集有已知声学来源重叠。三域结果、GPU 与复算日志见 [全量汇总](reports/rawnet2-three-domain-20261120/REPORT.md)。

# 重训版 RawNet2 全量 ASVspoof2019 LA eval — 2026-11-20

评测固定的三个 `typed_response` pilot checkpoint，复用首轮 AASIST 与 SSL+AASIST 的整句观测，重新测量重训版 RawNet2。32 条真实录音的 224 个视图在 GPU 1 上复核，embedding 和 margin 与 pilot 缓存完全一致，三个融合模型的 logit 最大绝对差约为 1.91e-6，检查退出 0。全量命令为 `python -u -m scripts.evaluate_rawnet2_full --devices cuda:0 cuda:1 --audio-workers 12 --official-metric ${EXPERT_ROOT}/aasist/evaluation.py --output reports/rawnet2-full-asv2019-20261120`，以新目录保存分块预测和逐句复算结果。

16:24 全量命令退出 0。两张 RTX A6000 完成 279 个分块，71,237 条全部评分，失败 0。重训版单专家官方 EER 6.360809%，ROC 插值 EER 6.358599%。三个冻结融合模型的平均 ROC EER 为 0.507591%，seed 样本标准差为 0.015700 个百分点。CPU 逐句复算使用 `python ${TMPDIR}/ontoresponse-rawnet2-full-verify-20261120.py`，退出 0。单元测试使用 `python -m pytest -q -p no:cacheprovider tests/test_inference_batch.py tests/test_relation_tied.py`，退出 0，7 项通过。融合 checkpoint 来自 256 条开发录音的 pilot，评测覆盖完整官方 eval，包含既有 256 条评测子集。运行日志、逐句预测和指标复算见 [全量报告](reports/rawnet2-full-asv2019-20261120/REPORT.md)。

# 重训版 RawNet2 融合配对 pilot — 2026-11-20

使用 RTX A6000 GPU 1。入口为 `python -u -m scripts.compare_rawnet2_fusion --device cuda:1 --output reports/rawnet2-fusion-paired-20261120`。在 256 条开发录音和三套各 256 条留出录音上比较，抽样和融合设置已写入新目录。两版 RawNet2 共用新生成的七个视图，AASIST 和 SSL+AASIST 来自首轮观测。1,024 条录音的 7,168 个原始/探针缓存标识均与历史清单匹配。重训版在真实 GPU checkpoint 检查中与作者接口的整句 embedding 和 logit 一致。单元测试命令为 `python -m pytest -q -p no:cacheprovider tests/test_inference_batch.py tests/test_relation_tied.py`，退出 0，7 项通过。

正式 pilot 命令退出 0。两版各获得 7,168 个有效观测，提取分别用时 263.5 秒和 276.5 秒。CPU 进程预生成了后 624 条请求的探针缓存，GPU 任务复用同一缓存。18 个融合 checkpoint 齐全，均使用 256 条融合训练录音、16 个 epoch、128 步。CPU 逐句复算退出 0，全数核对指标和覆盖。主模型用重训版后，三个域的平均 EER 分别上升 0.781、3.125 和 5.469 个百分点。详细数字、逐句预测、训练曲线和限制见 配对试验报告（本地留存）。历史工件保留，当前结果属于已评估域的配对 pilot。

# 运行与评价正确性检查 — 2026-11-20

- 复核后续 RawNet2 接入条件。使用 `python -` 各执行一次只读 CPU 检查，两次均退出 0。第一项按 ID 和二元标签对齐首轮与重训单专家的 71,237 条 eval 预测，调用 `metrics` 得到同口径 ROC EER 5.084976% 与 6.358599%。第二项用作者 `RawNet` 严格加载 `best.pt` 的 `model_state`，对一真一假的两条官方 dev 录音推断，`fc1_gru` 输出形状为 (2, 1024)，logit 为 (2, 2)，margin 与保存的 dev 预测最大绝对差约 5.72e-6。当前融合适配器针对 detectionLib `RawNet2`。作者模型的融合接入和探针验证尚未执行。

- 正式 runner 复用证据前核对阶段清单、块集合、逐条审计行和请求顺序，拒绝错配以及重复派发同一个最终 checkpoint。ASV 协议的未知标签现在报错。已冻结的工作阈值须与当前校准记录一致。
- 条件 EER 与配对比较按请求清单保留全部条件。某个未见条件无法计算时，整项宏平均显示未定义；部分覆盖且各条件均有两类时，仍报告有效子集结果及覆盖数。配对报告按 ID 对齐。逐句概率形状与取值、导出与独立复算的阈值空间，以及 108 份正式报告中每一份的专家 EER 均有相应校验。
- Unit/synthetic 在 CPU 运行 `python -m pytest -q -p no:cacheprovider tests/test_pipeline.py::test_full_coverage_and_recomputation tests/test_pipeline.py::test_report_rejects_invalid_threshold_rows tests/test_pipeline.py::test_macro_does_not_drop_undefined_condition tests/test_pipeline.py::test_invalid_probability_vectors tests/test_independent_metrics.py tests/test_shareable_audit.py::test_shareable_zip_has_no_audio_weights_paths_and_recomputes tests/test_workflow.py::test_freeze_threshold_drift_stops_before_scoring tests/test_round1_batch.py::test_progress_and_hidden_are_not_in_la_eval tests/test_round1_batch.py::test_completed_parts_survive_changed_worker_count_without_reextraction tests/test_round1_batch.py::test_test_only_requires_all_final_models_and_cannot_enter_training tests/test_round1_batch.py::test_full_prediction_recalculation_checks_protocol_and_shared_observations tests/test_pipeline.py::test_fixed_point_resolution_and_invalid_threshold tests/test_pipeline.py::test_metrics_direction_ties_and_dev_threshold tests/test_pipeline.py::test_split_origin_speaker_source_leakage tests/test_round1_batch.py::test_test_eer_report_rejects_partial_data_and_requires_all_seeds`。退出 0，日志 `42 passed in 2.37s`。改动的 Python 文件经 `ruff check` 检查，退出 0。未运行包含训练的测试。
- Real-data 只读核对 `pool_from_config`、`test_rows`、保存的阶段清单，以及用 `torch.load(map_location="cpu", mmap=True)` 读取的证据包，退出 0。开发、2019 eval、2021 eval、ITW 分别为 50,224、71,237、148,176、31,779 条，197、279、579、125 个块全部匹配。108 份报告的排序指标均有限，各份专家 EER 均与存档逐句复算记录一致。主模型及基线的 EER/AUROC 与存档复算的最大绝对差为 1.39e-17。6 份已有 bounded 外评报告的条件均可计算，失败数均为 0。
- 用本地官方 LA 映射连接逐句清单，退出 0。2019 eval 有 22,097 条、2021 eval 有 45,404 条具备声学来源 ID，与开发池已识别来源的交集均为零。2021 这 45,404 条中有 35,586 条与 2019 eval 共用来源。计数单位为请求，缺少 ID 的来源关系仍未知。解释范围已更新到 [运行说明](docs/RUN_EXPERIMENTS.md)。本轮未做全量提取、训练、真实 checkpoint 推断或 GPU 验证，历史预测和报告保留原件。

# 最小修复与事实核查 — 2026-11-20

`ontoresponse/evaluation/report.py` 的条件 FPR/TPR 和失败界共用一次逐句阈值比较，识别历史隐式概率及现有显式空间。未知空间、缺值和非有限比较值报错。`tests/test_pipeline.py` 中两组参数化回归覆盖格式兼容、EER、失败界和错误输入。

- Unit/synthetic 命令为 `python -m pytest -q -o cache_dir=${TMPDIR}/ontoresponse-report-pytest-cache tests/test_pipeline.py::test_full_coverage_and_recomputation tests/test_pipeline.py::test_report_rejects_invalid_threshold_rows`。退出码 0，日志 `10 passed in 1.85s`，无跳过。补丁前同两组用例退出 1，7 项失败、3 项通过。
- Real-checkpoint 用同一 Python 在 CPU 只读加载本地工件，退出码 0。正式最终模型三个 seed 均为 `typed_response` 宽 64、224,385 参数、3 epoch，`relation_tied` 宽 72、228,241 参数、3 epoch。旧对比同时改变宽度与关系权重共享。36 个最终 checkpoint 和 1,180 个开发及测试证据包的专家元数据完全一致，当前文件的路径、大小及修改时间也与记录相符；历史同路径权重内容未核验。
- 正式开发 runner 按带 `min_delta=1e-6` 的验证 BCE 保存折内最佳 checkpoint，按架构取两折×三 seed 的最佳 epoch 中位数并转整数、至少为 1，再用完整开发池重训。单专家按两组原始 margin 的平均 EER、再按专家索引选择，三个 seed 均选 SSL+AASIST，最终 0 次优化。72 条开发曲线中 39 条的 BCE 最佳 epoch 的 EER 严格高于同曲线最小 EER，`typed_response` 为 5/6、`relation_tied` 为 4/6。仅检查开发曲线。
- Real-data 仅用保存的 `response_mlp` seed 17 的 24 条 pilot 预测，在 CPU 调用 `summarize` 复算，退出码 0。新报告为 threshold-workpoint-20261120.json（本地留存）。旧比较公式得到 FPR 1，正确值为 0，与原 pilot 报告一致。两次 EER 均为 0，AUROC 均为 1。正式三套测试直接在原始 logit 上计算排序指标，已有 108 份预测报告的复算记录通过。历史预测、报告与缓存均未写入。本轮未执行 GPU 验证、专家推断或训练。

# 当前状态 — 2026-11-17

RawNet2单专家训练与最终评价已于2026-11-17 20:40完成，退出码0。100/100 epochs和100个逐epoch checkpoint齐全；完整官方dev选择epoch 21（官方EER 0.435626%），冻结后在ASVspoof2019 LA eval的71237条录音上评价，失败0，官方EER 6.360809%，ROC线性插值EER 6.358599%。论文Mel RawNet2参考EER为5.64%，本轮高0.720809个百分点。由于论文使用官方train加90% dev、batch32，而本轮遵照用户要求严格train-only、完整dev选模、实测batch128，本结果可作为当前数据对齐的single baseline，但不能声称严格复现达到论文值。完整结果见`reports/rawnet2-single-20261117/result.json`、`REPORT.md`和逐句预测。

RawNet2 单专家正式训练已获用户明确授权，设置为ASVspoof2019 LA官方train（25380条）训练、完整官方dev（24844条）逐epoch验证和选择，选择冻结后才评价eval。GPU0/1 profiling均可用；GPU0真实训练前反向实测batch32/64/128吞吐约205.02/218.57/224.46条每秒，峰值显存约5.14/9.82/19.16 GiB，故选择batch128、FP32。作者实际main.py裁剪64600点（其YAML的nb_samp字段为64000），本轮跟随可执行入口。论文Mel参考EER为5.64%，但论文训练还使用90% dev且batch32；本轮严格train-only、dev-only选择，最终只能作受控复现比较。运行产物位于`reports/rawnet2-single-20261117`，支持逐epoch断点续训；按用户追加要求，`checkpoints/epoch_NNN.pt`保留每个完整epoch的模型、优化器和恢复状态，另保留`last.pt`和按dev EER选择的`best.pt`。不使用hash/SHA审计。

# 上一阶段状态 — 2026-11-14

2019 LA eval已完成71237条录音及36个模型评分，失败0。三个seed的本体融合EER为0.348615% ± 0.125739%，响应MLP为0.216023% ± 0.012425%，同邻接共享关系模型为0.343384% ± 0.076784%；本体未优于这些强对照，保留固定模型继续外测。切换2021 LA后出现音频解码异常，已验证兼容解码并恢复GPU0/1；ITW随后进行。全部测试使用已保存的36个最终模型，不进入训练或据测试EER重新选择。

| 阶段 | 实际状态 |
|---|---|
| 1024条pilot | 4/4块提取、72次两折/三seed比较完成 |
| 50224条完整开发数据 | 197/197块提取、另72次比较完成，开发选择已固定 |
| 最终模型 | 36/36 checkpoint已保存，models-ready.json记录完整清单 |
| 2019 LA eval | 279/279块、71237/71237条、36/36模型完整报告，失败0；EER已发布 |
| 2021 LA eval | 原首4块有389条soundfile解码失败；修复后这4块1024条、21504项观测全部有效，GPU0/1继续后续分块；总量148176条/579块，实时进度见progress.json |
| In-the-Wild | 尚未开始，总量31779条/125块，等待2021阶段完成 |

当前命令：`python -u -m scripts.round1_batch --config configs/round1-batch.yaml --test-only --workers-per-gpu 2 --scratch-dir ${TMPDIR}/ontoresponse-round1-cache --batch-profile reports/batch-throughput-20261114/selected-policy.json --dynamic-queue`。PID见launch.json，总进度progress.json，逐数据集进度test_evidence/<dataset>/progress.json，日志runner.log。已仅重启本项目调度器，复用已完成观测包和部分缓存；提取任务独占领取，同一录音全部视图保持在同一任务中。后续36个模型按完整checkpoint动态分配GPU0/1，各自在完整测试集计算EER。临时缓存使用本地SSD；每卡2进程，真实推断batch为AASIST32、SSL+AASIST32、RawNet2-64。音频处理/缓存打包期间GPU利用率仍可能下降。上游权重、crop和FP32不变。与相同batch原生模型输出精确一致；已有开发样本的12个融合模型决策不变。原batch1存在浮点差异，详见[加速报告](reports/batch-throughput-20261114/REPORT.md)，不承诺旧/新EER完全一致。GPU2/3任务未改动。

[完整测试EER表](reports/round1-batch-20261113/TEST_EER.md)每30秒本地更新，只接受71237/148176/31779条全量覆盖、失败0并齐全三个seed的报告。每个数据集的36份报告完成后自动同步小报告到GitHub；进程结束或失败也更新。原始音频、权重、观测包和逐句大文件留本地。

已按用户目标“定时监测进度，完成上述实验”保持后台监测，健康GPU调度器没有重启。实时表新增实际已打包录音数、分块数和检查UTC；2021监测验证快照28/579块、7168条，余下2021和ITW仍未完成。每个数据集36份评分齐全后自动从全部逐句预测复算，核对协议覆盖、标签、状态及所有模型共用的专家观测，再同步小报告。2019全部36份已通过复算，主表ROC插值EER、AUROC、AUPRC与保存指标误差≤1e-12；上游nearest-DET约定另记，不替换主表定义。命令、退出码和监测PID见[监测记录](reports/monitor-completion-20261114/REPORT.md)，2019复算结果见[prediction-check-asv2019_eval.json](reports/round1-batch-20261113/prediction-check-asv2019_eval.json)。

2021恢复详情见[解码修复报告](reports/flac-recovery-20261114/REPORT.md)：原有soundfile可正常读取的路径保持原样；仅FLAC解码报错时使用严格FFmpeg，拒绝任何解码错误或与流元数据不符的帧数，不重采样。389条失败录音及64条成功对照共453条与独立SoX完整PCM逐样本一致。16条原失败录音的实际GPU提取336观测、关系/缓存读取均通过。原失败摘要和日志保留，2019结果与所有已完成观测复用，未删测试请求。

[开发验证EER](reports/round1-batch-20261113/DEVELOPMENT_EER.md)：本体0.029234%、全视图MLP0.019376%，未显示本体开发增益，不能视为测试结果。专家开发曝光、RawNet2监督未知和两个来源组件的限制保留。

[操作说明](docs/RUN_EXPERIMENTS.md)、[批量报告](reports/round1-batch-20261113/REPORT.md)。双卡调度14项通过；真实checkpoint在16条既有开发证据上同时运行GPU0/1，最大logit差异0，见reports/batch-throughput-20261114/two-gpu-fusion-check.json。最新完整回归199 passed、0 skipped、退出0，含解码兼容及完整预测覆盖、指标和观测一致性检查，见reports/monitor-completion-20261114/full-regression.command.json/.log。真实解码、真实GPU提取、完整测试效果及复算分开记录；2021/ITW完整EER尚未生成。无需SHA或文档封存。

## 2026-11-22 · 任务书阶段 0

实际入口是 scripts/round1_batch.py::train_fold → ontoresponse.train.pilot.fit_one，开发配置复制至 cfg["pilot"]，以验证 BCE 选 checkpoint。普通 train CLI 的 fit 为最多 20 个 full-batch 步。阶段 1 只用固定逻辑回归，不传 validation_eer_conditions。reference/core.py、reference/registry.py、scripts/prepare_round1.py 与正式开发 evidence.pt 均在。重新用官方 train/dev 协议与 VCTK 映射得到 50,224 条、两个组件，原始声学来源在两官方划分间共享 1,043 个。详细计数见 reports/acoustic-response-v2/pilot/pool.json。

包内 evaluation/report.py 已对条件工作点与失败界共用阈值比较；普通 workflow 输出新增概率空间标识。10 个直接相关数值回归通过。24 条历史真实预测复算的 FPR=0、TPR=1、EER=0，失败界与历史已更正报告一致。初次逐字段比对因新报告增添覆盖计数字段而退出 1，随后核对全部既有条件指标和失败界，退出 0。存档见 threshold-real.json。随包声学工具及说明已定位；修正特定专家/探针在训练折无有效配对时验证 mask 启用的边界，单元回归通过。1024 条真实开发音频已解码，project-native soundfile 1024、失败 0。上述运行命令与分级证据汇总在本轮报告。

## 2026-11-22 · 阶段 1 完成

真实开发集跨组件两折各训练 512、验证 512，各角色 256 真与 256 假。AASIST 和 SSL+AASIST 复用全部缓存，重训 RawNet2 复用 83 条、RTX A6000 补 941 条 × 7 视图；全部 21,504 个专家观测及 16,384 个入模声学值有效。四臂两折都收敛，验证 EER 均为 0%，固定 SSL+AASIST 也均为 0%。结论为小样本饱和，声学量的两项 EER 差均为 0，验证 BCE 均略升。交付两折原始预测/线性系数、3,072 条固定专家验证 margin、108 行处理响应统计、6 张固定抽样图及 1 张固定阈值漏报图。独立重放 8,192 个线性 logit 全部一致，单元回归 10+1 通过。阶段 0/1 主命令均退出 0，资源无缺项，命令、分级证据、后续建议在 reports/acoustic-response-v2/pilot/REPORT.md。本轮在阶段 1 停止。

## 2026-11-22 · SSL 扩大饱和诊断与 DF 盘点

当前三专家均用 2019 LA 官方 train/dev 训练或选权重，第三位为重训版 RawNet2。沿用已核实的阈值空间与阶段 1 回归/重放。未定位覆盖 50,224 条且身份相同的独立 SSL 原始分数表。按完整分组、seed 17 固定 7,944 条（保留原 1,024），CPU mmap 仅读正式缓存 SSL 原始列。覆盖 7,944/7,944；p229、p241、合并 EER 均 0%，双向中点工作阈值均 FP=FN=0，结论 A。原 1,024 条缓存 AASIST EER 从 0.390625% 到 20 dB 噪声后的 2.929688%。本地 DF 有 611,829 个唯一音频 ID，full keys 与来源映射均齐；452,133 个 VCC eval ID 全部出现在 TTA 已评分记录，可作有历史暴露的开发来源。两个诊断命令均退出 0；无训练、无新增推断。结果、逐条分数与命令见 reports/acoustic-response-v2/ssl-diagnostic-20261122/REPORT.md。

## 2026-11-22 · DF VCC 原始视图线性开发实验

固定 eval / notrim / nocodec，seed 17，两来源各 256 真、256 假，完整映射在抽样前归并为 2 个来源组件，混合组件 0。SSL 原始证据覆盖 1,024/1,024，复用 482 条，严格 FLAC 解码后 GPU 0 补 542 条原始前向。16 维声学量无缺项。VCC2018→2020 的 S_SSL/B_SSL/B_A_SSL EER 为 2.34375%/2.34375%/3.12500%，反向 1.953125%/4.68750%/5.078125%。四次线性拟合收敛，两个方向加入原始声学量后 EER 与 BCE 都增加，训练阈值迁移结果分方向记录。抽样、GPU 提取、拟合和复算均退出 0，先前 CPU 提取在加载期间退出 130。真实逐条复算、命令、限制与文件见 reports/acoustic-response-v2/df-vcc-original-pilot-20261122/REPORT.md。本轮完成。

## 2026-11-22 · DF VCC 固定 SSL 分数与 16A 对照完成

在原 1,024 条两折上正式比较固定 S、单分数 L_S、分数加 16A 的 L_SA。L_S 两折正斜率，EER 与原工作点判决逐条复现 S。VCC2018→2020 的 S/L_S/L_SA EER 为 2.34375%/2.34375%/2.734375%，反向为 1.953125%/1.953125%/4.6875%。判定 A，结束当前静态 16A 直接入模路线。四次正式 CPU 拟合收敛，新增专家推断、音频特征和 GPU 任务均为 0。初次阈值等值判决检查退出 1，修正浮点运算顺序后同配置运行及独立复算均退出 0。完整报告、命令、耗时和两折产物见 reports/acoustic-response-v2/df-vcc-score-acoustic-control-20261122-verified/REPORT.md。

## 2026-11-22 · 固定 SSL 错误证据复盘

16A 直接入模路线保持判定 A 并正式结束。固定 S 的 1,024 条已有验证预测中，VCC2018 误报 45/256，VCC2020 漏报 29/256。74 个工作点错误中 37 条无异类逆序、37 条伴随逆序。按预定规则各来源绘四张 CPU 图并检查，当前证据不足以提出新声学机制假设。本轮训练、专家推断、GPU 任务均为 0，主命令和独立复算退出 0。记录见 reports/acoustic-response-v2/ssl-error-review-20261122/REPORT.md。

## 2026-11-22 · ASV2019 专项残差实验进行中

GPU 0 的 64 条试测两专项双视图全部有效。专项按官方 train 真实语音和说话人隔离训练，过平滑第一次完成，相位因上游池化 CUDA 反传确定性限制做一次定向重试后完成。256 条 held-out 受控目标对照的两专家 AUC 均为 1.0，已另存 16 张预定说话人分层案例图。固定 DF 清单 4,866、原 1,024 全保留。全量 2019 train/dev 的 SSL 原始分数已按同身份缓存复算，dev EER 0.049336%。融合和完整基准仍在运行范围内，日志及当前命令位于 reports/artifact-relational-asv19/run-20261122/。

### 正式过平滑修复与运行位置

SPTK LPC→LSP 第 0 列是增益，已用幅度缩放对照证实。首轮开发提取退出 130，保留原目录。run-20261122-lsf 复用原始清单和最终相位权重，以去除增益列的 LSF 从头进行过平滑的唯一一次重试，退出 0。修正后 held-out AUC 仍为 1.0，目标操作与 MP3 的配对中位 logit 变化分别为 +22.3293 和 +6.6833。正式依次运行开发、2019 LA、In-the-Wild、2021 LA、bootstrap 与独立复算。当前具体阶段、命令和退出码见 reports/artifact-relational-asv19/run-20261122-lsf/execution.tsv。

开发已锁定 21 次融合拟合及三种子，所有正式开发观测有效。2019 LA 71,237 条和 In-the-Wild 31,779 条均已完成，当前执行 2021 LA 官方 eval；随后仅做预定 bootstrap 和独立复算。正式产物目录为 reports/artifact-relational-asv19/run-20261122-lsf/。

### 专项残差全量复测完成

三项历史基准合计 251,192 条，全部有效且无专项回退。固定 SSL、F0、F1、R1（代表 seed 17）在 2019 LA 的 EER 分别为 0.61183%、0.58464%、1.20378%、0.69341%，2021 LA 为 5.88707%、5.78134%、6.30400%、5.57505%，In-the-Wild 为 9.52099%、9.74103%、12.48810%、9.72299%。R1 在三项基准和三个融合种子的九组配对中均优于同输入、相近参数量的 F1。2021 LA 的 R1 固定阈值 FNR 为 64.27%，固定 SSL 为 27.34%。保留 SSL 作为当前主参照。

正式专项、检查图、开发、三项全量评价、500 次说话人配对 bootstrap 和独立逐条复算均退出 0。单 RTX A6000 GPU 0 用时上界约 60.3 分钟，正式阶段合计 2,972 秒，两次运行产物共 2.335 GB。正式命令、阶段退出码和耗时见 execution.tsv（本地留存），逐条校核见 verification.log（本地留存）。资源边界、细分结果和限制见 REPORT.md（本地留存）。本阶段结束。

## 2026-11-22 · 专项融合冻结分数诊断完成

在标准化 SSL 空间，seed 17 的 DF 阈值由 S 的 0.845662 升至 R1 的 0.966367。两者均 7/770 误报，全部来自 VCC2018。2021 LA 上 R1 在指定四个低 FPR 点均少漏报，正式 DF 工作点下净增 49,257 个漏报，阈值抬升与负向有效残差均可在冻结分数中观察到。R1 残差绝对值中位数小于容量匹配 F1，MP3 响应有来源偏移。R1−R1_tied 的三个说话人配对区间均含 0，种子点估计有方向反转。

正式预测只读。唯一补算为 DF 4,866 条观测上的 12 个冻结融合头 CPU 评分，各一次。音频读取、数据下载、SSL／专项专家前向、新训练和 GPU 任务均为 0。诊断命令退出 0，用时 25.88 秒，产物约 0.6 MB。报告链接、汇总覆盖、翻转计数、余量界限、配对次数及三张图已核对。命令见 DIAGNOSTIC.md（本地留存），资源见 run.log（本地留存）。

## 2026-11-23 · 残差正则与统一低误报开发选择完成

F1_match 和 R1 完成 18 次 CPU 拟合、108 次固定 epoch 开发检查，均选定 λ=1。DF 三种子平均 J 分别为 13.037%、12.891%，固定 SSL 为 11.914%，仍保留 SSL。相对同协议 λ=0，两头的 DF 平均绝对残差下降约 98%。三项历史复测覆盖 251,192 条、每条 13 组分数。两头相对 SSL 只在 2019 LA 的 EER 略低，2021 LA 和 In-the-Wild 的 EER 略高。

开发与复测退出 0，分别用时 84.85 和 17.99 秒。损失与选择的 9 项合成测试通过，真实缓存开发表及压缩逐条预测复算退出 0。专家前向、音频读取、专家训练、GPU 任务和数据下载均为 0。命令、日志、代码差异和每种子明细见 REPORT.md（本地留存）。

## 2026-11-23 · 并行证据实验完成可执行范围

固定 VCC2018 的 2,468 条与 VCC2020 的 2,398 条各为一个关联连通分量，两个方向均无法构造合规 fit／inner-val。A 监督覆盖和 B 自然增量假设未被检验。B 完成六个 CPU 专项、15,415 个全有效初始 LSF 视图。所有受控操作 AUROC 为 1.0。MP3 32 操作误警由 3／3／4 降至 1／1／1，漏检均为 0，原输入误警增加。B 晋级门槛未达到。

统一历史阶段在候选落盘后复算固定 SSL，三项合计 251,192 条，均有效。无合法内验证阈值。B 新增历史视图、SSL／相位前向及 GPU 任务均为 0。准备、B、统一复测及复算退出 0，B 和历史阶段分别用时 233.62 与 9.66 秒，总产物约 17.5 MB。总报告（本地留存） · 命令及退出码（本地留存）

## 2026-11-24 · VCC 整源训练自然评价完成

完整来源分别作 fit 和反向评价，已登记排除为 0。D0 共用三种子权重，29 次新 CPU 拟合，21 个神经头均止于第 1,500 次更新。Dmix、M0、M1 的方向宏 EER 分别为 1.88608%、1.81912%、1.85260%，固定 SSL 为 1.90476%。A 的小幅 EER 改善与 B 的自然指标均未达到各自晋级门槛。经验线性头在两个自然方向均落后固定 SSL，其中 Dmix 20to18 在两个历史基准的 EER 有改善。

A 的 15 个候选各覆盖 251,192 条历史录音，B 新增历史声学视图为 0。音频读取、上游专家前向、GPU 和数据下载为 0。A/B 训练用 27.25／28.65 秒，历史复测 20.44 秒，产物约 42 MB。七个 CLI 阶段均退出 0，已从保存权重及统计复算全部自然和历史分数。报告（本地留存） · 命令与退出码（本地留存）

## 2026-11-24 · 全量 GPU 局部声学实验，资源核查
- 已查音频：固定 DF 清单 4,866/4,866 条路径存在。VCC2018 为 420 真 + 2,048 假，VCC2020 为 350 真 + 2,048 假。两来源音频在 ASVspoof2021 DF eval 的四个分片中。
- 权重及数据：SSL best.pt 为 epoch 7、global_step 4,224；真实 checkpoint 含 24 个 Transformer 块，最后两块 25,192,448 个参数。上游 fit 覆盖 25,380 条官方 train，source_val 的 5,654 条均在官方 dev。完整 dev 中 8,361 条与 fit 共享 1,043 个官方原语音 ID。未读本轮开发性能。
- 宿主机只读 nvidia-smi 查询成功（退出 0），看到四张 RTX A6000。CPU 合成检查覆盖时间差分、短语音掩码、各头零初始残差、F/R 共用初始化、真实/置乱关系、float64 并列阈值和缺失分母（退出 0）。未执行真实 checkpoint 前向。
- 已新增本轮配置及脚本。命令 `python scripts/acoustic_concept_run.py --stage inventory --resume` 在创建进程前被自动审批拒绝，因此无进程退出码。审批引用了此前固定 SSL 复盘的零 GPU 限制。已请求用户确认本轮授权及开发重叠口径。正式拟合 0/42，锁定模型 0/32，正式评价 0 条，尚无研究结论。

续查：train/dev 的 trial ID 交集为 0。官方映射的 1,043 个共同原语音在 fit 一侧均用于伪造录音（7,600 条），在 dev 一侧涉及 1,043 条真实和 7,318 条伪造录音。已将大数组改为按微批从内存映射读取，缓存预算不足以保存可选前缀时 FT 走在线前向。临时合成数据验证三条取数路径、开发最佳 checkpoint 与分数的中断恢复，退出 0。正式运行目录尚未产生，审批仍待确认。

## 2026-11-25 · 全量 GPU 实验已恢复
用户确认 42 次正式拟合与全量评价。固定模式 A：每轮完整计算 dev19 的 24,844 条，16,483 条无已知直接跨界记录与 VCC2018 等权选点，并列使用相同两域平衡 BCE；阈值只用其中 1,505 条真实录音。审批已通过，新运行目录为 `reports/acoustic-concept-full/run-20261125-094936`。主命令 `python scripts/acoustic_concept_run.py --stage all --resume`。inventory 与 14 条真实音频的 GPU smoke 均退出 0。原 SSL 接口与冻结前缀重放误差均为 0，两个末层的梯度范数为 0.02513、0.01518，均发生参数更新。试运行权重已丢弃。

原始 SSL 数值核对：完整 fit 的 25,380 条已计算新帧并保留原始存档 margin，新前向与存档分数最大差 1.249015。在预先按清单顺序取的前 16 条 fit 上，以同一波形、权重和类别映射对照：历史单条/cuDNN TF32 设置精确复现 16/16 个存档值；本轮 batch16/严格 float32 原生前向的最大绝对差 0.019105。该对照只解释这 16 条的数值来源。固定 S 及冻结头标量输入使用精确存档值，FT 的帧与 margin 使用各模型自身实时前向。命令与完整数值保存在新运行的 `execution/margin-check.json`。

11 月 25 日开发输入修正。VCC2018 共 2,468 条，其中 2,224 条历史 margin 来自旧 TTA 解码，244 条由项目原生解码后前向。全量逐采样比较发现 585 条 TTA 输入与项目真实波形不同，首个差异均为旧解码 +1.0、当前解码 −1.0。用原 TTA 环境、同一 checkpoint、原三条批形和 CPU 读出，按共同波形重算这 585 条。其余 1,883 条逐条保留。固定 S 的 VCC2018 开发 EER 从 2.38095% 变为 2.14286%。这是解码差异对同一模型的影响。VCC2020 仅在锁定后用同一规则处理。三个历史库、fit 和 dev19 的存档分数全部源自项目 round1。

`--stage verify-development-input --resume` 退出 0。第一次全量进程以指定 PID 的 SIGTERM 中断。已保留其 16 个冻结候选的 299 个旧口径 epoch，其中 14 个候选已训练至 20 轮；非最佳的全部逐轮权重没有保存，故候选正式选点需按原网格重放。两组 CPU 线性权重逐值复用，dev19 与 VCC2018 未受影响录音的线性分数逐条相等。全量入口已恢复。详情见本轮 `common-input/dev_vcc.json`、`execution/verify-development-input.json` 与 `superseded-development-scoring/reason.json`。

11:21 冻结阶段退出 0，用时 3,186.97 秒。28 个正式候选的 560 个完整 epoch 均已核对，每轮训练 25,380 个唯一 ID、评分完整开发清单，并按去跨界 dev19 与 VCC2018 等权选点。核对了 21 个冻结实例的学习率与最佳 epoch；G 的 seed17 获选学习率在修正后为 0.001。VCC2018 先前 pilot 的 512 条 A16 已和本轮物理波形重算核对，数值及有效掩码逐项一致。

11:21 至 11:23 的阶段切换中，上一批 GPU 工作进程退出时的占用读数触发了旧的 GPU 0 回退。仅终止本任务 PID 2575996（主进程退出 143，适配检查点或已提交 epoch 均为 0）。全量入口以相同命令恢复，直接复用已完成的 30 个拟合。现在分配器等候实测空闲卡，12 个适配候选在卡 1、2 按 seed17 候选和选定学习率后的候选分两批，训练参数与开发规则相同。

13:38，`train-adapt` 与 `lock` 均退出 0。适配阶段用时 8,100.31 秒，12 个候选、120 个完整 epoch，每个候选 7,940 次优化更新，小头和两个 Transformer 层均发生实际权重变化。三种配置的 seed17 开发优胜 encoder lr 分别为 S-feat 1e-6、F 1e-6、R 5e-6。32 个实例均在保存开发分数上复核，32 个实际开发误报数均为 15/1,505。正式拟合总数为 28 + 2 + 12。四域评价在锁定后启动。

14:45，全量评价及报告阶段均退出 0，正式恢复命令最终退出 0。2,398 条 VCC2020、71,237 条 2019 LA、148,176 条 2021 LA、31,779 条 ITW 全部成功，共同分母 253,590，32 个模型分数 8,114,880，解码失败 0。VCC2020 中 996 条原 TTA 输入需修正，固定 SSL EER 从 1.42857% 变为 1.85547%。两来源的修正涉及原 1,024 条试验录音共 0 条。三套历史库的 S 与原分数存档逐条相等。

已从最终 NPZ 独立按并分分组 ROC 复算四域 128 组 EER 及 FP/FN，并核对 64 个固定案例记录与模型分数；退出 0。冻结 R 的四域平均 EER 比 F 低 0.0163、0.0153、0.2295、0.0631 个百分点，但 R-shuffle 的四域均值均低于 R。FT 后，两套 LA 上 F-FT 的 EER 优于 S-feat-FT，配对三种子方向一致。固定阈值在 ITW 上将 F、R 及各自 FT 的所有录音判为伪造。训练及逐轮开发 GPU 进程墙钟合计 5.33 小时，评价 1.88 小时，训练/评价峰值 CUDA 分配 44.49/8.28 GiB，新缓存 73.49 GiB；另有开发输入修正前 0.39 GPU 进程小时的旧口径 epoch。报告、配置、32 列分数、拟合台账、案例和阶段命令均在 `reports/acoustic-concept-full/run-20261125-094936/`。

## 2026-11-25 双路线全量实验
19:34:25 +0800 开始，截止 03:34:25。复用 run-20261125-094936 的最终共同输入及冻结缓存。模式 A 两域等权选择，dev19 仅用无已知跨界的 16,483 条选点。阶段记录位于 reports/ontology-dual-track/run-20261125-night。

11 月 25 日 19:45，双路线 prepare 与 smoke 退出 0。原生分数与帧核查通过；完整训练、dev19、VCC2018 分别为 25,380、24,844、2,468 条。两张 RTX A6000 开始正式核心 seed17，统一 10 epoch。命令、资源和准入估计见新运行目录 logs/、smoke.json 和 admissions.jsonl。

双路线阶段更新：RUNNING · seed17 complete · 14 completed fits · 7 selected core heads · remaining 7.59 h。

双路线阶段更新：RUNNING · core seed29 complete · 21 completed fits · 14 selected core heads · remaining 7.48 h。

双路线阶段更新：RUNNING · core seed43 complete · 28 completed fits · 21 selected core heads · remaining 7.38 h。

20:11，核心 28/28 完成，21 个模型已按开发集锁定。首轮切换 FT 工作进程时 CUDA 首次分配返回设备 busy/unavailable，退出 1，未产生 FT 更新。恢复入口直接复用完整 core-selected.json 与 28 份结果，重新检查空闲卡。首次失败命令和原日志保留。

11 月 26 日，双路线原 8 小时窗口到期，状态 PARTIAL。核心 28/28 次拟合、280 个全量 epoch，开发选定 21 个实例。首组 FT 已准入但 CUDA 初始化和恢复各退出 1。四域新分数 0/5,578,980。截止后在 CPU 上从已存输出整理开发分数、独立复算 EER 和操作点计数并登记阈值。开发比较和资源记录见 reports/ontology-dual-track/run-20261125-night/REPORT.md。

11 月 26 日 10:50，用户同意追加 2.5 小时。启动 21 个核心模型及固定参照的四域全量评价和报告。原模型、阈值和种子沿用已锁定清单。

11:11，双路线四域评价并行使用两张 RTX A6000。物理 GPU 1 负责两套 LA，物理 GPU 2 负责 VCC2020 和 In-the-Wild。共用同一模型与阈值登记。

2026-11-26 11:48:24，双路线核心及四域全量复测完成。追加窗口已用 58.4 分钟。核心 28 次拟合、21 个选定实例，FT 0 次。两张 A6000 的评价进程均退出 0，四域全部 253,590 条均获 22 个有效新分数，共 5,578,980 个，失败 0。92 组 EER/FP/FN 与 252 个同种子配对复核通过。A 的双对照平均 EER 优势集中在 In-the-Wild，B 的共享关系双对照优势集中在 2019 LA。报告、工作点迁移与资源明细见 reports/ontology-dual-track/run-20261125-night/REPORT.md。

2026-11-26 16:18:13 +08 开始两卡扩展验证；四历史域、CoSG、WaveFake 英语与可选 MLAAD-tiny 英语；12 小时截止时间已登记。

扩展验证 · A-Mean 已完成 3 次拟合。

2026-11-26 16:58 +08。A-Mean 已完成 3/3；C-FT 与 A-Ont-FT 的 seed 17 各完成 5 个 epoch。真实末两层梯度与 CPU 输入隔离检查通过。CoSG 1,797 条已就绪；WaveFake 官方目录去除 16,283 个重复路径后，英语清单为 121,083 条（含 13,100 条 LJSpeech 真语音）。新增评价分数尚未查看。

扩展验证 · 已执行 FT seed 17 种子块，当前共有 8 次完整新增拟合。

扩展验证 · 已执行 FT seed 29 种子块，当前共有 13 次完整新增拟合。

扩展验证 · 已执行 FT seed 43 种子块，当前共有 18 次完整新增拟合。

扩展验证 · 所有模型与开发阈值已锁定，开始历史域与完整新增来源逐条评分。

2026-11-26 19:20 +08。18/18 正式拟合和 105 个完整 epoch 已核验，40 个实例及阈值锁定。2021 LA 两个评分分片合计 148,176/148,176 条，累计 0 个失败 ID。其余域继续评分。WaveFake 两个正式字节段已续传超过 25 GB，截止时间不变。

2026-11-26 20:13 +0800。五个域的 255,387 条录音已完成 40 实例评分，零失败。四个历史域复用的 5,578,980 个分数和父实验逐项完全相同。WaveFake 英语（13,100 真 / 107,983 假）与 MLAAD-tiny 英语（6,070 真 / 6,400 假）已在原四小时窗口内逐条解码；tiny 的伪造语言元数据零冲突、零缺失。两个域的正式评分子进程已启动。

扩展验证 · COMPLETE · 正式拟合 18/18 · 完成评价域 7 · 报告与逐条分数已保存。

前三步研究 2026-11-26 20:50:10 +08 开始。沿用已验证的 18 个 A-Mean/FT 拟合，新增仅从同种子旧 C-best 开始。先测 H 提取成本、核对原作者属性与 STOPA 训练职责，再逐块准入；所有试验选择只使用原开发集。 预算和阶段目录为 reports/ontology-research-stages123/run-20261126-205010。

2026-11-26T21:02:23+08:00 步骤1 COMPLETE，三次 A-Mean 与十五次末两层适配配置、输入和训练曲线匹配，直接复用。

2026-11-26T21:07:16+08:00 C3B2-17 完整拟合 0/6。

2026-11-26T21:15:09+08:00 C3B2-17 完整拟合 6/6。

2026-11-26T21:27:52+08:00 B3-17 完整拟合 4/4。

2026-11-26T21:34:54+08:00 C3B2-29 完整拟合 6/6。

2026-11-26T21:43:38+08:00 B3-29 完整拟合 4/4。

2026-11-26T21:49:33+08:00 C3B2-43 完整拟合 6/6。

2026-11-26T21:55:39+08:00 B3-43 完整拟合 4/4。

2026-11-26T21:59:39+08:00 A4-17 完整拟合 4/4。

2026-11-26T22:03:18+08:00 A4-29 完整拟合 4/4。

2026-11-26T22:06:58+08:00 A4-43 完整拟合 4/4。

2026-11-26T22:08:54+08:00 B-weak-screen 完整拟合 2/2。

2026-11-26T22:08:55+08:00 开发探索结束，已锁定全部候选及阈值。

2026-11-26T22:11:59+08:00 check_vcc 共同评分 2398/2398。

2026-11-26T23:21:19+08:00 history19 共同评分 71237/71237。

2026-11-27T01:26:46+08:00 history21la 共同评分 148176/148176。

2026-11-27T01:39:57+08:00 history_itw 共同评分 31779/31779。

2026-11-27T01:40:55+08:00 COMPLETE · 本轮新增成功拟合 44，82 个锁定实例，四域共同有效 253,590 条，完成独立复算。

2026-11-27T10:03:04+08:00 冻结 B2 的扩展跨来源验证已锁定 15 个新评分列、40 个复用列。原清单 CoSG 1,797、WaveFake 121,083、MLAAD-tiny 12,470。register 退出码 0。两张 A6000 分片评分中，配置和日志见 reports/frozen-b2-cross-source/run-20261127-095923。

2026-11-27T10:25:24+08:00 COMPLETE · 冻结 B2 的扩展跨来源验证。135,350 / 135,350 条共同有效，55 个实例，2,030,250 个新增分数、5,414,000 个复用分数。新增训练和 H 提取均为零。 报告 reports/frozen-b2-cross-source/run-20261127-095923/REPORT.md。

2026-11-27T14:21:11+08:00 训练协议已锁定，每个配置 5 轮。实测估计每轮 877 秒，最终评价预留 3.00 小时。

2026-11-27T15:34:40+08:00 C-17-0 完成 5 轮，开发 J 0.67054%。

2026-11-27T15:36:10+08:00 P-17-0.1 完成 5 轮，开发 J 0.55085%。

2026-11-27T16:47:36+08:00 W-17-0.1 完成 5 轮，开发 J 0.64839%。

2026-11-27T16:48:55+08:00 P-17-1 完成 5 轮，开发 J 0.47981%。

2026-11-27T18:08:34+08:00 W-17-1 完成 5 轮，开发 J 0.56039%。

2026-11-27T18:08:34+08:00 seed17 对称筛查完成，共同 λ=1，无信号停止条件=False。

2026-11-27T18:34:51+08:00 核心代码已发布至 GitHub 745165806/ontoresponse 的 main，提交 05ec815。独立发布副本相关 CPU 测试 100 项通过，SSH 推送及远端 main 回读退出码均为 0。训练任务延续原预算与原进程。

2026-11-27T19:22:13+08:00 C-29-0 完成 5 轮，开发 J 0.41305%。

2026-11-27T19:22:50+08:00 P-29-1 完成 5 轮，开发 J 0.46414%。

2026-11-27T20:33:40+08:00 C-43-0 完成 5 轮，开发 J 0.48394%。

2026-11-27T20:34:07+08:00 W-29-1 完成 5 轮，开发 J 0.40519%。

2026-11-27T21:45:15+08:00 P-43-1 完成 5 轮，开发 J 0.37368%。

2026-11-27T21:45:31+08:00 W-43-1 完成 5 轮，开发 J 0.33551%。

2026-11-27T21:48:24+08:00 audit_seen 共同有效 5895/5895，评分进程退出码 [0, 0]。

2026-11-27T21:48:24+08:00 audit_held 共同有效 3930/3930，评分进程退出码 [0, 0]。

2026-11-27T22:43:29+08:00 check_vcc 共同有效 2398/2398，评分进程退出码 [0, 0]。

2026-11-27T22:43:30+08:00 history19 共同有效 71237/71237，评分进程退出码 [0, 0]。

2026-11-27T22:43:31+08:00 history21la 共同有效 148176/148176，评分进程退出码 [0, 0]。

2026-11-27T22:43:31+08:00 history_itw 共同有效 31779/31779，评分进程退出码 [0, 0]。

2026-11-27T22:43:32+08:00 cosg 共同有效 1797/1797，评分进程退出码 [0, 0]。

2026-11-27T22:43:32+08:00 tiny 共同有效 12470/12470，评分进程退出码 [0, 0]。

2026-11-27T22:43:38+08:00 COMPLETE · 完成 11 次拟合进程，总共同评价 277,682 条，已从分数复算。

2026-11-27T22:49:06+08:00 来源配对实验完成。11/11 个拟合，六个历史域 267,857/267,857 条共同有效，零失败。留出 Parallel WaveGAN 的平均 EER 为 C 1.4249%、P 1.0687%、W 1.0178%。报告重放退出 0，七份数值表逐字节一致。公开 main 已回读至 3dd47ea。报告 reports/paired-generation-relations/run-20261127-141042/REPORT.md。

## 2026-12-02 归档与来源配对核对

两份 11 月 26 日任务书按原 COMPLETE 状态原地归档，沿用原训练、评价及完整复算记录。 [扩展验证](reports/ontology-followup/run-20261126-161813/REPORT.md) · [前三步研究](reports/ontology-research-stages123/run-20261126-205010/REPORT.md)

2026-12-02T17:41:19+08:00 C/P/W 原运行完成 11/11 项、55 轮。按已保存日志整理逐轮开发指标、吞吐和同种子差值。一次独立训练小批仅求配对梯度，优化器更新 0，退出码 0。 [详细状态](reports/paired-generation-relations/run-20261127-141042/STATUS-20261202.md)

2026-12-02T19:16:09+08:00 九份研究报告与配套指标已公开。配对监督、扩展验证、前三步研究、冻结 B2、双路线、局部声学概念、16A 和两份 RawNet2 基线均可从[结果索引](https://github.com/745165806/ontoresponse/blob/596123dec4eb3f1553f7caa06515d1db345d09b0/reports/RESULTS.md)查阅。16,346 行 CSV 汇总核对及 73 处相对链接检查通过。git push origin HEAD:main、git ls-remote 核对退出码均为 0，远端 main 提交为 596123d。本次只发布既有结果，训练和全量分数复算均为 0。

2026-12-02T19:29:32+08:00 单录音判决分歧复核 COMPLETE。103,016 / 103,016 条，预检、正式分析、独立复算均退出 0。In-the-Wild 等额复核净多发现 0 个 SSL 错误，ASV2019 LA 净多 2 个。主域 95% 簇区间上界仅为每百条 0.0105 个，低于预登记的 0.5。本轮停止该规则。两个历史域已有研究暴露。研究墙钟 10 分 46 秒，GPU 与训练均为零。 [报告](reports/single-recording-review/run-20261202/REPORT.md) · 命令（本地留存）

2026-12-02 新一轮单录音研究及历史固定 SSL 错误复盘已上传 GitHub。提交 26009e4，git push origin HEAD:main 退出 0，git ls-remote 远端 main 与本地提交一致。公开 363 行匿名说话人政策统计、重放入口与回执，并核对 VCC 原 1,024 条诊断的类别及分组计数。[公开结果索引](https://github.com/745165806/ontoresponse/blob/26009e4/reports/RESULTS.md)

2026-12-03 MOS-FAD 分数融合与结构门控阶段交付。S COMPLETE，2,816 条唯一录音、48 个候选、25 个锁定实例，70,400 个分数、175 行分实例指标和 45 个配对区间独立复算通过。In-the-Wild 历史面板 128 真、128 假，D−C 与 D−E 的 EER 差为 −0.78、−0.26 个百分点，区间均跨零；D−A 固定平衡错误率为 +3.39 个百分点 [ +0.28, +8.34 ]。R 原七模型缺作者工件和本地 VoiceMOS main，官方 DF eval 533,928 条、全量 611,829 条均逐 ID 核对。替代三专家四种分数融合在 1,024 条历史 VCC 上实际运行并复算。真实 GPU 仅补缺失观测与 Base+ 成本测量。正式步骤退出码均为 0。 [研究报告](MOS_FAD/run-20261203/REPORT.md) · [命令](MOS_FAD/run-20261203/COMMANDS.md)

2026-12-03 MOS-FAD 完整清单复测进行中。研究分支代码集中在 MOS_FAD/。prepare_full.py 和 baselines.py 退出 0；三个单专家在 In-the-Wild、2019 LA eval、2021 LA eval 都有完整逐条分数。两张 A6000 仅做冻结模型推断。In-the-Wild 已完成 31,779 / 31,779 条、25 个锁定实例的复算，evaluate_full.py 和 intervals.py 均退出 0。其余域随逐条评分完成而更新。[代码索引](MOS_FAD/README.md) · [全量报告](MOS_FAD/full-20261203/REPORT.md) · 运行日志（本地留存）

2026-12-04 MOS-FAD 锁定模型全量复测 COMPLETE。S 的 25 个实例在 In-the-Wild、2019 LA eval、2021 LA 官方 eval 覆盖 251,192/251,192 条。三个域均以固定 SSL+AASIST 的 EER 最低，正确分组未显示独有收益。R 三专家迁移的四个方案均覆盖 DF 的 611,829/611,829 条，官方 eval 为 533,928/533,928，连续 MOS 门控 EER 3.3895%，加硬规则为 7.7408%。一条严格解码失败的本地原件经 PCM 对照后补齐，其余 611,828 条预测与首轮逐项一致。两张 A6000 用于冻结推断，本次新增训练 0。单条补算、八次官方命令、清单核对和最终汇总均退出 0。京都七模型原样复现因完整作者权重缺失仍为 BLOCKED。[全量报告](MOS_FAD/full-20261203/REPORT.md) · [清单核对](MOS_FAD/full-20261203/df-final/verification.json) · [命令与退出码](MOS_FAD/full-20261203/COMMANDS.md)

2026-12-04 MOS-FAD 专家关系实验已登记。15 个小头在全部开发面板选轮后统一锁定，所有预定方法均做完整测试。协议（本地留存）


## 2026-12-04 GitHub 代码与重要结果发布

按用户要求整理 MOS-FAD 当前源码、子集与全量报告、锁定参数、开发曲线、指标、配对区间及复算回执。临时发布副本基于远端 main；本地 .git 不含可用元数据。遵循单文件 1 MiB 公开规则并模板化私人路径，保留音频、权重和完整缓存。准备结果为 122 个选中文件、25,999 行 CSV 数字核对、23 份 Python 语法检查；公开版 `python MOS_FAD/mos_group_gate.py --self-test` 退出 0。S 251,192 条、DF 611,829 条及 eval 533,928 条分母一致，既有八条官方评分命令均退出 0。这些是发布检查和既有真实结果回执，未新增真实 checkpoint、真实数据或 GPU 评价。本阶段新增训练及全量推断为 0，仅使用 CPU。发布命令与退出状态见 reports/github-publish-20261204/；推送完成后追加远端回读记录。原京都七模型权重不足的 BLOCKED 限制保留。

发布副本最终检查：126 个暂存文件，最大文件 631,695 字节，133 处相对链接存在，23 份 Python 可解析；CSV 数字核对与门控合成自检退出 0。普通 `git diff --cached --check` 因保留的上游 NISQA 源码、模型许可和 KyotoMOS2 摘录尾空格退出 2；排除这些第三方原文后的项目差异检查退出 0，未修改第三方原文格式。发布检查不新增真实数据评价。
