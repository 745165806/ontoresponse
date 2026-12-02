# DF VCC 固定 SSL 分数与 16A 对照

| 训练 → 验证 | 方法 | EER | BCE（未经独立校准） | FP / FN | FPR / FNR | 总错误 |
|---|---|---:|---:|---:|---:|---:|
| VCC2018 → VCC2020 | S | 2.3438% | — | 0 / 29 | 0.00% / 11.33% | 29 |
| VCC2018 → VCC2020 | L_S | 2.3438% | 0.194290 | 0 / 29 | 0.00% / 11.33% | 29 |
| VCC2018 → VCC2020 | L_SA | 2.7344% | 0.190470 | 0 / 33 | 0.00% / 12.89% | 33 |
| VCC2020 → VCC2018 | S | 1.9531% | — | 45 / 0 | 17.58% / 0.00% | 45 |
| VCC2020 → VCC2018 | L_S | 1.9531% | 0.246607 | 45 / 0 | 17.58% / 0.00% | 45 |
| VCC2020 → VCC2018 | L_SA | 4.6875% | 0.290793 | 43 / 0 | 16.80% / 0.00% | 43 |

**判定 A。结束当前 16A 直接入模路线。** 去掉嵌入和 quality4 后，L_SA 的 EER 仍未优于固定 SSL。两个方向分别增加 **0.390625** 和 **2.734375 个百分点**。反向的 L_SA EER 与上轮 B_SSL 相同，仍劣于固定 S。L_S 的斜率两折均为正，EER 和使用映射阈值的逐条判决均与 S 一致。

加入声学量后，VCC2018 → VCC2020 的 BCE 相对 L_S 下降 0.003821，同时多 4 个漏报，EER 上升。反向少 2 个误报，同时 BCE 增加 0.044186，EER 上升。这些结果分别反映排序、未经独立校准的分数输出和单个迁移工作点上的表现。本轮是已使用开发数据上的追加消融，系数只描述拟合模型，后续实验未启动。

## 样本与拟合

复用原目录中同一批 **1,024 条** `eval / notrim / nocodec` 录音和角色。每方向训练 512、验证 512，每边均为 256 真、256 假。按 ID、官方来源和原角色对齐。读取冻结 SSL original 的伪造方向 margin，用两份上轮分类头状态的 `acoustic_names` 确定共同的 16 列，由列名在原侧车中索引。分数和声学值均完整且有限。L_S 使用 1 个实值，L_SA 使用 17 个实值。输入中无常量 mask、嵌入、quality4 或标签以外的训练元数据。实验登记为 `development_exploration`，`independent_confirmation=false`。原始实验及数据登记（本地留存） · [全部输入路径及列名](summary.json)

两折分别用训练音频拟合统计。两头共享同一 SSL 标准化参数。17 维在两个训练折均无常量和全缺失维度。scikit-learn 1.7.2，L2、C=1、lbfgs、max_iter=1000、tol=1e−6、fit_intercept=True，seed 17。四次正式拟合均收敛，fold0 的 L_S/L_SA 分别迭代 11/31 次，fold1 为 11/34 次。保存的概率字段为逻辑回归 sigmoid 输出，其在另一来源上的校准未验证。EER 使用原始 margin 或未舍入 logit。[fold0 训练统计和参数](parameters_fold0.json) · [fold1 训练统计和参数](parameters_fold1.json)

| 方向 | L_S 标准化分数系数 | 原 margin 等价斜率 | S 阈值（margin） | L_S 映射阈值（logit） | L_SA 训练阈值（logit） |
|---|---:|---:|---:|---:|---:|
| VCC2018 → VCC2020 | 5.182315 | 1.051996 | 4.137061 | 1.292400 | 1.308636 |
| VCC2020 → VCC2018 | 4.350114 | 0.873344 | −3.074101 | −1.880371 | −1.207077 |

S 直接复用原阈值。L_S 将该阈值通过与逐条分数相同的标准化和仿射运算映射。L_SA 按原训练 ROC 规则确定阈值，先比较绝对 FPR/FNR 差，再比较平均错误率，最后取较大阈值。三者均以大于等于阈值判假。fold0 验证预测（本地留存） · fold1 验证预测（本地留存） · [独立复算](verification.log)

### L_SA 标准化输入系数

| 输入列 | VCC2018 拟合 | VCC2020 拟合 |
|---|---:|---:|
| `ssl_original_margin` | 5.174675 | 4.631422 |
| `band_0_2000hz_share_mean` | 0.043202 | -0.313848 |
| `band_0_2000hz_share_std` | -0.262899 | -0.239396 |
| `band_2000_4000hz_share_mean` | 0.143678 | -0.478491 |
| `band_2000_4000hz_share_std` | 0.102114 | -0.084121 |
| `band_4000_6000hz_share_mean` | -0.370884 | 1.038246 |
| `band_4000_6000hz_share_std` | -0.127931 | -0.475988 |
| `band_6000_8000hz_share_mean` | 0.169332 | 0.086002 |
| `band_6000_8000hz_share_std` | -0.225317 | -0.227190 |
| `spectral_flatness_median` | -0.247710 | -0.360321 |
| `spectral_flatness_iqr` | 0.557648 | -0.574171 |
| `centroid_nyquist_mean` | 1.038409 | 0.152712 |
| `centroid_nyquist_std` | -0.577253 | -0.197209 |
| `spectral_shape_flux_mean` | -0.138477 | 0.351818 |
| `spectral_shape_flux_p90` | 0.192088 | -0.035784 |
| `spectral_shape_second_difference_mean` | -0.068548 | 0.264942 |
| `spectral_shape_second_difference_p90` | -0.685717 | -0.023965 |
| 截距 | -1.610414 | 0.855280 |

## 实际执行

新增一个 CPU 驱动 `scripts/acoustic_exploration/df_vcc_score_control.py`，复用现有标准化、ROC 指标和训练阈值规则。新增专家推断 **0**，音频特征提取 **0**，GPU 任务 **0**。

```bash
PY=python
D=reports/acoustic-response-v2
M=scripts.acoustic_exploration.df_vcc_score_control

env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$PY" -m "$M" --source "$D/df-vcc-original-pilot-20261122" \
  --output "$D/df-vcc-score-acoustic-control-20261122"

env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$PY" -m "$M" --source "$D/df-vcc-original-pilot-20261122" \
  --output "$D/df-vcc-score-acoustic-control-20261122-verified"

env OPENBLAS_NUM_THREADS=1 PYTHONPATH=. \
  "$PY" ${TMPDIR}/ontoresponse-df-vcc-score-control-verify.py \
  > "$D/df-vcc-score-acoustic-control-20261122-verified/verification.log" 2>&1
```

| 执行 | 退出码 | 耗时 |
|---|---:|---:|
| 首次运行 | 1 | 未写出总计时 |
| 修正后正式运行 | 0 | 驱动内 0.254 秒 |
| 独立复算 | 0 | 命令约 0.69 秒 |

首次执行在四次拟合后因单调工作点检查中止。反向折有一条训练记录的原始分数等于阈值，初版阈值公式的浮点乘除顺序偏移了该等值判决。阈值改为调用与逐条分数相同的运算路径，随后在新目录按同一配置完成四次正式拟合。CPU 总共执行过八次拟合，其中四次属于中止的运行。复算从正式产物独立验证两折统计、系数、3,072 条验证预测、阈值及错误数。
