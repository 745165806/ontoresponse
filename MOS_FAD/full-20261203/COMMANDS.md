# 全量复测入口

从 OntoResponse 仓库根目录运行。inputs/complete.json 记载四个完整清单的条数。两张卡运行相同入口，按文件锁领取互不重复的分块，成功完成的分块自动跳过。

```bash
PY=python
D=MOS_FAD/full-20261203
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMBA_CACHE_DIR=${TMPDIR}/onto-mos-numba MPLCONFIGDIR=${TMPDIR}/onto-mos-mpl
"$PY" "$D/prepare_full.py"
"$PY" "$D/baselines.py"
"$PY" -u "$D/score_full.py" --device cuda:0 > "$D/logs/gpu0.log" 2>&1 &
"$PY" -u "$D/score_full.py" --device cuda:1 > "$D/logs/gpu1.log" 2>&1 &
"$PY" -u "$D/finish_full.py" --watch
```

需要从已有评分重做某域的指标时，可单独运行以下命令。

```bash
"$PY" "$D/evaluate_full.py" inthewild
"$PY" "$D/intervals.py" inthewild
"$PY" "$D/evaluate_full.py" df
```

三个 S 域的评价与区间计算分别退出 0，记录在 logs/ 中相应 evaluate.log。DF 首轮有一条解码失败。四种模型的最终整库双列分数、NPZ 与官方命令回执均位于 df-final/。NPZ 的 ids 与 scores 逐行对应，tags 给出列名。S 的 scores 是支持真实的 logit 或原始 margin，R 的 scores 是支持真实的概率形式输出。

## 补齐 DF 并汇总

沿用上述 PY、D 和环境配置。补算使用 df-final/reference/ 中的同 ID 镜像样本核对本地解码，正式前向读取本地原件生成的 PCM。以下两条命令均退出 0。

```bash
"$PY" -u "$D/complete_df.py" --device cuda:1
"$PY" "$D/finish_full.py"
```

四种模型在 eval 和 progress 的八条官方评测命令均退出 0。hidden 和整库使用官方 compute_eer 在原分区上计算。[官方命令及输出](df-final/df-official-cli.json) · [分区和分母核对](df-final/verification.json) · [首轮报告](df-first-pass-REPORT.md)

## 运行已下载的作者 MOS 模型

以下三条输入是部署检查实际使用的开发录音。两项最终命令均退出 0。LDNet 使用 py310；MOSNet 使用已有 jw TensorFlow 环境与分支内的兼容包，均在 CPU 上运行。

```bash
D=MOS_FAD/full-20261203
A=${DATA_ROOT}/asvspoof2019/LA/ASVspoof2019_LA_dev/flac
clips=("$A/LA_D_6302480.flac" "$A/LA_D_5135534.flac" "$A/LA_D_9134844.flac")
python "$D/author_mos.py" --output "$D/ldnet-verification.csv" "${clips[@]}"
env CUDA_VISIBLE_DEVICES= TF_USE_LEGACY_KERAS=1 TF_CPP_MIN_LOG_LEVEL=3 TF_NUM_INTEROP_THREADS=1 TF_NUM_INTRAOP_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$D/tools/mosnet-runtime" python "$D/mosnet_infer.py" --output "$D/mosnet-verification.csv" "${clips[@]}"
```

MOSNet 的兼容包是本地安装的 numpy 1.26.4、protobuf 4.25.8 和 tf-keras 2.17.0。初始 jw 环境的 protobuf 导入和 NumPy 2 张量转换分别报错；修复只涉及上述运行命令的模块搜索路径。
