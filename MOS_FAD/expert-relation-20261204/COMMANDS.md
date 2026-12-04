# 运行与复算

从 OntoResponse 仓库根目录执行。使用原三专家、NISQA-TTS、WaveFake 原发布 ZIP、LJSpeech 1.1 和已登记的 DF 本地编目。FMFCC_ROOT 可指定包含 FMFCC-Adataset/ 和 FMFCC-AdatasetLabel.txt 的目录。依赖和权重沿用原环境。原始音频、训练包和逐句分数另存本地。

```bash
PY=${ONTORESPONSE_PYTHON:-python}
D=MOS_FAD/expert-relation-20261204
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/onto-mos-mpl NUMBA_CACHE_DIR=/tmp/onto-mos-numba
"$PY" -u "$D/data.py"
"$PY" -u "$D/workers.py" > "$D/logs/workers.log" 2>&1 &
"$PY" -u "$D/train.py" > "$D/logs/train.log" 2>&1 &
"$PY" -u "$D/evaluate.py" > "$D/logs/evaluate.log" 2>&1 &
"$PY" -u "$D/report.py" > "$D/logs/report.log" 2>&1 &
wait
```

清单准备只需执行一次。断点恢复时保留原开始时间、完整观测块、逐模型训练曲线和锁定文件，仅恢复已停止的相应进程。GPU 守护进程持互斥锁，两张卡按块互斥领取任务。训练程序先用原真实开发观测实验验证零修正和梯度，再等待两组开发观测到齐。目标域在锁模后开始计分。逐域复算从保存的预测读取。相同 ID 的各模型采用共同有效分母。FMFCC 缺少可靠聚类信息，只报告点估计。

可单独执行以下两个快速检查。

```bash
"$PY" "$D/train.py" --preflight
"$PY" "$D/evaluate.py" --test-det
```

保留本地预测后，可通过 `"$PY" "$D/evaluate.py" --from-scores df` 重放官方指标与说话人配对区间。此入口只读取已保存的逐句分数、模型阈值与官方标签。

正式探针结果汇总前，533,928 条原门控分数已在本轮输入上独立核对。随后对之前的整库双列输入执行原官方命令，退出码为 0。[基准复现](df-parent-input-check.json)

```bash
"$PY" "$ONTORESPONSE_DF_EVALUATOR" MOS_FAD/full-20261203/df-final/df-gate.score "$ONTORESPONSE_ASV_LA_ROOT/ASVspoof2021_DF_keys_full/DF" eval
```

## 本轮退出码

- prepare 退出 0。
- train 退出 0。
- workers 退出 0。
- evaluate 退出 0。
- report 退出 0。

[实际墙钟和逐卡吞吐](execution.json)
