# 执行与重放

从真实仓库根目录运行。下列变量缩写对应当次绝对 Python 路径及实验目录。以下所有实验步骤最后一次实际执行均退出 0。正式指标按命令顺序在模型和阈值锁定后计算。MOS 与缺失专家测量在不同进程并行。

```bash
PY=python
D=MOS_FAD/run-20261203
export PYTHONPATH=.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" MOS_FAD/mos_group_gate.py --self-test
"$PY" "$D/register.py"
"$PY" "$D/observe.py" cache
env OMP_NUM_THREADS=2 NUMBA_CACHE_DIR=${TMPDIR}/onto-mos-numba MPLCONFIGDIR=${TMPDIR}/onto-mos-mpl "$PY" "$D/mos.py" profile
env OMP_NUM_THREADS=2 NUMBA_CACHE_DIR=${TMPDIR}/onto-mos-numba MPLCONFIGDIR=${TMPDIR}/onto-mos-mpl "$PY" "$D/mos.py" rest
"$PY" "$D/observe.py" profile --device cuda:1
"$PY" "$D/observe.py" rest --device cuda:1
"$PY" "$D/r_profile.py" cuda:3
"$PY" "$D/r_gate.py"
"$PY" "$D/train_s.py" profile
"$PY" "$D/train_s.py" train
"$PY" "$D/train_s.py" score
"$PY" "$D/metrics_s.py"
"$PY" "$D/replay.py"
env OMP_NUM_THREADS=2 NUMBA_CACHE_DIR=${TMPDIR}/onto-mos-numba MPLCONFIGDIR=${TMPDIR}/onto-mos-mpl "$PY" "$D/mos.py" extra-r
"$PY" "$D/r_transfer.py"
"$PY" "$D/diagnostics.py"
```

使用现有数据和缓存，仅复核主表可运行 replay.py 和 diagnostics.py。若需要完整重新运行并保存旧结果，复制本目录中的 Python 文件和 upstream 到 MOS_FAD 下新建的兄弟目录，创建 R、S、logs 三个子目录，把 D 指向新路径即可。两张卡在使用前通过宿主的 nvidia-smi 查询可用；CPU 流程不需要 CUDA。原双任务书和历史评分文件均在原位置。

使用 curl 的公开作者工件来源如下，保存至本目录。初次沙箱内网络请求未连通，宿主读取成功。原京都仓库 API 返回 HTTP 404，KyotoMOS2 的 README 写明代码和权重待发布。NISQA 仅取自然度权重、模型实现和两份许可。

```bash
curl -LsS --max-time 20 -w '\nhttp %{http_code}\n' https://api.github.com/repos/superphysics/KyotoMOS
curl -fLsS --max-time 30 'https://api.github.com/search/repositories?q=KyotoMOS' -o "$D/R/author-search.json"
curl -fLsS --max-time 25 https://api.github.com/repos/SuperPhysics/KyotoMOS2/contents -o "$D/R/kyotomos2-contents.json"
curl -fLsS --max-time 20 https://raw.githubusercontent.com/SuperPhysics/KyotoMOS2/main/README.md -o "$D/R/kyotomos2-readme.md"
curl -fLsS --retry 2 --max-time 90 https://raw.githubusercontent.com/gabrielmittag/NISQA/master/weights/nisqa_tts.tar -o "$D/upstream/nisqa_tts.tar"
curl -fLsS --retry 2 --max-time 45 https://raw.githubusercontent.com/gabrielmittag/NISQA/master/nisqa/NISQA_lib.py -o "$D/upstream/NISQA_lib.py"
curl -fLsS --retry 2 --max-time 45 https://raw.githubusercontent.com/gabrielmittag/NISQA/master/weights/LICENSE_model_weights -o "$D/upstream/LICENSE_model_weights"
curl -fLsS --max-time 20 https://raw.githubusercontent.com/gabrielmittag/NISQA/master/LICENSE -o "$D/upstream/LICENSE"
```

官方 DF 的原脚本入口为 SSL_Anti-spoofing/evaluate_2021_DF.py 和 eval_metrics_DF.py。前者要求先提交全部 611,829 个 ID，再按 phase 选择。无七模型逐条分数时不能调用它生成整域 MOS-FAD 数值。R 迁移的 1,024 条用相同的 compute_eer 函数计算 nearest-DET，并单列同分聚合的 ROC 插值。零、一及其他并列均保留。
