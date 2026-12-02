# 执行与恢复

工作目录为 ${PROJECT_ROOT}。恢复沿用同一 protocol.json、最新完整 epoch、开发选择和截止时间。

```sh
python -u scripts/paired_relation_run.py all --resume
python -u scripts/paired_relation_run.py report
```

| 记录 | 实际命令 | 退出码 | 秒 |
|---|---|---:|---:|
| coordinator.execution.json | `python -u scripts/paired_relation_run.py all --resume` | 0 | 未单列 |
| fit-C-17-0-1795760471.execution.json | `env CUDA_VISIBLE_DEVICES=${GPU_1_UUID} python -u scripts/paired_relation_run.py fit --mode C --seed 17 --lam 0.0` | 0 | 4409.02 |
| fit-C-29-0-1795774114.execution.json | `env CUDA_VISIBLE_DEVICES=${GPU_1_UUID} python -u scripts/paired_relation_run.py fit --mode C --seed 29 --lam 0.0` | 0 | 4419.08 |
| fit-C-43-0-1795778570.execution.json | `env CUDA_VISIBLE_DEVICES=${GPU_2_UUID} python -u scripts/paired_relation_run.py fit --mode C --seed 43 --lam 0.0` | 0 | 4250.04 |
| fit-P-17-0.1-1795760471.execution.json | `env CUDA_VISIBLE_DEVICES=${GPU_2_UUID} python -u scripts/paired_relation_run.py fit --mode P --seed 17 --lam 0.1` | 0 | 4499.14 |
| fit-P-17-1-1795764970.execution.json | `env CUDA_VISIBLE_DEVICES=${GPU_2_UUID} python -u scripts/paired_relation_run.py fit --mode P --seed 17 --lam 1.0` | 0 | 4364.94 |
| fit-P-29-1-1795774114.execution.json | `env CUDA_VISIBLE_DEVICES=${GPU_2_UUID} python -u scripts/paired_relation_run.py fit --mode P --seed 29 --lam 1.0` | 0 | 4456.46 |
| fit-P-43-1-1795782820.execution.json | `env CUDA_VISIBLE_DEVICES=${GPU_2_UUID} python -u scripts/paired_relation_run.py fit --mode P --seed 43 --lam 1.0` | 0 | 4294.59 |
| fit-W-17-0.1-1795764880.execution.json | `env CUDA_VISIBLE_DEVICES=${GPU_1_UUID} python -u scripts/paired_relation_run.py fit --mode W --seed 17 --lam 0.1` | 0 | 4376.13 |
| fit-W-17-1-1795769256.execution.json | `env CUDA_VISIBLE_DEVICES=${GPU_1_UUID} python -u scripts/paired_relation_run.py fit --mode W --seed 17 --lam 1.0` | 0 | 4857.82 |
| fit-W-29-1-1795778533.execution.json | `env CUDA_VISIBLE_DEVICES=${GPU_1_UUID} python -u scripts/paired_relation_run.py fit --mode W --seed 29 --lam 1.0` | 0 | 4314.13 |
| fit-W-43-1-1795782847.execution.json | `env CUDA_VISIBLE_DEVICES=${GPU_1_UUID} python -u scripts/paired_relation_run.py fit --mode W --seed 43 --lam 1.0` | 0 | 4283.42 |
| prepare.execution.json | `PYTHONPATH=scripts python -u -m acoustic_concept.paired_data` | 0 | 未单列 |
| profile.execution.json | `env CUDA_VISIBLE_DEVICES=${GPU_1_UUID} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u scripts/paired_relation_run.py profile` | 0 | 未单列 |
| report-1795790612.execution.json | `python -u scripts/paired_relation_run.py report` | 0 | 6.97 |
| score-audit-0-1795787131.execution.json | `env CUDA_VISIBLE_DEVICES=${GPU_1_UUID} python -u scripts/paired_relation_run.py score --scope audit --shard 0` | 0 | 172.68 |
| score-audit-1-1795787131.execution.json | `env CUDA_VISIBLE_DEVICES=${GPU_2_UUID} python -u scripts/paired_relation_run.py score --scope audit --shard 1` | 0 | 153.16 |
| score-external-0-1795787304.execution.json | `env CUDA_VISIBLE_DEVICES=${GPU_1_UUID} python -u scripts/paired_relation_run.py score --scope external --shard 0` | 0 | 3304.75 |
| score-external-1-1795787304.execution.json | `env CUDA_VISIBLE_DEVICES=${GPU_2_UUID} python -u scripts/paired_relation_run.py score --scope external --shard 1` | 0 | 3303.18 |
| score-report-replay-1795790860.execution.json | `python -u scripts/paired_relation_run.py report` | 0 | 6.20 |
| score-report-replay.execution.json | `python -u scripts/paired_relation_run.py report` | 0 | 6.50 |
