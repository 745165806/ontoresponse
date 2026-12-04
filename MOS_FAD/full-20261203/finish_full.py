"""Evaluate each complete domain once its saved inference blocks are available."""

import argparse
import csv
import shlex
import subprocess
import sys
import time

from common_full import DOMAIN, OUT


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def report():
    lines = [
        "# MOS-FAD 完整清单复测",
        "",
        "S 的问题是按探针家族约束 MOS 门控能否改善排序。D−C 比较正确分组与自由门控，D−E 比较正确与错置分组，D−A 比较结构门控与固定 SSL+AASIST。下表为两个训练关联组、三个固定种子的均值；差值为 EER 百分点，负值表示 D 的 EER 较低。区间按说话人配对重采样。",
        "",
        "| S 域 | 已评价 / 计划 | A | B | C | D | E | D−C [95%] | D−E [95%] | D−A [95%] |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for domain in list(DOMAIN)[:-1]:
        f = OUT / f"{domain}-paired.csv"
        if not f.exists():
            lines.append(
                f"| {domain} | 等待完整评分 / {DOMAIN[domain]:,} | | | | | | | | |"
            )
            continue
        tags = [
            r
            for r in read(OUT / f"{domain}-arms.csv")
            if r["metric"] == "eer_pct" and r["size"] == "2"
        ]
        pairs = [r for r in read(f) if r["metric"] == "eer_pct" and r["size"] == "2"]
        vals = [f"{float(r['value']):.3f}%" for r in tags]
        vals += [
            f"{float(r['value']):+.3f} [{float(r['lo']):+.3f}, {float(r['hi']):+.3f}]"
            for r in pairs
        ]
        lines.append(
            f"| {domain} | {int(tags[0]['n']):,} / {DOMAIN[domain]:,} | "
            + " | ".join(vals)
            + " |"
        )
    if all((OUT / f"{d}-paired.csv").exists() for d in ("inthewild", "asv2019_eval", "asv2021_la")):
        lines += [
            "",
            "三个完整域合计 251,192 条，每域分别计分。正确分组在两个 LA 域的排序优于自由门控，但两个 LA 域的错分组 EER 又更低；在预定主域 In-the-Wild，D−C 与 D−E 的区间均跨零。固定 SSL+AASIST 在三个域的 EER 均低于 D。在现有锁定模型与这些历史域上，数据未支持探针家族分组带来独有收益。",
            "",
            "在 In-the-Wild 的目标 ROC 上，1% FPR 处 D 的三种子平均漏报率为 98.93%，A 为 39.59%。另按各自锁定的开发阈值判决，D 相对 A 的平衡错误率增加 3.16 个百分点，95% 配对区间为 [1.35, 5.99]。",
        ]
    lines += [
        "",
        "A 是冻结 SSL+AASIST，B 是静态融合，C 是自由门控，D 是正确分组，E 是错分组。每个域的逐种子 EER、低误报区漏报、锁定阈值的 FP/FN 以及相对 A 纠正与新增的错误见该域的 metrics.csv。arms.csv 与 paired.csv 给出两种训练规模的区间。所有域均有历史开发或复测曝光。",
        "",
        "## 三专家迁移与论文原值",
        "",
        "论文采用京都 MOS 和七个检测器。项目迁移实现采用 NISQA-TTS 和三个已有检测器，两者采用的预测器、分数分布与训练样本不同。迁移头在旧实验过滤后的 63 条训练、226 条开发录音上拟合和选择。原文未公开逐条计分 ID。pure 仅使用三专家分数，concat 拼接 MOS，gate 用 MOS 连续调节专家权重，hard 在 gate 输出上增加 MOS 硬判。",
        "",
        "| 模型 | 论文表 3 | DF eval 官方 DET | DF eval 并列分组 ROC | 611,829 全库存 ROC |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    df = OUT / "df-metrics.csv"
    final_df = (OUT / "df-final/df-replay.json").is_file()
    if final_df:
        df = OUT / "df-final/df-metrics.csv"
    r_rows = read(df) if df.exists() else []
    bykey = {(r["phase"], r["arm"]): r for r in r_rows}
    for tag, published in zip(
        ["pure", "concat", "gate", "hard"], [21.10, 31.60, 16.61, 13.51]
    ):
        if not r_rows:
            lines.append(f"| {tag} | {published:.2f}% | 待完成 | | |")
            continue
        r, a = bykey["eval", tag], bykey["all", tag]
        lines.append(
            f"| {tag} | {published:.2f}% | {float(r['official_det_pct']):.3f}% ({r['actual']}/{r['planned']}) | {float(r['roc_eer_pct']):.3f}% | {float(a['roc_eer_pct']):.3f}% ({a['actual']}/{a['planned']}) |"
        )
    if final_df:
        g = bykey["eval", "gate"]
        h = bykey["eval", "hard"]
        lines += [
            "",
            f"官方 eval 的 {int(g['real']):,} 条真语音和 {int(g['spoof']):,} 条伪造语音均已计分。在这四个锁定方案中，连续 MOS 门控的 EER 最低。加上 <2.5 和 >4.0 的硬判后，EER 增加 {float(h['official_det_pct']) - float(g['official_det_pct']):.3f} 个百分点，FNR@1% FPR 从 {float(g['roc_fnr1_pct']):.2f}% 增至 {float(h['roc_fnr1_pct']):.2f}%。这些数值来自项目三专家迁移系统。京都原版缺少可验证的完整权重。",
            "",
            "首轮 DF 严格解码器拒绝了 DF_E_2101080。原件包含七个连续的 4,096 采样点音频帧，帧校验均通过，容器的整体校验信息存在不一致。用 SoX 解码本地原件所得的 28,672 个单声道 16 kHz 整数采样点，与公开镜像的同 ID 录音逐点相等。将原件解码得到的 PCM 交给原冻结模型，只补算该条。其余 611,828 条的逐句预测与首轮逐项相同。可分别查阅[首轮指标](df-metrics.csv)、[恢复记录](df-final/recovery.json)、[最终指标](df-final/df-metrics.csv)、[官方命令及退出码](df-final/df-official-cli.json)和[最终逐句预测](df-final/df-predictions.npz)。",
        ]
    lines += [
        "",
        "DF 的 progress、hidden、eval 分别计分。真实概率为 0 或 1 的集中并列可使官方 nearest-DET 与并列整组插值 ROC 产生差异。硬规则结果保留两种口径。R 迁移头未锁定用于 FP/FN 的开发判决阈值。",
        "",
        "## 实现和复算",
        "",
        "诊断输入为整句音频上预测的自然度。原始 MOS、逐条真实向融合分数、标签、清单内 ID、说话人及阶段保存在各域 predictions.npz；按录音 ID 核对后，官方 DF 评价输入为两列文本。各域 replay.json 记录共同分母和与旧面板重叠样本的最大数值偏差。单专家全量分数汇总见 [single-experts.csv](single-experts.csv)。",
        "",
        "[运行命令](COMMANDS.md) · [模型与数据协议](PROTOCOL.md) · [MOS 工具来源](TOOLS.md)",
    ]
    dest = OUT / "REPORT.md"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(dest)


def run(script, domain):
    cmd = [sys.executable, str(OUT / script), domain]
    with (OUT / "logs" / f"{domain}-evaluate.log").open("a") as log:
        print(shlex.join(cmd), file=log, flush=True)
        code = subprocess.run(cmd, stdout=log, stderr=log).returncode
        print("exit", code, file=log, flush=True)
    if code:
        raise RuntimeError(f"{script} {domain}: exit {code}")


def main(watch):
    report()
    pending = list(DOMAIN)
    while pending:
        for domain in pending.copy():
            inputs = OUT / "inputs" / domain
            parts = OUT / "parts" / domain
            planned = {p.name for p in inputs.glob("*.npz")}
            if not planned or planned != {p.name for p in parts.glob("*.npz")}:
                continue
            if not (OUT / f"{domain}-replay.json").exists():
                run("evaluate_full.py", domain)
            if domain != "df" and not (OUT / f"{domain}-paired.csv").exists():
                run("intervals.py", domain)
            report()
            pending.remove(domain)
            print("verified", domain, flush=True)
        if not watch or not pending:
            break
        time.sleep(45)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--watch", action="store_true")
    main(p.parse_args().watch)
