"""Verify saved scores using NumPy and summarize only completed domain evaluations."""

import argparse
import csv
import json
import time

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_curve

from data import COUNTS, DEADLINE, HERE, HIST, PARENT, blocks, observations, put_json
from train import ARMS


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def read(p):
    return json.loads(p.read_text())


def verify(domain, lock):
    data = observations(domain)
    valid = np.isfinite(data["q"]) & np.isfinite(data["margins"]).all(axis=(1, 2))
    m = data["margins"][valid]
    q = data["q"][valid]
    y = data["label"][valid]
    scale = lock["stats"]
    dz = (m[:, :, 1:] - m[:, :, :1]) / scale["rms"]
    x = expit(-m[:, :, 0])
    z = (q - scale["q_mean"]) / scale["q_sd"]
    base = read(PARENT / "R/transfer-locked.json")["gate"]["parameters"]
    g0 = q[:, None] * np.ravel(base["g.weight"]) + base["g.bias"]
    metrics = {r["tag"]: r for r in table(HERE / f"{domain}-metrics.csv")}
    maxerr = 0.0
    with np.load(HERE / f"{domain}-predictions.npz") as f:
        tags = f["tags"].tolist()
        saved = f["scores"]
        np.testing.assert_array_equal(f["ids"], data["ids"][valid])
        np.testing.assert_array_equal(f["label"], y)
        np.testing.assert_array_equal(f["group"], data["group"][valid])
    for j, r in enumerate([None, *lock["models"]]):
        g = g0
        if r:
            pp = r["parameters"]
            offset = np.array(pp["offset"])
            arm = r["arm"]
            g = g0 + offset[:, 0] + z[:, None] * offset[:, 1]
            if arm != "mos":
                u = dz if arm.startswith("signed_") else abs(dz)
                w = np.array(pp["weight"])
                if w.ndim == 2:
                    adjustment = u.reshape(-1, 6) @ w.T
                else:
                    shift = (
                        -1
                        if arm.endswith("wrong_plus")
                        else 1
                        if arm.endswith("wrong_minus")
                        else 0
                    )
                    adjustment = np.einsum("nek,k->ne", np.roll(u, shift, axis=1), w)
                g = g - adjustment
        hidden = expit((x * expit(g)) @ np.array(base["h.weight"]).T)
        expected = expit(hidden @ np.ravel(base["out.weight"]) + base["out.bias"][0])
        scores = saved[:, j]
        maxerr = max(maxerr, float(abs(scores - expected).max()))
        np.testing.assert_allclose(expected, scores, atol=1e-12, rtol=0)
        rec = metrics[tags[j]]
        fpr, tpr, _ = roc_curve(y, -scores, drop_intermediate=False)
        fnr = 100 * (1 - np.interp(0.01, fpr, tpr))
        np.testing.assert_allclose(fnr, float(rec["fnr1"]), atol=1e-10, rtol=0)
        decision = -scores >= float(rec["threshold"])
        assert decision[y == 0].sum() == int(rec["fp"]) and (
            ~decision[y == 1]
        ).sum() == int(rec["fn"])
    put_json(
        HERE / f"{domain}-independent.json",
        dict(
            trials=len(y),
            columns=len(tags),
            max_abs_score_error=maxerr,
            verified=["ids", "labels", "groups", "scores", "FNR@1%", "FP", "FN"],
        ),
    )


def summary(partial=False):
    domains = ("df", "fmfcc", *HIST)
    ready = [d for d in domains if (HERE / f"{d}-independent.json").exists()]
    planned = {
        **COUNTS,
        "inthewild": 31779,
        "asv2019_eval": 71237,
        "asv2021_la": 148176,
    }
    full = len(ready) == len(domains) and all(
        read(HERE / f"{d}-replay.json")["actual"] == planned[d] for d in ready
    )
    if not partial and not ready:
        raise RuntimeError("no finished evaluation")
    lines = ["# 专家响应能否改善连续 MOS-FAD 门控", ""]
    if "df" in ready:
        pairs = table(HERE / "df-paired.csv")
        main = {r["ref"]: r for r in pairs if r["arm"] == "correct"}
        w1, w2 = main["wrong_plus"], main["wrong_minus"]
        support = all(float(r["hi"]) < 0 for r in (w1, w2))
        dfrows = table(HERE / "df-metrics.csv")
        stats = {
            arm: float(
                np.mean(
                    [
                        float(r["official_eer"])
                        for r in dfrows
                        if r["tag"] == arm or r["tag"].rsplit("-", 1)[0] == arm
                    ]
                )
            )
            for arm in ("parent", *ARMS)
        }
        lines.extend(
            [
                f"在 DF 官方 eval 上，原门控 EER 为 {stats['parent']:.4f}%，正确关系三种子均值为 {stats['correct']:.4f}%，自由融合为 {stats['free']:.4f}%。",
                f"正确关系对两个循环错接的 EER 差依次为 {float(w1['official_eer']):+.4f} [{float(w1['lo']):+.4f}, {float(w1['hi']):+.4f}] 和 {float(w2['official_eer']):+.4f} [{float(w2['lo']):+.4f}, {float(w2['hi']):+.4f}] 个百分点。两项预定区间的判据{'达到，支持本数据上专家归属的贡献' if support else '未达到，尚无足够证据归因于专家归属'}。",
                "",
            ]
        )
        for key, label in (
            ("mos", "仅用同一训练数据适配 MOS 门控"),
            ("parent", "原始冻结门控"),
        ):
            r = main[key]
            lines.extend(
                [
                    f"相对{label}，正确关系的 EER 差为 {float(r['official_eer']):+.3f} 个百分点，95% 配对区间 [{float(r['lo']):+.3f}, {float(r['hi']):+.3f}]。",
                    "",
                ]
            )
        if not full:
            lines.extend(["上述数字仅适用于表中的共同有效录音。", ""])
    else:
        lines.extend(
            ["DF 正式评价尚未完成，专家归属的预定主检验未取得可交付结果。", ""]
        )
    decision = (
        read(HERE / "development-decision.json")
        if (HERE / "development-decision.json").is_file()
        else {}
    )
    lines += [
        "## 全量测试",
        "",
        "各列为 EER（%）。DF 采用官方 nearest-DET，其余域采用并列成组的 ROC 插值。各臂先逐种子计分，再取均值。",
        "",
        "| 来源 | 实际 / 计划 | 原门控 | 仅适配 MOS | 自由 | 正确 | 错接 +1 | 错接 +2 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in domains:
        if d not in ready:
            lines.append(f"| {d} | 未完成 / {planned[d]:,} | | | | | | |")
            continue
        rs = table(HERE / f"{d}-metrics.csv")
        k = "official_eer" if d == "df" else "roc_eer"
        vals = [
            np.mean(
                [
                    float(r[k])
                    for r in rs
                    if r["tag"] == a or r["tag"].rsplit("-", 1)[0] == a
                ]
            )
            for a in ("parent", *ARMS)
        ]
        lines.append(
            f"| {d} | {int(rs[0]['actual']):,} / {planned[d]:,} | "
            + " | ".join(f"{i:.4f}" for i in vals)
            + " |"
        )
    if "fmfcc" in ready:
        rs = table(HERE / "fmfcc-paired.csv")
        ds = [
            float(
                next(r for r in rs if r["arm"] == "correct" and r["ref"] == w)[
                    "roc_eer"
                ]
            )
            for w in ("wrong_plus", "wrong_minus")
        ]
        lines += [
            "",
            f"FMFCC-A 整库的正确关系对两个错接的 EER 差为 {ds[0]:+.4f}、{ds[1]:+.4f} 个百分点。逐条标签缺少可用的说话人或派生分组，因此仅作整库点估计。",
        ]
    lines += [
        "",
        "## 固定工作点与低误报区",
        "",
        "各方案使用自己的独立开发校准阈值。表内 FP、FN 是逐种子实际计数的均值，逐种子整数保存在各域 metrics.csv。",
        "",
        "| 域 | 方法 | FNR@1% FPR | 固定 FP / 真 | 固定 FN / 假 |",
        "|---|---|---:|---:|---:|",
    ]
    for d in ready:
        rs = table(HERE / f"{d}-metrics.csv")
        for a in ("parent", "free", "correct"):
            ar = [r for r in rs if r["tag"] == a or r["tag"].rsplit("-", 1)[0] == a]
            mean = lambda k: np.mean([float(r[k]) for r in ar])
            lines.append(
                f"| {d} | {a} | {mean('fnr1'):.3f}% | {mean('fp'):.2f} / {ar[0]['real']} | {mean('fn'):.2f} / {ar[0]['spoof']} |"
            )
    if decision:
        lines += [
            "",
            "## 开发决策",
            "",
            "两个开发面板等权，三种子选定轮的平均 J（%）为 "
            + "，".join(f"{a} {v:.4f}" for a, v in decision["dev_J"].items())
            + "。",
        ]
        if decision["additional"] and "df" in ready:
            p = table(HERE / "df-paired.csv")
            lines += [
                "",
                "已在查看外测前登记并实施一次有符号响应试验。以下为探索性 DF 官方 EER 差，单位为百分点。",
                "",
                "| 正确关系变体 | 对应错接 | 差值 | 95% 配对区间 |",
                "|---|---|---:|---|",
            ]
            for r in p:
                if r["arm"] != "correct" and "wrong" in r["ref"]:
                    lines.append(
                        f"| {r['arm']} | {r['ref']} | {float(r['official_eer']):+.4f} | [{float(r['lo']):+.4f}, {float(r['hi']):+.4f}] |"
                    )
            lines.extend(
                [
                    "",
                    "以下比较固定正确的专家对应，单列响应方向和权重符号约束的影响。数值为三种子平均 EER（%）。",
                    "",
                    "| 来源 | 原绝对差（系数非负） | 绝对差（系数可正可负） | 有符号差（系数可正可负） | 后两者差值 |",
                    "|---|---:|---:|---:|---:|",
                ]
            )
            for d in ready:
                rows = table(HERE / f"{d}-metrics.csv")
                metric = "official_eer" if d == "df" else "roc_eer"
                values = [
                    np.mean(
                        [
                            float(r[metric])
                            for r in rows
                            if r["tag"].rsplit("-", 1)[0] == a
                        ]
                    )
                    for a in ("correct", "abs_freecoef_correct", "signed_correct")
                ]
                lines.append(
                    f"| {d} | {values[0]:.4f} | {values[1]:.4f} | {values[2]:.4f} | {values[2] - values[1]:+.4f} |"
                )
        else:
            lines += ["开发决策记录列明追加试验是否触发。"]
    wall = time.time() - (DEADLINE - 86400)
    lines += [
        "",
        "## 执行与复算",
        "",
        f"本轮状态为 **{'COMPLETE' if full else 'PARTIAL'}**。正式小头已完成 {len(list((HERE / 'fits/models').glob('*.json')))} 个，每个 30 轮。专家与自然度模型的训练次数均为零。开始后经过 {wall / 3600:.2f} 小时。",
        "",
        "DF 官方命令使用从原始 key 保序选出的 eval 行，满足评分程序的 trial 数约束；对完整 eval，原门控同时与上一轮使用原始整库 key 的结果逐条核对。DF 的 95% 区间按官方说话人字段进行 1,000 次同组配对重采样。语者标识反映数据发布方的分组。三个历史域和 DF 均已有研究暴露。WaveFake 训练来源为单个 LJSpeech 说话人，外推具有这一限制。",
        "",
        "逐句分数和受限音频保留在本地。分域指标列出每个种子，以及相应分母、阈值与 FNR。独立 NumPy 重放检查全部已报告分数、固定 FP/FN 和低误报点。[实验协议](PROTOCOL.md) · [实际命令和运行说明](COMMANDS.md)",
    ]
    for d in ready:
        lines.append(
            f"- {d} 的[完整指标]({d}-metrics.csv)、[配对差值]({d}-paired.csv)与[独立复算]({d}-independent.json)"
        )
    if not ready:
        lines += ["", "当前抽取进度按完整观测块统计，预定全量分母保持原值。"]
        for d in ("fit", "dev", "fmfcc", "df"):
            lines.append(
                f"- {d} 已保存 {len(list((HERE / 'parts' / d).glob('*.npz')))} / {len(blocks(d))} 个块。"
            )
    dest = HERE / "REPORT.md"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(dest)
    print("report", "COMPLETE" if full else "PARTIAL", "domains", ready, flush=True)
    return full


def main():
    while time.time() < DEADLINE - 900:
        if (HERE / "locked.json").is_file():
            lock = read(HERE / "locked.json")
            for d in ("df", "fmfcc", *HIST):
                if (HERE / f"{d}-replay.json").is_file() and not (
                    HERE / f"{d}-independent.json"
                ).is_file():
                    verify(d, lock)
                    print("independent", d, flush=True)
            if all(
                (HERE / f"{d}-independent.json").is_file()
                for d in ("df", "fmfcc", *HIST)
            ):
                summary()
                return
        time.sleep(30)
    summary(True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--status-report", action="store_true")
    summary(True) if parser.parse_args().status_report else main()
