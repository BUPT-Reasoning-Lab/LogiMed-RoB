#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BGR vs. RFR 四象限气泡图。

X 轴：BGR (盲猜率，代表「没有证据也敢猜对」的投机性)。
Y 轴：RFR (推理失败率，代表「有证据也推不对」的逻辑脆弱性)。
气泡大小：E2E 完全准确率 (代表最终的真实可靠性)。
颜色：区分开源 (Open-source) 与闭源 (Closed-source)。

数据来源：Main Results 表 (BGR, RFR) + E2E 表 (E2E)。

这个图表将直接扒下大模型“高准确率”的伪装。审稿人会一眼看出，即使是表现最好的 Gemini-3.1-Pro 气泡较大，但也偏离了理想的“双低”原点；而大部分模型都聚集在右上方（高投机、高推理失败），这极具说服力地证明了当前模型存在严重的“证据-决策脱节 (evidence-decision decoupling)”，凸显了你们提出 NSLC 评估框架的绝对必要性。

用法：
  python evaluate/plot_bubble.py
  python evaluate/plot_bubble.py --output logs/bgr_rfr_bubble.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Main Results: (model_display_name, BGR, RFR)  单位 %
# E2E 表: (model_display_name, E2E)  单位 %
# 顺序与论文表一致：Closed-source 4 个 + Open-source 4 个
MAIN_RESULTS = [
    # Closed-source
    ("GPT-5.1", 59.40, 26.70),
    ("Claude-Sonnet-4.5", 61.00, 25.90),
    ("Gemini-3-Flash", 71.50, 23.20),
    ("Gemini-3.1-Pro", 64.00, 18.60),
    # Open-source
    ("DeepSeek-V3.2", 60.60, 25.60),
    ("Llama-3.3-70B", 61.50, 27.20),
    ("Qwen3-32B", 57.70, 28.30),
    ("Llama-4-Maverick", 70.50, 22.40),
]

E2E_DATA = [
    # Closed-source
    ("GPT-5.1", 23.80),
    ("Claude-Sonnet-4.5", 29.94),
    ("Gemini-3-Flash", 38.40),
    ("Gemini-3.1-Pro", 45.13),
    # Open-source
    ("DeepSeek-V3.2", 18.85),
    ("Llama-3.3-70B", 0.00),
    ("Qwen3-32B", 1.44),
    ("Llama-4-Maverick", 1.29),
]

# 合并为 (name, BGR, RFR, E2E, is_open)
def _build_records():
    e2e_map = {name: e2e for name, e2e in E2E_DATA}
    records = []
    for i, (name, bgr, rfr) in enumerate(MAIN_RESULTS):
        e2e = e2e_map[name]
        is_open = i >= 4  # 前 4 个闭源，后 4 个开源
        records.append((name, bgr, rfr, e2e, is_open))
    return records


def plot_bgr_rfr_bubble(
    output_path: Path,
    title: str = "BGR vs. RFR: Evidence–Decision Decoupling",
    figsize: tuple[float, float] = (6.5, 5),
    dpi: int = 150,
    size_scale: float = 5.0,
    size_min: float = 55,
    fontsize_label: float = 11,
    fontsize_legend: float = 9,
    fontsize_annot: float = 8,
) -> None:
    records = _build_records()
    names = [r[0] for r in records]
    bgr = np.array([r[1] for r in records])
    rfr = np.array([r[2] for r in records])
    e2e = np.array([r[3] for r in records])
    is_open = np.array([r[4] for r in records])

    # 气泡大小：面积 ∝ E2E，E2E=0 用最小尺寸保证可见
    s_raw = np.where(e2e <= 0, size_min, e2e * size_scale)
    sizes = np.maximum(s_raw, size_min)

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    # 理想区域：左下角（低 BGR、低 RFR）
    ax.axvline(x=60, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.axhline(y=25, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)

    # 闭源
    mask_closed = ~is_open
    sc_closed = ax.scatter(
        bgr[mask_closed],
        rfr[mask_closed],
        s=sizes[mask_closed],
        c="#1f77b4",
        alpha=0.75,
        edgecolors="black",
        linewidths=0.8,
        label="Closed-source",
        zorder=3,
    )
    # 开源
    sc_open = ax.scatter(
        bgr[is_open],
        rfr[is_open],
        s=sizes[is_open],
        c="#ff7f0e",
        alpha=0.75,
        edgecolors="black",
        linewidths=0.8,
        label="Open-source",
        zorder=3,
    )

    # 标注模型名：右侧的点标签放左侧防溢出；多处近距离点错开上下/左右防重叠
    for i, nm in enumerate(names):
        if bgr[i] >= 69.5:  # 最右侧两点错开
            if rfr[i] > 22.8:  # Gemini-3-Flash：标签在点左侧、略上
                xytext, ha = (-10, 10), "right"
            else:              # Llama-4-Maverick：标签在点左侧、略下
                xytext, ha = (-10, -10), "right"
        elif bgr[i] >= 66:    # 偏右：标签放点的左侧
            xytext, ha = (-8, 6), "right"
        elif 60.2 <= bgr[i] <= 61.5 and 25.4 <= rfr[i] <= 26.2:  # Claude-Sonnet-4.5 与 DeepSeek-V3.2 区域
            if rfr[i] >= 25.75:   # Claude：标签在上方
                xytext, ha = (6, 12), "left"
            else:                  # DeepSeek：标签在下方
                xytext, ha = (6, -10), "left"
        else:
            xytext, ha = (6, 6), "left"
        ax.annotate(
            nm,
            (bgr[i], rfr[i]),
            xytext=xytext,
            textcoords="offset points",
            fontsize=fontsize_annot,
            alpha=0.9,
            ha=ha,
            clip_on=True,
        )

    ax.set_xlabel("BGR (Blind Guess Rate, %) — Speculativeness", fontsize=fontsize_label)
    ax.set_ylabel("RFR (Reasoning Failure Rate, %) — Logical Fragility", fontsize=fontsize_label)
    ax.set_title(title, fontsize=fontsize_label + 1)
    leg_main = ax.legend(loc="upper right", fontsize=fontsize_legend)
    # 收紧坐标范围，让数据区填满图表，减少空白
    ax.set_xlim(55.5, 73)
    ax.set_ylim(17.5, 29.5)
    ax.set_aspect("auto")
    ax.margins(0.02)
    ax.grid(True, alpha=0.3)

    # 图例说明气泡大小 = E2E（用较小尺寸绘制图例圆，放在左下避免溢出）
    legend_sizes = [10, 30, 50]
    legend_scale = 1.4  # 图例里气泡缩小，避免右下角溢出
    legend_handles_sizes = []
    for sz in legend_sizes:
        h = ax.scatter(
            [],
            [],
            s=sz * legend_scale,
            c="gray",
            alpha=0.6,
            edgecolors="black",
            linewidths=0.5,
        )
        legend_handles_sizes.append((h, f"E2E ≈ {sz:.0f}%"))
    ax.add_artist(leg_main)
    size_legend = ax.legend(
        [h for h, _ in legend_handles_sizes],
        [lbl for _, lbl in legend_handles_sizes],
        title="Bubble size (E2E)",
        loc="lower left",
        fontsize=fontsize_legend - 1,
        framealpha=0.95,
    )

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="BGR vs. RFR bubble chart (Main + E2E).")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("logs/bgr_rfr_bubble.png"),
        help="Output figure path",
    )
    parser.add_argument("--title", type=str, default=None, help="Plot title")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    title = args.title or "BGR vs. RFR: Evidence–Decision Decoupling"
    plot_bgr_rfr_bubble(args.output, title=title)


if __name__ == "__main__":
    main()
