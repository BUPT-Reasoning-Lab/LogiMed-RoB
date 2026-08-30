#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
绘制 Domain Consistency 热力图。

行：10 个模型；列：Domain (LF) 的 D1–D5（RoB 2.0 各域 Logical Fidelity）。
直观凸显「测量与报告选择等某些域是一致性瓶颈」——多模型在 D2/D3/D4/D5 等域偏低。

数据来源：Main Performance on NSLC Metrics 表中 Domain (LF) 列。

用法：
  python evaluate/plot_domain_hot.py
  python evaluate/plot_domain_hot.py --output logs/domain_consistency_heatmap.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

# 蓝橙配色：低值→橙红，高值→蓝
BLUE_ORANGE_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "blue_orange", ["#d6604d", "#f4a582", "#fddbc7", "#92c5de", "#2166ac"], N=256
)

# Domain (LF): Logical Fidelity per RoB 2.0 domain (D1--D5)，与主表一致
# 行顺序：Proprietary 4 个 + Open-weight 6 个
DOMAIN_LF_DATA = [
    # (model_display_name, D1, D2, D3, D4, D5)
    ("GPT 5.1", 80.67, 48.24, 81.15, 95.84, 87.38),
    ("Claude Sonnet 4.5", 88.67, 55.34, 88.03, 85.90, 78.16),
    ("Gemini 3 Flash", 92.96, 50.24, 90.56, 96.96, 88.80),
    ("Gemini 3.1 Pro", 95.13, 58.48, 87.91, 97.47, 99.10),
    ("DeepSeek V3.2", 91.85, 71.73, 72.52, 76.48, 87.38),
    ("Llama 3.3 70B", 90.87, 22.72, 45.76, 63.84, 77.32),
    ("Qwen3 32B", 88.14, 49.28, 40.96, 30.00, 48.48),
    ("Llama 4 Maverick", 92.08, 47.33, 19.03, 72.37, 76.94),
    ("Baichuan M2", 82.88, 41.60, 49.92, 64.74, 45.44),
    ("Baichuan M3", 89.82, 35.26, 84.39, 89.46, 63.86),
]

DOMAIN_LABELS = ["D1", "D2", "D3", "D4", "D5"]


def plot_domain_heatmap(
    output_path: Path,
    title: str = "Domain Consistency (Logical Fidelity by RoB 2.0 Domain)",
    figsize: tuple[float, float] = (7, 5),
    dpi: int = 150,
    vmin: float = 15,
    vmax: float = 100,
    annot_fontsize: float = 9,
) -> None:
    models = [row[0] for row in DOMAIN_LF_DATA]
    data = np.array([row[1:6] for row in DOMAIN_LF_DATA])  # (10, 5)
    n_rows, n_cols = data.shape

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    # 热力图：行=模型，列=D1..D5；蓝橙配色，低值偏蓝、高值偏橙
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    im = ax.imshow(data, cmap=BLUE_ORANGE_CMAP, norm=norm, aspect="auto")

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(DOMAIN_LABELS)
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(models)
    ax.set_xlabel("Domain (RoB 2.0)")
    ax.set_ylabel("Model")

    # 网格线分隔格子
    for i in range(n_rows + 1):
        ax.axhline(i - 0.5, color="gray", linewidth=0.5)
    for j in range(n_cols + 1):
        ax.axvline(j - 0.5, color="gray", linewidth=0.5)

    # 格子内数值标注：两端（橙红/蓝）偏深用白字，中间偏浅用黑字
    for i in range(n_rows):
        for j in range(n_cols):
            val = data[i, j]
            nval = (val - vmin) / (vmax - vmin)
            text_color = "black" if 0.35 <= nval <= 0.75 else "white"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=annot_fontsize, color=text_color)

    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Logical Fidelity (%)", fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=dpi)
    plt.close()
    print(f"Saved: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Domain Consistency heatmap (D1–D5 LF).")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "logs" / "domain_consistency_heatmap.png",
        help="Output figure path",
    )
    parser.add_argument("--title", type=str, default=None, help="Figure title (default: Domain Consistency ...)")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    title = args.title or "Domain Consistency (Logical Fidelity by RoB 2.0 Domain)"
    plot_domain_heatmap(args.output, title=title)


if __name__ == "__main__":
    main()
