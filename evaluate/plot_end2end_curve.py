#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
绘制端到端误差累计效应曲线图。

展示单步判断（Atomic/Domain Overall）与完全正确率（Atomic/Domain 严格全对）的对比，
凸显多步推理下误差累计导致整体完全正确率极速下滑。

用法：
  python evaluate/plot_end2end_curve.py
  python evaluate/plot_end2end_curve.py --output logs/end2end_error_compounding.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# 单步判断准确率：仅使用 Atomic Overall、Domain Overall（与主表一致）
# 表1：Main Performance on NSLC Metrics
STEPWISE_DATA = [
    # (model_display_name, Atomic Overall, Domain Overall)
    ("GPT-5.1", 98.34, 78.65),
    ("Claude-Sonnet-4.5", 97.20, 79.22),
    ("Gemini-3-Flash", 98.85, 83.90),
    ("Gemini-3.1-Pro", 98.88, 87.61),
    ("DeepSeek-V3.2", 92.01, 79.99),
    ("Llama-3.3-70B", 68.18, 60.10),
    ("Qwen3-32B", 80.83, 51.39),
    ("Llama-4-Maverick", 73.00, 61.54),
]

# 完全正确率：Atomic、Domain 与上表对应，凸显误差累计导致的下滑
# 表2：Complete Correctness Rates
COMPLETE_DATA = [
    # (Atomic, Domain) 与 STEPWISE_DATA 同序对应
    (84.03, 28.12),   # GPT-5.1
    (77.35, 31.72),   # Claude-Sonnet-4.5
    (90.56, 38.88),   # Gemini-3-Flash
    (88.99, 46.75),   # Gemini-3.1-Pro
    (41.69, 37.06),   # DeepSeek-V3.2
    (0.00, 5.59),     # Llama-3.3-70B
    (8.80, 3.04),     # Qwen3-32B
    (2.10, 4.03),     # Llama-4-Maverick
]


def plot_end2end_curve(
    output_path: Path,
    title: str = "Error Compounding: Step-wise vs. Complete Correctness",
    sort_by_stepwise: bool = True,
) -> None:
    # 按单步整体表现降序：好模型在 x 轴左侧，从左到右整体呈降序
    rows = list(zip(STEPWISE_DATA, COMPLETE_DATA))
    if sort_by_stepwise:
        # 用 Atomic Overall + Domain Overall 综合分降序，保证整体一条龙降序
        rows = sorted(rows, key=lambda t: (t[0][1] + t[0][2], t[0][1], t[0][2]), reverse=True)

    models = [r[0][0] for r in rows]
    step_atomic = np.array([r[0][1] for r in rows])
    step_domain = np.array([r[0][2] for r in rows])
    comp_atomic = np.array([r[1][0] for r in rows])
    comp_domain = np.array([r[1][1] for r in rows])

    x = np.arange(len(models))

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_ylim(0, 105)
    ax.set_ylabel("Performance (%)", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=25, ha="right", fontsize=13)
    ax.set_xlabel("")  # 不显示 "Model"，只保留模型名称
    ax.tick_params(axis="y", labelsize=13)
    ax.tick_params(axis="x", labelsize=13)

    # 单步：较高，实线 + 圆点（增大标记）
    ax.plot(
        x, step_atomic,
        "o-", color="C0", linewidth=2, markersize=12,
        label="Atomic (Step-wise)",
    )
    ax.plot(
        x, step_domain,
        "s-", color="C1", linewidth=2, markersize=12,
        label="Domain (Step-wise)",
    )
    # 完全正确：明显下滑，虚线 + 三角（增大标记）
    ax.plot(
        x, comp_atomic,
        color="C0", linewidth=2, markersize=12, linestyle="--", marker="^", alpha=0.9,
        label="Atomic (Complete)",
    )
    ax.plot(
        x, comp_domain,
        color="C1", linewidth=2, markersize=12, linestyle="--", marker="v", alpha=0.9,
        label="Domain (Complete)",
    )

    ax.legend(loc="upper right", fontsize=12, ncol=2)
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_title(title, fontsize=14)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {output_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot end-to-end error compounding curve (step-wise vs complete correctness).")
    parser.add_argument("--output", type=str, default=None, help="Output image path (default: logs/end2end_error_compounding.png)")
    parser.add_argument("--title", type=str, default=None, help="Plot title")
    parser.add_argument("--no-sort", action="store_true", help="Keep original table order (no sort by step-wise)")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    logs_dir = project_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    out_path = Path(args.output) if args.output else logs_dir / "end2end_error_compounding.png"
    if not out_path.is_absolute():
        out_path = project_root / out_path

    title = args.title or "Error Compounding: Step-wise vs. Complete Correctness"
    plot_end2end_curve(out_path, title=title, sort_by_stepwise=not args.no_sort)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
