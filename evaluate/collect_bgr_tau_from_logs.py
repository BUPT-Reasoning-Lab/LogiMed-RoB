#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 evaluate_evidence_result 的日志中提取指定 τ 下的 BGR（条件）与 new_BGR（联合）及 Wilson 置信区间，
按 models.txt 汇总为 CSV。

输出列为：model, tau, bgr_conditional（如 0.577 [0.537, 0.617]）, new_bgr_joint（同上）, log_file。

用法：
  python evaluate/collect_bgr_tau_from_logs.py
  python evaluate/collect_bgr_tau_from_logs.py --tau 0.8 --mode default --output logs/bgr_newbgr_tau080.csv
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Dict, List, Optional


def read_models(path: Path) -> List[str]:
    models: List[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        models.append(line)
    return models


def model_to_safe_name(model: str) -> str:
    return model.replace("/", "_").replace("\\", "_")


def parse_tau_line(text: str, tau: float) -> Optional[Dict[str, str]]:
    """
    从「详细置信区间」行解析盲猜率对比。
    例：τ=0.8: 盲猜率对比: BGR(条件)=0.577 [0.537, 0.617] (n_low=589)  ||  new_BGR(联合)=0.324 [0.297, 0.353] (n_total=1048, low_correct=340) |
    """
    for line in text.splitlines():
        if "盲猜率对比" not in line or "BGR(条件)" not in line:
            continue
        m_tau = re.search(r"τ=(\d+\.?\d*):", line)
        if not m_tau:
            continue
        if abs(float(m_tau.group(1)) - tau) > 1e-6:
            continue

        m = re.search(
            r"BGR\(条件\)=(N/A|[\d.]+)(?:\s*\[([\d.]+),\s*([\d.]+)\])?\s*\(n_low=(\d+)\)\s*"
            r"\|\|\s*"
            r"new_BGR\(联合\)=([\d.]+)\s*\[([\d.]+),\s*([\d.]+)\]\s*"
            r"\(n_total=(\d+),\s*low_correct=(\d+)\)",
            line,
        )
        if not m:
            continue
        bg_val, bg_lo, bg_hi, n_low, nb_val, nb_lo, nb_hi, n_total, low_correct = m.groups()
        return {
            "bgr_point": bg_val,
            "bgr_ci_low": "" if bg_lo is None else bg_lo,
            "bgr_ci_high": "" if bg_hi is None else bg_hi,
            "n_low": n_low,
            "new_bgr_point": nb_val,
            "new_bgr_ci_low": nb_lo,
            "new_bgr_ci_high": nb_hi,
            "n_total": n_total,
            "low_correct": low_correct,
        }
    return None


def format_rate_ci(point: str, lo: str, hi: str, *, decimals: int = 3) -> str:
    """例如 0.814 [0.776, 0.846]；无区间时只返回点估计或 N/A。"""
    if point == "N/A":
        return "N/A"
    if not lo or not hi:
        return point
    try:
        p, a, b = float(point), float(lo), float(hi)
        fmt = f"{{:.{decimals}f}}"
        return f"{fmt.format(p)} [{fmt.format(a)}, {fmt.format(b)}]"
    except ValueError:
        return f"{point} [{lo}, {hi}]"


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect BGR / new_BGR at fixed τ from evaluate_evidence_result logs.")
    parser.add_argument("--models-file", type=str, default=None, help="模型列表（默认：项目根 models.txt）")
    parser.add_argument("--logs-dir", type=str, default=None, help="日志目录（默认：项目根 logs）")
    parser.add_argument("--mode", type=str, default="default", help="与 auto_evaluate.sh 一致的模式后缀（默认 default）")
    parser.add_argument("--tau", type=float, default=0.8, help="阈值 τ（默认 0.8）")
    parser.add_argument("--output", type=str, default=None, help="输出 CSV 路径（默认 logs/bgr_newbgr_tau{tau}.csv）")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    models_path = Path(args.models_file) if args.models_file else project_root / "models.txt"
    logs_dir = Path(args.logs_dir) if args.logs_dir else project_root / "logs"
    tau = float(args.tau)
    tau_tag = f"{tau:g}".replace(".", "p") if tau != int(tau) else str(int(tau))
    out_path = Path(args.output) if args.output else logs_dir / f"bgr_newbgr_tau{tau_tag}.csv"
    if not out_path.is_absolute():
        out_path = project_root / out_path

    if not models_path.is_file():
        print(f"未找到模型列表: {models_path}")
        return 1

    models = read_models(models_path)
    script_basename = "evaluate_evidence_result"

    rows: List[Dict[str, str]] = []
    for model in models:
        safe = model_to_safe_name(model)
        log_file = logs_dir / f"evaluate_{script_basename}_{safe}_{args.mode}.log"
        try:
            log_rel = str(log_file.relative_to(project_root))
        except ValueError:
            log_rel = str(log_file)
        row: Dict[str, str] = {
            "model": model,
            "tau": f"{tau:g}" if tau != int(tau) else str(int(tau)),
            "bgr_conditional": "",
            "new_bgr_joint": "",
            "log_file": log_rel,
        }
        if not log_file.is_file():
            rows.append(row)
            continue
        text = log_file.read_text(encoding="utf-8", errors="replace")
        parsed = parse_tau_line(text, tau)
        if not parsed:
            rows.append(row)
            continue
        row["bgr_conditional"] = format_rate_ci(
            parsed["bgr_point"], parsed["bgr_ci_low"], parsed["bgr_ci_high"]
        )
        row["new_bgr_joint"] = format_rate_ci(
            parsed["new_bgr_point"], parsed["new_bgr_ci_low"], parsed["new_bgr_ci_high"]
        )
        rows.append(row)

    fieldnames = ["model", "tau", "bgr_conditional", "new_bgr_joint", "log_file"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})

    print(f"Wrote {len(rows)} rows -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
