#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 evaluate_domain_consistency.py 写出的 JSON（data/domain_consistency_<model>.json）
汇总各模型、各 domain 的「逻辑结果准确率」与「LLM 结果准确率」（点估计 + 95% Wilson CI），输出为 CSV。

默认读取项目根 models.txt，与 evaluate_domain_consistency 的 domain 顺序一致。

用法（输出均为标准逗号分隔 CSV，UTF-8 BOM，便于 Excel 打开）：
  python evaluate/collect_domain_consistency_table.py
  python evaluate/collect_domain_consistency_table.py --output logs/domain_consistency_llm_logic_by_domain.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# 与 evaluate_domain_consistency.DOMAIN_MAPPING 顺序一致；overall 置末
DOMAIN_ORDER: List[str] = [
    "randomisation_process",
    "intended_interventions",
    "missing_outcome_data",
    "measurement_outcome",
    "selection_reported_result",
    "overall",
]


def read_models(path: Path) -> List[str]:
    models: List[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        models.append(line)
    return models


def model_to_dirname(model: str) -> str:
    return model.replace("/", "_").replace("\\", "_")


def format_accuracy_ci(block: Optional[Dict[str, Any]], decimals: int = 4) -> str:
    """logical_accuracy / llm_accuracy 块 -> '0.5974 [0.5585, 0.6352]'"""
    if not block or "accuracy" not in block:
        return ""
    lo, hi = None, None
    ci = block.get("ci_95")
    if isinstance(ci, (list, tuple)) and len(ci) >= 2:
        lo, hi = float(ci[0]), float(ci[1])
    acc = float(block["accuracy"])
    fmt = f"{{:.{decimals}f}}"
    if lo is not None and hi is not None:
        return f"{fmt.format(acc)} [{fmt.format(lo)}, {fmt.format(hi)}]"
    return fmt.format(acc)


def load_evaluation_results(json_path: Path) -> Tuple[Optional[str], Optional[Dict[str, Any]], str]:
    """
    返回 (model_name, evaluation_results 字典, status)。
    status: ok | json_missing | invalid_json | no_evaluation_results
    """
    if not json_path.is_file():
        return None, None, "json_missing"
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None, None, "invalid_json"
    ev = data.get("evaluation_results")
    if not isinstance(ev, dict):
        return data.get("model_name"), None, "no_evaluation_results"
    return data.get("model_name"), ev, "ok"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Collect per-domain logical vs LLM accuracy (with 95%% CI) from domain_consistency JSON files."
    )
    parser.add_argument("--models-file", type=str, default=None, help="模型列表（默认：项目根 models.txt）")
    parser.add_argument("--data-dir", type=str, default=None, help="JSON 所在目录（默认：项目根 data）")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出文件路径，须为 .csv（默认：logs/domain_consistency_llm_logic_by_domain.csv）",
    )
    parser.add_argument(
        "--decimals",
        type=int,
        default=4,
        help="点估计与 CI 的小数位数（默认 4，与 evaluate 日志摘要一致）",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    models_path = Path(args.models_file) if args.models_file else project_root / "models.txt"
    data_dir = Path(args.data_dir) if args.data_dir else project_root / "data"
    out_path = Path(args.output) if args.output else project_root / "logs" / "domain_consistency_llm_logic_by_domain.csv"
    if not out_path.is_absolute():
        out_path = project_root / out_path

    if not models_path.is_file():
        print(f"未找到模型列表: {models_path}")
        return 1

    models = read_models(models_path)
    dec = int(args.decimals)

    fieldnames = [
        "model",
        "domain",
        "total_cases",
        "logical_accuracy_95ci",
        "llm_accuracy_95ci",
        "source_json",
        "status",
    ]
    rows: List[Dict[str, str]] = []

    for model in models:
        safe = model_to_dirname(model)
        json_path = data_dir / f"domain_consistency_{safe}.json"
        try:
            src = str(json_path.relative_to(project_root))
        except ValueError:
            src = str(json_path)

        name_in_json, ev, st = load_evaluation_results(json_path)
        if st != "ok" or ev is None:
            rows.append(
                {
                    "model": model,
                    "domain": "",
                    "total_cases": "",
                    "logical_accuracy_95ci": "",
                    "llm_accuracy_95ci": "",
                    "source_json": src,
                    "status": st,
                }
            )
            continue

        for domain in DOMAIN_ORDER:
            if domain not in ev:
                continue
            block = ev[domain]
            if not isinstance(block, dict):
                continue
            total = block.get("total_cases", "")
            log_acc = format_accuracy_ci(block.get("logical_accuracy"), decimals=dec)
            llm_acc = format_accuracy_ci(block.get("llm_accuracy"), decimals=dec)
            rows.append(
                {
                    "model": model,
                    "domain": domain,
                    "total_cases": str(total) if total != "" else "",
                    "logical_accuracy_95ci": log_acc,
                    "llm_accuracy_95ci": llm_acc,
                    "source_json": src,
                    "status": "ok",
                }
            )
        # 若 JSON 中 model 名与列表不一致，不单独建列；可在后续用 source_json 核对

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {len(rows)} rows -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
