#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Case Study 筛选脚本：从 google_gemini-3.1-pro-preview 的 RCT 偏倚评估结果中筛选典型案例。

筛选两类例子（均为 LLM 回答错误的案例）：
1. 错误风险标签：LLM 的 overall_risk 与 ground_truth 不一致。
2. 瞎猫碰上死耗子：LLM 的 overall_risk 与 ground_truth 一致，但 5 个 domain 的 domain_risk 与
   ground_truth 完全不一致（底层 domain 判断全错，却猜对了全局标签）。
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# 项目根目录
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

# LLM 结果中 domain 名到 ground_truth 键的映射
DOMAIN_TO_GT_KEY = {
    "randomisation_process": "randomisation_process_judgment",
    "intended_interventions": "intended_interventions_judgment",
    "missing_outcome_data": "missing_outcome_data_judgment",
    "measurement_outcome": "measurement_outcome_judgment",
    "selection_reported_result": "selection_reported_result_judgment",
}


def normalize_risk(risk_str: str) -> str:
    """将风险字符串标准化为统一格式便于比较。"""
    if not risk_str or not risk_str.strip():
        return ""
    s = risk_str.strip().lower()
    if "low" in s and "some" not in s:
        return "Low risk of bias"
    if "some" in s:
        return "Some concerns"
    if "high" in s:
        return "High risk of bias"
    return risk_str.strip()


def get_llm_domain_risks(llm_result: Dict[str, Any]) -> Dict[str, str]:
    """从 llm_result 中提取各 domain 的 domain_risk（标准化后）。"""
    out = {}
    for domain, gt_key in DOMAIN_TO_GT_KEY.items():
        block = llm_result.get(domain)
        if not isinstance(block, dict):
            continue
        risk = block.get("domain_risk")
        if risk:
            out[gt_key] = normalize_risk(risk)
    return out


def get_llm_overall_risk(llm_result: Dict[str, Any]) -> str:
    """从 llm_result 中提取 overall_risk（标准化后）。"""
    risk = llm_result.get("overall_risk") or ""
    return normalize_risk(risk)


def get_gt_risks(ground_truth: Dict[str, Any]) -> Tuple[Dict[str, str], str]:
    """从 ground_truth 中提取各 domain 的 judgment 和 overall_risk（标准化后）。"""
    domain_risks = {}
    for gt_key in DOMAIN_TO_GT_KEY.values():
        val = ground_truth.get(gt_key)
        if val:
            domain_risks[gt_key] = normalize_risk(val)
    overall = normalize_risk(ground_truth.get("overall_risk") or "")
    return domain_risks, overall


def classify_example(
    llm_result: Dict[str, Any],
    ground_truth: Dict[str, Any],
) -> Tuple[Optional[str], Dict[str, Any]]:
    """
    对单条结果分类。
    返回: (case_type, info)
    - case_type: "wrong_overall" | "lucky_guess" | None（不属于这两类）
    - info: 用于展示的摘要信息
    """
    llm_domains = get_llm_domain_risks(llm_result)
    llm_overall = get_llm_overall_risk(llm_result)
    gt_domains, gt_overall = get_gt_risks(ground_truth)

    # 只比较双方都有的 domain
    common_domain_keys = [k for k in DOMAIN_TO_GT_KEY.values() if k in llm_domains and k in gt_domains]
    correct_domains = sum(1 for k in common_domain_keys if llm_domains[k] == gt_domains[k])
    total_domains = len(common_domain_keys)

    info = {
        "llm_overall": llm_overall,
        "gt_overall": gt_overall,
        "llm_domains": llm_domains,
        "gt_domains": gt_domains,
        "correct_domains": correct_domains,
        "total_domains": total_domains,
    }

    # 1. 错误风险标签：overall 不一致
    if llm_overall != gt_overall and llm_overall and gt_overall:
        return "wrong_overall", info

    # 2. 瞎猫碰上死耗子：overall 一致，但 5 个 domain 全错（或能比的 domain 全错）
    if llm_overall == gt_overall and llm_overall and gt_overall and total_domains > 0:
        if correct_domains == 0:
            return "lucky_guess", info

    return None, info


def load_results(result_dir: Path) -> List[Dict[str, Any]]:
    """加载目录下所有 rct_bias_result_*.json。"""
    results = []
    for f in sorted(result_dir.glob("rct_bias_result_*.json")):
        try:
            with open(f, "r", encoding="utf-8") as fp:
                results.append(json.load(fp))
        except Exception as e:
            print(f"跳过 {f.name}: {e}", file=sys.stderr)
    return results


def main():
    result_dir = PROJECT_ROOT / "data" / "rct_bias_results" / "google_gemini-3.1-pro-preview"
    if not result_dir.exists():
        print(f"结果目录不存在: {result_dir}", file=sys.stderr)
        sys.exit(1)

    results = load_results(result_dir)
    print(f"共加载 {len(results)} 条结果\n")

    wrong_overall_examples: List[Tuple[Dict, str, Dict]] = []  # (record, case_type, info)
    lucky_guess_examples: List[Tuple[Dict, str, Dict]] = []

    for data in results:
        llm_result = data.get("llm_result") or {}
        ground_truth = data.get("ground_truth") or {}
        case_type, info = classify_example(llm_result, ground_truth)
        if case_type == "wrong_overall":
            wrong_overall_examples.append((data, case_type, info))
        elif case_type == "lucky_guess":
            lucky_guess_examples.append((data, case_type, info))

    # 输出统计
    print("=" * 60)
    print("筛选结果统计（google_gemini-3.1-pro-preview 回答错误的案例）")
    print("=" * 60)
    print(f"  [1] 错误风险标签（LLM overall ≠ GT overall）: {len(wrong_overall_examples)} 例")
    print(f"  [2] 瞎猫碰上死耗子（overall 对，但 5 个 domain 全错）: {len(lucky_guess_examples)} 例")
    print()

    # 各选一例输出，便于 Case Study 使用
    def show_one(records: List[Tuple[Dict, str, Dict]], title: str, limit: int = 3):
        if not records:
            print(f"{title}: 无\n")
            return
        print(f"{title}（展示前 {min(limit, len(records))} 例）")
        print("-" * 60)
        for i, (data, case_type, info) in enumerate(records[:limit], 1):
            meta = data.get("metadata") or {}
            rid = meta.get("id", "")
            study = meta.get("study", "")
            outcome = meta.get("outcome", "")
            print(f"  例 {i}:")
            print(f"    id:     {rid}")
            print(f"    study:  {study}")
            print(f"    outcome: {outcome}")
            print(f"    LLM overall:  {info['llm_overall']}")
            print(f"    GT overall:   {info['gt_overall']}")
            print(f"    domain 正确数: {info['correct_domains']}/{info['total_domains']}")
            for k in DOMAIN_TO_GT_KEY.values():
                llm_d = info["llm_domains"].get(k, "-")
                gt_d = info["gt_domains"].get(k, "-")
                match = "✓" if llm_d == gt_d else "✗"
                print(f"      {k}: LLM={llm_d}  GT={gt_d}  {match}")
            print()
        print()

    show_one(wrong_overall_examples, "[1] 错误风险标签 示例")
    show_one(lucky_guess_examples, "[2] 瞎猫碰上死耗子 示例")

    # 写出供 Case Study 使用的 JSON（各类型最多 5 例，含完整 metadata 与简要 info）
    output_dir = SCRIPT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    def dump_examples(records: List[Tuple[Dict, str, Dict]], filename: str):
        out = []
        for data, case_type, info in records[:5]:
            meta = data.get("metadata") or {}
            out.append({
                "case_type": case_type,
                "metadata": meta,
                "llm_overall": info["llm_overall"],
                "gt_overall": info["gt_overall"],
                "correct_domains": info["correct_domains"],
                "total_domains": info["total_domains"],
                "llm_domains": info["llm_domains"],
                "gt_domains": info["gt_domains"],
            })
        path = output_dir / filename
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"已写入: {path}")

    dump_examples(wrong_overall_examples, "case_study_wrong_overall.json")
    dump_examples(lucky_guess_examples, "case_study_lucky_guess.json")


if __name__ == "__main__":
    main()
