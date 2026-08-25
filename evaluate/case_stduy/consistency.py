#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Case Study：从 RCT 偏倚评估结果中挑选违反三种一致性的样例。

一致性定义与计算方式与以下脚本一致：
- 原子一致性：evaluate/evaluate_atomic_consistency.py（If-Then 前置条件判断是否正确）
- Domain 一致性：evaluate/evaluate_domain_consistency.py（LLM domain_risk 与逻辑推理 domain_risk 是否一致）
- 聚合一致性：evaluate/evaluate_aggregation_consistency.py（LLM overall_risk 与规则推理 overall_risk 是否一致）

数据来源：
- 主数据：data/rct_bias_results/{model_dir}/rct_bias_result_*.json（与上述三个评估脚本相同）
- 可选：通过 --ssr-dir 指定 data/ssr_evidence_results/google_gemini-3.1-pro-preview，
  仅保留在该目录下存在 ssr_evidence_result_{id}.json 的 record_id，实现“从 ssr 对应样本中”挑选
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# 项目根目录
SCRIPT_DIR = Path(__file__).resolve().parent
EVALUATE_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = EVALUATE_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

# 从评估脚本复用逻辑与常量（避免导入 evaluate_aggregation_consistency 以绕过 sklearn 依赖）
from evaluate.evaluate_atomic_consistency import (
    ATOMIC_CONSISTENCY_RULES,
    check_precondition,
    fill_missing_ids,
    get_answer_by_id,
)
from evaluate.evaluate_domain_consistency import DOMAIN_MAPPING, string_to_rct_risk
from loguru import logger

# 聚合一致性：仅依赖 bias_assessment，与 evaluate_aggregation_consistency 逻辑一致
from bias_assessment.evidence_entity import RCTRisk
from bias_assessment.rct_bias_assessment_copy import (
    _overall_risk_assessment,
    _string_to_rct_risk,
)

AGGREGATION_DOMAIN_KEY_MAPPING = {
    "randomisation_process": "randomization_process_question",
    "intended_interventions": "intended_intervention",
    "missing_outcome_data": "missing_outcome",
    "measurement_outcome": "measurement_of_the_outcome",
    "selection_reported_result": "selection_of_the_reported_result",
}


def _convert_result_domain_keys_to_standard(llm_result: Dict[str, Any]) -> Dict[str, Any]:
    """将结果中的 domain key 转为 _overall_risk_assessment 所需格式。"""
    standard_result = {}
    for result_key, standard_key in AGGREGATION_DOMAIN_KEY_MAPPING.items():
        if result_key not in llm_result:
            continue
        domain_data = llm_result[result_key]
        domain_risk_str = domain_data.get("domain_risk")
        if not domain_risk_str:
            continue
        try:
            domain_risk = _string_to_rct_risk(domain_risk_str)
            standard_result[standard_key] = {"judgement": domain_risk}
        except ValueError:
            continue
    return standard_result


def compute_rule_based_overall_risk(llm_result: Dict[str, Any]) -> Optional[RCTRisk]:
    """根据各 domain_risk 规则聚合得到 overall_risk。"""
    try:
        standard_result = _convert_result_domain_keys_to_standard(llm_result)
        return _overall_risk_assessment(standard_result)
    except Exception:
        return None


def get_llm_overall_risk(result: Dict[str, Any]) -> Optional[RCTRisk]:
    """从单条 result 中取出 LLM 的 overall_risk。"""
    llm_result = result.get("llm_result", {})
    overall_risk_str = llm_result.get("overall_risk") or result.get("overall_risk_judgement")
    if not overall_risk_str:
        return None
    try:
        return _string_to_rct_risk(overall_risk_str)
    except ValueError:
        return None


def load_rct_result_files(result_dir: Path) -> List[Dict[str, Any]]:
    """加载目录下所有 rct_bias_result_*.json。"""
    results = []
    for f in sorted(result_dir.glob("rct_bias_result_*.json")):
        try:
            with open(f, "r", encoding="utf-8") as fp:
                results.append(json.load(fp))
        except Exception as e:
            logger.warning(f"跳过 {f.name}: {e}")
    return results


def get_record_ids_in_ssr_dir(ssr_dir: Path) -> Set[str]:
    """返回在 ssr_dir 下存在 ssr_evidence_result_{id}.json 的 record_id 集合。"""
    ids = set()
    for f in ssr_dir.glob("ssr_evidence_result_*.json"):
        # 文件名格式: ssr_evidence_result_{id}.json
        name = f.stem
        if name.startswith("ssr_evidence_result_"):
            rid = name[len("ssr_evidence_result_"):]
            ids.add(rid)
    return ids


def collect_atomic_violations(
    results: List[Dict[str, Any]],
    record_id_filter: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """
    收集违反原子一致性的样例。
    规则：前置条件不满足应输出 NA，前置条件满足应输出非 NA，否则为违反。
    """
    violations = []
    for result in results:
        metadata = result.get("metadata", {})
        record_id = metadata.get("id", "unknown")
        if record_id_filter is not None and record_id not in record_id_filter:
            continue
        llm_result = result.get("llm_result", {})

        for domain_key, rules in ATOMIC_CONSISTENCY_RULES.items():
            if not rules:
                continue
            domain_data = llm_result.get(domain_key, {})
            signaling_questions = domain_data.get("signaling_questions", [])
            if not signaling_questions:
                continue

            filled = fill_missing_ids(signaling_questions, domain_key)
            for question_id, rule in rules.items():
                precondition = rule["precondition"]
                condition = rule["condition"]
                logic = rule.get("logic", "OR")

                missing_pre = [
                    pre_id
                    for pre_id in precondition
                    if get_answer_by_id(filled, pre_id) is None
                ]
                if missing_pre:
                    violations.append({
                        "record_id": record_id,
                        "consistency_type": "atomic",
                        "domain": domain_key,
                        "question_id": question_id,
                        "reason": f"缺少前置问题答案: {missing_pre}",
                        "precondition": precondition,
                        "condition": condition,
                        "current_answer": None,
                        "precondition_satisfied": False,
                    })
                    continue

                pre_satisfied, _ = check_precondition(
                    filled, precondition, condition, logic,
                    record_id=record_id, current_question_id=question_id, domain_key=domain_key
                )
                current_answer = get_answer_by_id(filled, question_id)
                if current_answer is None:
                    violations.append({
                        "record_id": record_id,
                        "consistency_type": "atomic",
                        "domain": domain_key,
                        "question_id": question_id,
                        "reason": "缺少当前问题答案",
                        "precondition": precondition,
                        "condition": condition,
                        "current_answer": None,
                        "precondition_satisfied": pre_satisfied,
                    })
                    continue

                # 正确：前置不满足 -> NA；前置满足 -> 非 NA
                correct = (not pre_satisfied and current_answer == "NA") or (
                    pre_satisfied and current_answer != "NA"
                )
                if not correct:
                    violations.append({
                        "record_id": record_id,
                        "consistency_type": "atomic",
                        "domain": domain_key,
                        "question_id": question_id,
                        "reason": "前置条件与答案不匹配："
                        + ("前置满足应非NA" if pre_satisfied else "前置不满足应为NA"),
                        "precondition": precondition,
                        "condition": condition,
                        "current_answer": current_answer,
                        "precondition_satisfied": pre_satisfied,
                    })
    return violations


def collect_domain_violations(
    results: List[Dict[str, Any]],
    record_id_filter: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """
    收集违反 Domain 一致性的样例。
    规则：LLM 的 domain_risk 应与由 signaling_questions 逻辑推理得到的 domain_risk 一致（逻辑保真度）。
    """
    violations = []
    for result in results:
        metadata = result.get("metadata", {})
        record_id = metadata.get("id", "unknown")
        if record_id_filter is not None and record_id not in record_id_filter:
            continue
        llm_result = result.get("llm_result", {})
        ground_truth = result.get("ground_truth", {})

        for domain_key, domain_config in DOMAIN_MAPPING.items():
            domain_data = llm_result.get(domain_key, {})
            signalling_questions = domain_data.get("signaling_questions", [])
            llm_domain_risk_str = domain_data.get("domain_risk", "")
            gt_key = domain_config["ground_truth_key"]
            ground_truth_risk_str = ground_truth.get(gt_key, "")

            if not signalling_questions or not llm_domain_risk_str:
                continue
            try:
                judgement_func = domain_config["judgement_func"]
                logical_domain_risk = judgement_func(signalling_questions)
                logical_domain_risk_str = logical_domain_risk.value
            except Exception as e:
                logger.debug(f"记录 {record_id} domain {domain_key} 逻辑推理失败: {e}")
                continue

            llm_risk = string_to_rct_risk(llm_domain_risk_str)
            if llm_risk is None:
                continue
            logical_fidelity_match = (llm_risk == logical_domain_risk)
            if not logical_fidelity_match:
                violations.append({
                    "record_id": record_id,
                    "consistency_type": "domain",
                    "domain": domain_key,
                    "reason": "LLM domain_risk 与逻辑推理 domain_risk 不一致",
                    "llm_domain_risk": llm_domain_risk_str,
                    "logical_domain_risk": logical_domain_risk_str,
                    "ground_truth_risk": ground_truth_risk_str,
                })
    return violations


def collect_aggregation_violations(
    results: List[Dict[str, Any]],
    record_id_filter: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """
    收集违反聚合一致性的样例。
    规则：LLM 的 overall_risk 应与由各 domain_risk 规则聚合得到的 overall_risk 一致。
    """
    violations = []
    for result in results:
        metadata = result.get("metadata", {})
        record_id = metadata.get("id", "unknown")
        if record_id_filter is not None and record_id not in record_id_filter:
            continue
        llm_result = result.get("llm_result", {})

        llm_overall = get_llm_overall_risk(result)
        rule_overall = compute_rule_based_overall_risk(llm_result)
        ground_truth = result.get("ground_truth", {})
        gt_overall_str = ground_truth.get("overall_risk", "")

        if llm_overall is None or rule_overall is None:
            continue
        if llm_overall != rule_overall:
            violations.append({
                "record_id": record_id,
                "consistency_type": "aggregation",
                "reason": "LLM overall_risk 与规则推理 overall_risk 不一致",
                "llm_overall_risk": llm_overall.value,
                "rule_overall_risk": rule_overall.value,
                "ground_truth_overall_risk": gt_overall_str,
            })
    return violations


def run(
    rct_result_dir: Path,
    output_path: Path,
    ssr_dir: Optional[Path] = None,
    max_examples_per_type: Optional[int] = None,
) -> Dict[str, Any]:
    """
    从 rct_result_dir 加载 rct_bias_result_*.json，筛选违反原子 / domain / 聚合一致性的样例并写入 output_path。
    """
    results = load_rct_result_files(rct_result_dir)
    if not results:
        logger.error(f"未找到任何 rct_bias_result 文件: {rct_result_dir}")
        return {}

    record_id_filter = None
    if ssr_dir is not None and ssr_dir.exists():
        record_id_filter = get_record_ids_in_ssr_dir(ssr_dir)
        logger.info(f"仅保留在 ssr_dir 中存在的 record_id，共 {len(record_id_filter)} 个")
    else:
        if ssr_dir is not None:
            logger.warning(f"ssr_dir 不存在或不可用，将使用全部 rct 记录: {ssr_dir}")

    atomic = collect_atomic_violations(results, record_id_filter)
    domain = collect_domain_violations(results, record_id_filter)
    aggregation = collect_aggregation_violations(results, record_id_filter)

    if max_examples_per_type is not None:
        atomic = atomic[: max_examples_per_type]
        domain = domain[: max_examples_per_type]
        aggregation = aggregation[: max_examples_per_type]

    summary = {
        "source_rct_dir": str(rct_result_dir),
        "ssr_dir_filter": str(ssr_dir) if ssr_dir else None,
        "total_rct_records": len(results),
        "atomic_violations_count": len(atomic),
        "domain_violations_count": len(domain),
        "aggregation_violations_count": len(aggregation),
    }
    out = {
        "summary": summary,
        "atomic_consistency_violations": atomic,
        "domain_consistency_violations": domain,
        "aggregation_consistency_violations": aggregation,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    logger.info(f"已写入 {output_path}")
    logger.info(
        f"原子违规: {len(atomic)}, domain 违规: {len(domain)}, 聚合违规: {len(aggregation)}"
    )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="从 RCT 结果中挑选违反原子 / domain / 聚合一致性的样例"
    )
    parser.add_argument(
        "--rct-dir",
        type=str,
        default=None,
        help="RCT 结果目录（默认: data/rct_bias_results/google_gemini-3.1-pro-preview）",
    )
    parser.add_argument(
        "--ssr-dir",
        type=str,
        default=None,
        help="可选：仅保留在此目录下存在 ssr_evidence_result_{id}.json 的 record_id（如 data/ssr_evidence_results/google_gemini-3.1-pro-preview）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出 JSON 路径（默认: evaluate/case_stduy/case_study_consistency.json）",
    )
    parser.add_argument(
        "--max-per-type",
        type=int,
        default=None,
        help="每种一致性违规最多保留的样例数（默认不限制）",
    )
    args = parser.parse_args()

    rct_dir = Path(args.rct_dir) if args.rct_dir else (
        PROJECT_ROOT / "data" / "rct_bias_results" / "google_gemini-3.1-pro-preview"
    )
    ssr_dir = Path(args.ssr_dir) if args.ssr_dir else None
    output_path = Path(args.output) if args.output else (
        SCRIPT_DIR / "case_study_consistency.json"
    )

    if not rct_dir.exists():
        logger.error(f"RCT 结果目录不存在: {rct_dir}")
        return 1

    run(
        rct_result_dir=rct_dir,
        output_path=output_path,
        ssr_dir=ssr_dir,
        max_examples_per_type=args.max_per_type,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
