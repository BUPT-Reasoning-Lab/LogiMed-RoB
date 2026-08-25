#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
按统一错误分类体系统计各模型「条目」级错误占比，并打印到标准输出。

分类与操作化定义（与现有评估脚本对齐）：

1. 原子层错误（Atomic）：**仅**统计「拓扑结构 / 条件分支违规」——在信号题答案链已齐全的前提下，
   违反 Cochrane 式条件跳转；与 evaluate_three_consistency.check_atomic_consistency_for_domain 报错
   「前置条件判断错误」一致；**不**含缺题、缺 signaling 等。
   按 domain：「至少发生一起该类违规的 RCT 条数 / N」；无数值 if 规则的 domain 恒为 0。
   **与 evaluate_atomic_consistency.py 的关系**：该脚本对「有 if 的子题」在**子题粒度**上统计 correct/incorrect，
   且 incorrect **还包含**「找不到前置/当前题答案」；本脚本原子层**只取**与上述 NA/非 NA 规则冲突的那一类
   （等价于其循环里走到最终 NA 判定且 is_correct=False、且非缺题早退的情形），且聚合为**条目共现**而非子题 CAR。

2. 领域合成错误（Domain Synthesis），按 domain：
   在有效样本上（与 evaluate_domain_consistency 相同：有 signaling_questions、
   llm domain_risk、可解析的 ground_truth domain risk）。
   - 虚假相关性：LLM domain_risk == GT，但 LLM domain_risk ≠ 规则由 signaling 推出的 logical domain_risk。
   - 聚合发散：LLM domain_risk ≠ logical 且 LLM domain_risk ≠ GT（与专家规则路径不一致且标签也错）。

3. 全局聚合错误（Global Aggregation）：与三种一致性中的聚合一致性一致
   （LLM overall_risk 与基于各 domain LLM 标签的 _overall_risk_assessment 规则结果不一致）。

4. 证据锚定错误（Evidential）：来自 data/ssr_evidence_results/<model_dir>/ssr_evidence_result_*.json，
   与 evaluate_evidence_result 一致（success=True 子集）：
   - 盲猜：检索强度 < τ 且回答正确（相对 GT label）。
   - 推理失效：检索强度 ≥ τ 且回答错误。
   比例分母为该模型 SSR 有效样本数 M（可与 RCT 条目数 N 不同）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

# 项目根
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from evaluate.evaluate_domain_consistency import (  # noqa: E402
    DOMAIN_MAPPING,
    model_name_to_dirname,
    string_to_rct_risk,
)
from evaluate.evaluate_evidence_result import (  # noqa: E402
    get_mode_suffix as get_evidence_mode_suffix,
    load_ssr_evidence_results,
)
from evaluate.evaluate_three_consistency import (  # noqa: E402
    ATOMIC_CONSISTENCY_RULES,
    check_single_result,
    get_mode_suffix as get_rct_mode_suffix,
    load_result_files,
)

def _domain_has_topology_branch_violation(domain_result: Dict[str, Any]) -> bool:
    """该 domain 原子检查结果中是否含「前置条件判断错误」（条件分支 / 拓扑违规）。"""
    if domain_result.get("correct"):
        return False
    for msg in domain_result.get("errors") or []:
        if isinstance(msg, str) and "前置条件判断错误" in msg:
            return True
    return False


def _domain_synthesis_per_domain(
    result: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """
    每个 domain：是否有效、是否虚假相关性、是否聚合发散。
    """
    llm_result = result.get("llm_result") or {}
    ground_truth = result.get("ground_truth") or {}
    out: Dict[str, Dict[str, Any]] = {}

    for domain_key, domain_config in DOMAIN_MAPPING.items():
        domain_data = llm_result.get(domain_key) or {}
        signaling_questions = domain_data.get("signaling_questions") or []
        llm_domain_risk_str = domain_data.get("domain_risk") or ""
        ground_truth_key = domain_config["ground_truth_key"]
        ground_truth_risk_str = ground_truth.get(ground_truth_key) or ""

        entry: Dict[str, Any] = {
            "valid": False,
            "spurious": False,
            "agg_diverge": False,
        }
        if not signaling_questions or not llm_domain_risk_str or not ground_truth_risk_str:
            out[domain_key] = entry
            continue

        try:
            judgement_func = domain_config["judgement_func"]
            logical_domain_risk = judgement_func(signaling_questions)
        except Exception:
            out[domain_key] = entry
            continue

        llm_risk = string_to_rct_risk(llm_domain_risk_str)
        gt_risk = string_to_rct_risk(ground_truth_risk_str)
        if llm_risk is None or gt_risk is None:
            out[domain_key] = entry
            continue

        entry["valid"] = True
        logical_enum = logical_domain_risk
        if llm_risk == logical_enum:
            out[domain_key] = entry
            continue
        # LLM 与符号规则路径不一致 → 领域合成类
        if llm_risk == gt_risk:
            entry["spurious"] = True
        else:
            entry["agg_diverge"] = True
        out[domain_key] = entry

    return out


def _collect_rct_subdirs(rct_root: Path) -> List[str]:
    """列出 rct_bias_results 下含 rct_bias_result_*.json 的子目录名（与磁盘一致，可已含 _agent 等后缀）。"""
    names: List[str] = []
    if not rct_root.is_dir():
        return names
    for p in sorted(rct_root.iterdir()):
        if not p.is_dir():
            continue
        if any(p.glob("rct_bias_result_*.json")):
            names.append(p.name)
    return names


def _read_models_file(path: Path) -> List[str]:
    lines: List[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        lines.append(s)
    return lines


def _print_model_block(
    model_name: str,
    rct_dir: Path,
    ssr_dir: Path,
    tau: float,
    strength_metric: str,
) -> None:
    results = load_result_files(rct_dir)
    n = len(results)
    print("\n" + "=" * 72)
    print(f"模型: {model_name}")
    print(f"RCT 结果目录: {rct_dir}")
    print(f"RCT 条目数 N = {n}")

    def pct(a: int, d: int) -> str:
        if d <= 0:
            return "N/A"
        return f"{100.0 * a / d:.2f}%"

    n_global_agg = 0

    atomic_domain_keys = list(ATOMIC_CONSISTENCY_RULES.keys())
    atomic_topology: Dict[str, int] = {dk: 0 for dk in atomic_domain_keys}

    domain_keys = list(DOMAIN_MAPPING.keys())
    domain_valid = {k: 0 for k in domain_keys}
    domain_spurious = {k: 0 for k in domain_keys}
    domain_agg = {k: 0 for k in domain_keys}

    if n == 0:
        print("（无 RCT 结果文件，【1】–【3】跳过）")
    else:
        for result in results:
            _ok, check_result = check_single_result(result)
            atomic = check_result.get("atomic_consistency") or {}
            dr_all = atomic.get("domain_results") or {}
            for dk in atomic_domain_keys:
                dr = dr_all.get(dk) or {}
                if _domain_has_topology_branch_violation(dr):
                    atomic_topology[dk] += 1
            agg = check_result.get("aggregation_consistency") or {}
            if not agg.get("correct"):
                n_global_agg += 1

            ds = _domain_synthesis_per_domain(result)
            for dk in domain_keys:
                cell = ds.get(dk) or {}
                if not cell.get("valid"):
                    continue
                domain_valid[dk] += 1
                if cell.get("spurious"):
                    domain_spurious[dk] += 1
                if cell.get("agg_diverge"):
                    domain_agg[dk] += 1

        print("\n【1】原子层错误 — 拓扑结构 / 条件分支违规（按 domain）")
        print(
            "  定义: 前置题与当前题答案均已给出时，仍违反「不满足前置须 NA / 满足前置须非 NA」等规则；"
            "与检查器报错「前置条件判断错误」一致。分母 N = RCT 条数；分子 = 该 domain 下至少发生一次该类违规的条数。"
        )
        for dk in atomic_domain_keys:
            k = atomic_topology[dk]
            has_rules = bool(ATOMIC_CONSISTENCY_RULES.get(dk))
            line = f"  {dk}: {k}/{n} = {pct(k, n)}"
            if not has_rules:
                line += "（无数值 if 规则，恒为 0）"
            print(line)

        print("\n【2】领域合成错误 Domain Synthesis（按 domain；分母为该 domain 有效条目数）")
        print(
            "  定义: 虚假相关性 = LLM 标签=GT 但 ≠ 由 signaling 推出的规则标签；"
            "聚合发散 = LLM≠规则 且 LLM≠GT。"
        )
        for dk in domain_keys:
            v = domain_valid[dk]
            s = domain_spurious[dk]
            g = domain_agg[dk]
            print(
                f"  {dk}: 有效 {v} | 虚假相关性 {s} ({pct(s, v)}) | "
                f"聚合发散 {g} ({pct(g, v)}) | 合计合成类 {s + g} ({pct(s + g, v)})"
            )

        print("\n【3】全局聚合错误 Global Aggregation（分母：N）")
        print(
            "  定义: LLM overall_risk 与基于各 domain LLM 标签的「最坏原则」规则 overall 不一致。"
        )
        print(f"  {n_global_agg}/{n} = {pct(n_global_agg, n)}")

    print("\n【4】证据锚定错误 Evidential（SSR；分母 M = success 且可解析标签子集）")
    if not ssr_dir.is_dir():
        print(f"  （SSR 目录不存在: {ssr_dir}，跳过）")
        return

    try:
        df = load_ssr_evidence_results(ssr_dir)
    except Exception as e:
        print(f"  （无法加载 SSR: {e}）")
        return

    m = len(df)
    blind = 0
    reasoning_fail = 0
    for _, row in df.iterrows():
        strength = float(row.get(strength_metric, row.get("jaccard", 0.0)))
        low = strength < tau
        correct = bool(row.get("correct"))
        if low and correct:
            blind += 1
        if (not low) and (not correct):
            reasoning_fail += 1

    print(f"  SSR 目录: {ssr_dir}")
    print(f"  检索强度指标: {strength_metric}；阈值 τ = {tau}")
    print(f"  有效样本 M = {m}")
    print(f"  盲猜（强度<τ 且标签正确）: {blind}/{m} = {pct(blind, m)}")
    print(f"  推理失效（强度≥τ 且标签错误）: {reasoning_fail}/{m} = {pct(reasoning_fail, m)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="按错误分类体系统计各模型条目错误占比")
    parser.add_argument(
        "--rct-root",
        type=str,
        default=None,
        help="RCT 结果根目录（默认: <项目根>/data/rct_bias_results）",
    )
    parser.add_argument(
        "--ssr-root",
        type=str,
        default=None,
        help="SSR 证据结果根目录（默认: <项目根>/data/ssr_evidence_results）",
    )
    parser.add_argument(
        "--models-file",
        type=str,
        default=None,
        help="模型列表文件（每行一个模型名）；未指定则扫描 --rct-root 下含 rct 结果的子目录",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="仅统计单个模型（与扫描二选一）",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="default",
        choices=["default", "cot", "agent", "tool"],
        help="RCT 结果目录后缀（与 generate_rct_bias_result / evaluate_three_consistency 一致）。",
    )
    parser.add_argument(
        "--ssr-mode",
        type=str,
        default=None,
        choices=["default", "cot", "agent", "tool", "cot_agent"],
        help="SSR 结果目录后缀；默认与 --mode 相同（cot_agent 仅 SSR 支持时需显式指定）。",
    )
    parser.add_argument("--tau", type=float, default=0.8, help="证据锚定分类阈值 τ（默认 0.8）")
    parser.add_argument(
        "--strength-metric",
        type=str,
        default="jaccard",
        choices=["jaccard", "f1", "precision", "recall"],
        help="SSR 检索强度列名（默认 jaccard）",
    )
    args = parser.parse_args()

    project_root = _PROJECT_ROOT
    rct_root = Path(args.rct_root) if args.rct_root else project_root / "data" / "rct_bias_results"
    ssr_root = Path(args.ssr_root) if args.ssr_root else project_root / "data" / "ssr_evidence_results"

    rct_mode_suffix = get_rct_mode_suffix(args.mode)
    ssr_mode = args.ssr_mode or args.mode
    evidence_mode_suffix = get_evidence_mode_suffix(ssr_mode)

    if args.model_name:
        model_entries: List[Tuple[str, Path, Path]] = []
        md = model_name_to_dirname(args.model_name)
        model_entries.append(
            (
                args.model_name,
                rct_root / f"{md}{rct_mode_suffix}",
                ssr_root / f"{md}{evidence_mode_suffix}",
            )
        )
    elif args.models_file:
        model_entries = []
        for m in _read_models_file(Path(args.models_file)):
            md = model_name_to_dirname(m)
            model_entries.append(
                (m, rct_root / f"{md}{rct_mode_suffix}", ssr_root / f"{md}{evidence_mode_suffix}")
            )
    else:
        model_entries = []
        for folder in _collect_rct_subdirs(rct_root):
            model_entries.append((folder, rct_root / folder, ssr_root / folder))

    if not model_entries:
        print("未找到任何模型（请检查 --rct-root 或 --models-file / --model-name）。")
        return 1

    print("错误分类统计（条目占比 / domain 占比 / SSR 占比）")
    print(f"RCT mode 后缀: {repr(rct_mode_suffix)} | SSR mode 后缀: {repr(evidence_mode_suffix)}")

    for display_name, rct_dir, ssr_dir in model_entries:
        _print_model_block(display_name, rct_dir, ssr_dir, args.tau, args.strength_metric)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
