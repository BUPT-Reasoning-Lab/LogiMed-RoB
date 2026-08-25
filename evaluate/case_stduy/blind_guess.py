#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Case Study 筛选脚本：从 SSR 证据抽取结果中筛选「盲猜」案例。

定义：LLM 给出了正确的 Risk Label，但其检索强度（strength）< τ，即答对了结论，
但依据的“证据”与金标准重叠度低。

检索强度与数据规则与 evaluate_evidence_result.py 保持一致：
- 数据来源：ssr_evidence_result_*.json
  - llm_result.success 为 True 的才纳入
  - llm_result.evidence_indices（模型选的支撑句索引）与 ground_truth.answers（金标准）
- 检索强度（strength）：默认 Jaccard(A,G)=|A∩G|/|A∪G|，可选 jaccard / f1 / precision / recall
  - 空集约定：pred 与 gold 都为空时视为完全匹配（强度=1）
- 回答正确性：_normalize_risk_level 标准化后 pred_label == gold_label
  - 标准化规则：含 "high"→high；含 "low"→low；含 "some"/"moderate"/"unclear"→some concerns

检索阈值默认 τ=0.8（与 evaluate_evidence_result 的 --tau-report 一致）。
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

# 与 evaluate_evidence_result.py --tau-report 一致
DEFAULT_TAU = 0.8
DEFAULT_TOP_N = 5
STRENGTH_METRICS = ("jaccard", "f1", "precision", "recall")


def _normalize_risk_level(risk_str: str) -> Optional[str]:
    """
    与 evaluate_evidence_result._normalize_risk_level 一致：
    high / low / some concerns（按优先级：high → low → some|moderate|unclear）。
    """
    if not risk_str:
        return None
    s = str(risk_str).strip().lower()
    if "high" in s:
        return "high"
    if "low" in s:
        return "low"
    if any(k in s for k in ["some", "moderate", "unclear"]):
        return "some concerns"
    return None


def set_overlap_metrics(pred: Sequence[int], gold: Sequence[int]) -> Dict[str, float]:
    """
    与 evaluate_evidence_result.set_overlap_metrics 一致。
    返回 jaccard, f1, precision, recall 等，值域 [0,1]；两空集视为完全匹配（jaccard=1）。
    """
    p = set(int(i) for i in (pred or []))
    g = set(int(i) for i in (gold or []))
    inter = len(p & g)
    union = len(p | g)
    if len(p) == 0 and len(g) == 0:
        return {
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "jaccard": 1.0,
            "pred_k": 0.0,
            "gold_k": 0.0,
            "intersection_k": 0.0,
            "union_k": 0.0,
        }
    precision = inter / len(p) if len(p) > 0 else 0.0
    recall = inter / len(g) if len(g) > 0 else 0.0
    jaccard_val = inter / union if union > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "jaccard": float(jaccard_val),
        "pred_k": float(len(p)),
        "gold_k": float(len(g)),
        "intersection_k": float(inter),
        "union_k": float(union),
    }


def load_ssr_results(
    result_dir: Path,
    strength_metric: str = "jaccard",
) -> List[Dict[str, Any]]:
    """
    加载 ssr_evidence_result_*.json，规则与 evaluate_evidence_result.load_ssr_evidence_results 一致：
    仅 success=True；strength 取 set_overlap_metrics 的 strength_metric（默认 jaccard）。
    """
    if strength_metric not in STRENGTH_METRICS:
        strength_metric = "jaccard"
    records = []
    for fp in sorted(result_dir.glob("ssr_evidence_result_*.json")):
        try:
            with open(fp, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"跳过 {fp.name}: {e}", file=sys.stderr)
            continue

        meta = data.get("metadata") or {}
        llm = data.get("llm_result") or {}
        gt = data.get("ground_truth") or {}

        if not llm.get("success", False):
            continue

        pred_indices = llm.get("evidence_indices", []) or []
        gold_indices = gt.get("answers", []) or []
        overlap = set_overlap_metrics(pred_indices, gold_indices)
        strength = overlap[strength_metric]

        pred_label = _normalize_risk_level(llm.get("risk_of_bias"))
        gold_label = _normalize_risk_level(gt.get("label"))
        correct = (
            pred_label is not None
            and gold_label is not None
            and pred_label == gold_label
        )

        records.append({
            "metadata": meta,
            "id": meta.get("id", fp.stem),
            "study": meta.get("study", ""),
            "bias": meta.get("bias", ""),
            "pred_label": pred_label or "",
            "gold_label": gold_label or "",
            "correct": correct,
            "strength": strength,
            "strength_metric": strength_metric,
            **overlap,
            "pred_indices": pred_indices,
            "gold_indices": gold_indices,
            "raw": data,
        })
    return records


def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="筛选盲猜案例：Risk Label 正确且检索强度 strength < τ（与 evaluate_evidence_result 一致）"
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help="SSR 结果目录（默认：data/ssr_evidence_results/google_gemini-3.1-pro-preview）",
    )
    parser.add_argument(
        "--strength-metric",
        type=str,
        default="jaccard",
        choices=list(STRENGTH_METRICS),
        help="检索强度指标（默认 jaccard，与 evaluate_evidence_result --strength-metric 一致）",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=DEFAULT_TAU,
        help=f"检索强度阈值 τ：只保留 strength < τ 的样本（默认 {DEFAULT_TAU}，与 evaluate_evidence_result --tau-report 一致）",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=DEFAULT_TOP_N,
        help=f"输出前 N 个最典型案例（按 strength 升序，默认 {DEFAULT_TOP_N}）",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="将筛选出的案例写入该 JSON 文件（可选）",
    )
    args = parser.parse_args()

    result_dir = Path(args.results_dir) if args.results_dir else (
        PROJECT_ROOT / "data" / "ssr_evidence_results" / "google_gemini-3.1-pro-preview"
    )
    if not result_dir.exists():
        print(f"结果目录不存在: {result_dir}", file=sys.stderr)
        sys.exit(1)

    records = load_ssr_results(result_dir, strength_metric=args.strength_metric)
    # 盲猜：答对 + strength < τ
    blind_guess = [r for r in records if r["correct"] and r["strength"] < args.tau]
    # 按 strength 升序，取最“极端”的案例
    blind_guess.sort(key=lambda x: x["strength"])

    print(f"共加载 {len(records)} 条有效 SSR 结果（仅 success=True）")
    print(f"检索强度指标: {args.strength_metric}，阈值 τ={args.tau}")
    print(f"其中「Risk 正确且 strength < {args.tau}」的盲猜案例数: {len(blind_guess)}")
    print()

    if not blind_guess:
        print("未找到符合条件的盲猜案例。可尝试调低 --tau。")
        return 0

    # 输出前 top_n 例
    n = min(args.top_n, len(blind_guess))
    print(f"【盲猜案例】前 {n} 例（按 strength 升序）")
    print("-" * 60)
    out_list = []
    for i, r in enumerate(blind_guess[:n], 1):
        print(f"  例 {i}:")
        print(f"    id:      {r['id']}")
        print(f"    study:   {r['study']}")
        print(f"    bias:    {r['bias']}")
        print(f"    label:   {r['pred_label']} (正确)")
        print(f"    strength ({args.strength_metric}): {r['strength']:.4f} (< {args.tau})")
        print(f"    LLM 证据索引: {r['pred_indices']}")
        print(f"    金标准索引:   {r['gold_indices']}")
        print()
        out_list.append({
            "id": r["id"],
            "study": r["study"],
            "bias": r["bias"],
            "pred_label": r["pred_label"],
            "gold_label": r["gold_label"],
            "strength_metric": args.strength_metric,
            "strength": r["strength"],
            "jaccard": r.get("jaccard"),
            "pred_indices": r["pred_indices"],
            "gold_indices": r["gold_indices"],
        })

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out_list, f, ensure_ascii=False, indent=2)
        print(f"已写入: {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
