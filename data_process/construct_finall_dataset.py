#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
构建前三种一致性的最终数据集，结合RCT_ROB2_data.json与对应论文的原文
生成包含id、study、full_paper、outcome、各domain评估结果和overall_risk的新JSON文件
"""
import json
import uuid
from pathlib import Path
from typing import Dict, Any, List, Optional
from loguru import logger


def doi_to_filename(doi: str) -> str:
    """
    将 DOI 转换为文件名格式（将斜杠替换为冒号）

    Args:
        doi: DOI 字符串，如 "10.1097/HJH.0b013e328334c126"

    Returns:
        文件名格式，如 "10.1097:HJH.0b013e328334c126"
    """
    return doi.replace("/", ":")


def normalize_risk_value(risk_str: str) -> str:
    """
    标准化风险值字符串，处理可能的格式差异
    使用关键词 "low"、"some"、"high" 进行匹配，提高兼容性

    Args:
        risk_str: 风险值字符串

    Returns:
        标准化后的风险值字符串

    Raises:
        ValueError: 如果无法识别风险值字符串
    """
    if not risk_str:
        return ""

    risk_str = risk_str.strip()
    risk_lower = risk_str.lower()

    # 使用关键词匹配，按优先级顺序检查
    # 1. 检查 "low" 关键词（避免匹配 "some" 中的 "low"）
    if "low" in risk_lower and "some" not in risk_lower:
        return "Low risk of bias"
    # 2. 检查 "some" 关键词
    elif "some" in risk_lower:
        return "Some concerns"
    # 3. 检查 "high" 关键词
    elif "high" in risk_lower:
        return "High risk of bias"

    # 如果都不匹配，抛出错误
    raise ValueError(f"无法识别风险值字符串: '{risk_str}'。期望包含 'low'、'some' 或 'high' 关键词。")


def find_markdown_file(paper_md_dir: Path, doi: str) -> Optional[Path]:
    """
    根据 DOI 查找对应的 Markdown 文件
    优先查找 _remove_references.md 文件，如果不存在则查找原始 .md 文件

    Args:
        paper_md_dir: paper_md 目录路径
        doi: 论文 DOI

    Returns:
        Markdown 文件路径，如果不存在则返回 None
    """
    filename = doi_to_filename(doi)
    # 根据 batch_pdf_to_md.py 的输出结构：
    # paper_md/{filename}/{filename}.md
    # 优先查找 _remove_references.md
    md_file_processed = paper_md_dir / filename / f"{filename}_remove_references.md"
    md_file_original = paper_md_dir / filename / f"{filename}.md"

    if md_file_processed.exists() and md_file_processed.is_file():
        return md_file_processed
    elif md_file_original.exists() and md_file_original.is_file():
        return md_file_original

    return None


def read_markdown_content(md_file: Path) -> str:
    """
    读取 Markdown 文件内容

    Args:
        md_file: Markdown 文件路径

    Returns:
        文件内容字符串
    """
    try:
        with open(md_file, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        logger.error(f"读取Markdown文件失败 {md_file}: {e}")
        return ""


def normalize_judgment_fields(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    标准化记录中的所有judgment字段
    如果无法标准化，返回None（表示应忽略该记录）

    Args:
        record: 原始记录字典

    Returns:
        标准化后的记录字典，如果无法标准化则返回None
    """
    # 需要标准化的字段列表
    judgment_fields = [
        "randomisation_process_judgment",
        "intended_interventions_judgment",
        "missing_outcome_data_judgment",
        "measurement_outcome_judgment",
        "selection_reported_result_judgment",
        "overall_risk"
    ]

    normalized_record = record.copy()

    # 标准化所有judgment字段
    for field in judgment_fields:
        if field in normalized_record:
            try:
                normalized_record[field] = normalize_risk_value(normalized_record[field])
            except ValueError as e:
                logger.warning(f"无法标准化字段 {field}，值: '{normalized_record[field]}'，错误: {e}")
                return None  # 如果无法标准化，忽略该记录

    return normalized_record


def construct_dataset(
    input_json_path: Path,
    paper_md_dir: Path,
    output_json_path: Path
) -> Dict[str, Any]:
    """
    构建最终数据集

    Args:
        input_json_path: 输入的RCT_ROB2_data.json路径
        paper_md_dir: paper_md目录路径
        output_json_path: 输出的JSON文件路径

    Returns:
        包含统计信息的字典
    """
    # 读取输入JSON
    logger.info(f"读取输入文件: {input_json_path}")
    with open(input_json_path, 'r', encoding='utf-8') as f:
        input_data = json.load(f)

    logger.info(f"共读取 {len(input_data)} 条记录")

    # 处理每条记录
    output_data = []
    stats = {
        "total": len(input_data),
        "success": 0,
        "skipped_no_markdown": 0,
        "skipped_normalize_failed": 0
    }

    for idx, record in enumerate(input_data, 1):
        paper_doi = record.get("paper_DOI")
        if not paper_doi:
            logger.warning(f"记录 {idx}: 缺少 paper_DOI 字段，跳过")
            continue

        # 查找对应的Markdown文件
        md_file = find_markdown_file(paper_md_dir, paper_doi)
        if not md_file:
            logger.warning(f"记录 {idx}: 未找到DOI {paper_doi} 对应的Markdown文件，跳过")
            stats["skipped_no_markdown"] += 1
            continue

        # 读取Markdown内容
        full_paper = read_markdown_content(md_file)
        if not full_paper:
            logger.warning(f"记录 {idx}: 无法读取Markdown文件 {md_file}，跳过")
            stats["skipped_no_markdown"] += 1
            continue

        # 标准化judgment字段
        normalized_record = normalize_judgment_fields(record)
        if not normalized_record:
            stats["skipped_normalize_failed"] += 1
            continue

        # 构建新记录
        new_record = {
            "id": str(uuid.uuid4()),
            "study": paper_doi,
            "full_paper": full_paper,
            "outcome": record.get("outcome", ""),
            # 各domain的评估结果和原因
            "randomisation_process_judgment": normalized_record.get("randomisation_process_judgment", ""),
            "randomisation_process_reasoning": record.get("randomisation_process_reasoning", ""),
            "intended_interventions_judgment": normalized_record.get("intended_interventions_judgment", ""),
            "intended_interventions_reasoning": record.get("intended_interventions_reasoning", ""),
            "missing_outcome_data_judgment": normalized_record.get("missing_outcome_data_judgment", ""),
            "missing_outcome_data_reasoning": record.get("missing_outcome_data_reasoning", ""),
            "measurement_outcome_judgment": normalized_record.get("measurement_outcome_judgment", ""),
            "measurement_outcome_reasoning": record.get("measurement_outcome_reasoning", ""),
            "selection_reported_result_judgment": normalized_record.get("selection_reported_result_judgment", ""),
            "selection_reported_result_reasoning": record.get("selection_reported_result_reasoning", ""),
            # overall_risk
            "overall_risk": normalized_record.get("overall_risk", "")
        }

        output_data.append(new_record)
        stats["success"] += 1

        if idx % 100 == 0:
            logger.info(f"已处理 {idx}/{len(input_data)} 条记录")

    # 保存输出JSON
    logger.info(f"保存输出文件: {output_json_path}")
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    logger.info("=" * 60)
    logger.info("处理完成统计:")
    logger.info(f"  总计: {stats['total']}")
    logger.info(f"  成功: {stats['success']}")
    logger.info(f"  跳过（无Markdown文件）: {stats['skipped_no_markdown']}")
    logger.info(f"  跳过（标准化失败）: {stats['skipped_normalize_failed']}")
    logger.info("=" * 60)

    return stats


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(
        description="构建最终数据集，结合RCT_ROB2_data.json与对应论文的原文"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/RCT_ROB2_data.json",
        help="输入的RCT_ROB2_data.json文件路径（默认: data/RCT_ROB2_data.json）"
    )
    parser.add_argument(
        "--paper_md_dir",
        type=str,
        default="data/paper_md",
        help="paper_md目录路径（默认: data/paper_md）"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/RCT_ROB2_final_dataset.json",
        help="输出的JSON文件路径（默认: data/RCT_ROB2_final_dataset.json）"
    )

    args = parser.parse_args()

    # 获取脚本所在目录
    script_dir = Path(__file__).parent
    project_root = script_dir.parent

    # 设置路径
    input_json_path = project_root / args.input
    paper_md_dir = project_root / args.paper_md_dir
    output_json_path = project_root / args.output

    # 检查输入文件是否存在
    if not input_json_path.exists():
        logger.error(f"输入文件不存在: {input_json_path}")
        return

    # 检查paper_md目录是否存在
    if not paper_md_dir.exists():
        logger.error(f"paper_md目录不存在: {paper_md_dir}")
        return

    logger.info("=" * 60)
    logger.info("构建最终数据集")
    logger.info("=" * 60)
    logger.info(f"输入文件: {input_json_path}")
    logger.info(f"paper_md目录: {paper_md_dir}")
    logger.info(f"输出文件: {output_json_path}")
    logger.info("=" * 60)

    try:
        # 执行构建
        construct_dataset(
            input_json_path=input_json_path,
            paper_md_dir=paper_md_dir,
            output_json_path=output_json_path
        )
    except KeyboardInterrupt:
        logger.warning("用户中断操作")
    except Exception as e:
        logger.error(f"程序执行出错: {e}")
        logger.exception(e)


if __name__ == '__main__':
    main()
