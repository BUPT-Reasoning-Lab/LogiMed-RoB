#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 RCT_ROB2_data.json 中提取所有唯一的 DOI 并保存到 .txt 文件
"""

import json
from pathlib import Path

from loguru import logger


def get_all_unique_doi(json_path, output_path=None):
    """
    从 JSON 文件中提取所有唯一的 DOI 并保存到 .txt 文件

    Args:
        json_path: JSON 文件路径
        output_path: 输出 .txt 文件路径，如果为 None 则自动生成
    """
    # 读取 JSON 文件
    logger.info(f"正在读取文件: {json_path}")
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 收集所有 DOI
    doi_set = set()
    missing_doi_records = []  # 记录缺失 paper_DOI 的记录，格式为 (index, title)

    for index, record in enumerate(data):
        # 检查并提取 paper_DOI
        paper_doi = record.get('paper_DOI')

        if not paper_doi or not str(paper_doi).strip():
            # 缺失或为空 paper_DOI，记录错误信息（包括 index 和 title）
            title = record.get('title', '未知标题')
            missing_doi_records.append((index, title))
        else:
            # 提取有效的 paper_DOI
            doi = str(paper_doi).strip()
            doi_set.add(doi)

    # 打印缺失 paper_DOI 的记录
    if missing_doi_records:
        logger.warning(f"发现 {len(missing_doi_records)} 条记录缺失 paper_DOI:")
        for index, title in missing_doi_records:
            logger.warning(f"  - Index {index}: {title}")
    else:
        logger.info("所有记录都包含 paper_DOI")

    # 转换为排序后的列表（便于查看）
    unique_dois = sorted(list(doi_set))

    # 如果没有指定输出路径，自动生成
    if output_path is None:
        json_file = Path(json_path)
        output_path = json_file.parent / f"{json_file.stem}_unique_doi.txt"

    # 确保输出目录存在
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # 保存到 .txt 文件，每行一个 DOI
    logger.info(f"正在保存 DOI 到文件: {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        for doi in unique_dois:
            f.write(doi + '\n')

    logger.success(f"提取完成！共找到 {len(unique_dois)} 个唯一的 DOI")
    logger.info(f"输出文件: {output_path}")

    return output_path, unique_dois


if __name__ == "__main__":
    # 设置输入和输出路径
    base_dir = Path(__file__).parent.parent
    json_file = base_dir / "data" / "RCT_ROB2_data.json"
    output_file = base_dir / "data" / "RCT_ROB2_unique_doi.txt"

    try:
        get_all_unique_doi(json_file, output_file)
    except FileNotFoundError:
        logger.error(f"找不到文件 {json_file}")
    except Exception as e:
        logger.error(f"错误: {str(e)}")
        logger.exception(e)
