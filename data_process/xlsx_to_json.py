#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 xlsx 文件转换为 JSON 文件的脚本
"""

import pandas as pd
import json
import os
from pathlib import Path

from loguru import logger


def xlsx_to_json(xlsx_path, output_path=None):
    """
    将 xlsx 文件转换为 JSON 文件

    Args:
        xlsx_path: xlsx 文件路径
        output_path: 输出 JSON 文件路径，如果为 None 则自动生成
    """
    # 定义需要的列名
    required_columns = [
        'index',
        'source_DOI',
        'paper_DOI',
        'outcome',
        'title',
        'randomisation_process_judgment',
        'randomisation_process_reasoning',
        'intended_interventions_judgment',
        'intended_interventions_reasoning',
        'missing_outcome_data_judgment',
        'missing_outcome_data_reasoning',
        'measurement_outcome_judgment',
        'measurement_outcome_reasoning',
        'selection_reported_result_judgment',
        'selection_reported_result_reasoning',
        'overall_risk'
    ]

    # 读取 xlsx 文件
    logger.info(f"正在读取文件: {xlsx_path}")
    df = pd.read_excel(xlsx_path)

    # 检查并显示实际存在的列
    existing_columns = df.columns.tolist()
    logger.info(f"Excel 文件中的列: {existing_columns}")

    # 检查哪些必需的列存在，哪些缺失
    missing_columns = [col for col in required_columns if col not in existing_columns]
    if missing_columns:
        logger.warning(f"以下列在 Excel 文件中不存在: {missing_columns}")

    # 只选择存在的列
    available_columns = [col for col in required_columns if col in existing_columns]

    # 如果没有任何可用列，报错
    if not available_columns:
        raise ValueError("没有找到任何必需的列！")

    # 选择可用的列
    df_selected = df[available_columns].copy()

    # 处理 NaN 值，将其转换为 None（在 JSON 中会显示为 null）
    df_selected = df_selected.where(pd.notna(df_selected), None)

    # 转换为字典列表
    data = df_selected.to_dict('records')

    # 如果没有指定输出路径，自动生成
    if output_path is None:
        xlsx_file = Path(xlsx_path)
        output_path = xlsx_file.parent / f"{xlsx_file.stem}.json"

    # 确保输出目录存在
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # 保存为 JSON 文件
    logger.info(f"正在保存 JSON 文件: {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    logger.success(f"转换完成！共处理 {len(data)} 条记录")
    logger.info(f"输出文件: {output_path}")

    return output_path


if __name__ == "__main__":
    # 设置输入和输出路径
    base_dir = Path(__file__).parent.parent
    xlsx_file = base_dir / "data" / "RCT-ROB2-具体实施格式.xlsx"
    output_file = base_dir / "data" / "RCT_ROB2_data.json"

    try:
        xlsx_to_json(xlsx_file, output_file)
    except FileNotFoundError:
        logger.error(f"找不到文件 {xlsx_file}")
    except Exception as e:
        logger.error(f"错误: {str(e)}")
        logger.exception(e)

