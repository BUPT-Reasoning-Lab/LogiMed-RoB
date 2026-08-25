#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
构建证据忠实度一致性的数据集
整合 rob_dataset_merged_with_sentences.json 和 SSR_Cochrane_processed.json 最终生成 ssr_dataset_merged.json 文件
从 rob_dataset_merged_with_sentences.json 随机选择 500 条数据
与 SSR_Cochrane_processed.json 合并，检查并处理 id 重复冲突
"""
import json
import random
from pathlib import Path
from typing import Dict, Any, List, Set
from loguru import logger


def load_json_file(file_path: Path) -> List[Dict[str, Any]]:
    """
    加载 JSON 文件

    Args:
        file_path: JSON 文件路径

    Returns:
        JSON 数据列表
    """
    logger.info(f"正在读取文件: {file_path}")
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    logger.info(f"成功读取 {len(data)} 条记录")
    return data


def construct_ssr_dataset(
    rob_dataset_path: Path,
    ssr_dataset_path: Path,
    output_path: Path,
    sample_size: int = 500,
    random_seed: int = 42
) -> Dict[str, Any]:
    """
    构建证据忠实度一致性的数据集

    Args:
        rob_dataset_path: rob_dataset_merged_with_sentences.json 文件路径
        ssr_dataset_path: SSR_Cochrane_processed.json 文件路径
        output_path: 输出 JSON 文件路径
        sample_size: 从 rob_dataset 中随机选择的数据条数，默认 500
        random_seed: 随机种子，默认 42

    Returns:
        包含统计信息的字典
    """
    # 设置随机种子以确保可重复性
    random.seed(random_seed)

    # 读取两个数据集
    rob_data = load_json_file(rob_dataset_path)
    ssr_data = load_json_file(ssr_dataset_path)

    # 从 rob_data 中随机选择 sample_size 条数据
    if len(rob_data) < sample_size:
        logger.warning(
            f"rob_dataset 只有 {len(rob_data)} 条数据，少于请求的 {sample_size} 条，将使用全部数据"
        )
        sampled_rob_data = rob_data
    else:
        sampled_rob_data = random.sample(rob_data, sample_size)
        logger.info(f"从 rob_dataset 中随机选择了 {len(sampled_rob_data)} 条数据")

    # 收集所有已使用的 id
    used_ids: Set[str] = set()
    merged_data: List[Dict[str, Any]] = []
    duplicate_ids: List[str] = []

    # 先添加 SSR 数据（优先级更高）
    logger.info("处理 SSR_Cochrane_processed.json 数据...")
    for record in ssr_data:
        record_id = record.get("id", "")
        if not record_id:
            logger.warning("发现一条没有 id 的记录，跳过")
            continue

        if record_id in used_ids:
            logger.warning(f"发现重复的 id: {record_id}，跳过该记录")
            duplicate_ids.append(record_id)
            continue

        used_ids.add(record_id)
        merged_data.append(record)

    logger.info(f"SSR 数据: 成功添加 {len(merged_data)} 条，跳过 {len(duplicate_ids)} 条重复记录")

    # 再添加随机选择的 ROB 数据
    logger.info("处理随机选择的 rob_dataset 数据...")
    rob_added = 0
    rob_skipped = 0
    for record in sampled_rob_data:
        record_id = record.get("id", "")
        if not record_id:
            logger.warning("发现一条没有 id 的记录，跳过")
            rob_skipped += 1
            continue

        if record_id in used_ids:
            logger.warning(f"发现重复的 id: {record_id}，跳过该记录")
            duplicate_ids.append(record_id)
            rob_skipped += 1
            continue

        used_ids.add(record_id)
        merged_data.append(record)
        rob_added += 1

    logger.info(f"ROB 数据: 成功添加 {rob_added} 条，跳过 {rob_skipped} 条（包含重复记录）")

    # 保存合并后的数据
    logger.info(f"保存合并后的数据到: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(merged_data, f, ensure_ascii=False, indent=2)

    # 统计信息
    stats = {
        "total_rob_records": len(rob_data),
        "sampled_rob_records": len(sampled_rob_data),
        "total_ssr_records": len(ssr_data),
        "merged_total": len(merged_data),
        "ssr_added": len(merged_data) - rob_added,
        "rob_added": rob_added,
        "duplicate_ids_count": len(duplicate_ids),
        "duplicate_ids": duplicate_ids
    }

    logger.info("=" * 60)
    logger.info("处理完成统计:")
    logger.info(f"  ROB 数据集总数: {stats['total_rob_records']}")
    logger.info(f"  随机选择的 ROB 数据: {stats['sampled_rob_records']}")
    logger.info(f"  SSR 数据集总数: {stats['total_ssr_records']}")
    logger.info(f"  合并后总记录数: {stats['merged_total']}")
    logger.info(f"  SSR 数据添加数: {stats['ssr_added']}")
    logger.info(f"  ROB 数据添加数: {stats['rob_added']}")
    logger.info(f"  重复 id 数量: {stats['duplicate_ids_count']}")
    if duplicate_ids:
        logger.warning(f"  重复的 id 列表: {duplicate_ids}")
    logger.info("=" * 60)

    return stats


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(
        description="构建证据忠实度一致性的数据集，整合 rob_dataset 和 SSR_Cochrane 数据"
    )
    parser.add_argument(
        "--rob_dataset",
        type=str,
        default="data/rob_dataset_merged_with_sentences.json",
        help="rob_dataset_merged_with_sentences.json 文件路径（默认: data/rob_dataset_merged_with_sentences.json）"
    )
    parser.add_argument(
        "--ssr_dataset",
        type=str,
        default="data/SSR_Cochrane_processed.json",
        help="SSR_Cochrane_processed.json 文件路径（默认: data/SSR_Cochrane_processed.json）"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/ssr_dataset_merged.json",
        help="输出的 JSON 文件路径（默认: data/ssr_dataset_merged.json）"
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=500,
        help="从 rob_dataset 中随机选择的数据条数（默认: 500）"
    )
    parser.add_argument(
        "--random_seed",
        type=int,
        default=42,
        help="随机种子（默认: 42）"
    )

    args = parser.parse_args()

    # 获取脚本所在目录
    script_dir = Path(__file__).parent
    project_root = script_dir.parent

    # 设置路径
    rob_dataset_path = project_root / args.rob_dataset
    ssr_dataset_path = project_root / args.ssr_dataset
    output_path = project_root / args.output

    # 检查输入文件是否存在
    if not rob_dataset_path.exists():
        logger.error(f"ROB 数据集文件不存在: {rob_dataset_path}")
        return

    if not ssr_dataset_path.exists():
        logger.error(f"SSR 数据集文件不存在: {ssr_dataset_path}")
        return

    logger.info("=" * 60)
    logger.info("构建证据忠实度一致性的数据集")
    logger.info("=" * 60)
    logger.info(f"ROB 数据集: {rob_dataset_path}")
    logger.info(f"SSR 数据集: {ssr_dataset_path}")
    logger.info(f"输出文件: {output_path}")
    logger.info(f"随机选择数量: {args.sample_size}")
    logger.info(f"随机种子: {args.random_seed}")
    logger.info("=" * 60)

    try:
        # 执行构建
        stats = construct_ssr_dataset(
            rob_dataset_path=rob_dataset_path,
            ssr_dataset_path=ssr_dataset_path,
            output_path=output_path,
            sample_size=args.sample_size,
            random_seed=args.random_seed
        )
        logger.success("数据集构建完成！")
        return stats
    except Exception as e:
        logger.exception(f"构建数据集时发生错误: {e}")
        raise


if __name__ == "__main__":
    main()
