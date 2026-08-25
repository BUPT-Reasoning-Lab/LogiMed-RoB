#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查 PDF 文件是否已正确转换为 Markdown 格式
判断标准：检查输出目录中是否存在对应的子目录和必要的输出文件
"""
import shutil
import sys
from pathlib import Path

from loguru import logger


def is_pdf_processed(pdf_path: Path, output_dir: Path) -> tuple[bool, list[str]]:
    """
    检查 PDF 文件是否已被正确处理

    Args:
        pdf_path: PDF 文件路径
        output_dir: 输出目录

    Returns:
        (是否已处理, 缺失文件列表)
    """
    pdf_file_name = pdf_path.stem
    pdf_output_dir = output_dir / pdf_file_name

    # 检查子目录是否存在
    if not pdf_output_dir.exists() or not pdf_output_dir.is_dir():
        return False, [f"子目录不存在: {pdf_output_dir}"]

    # 检查必要的输出文件
    required_files = [
        f"{pdf_file_name}.md",  # Markdown 文件
        f"{pdf_file_name}_middle.json",  # 中间 JSON
        f"{pdf_file_name}_content_list.json",  # 内容列表
        f"{pdf_file_name}_origin.pdf",  # 原始 PDF 备份
    ]

    missing_files = []
    for file_name in required_files:
        file_path = pdf_output_dir / file_name
        if not file_path.exists() or not file_path.is_file():
            missing_files.append(file_name)

    # 如果所有必要文件都存在，则认为已正确处理
    is_processed = len(missing_files) == 0
    return is_processed, missing_files


def check_paper_md(
    pdf_dir: str,
    output_dir: str,
    delete_incomplete: bool = True,
) -> dict:
    """
    检查 PDF 文件转换状态

    Args:
        pdf_dir: PDF 文件所在目录
        output_dir: 输出目录
        delete_incomplete: 是否删除未完整处理的输出目录，默认为 True

    Returns:
        包含检查结果的字典
    """
    pdf_dir = Path(pdf_dir)
    output_dir = Path(output_dir)

    # 确保输出目录存在
    output_dir.mkdir(parents=True, exist_ok=True)

    # 查找所有 PDF 文件
    pdf_files = list(pdf_dir.glob('*.pdf'))
    total_files = len(pdf_files)

    logger.info(f"正在检查 {total_files} 个 PDF 文件...")

    processed_files = []
    unprocessed_files = []
    incomplete_dirs = []

    for pdf_path in pdf_files:
        is_processed, missing_files = is_pdf_processed(pdf_path, output_dir)

        if is_processed:
            processed_files.append(pdf_path.name)
            logger.debug(f"✓ {pdf_path.name} - 已正确处理")
        else:
            unprocessed_files.append(pdf_path.name)
            pdf_file_name = pdf_path.stem
            pdf_output_dir = output_dir / pdf_file_name

            logger.warning(f"✗ {pdf_path.name} - 未正确处理")
            if missing_files:
                logger.warning(f"  缺失文件: {', '.join(missing_files)}")

            # 如果输出目录存在但不完整，记录并准备删除
            if pdf_output_dir.exists():
                incomplete_dirs.append(pdf_output_dir)

    # 删除未完整处理的输出目录
    if delete_incomplete and incomplete_dirs:
        logger.info(f"\n正在删除 {len(incomplete_dirs)} 个未完整处理的输出目录...")
        for incomplete_dir in incomplete_dirs:
            try:
                shutil.rmtree(incomplete_dir)
                logger.info(f"  已删除: {incomplete_dir}")
            except Exception as e:
                logger.error(f"  删除失败: {incomplete_dir} - {e}")

    # 输出统计信息
    logger.info("=" * 60)
    logger.info("检查完成！")
    logger.info(f"总计: {total_files} 个 PDF 文件")
    logger.info(f"已正确处理: {len(processed_files)} 个")
    logger.info(f"未正确处理: {len(unprocessed_files)} 个")
    if delete_incomplete:
        logger.info(f"已删除未完整目录: {len(incomplete_dirs)} 个")
    logger.info("=" * 60)

    if unprocessed_files:
        logger.info("\n未正确处理的文件列表:")
        for file_name in unprocessed_files:
            logger.info(f"  - {file_name}")

    return {
        "total": total_files,
        "processed": len(processed_files),
        "unprocessed": len(unprocessed_files),
        "processed_files": processed_files,
        "unprocessed_files": unprocessed_files,
        "deleted_dirs": len(incomplete_dirs) if delete_incomplete else 0,
    }


def main():
    """主函数"""
    # 获取脚本所在目录
    script_dir = Path(__file__).parent
    project_root = script_dir.parent

    # 设置 PDF 目录和输出目录
    pdf_dir = project_root / "data" / "paper_pdf"
    output_dir = project_root / "data" / "paper_md"

    # 检查 PDF 目录是否存在
    if not pdf_dir.exists():
        logger.error(f"PDF 目录不存在: {pdf_dir}")
        sys.exit(1)

    logger.info("=" * 60)
    logger.info("检查 PDF 转换状态")
    logger.info("=" * 60)
    logger.info(f"PDF 目录: {pdf_dir}")
    logger.info(f"输出目录: {output_dir}")
    logger.info("=" * 60)

    # 执行检查
    result = check_paper_md(
        pdf_dir=str(pdf_dir),
        output_dir=str(output_dir),
        delete_incomplete=True,  # 删除未完整处理的输出目录
    )

    # 如果有未处理的文件，返回非零退出码
    if result["unprocessed"] > 0:
        sys.exit(1)


if __name__ == '__main__':
    main()

