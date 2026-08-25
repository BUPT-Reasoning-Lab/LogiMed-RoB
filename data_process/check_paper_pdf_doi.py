#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
比较 paper_pdf 文件夹中的PDF文件名和 RCT_ROB2_unique_doi.txt 中的DOI列表
检查哪些文件多了，哪些文件少了
"""

import os
from pathlib import Path

from loguru import logger


def normalize_filename(filename):
    """
    将PDF文件名转换为DOI格式
    去掉.pdf后缀，将冒号替换为斜杠
    """
    # 去掉.pdf后缀
    if filename.endswith('.pdf'):
        filename = filename[:-4]
    # 将冒号替换为斜杠
    doi = filename.replace(':', '/')
    return doi


def load_doi_list(txt_file):
    """
    从txt文件中加载DOI列表
    """
    dois = set()
    with open(txt_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:  # 忽略空行
                dois.add(line)
    return dois


def get_pdf_dois(pdf_dir):
    """
    从PDF文件夹中获取所有DOI（去掉.pdf后缀并转换格式）
    """
    dois = set()
    pdf_path = Path(pdf_dir)

    if not pdf_path.exists():
        logger.error(f"文件夹 {pdf_dir} 不存在")
        return dois

    for file in pdf_path.glob('*.pdf'):
        doi = normalize_filename(file.name)
        dois.add(doi)

    return dois


def main():
    # 设置路径
    base_dir = Path(__file__).parent.parent
    pdf_dir = base_dir / 'data' / 'paper_pdf'
    doi_txt = base_dir / 'data' / 'RCT_ROB2_unique_doi.txt'

    logger.info("=" * 60)
    logger.info("PDF文件与DOI列表比较工具")
    logger.info("=" * 60)

    # 加载DOI列表
    logger.info(f"正在读取DOI列表: {doi_txt}")
    txt_dois = load_doi_list(doi_txt)
    logger.info(f"DOI列表中共有 {len(txt_dois)} 个DOI")

    # 获取PDF文件对应的DOI
    logger.info(f"正在扫描PDF文件夹: {pdf_dir}")
    pdf_dois = get_pdf_dois(pdf_dir)
    logger.info(f"PDF文件夹中共有 {len(pdf_dois)} 个PDF文件")

    # 找出差异
    # 在PDF中但不在txt中的（多了的）
    extra_pdfs = pdf_dois - txt_dois
    # 在txt中但不在PDF中的（少了的）
    missing_pdfs = txt_dois - pdf_dois

    # 输出结果
    logger.info("=" * 60)
    logger.info("比较结果")
    logger.info("=" * 60)

    logger.info(f"PDF文件数量: {len(pdf_dois)}")
    logger.info(f"DOI列表数量: {len(txt_dois)}")

    if extra_pdfs:
        logger.warning(f"⚠️  多了 {len(extra_pdfs)} 个PDF文件（在PDF文件夹中但不在DOI列表中）:")
        logger.info("-" * 60)
        for doi in sorted(extra_pdfs):
            logger.warning(f"  • {doi}")
    else:
        logger.success("✅ 没有多余的PDF文件")

    if missing_pdfs:
        logger.warning(f"⚠️  少了 {len(missing_pdfs)} 个PDF文件（在DOI列表中但不在PDF文件夹中）:")
        logger.info("-" * 60)
        for doi in sorted(missing_pdfs):
            logger.warning(f"  • {doi}")

        # 保存缺失的DOI到文件
        missing_doi_file = base_dir / 'data' / 'missing_pdfs.txt'
        logger.info(f"正在保存缺失的DOI到文件: {missing_doi_file}")
        with open(missing_doi_file, 'w', encoding='utf-8') as f:
            for doi in sorted(missing_pdfs):
                f.write(doi + '\n')
        logger.success(f"✅ 已保存 {len(missing_pdfs)} 个缺失的DOI到 {missing_doi_file}")
    else:
        logger.success("✅ 没有缺失的PDF文件")

    if not extra_pdfs and not missing_pdfs:
        logger.success("🎉 完美匹配！所有文件都一致。")

    # 统计信息
    logger.info("=" * 60)
    logger.info("统计摘要")
    logger.info("=" * 60)
    logger.info(f"PDF文件总数: {len(pdf_dois)}")
    logger.info(f"DOI列表总数: {len(txt_dois)}")
    logger.info(f"匹配的文件数: {len(pdf_dois & txt_dois)}")
    logger.info(f"多余的PDF文件数: {len(extra_pdfs)}")
    logger.info(f"缺失的PDF文件数: {len(missing_pdfs)}")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()

