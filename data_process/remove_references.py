#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
删除 batch_pdf_to_md.py 输出的 Markdown 文件中的参考文献部分及其之后的所有内容
专门适配 batch_pdf_to_md.py 的输出目录结构：data/paper_md/{pdf_file_name}/{pdf_file_name}.md

使用正则表达式匹配，兼容多种标题格式（#、##、### 等）和空格方式
支持 REFERENCES 和 REFERENCE（大小写不敏感）
"""
import re
import sys
from pathlib import Path

from loguru import logger


def remove_references_from_content(content: str) -> str:
    """
    使用正则表达式删除 Markdown 文件中的参考文献部分及其之后的所有内容

    Args:
        content: Markdown 文件内容

    Returns:
        删除参考文献部分后的内容
    """
    # 正则表达式模式：
    # - ^\s*: 匹配行首的任意空格（包括0个）
    # - #{0,6}: 匹配0到6个 # 符号（0个表示普通文本行，1-6个表示Markdown标题级别）
    # - \s+: 匹配一个或多个空格（当有#时）或 \s* 匹配0个或多个空格（当没有#时）
    # - (?:REFERENCE|REFERENCES): 匹配 REFERENCE 或 REFERENCES（非捕获组）
    # - \s*: 匹配标题后的任意空格（包括0个）
    # - $: 行尾
    # re.IGNORECASE: 大小写不敏感
    # re.MULTILINE: 多行模式，^ 和 $ 匹配每一行的开始和结束

    pattern = r'^\s*#{0,6}\s+(?:REFERENCE|REFERENCES)\s*$'

    # 使用 re.MULTILINE 和 re.IGNORECASE 标志
    match = re.search(pattern, content, flags=re.MULTILINE | re.IGNORECASE)

    if match:
        # 找到匹配位置，删除从该位置开始的所有内容
        start_pos = match.start()
        return content[:start_pos].rstrip() + '\n'
    else:
        # 如果没有找到，返回原内容
        return content


def process_markdown_file(file_path: Path, overwrite: bool = False) -> str:
    """
    处理单个 Markdown 文件，删除参考文献部分

    Args:
        file_path: Markdown 文件路径
        overwrite: 是否覆盖原文件，默认为 False（另存为新文件）

    Returns:
        处理结果："success"=已处理, "skipped"=未找到参考文献, "failed"=处理失败
    """
    try:
        # 读取文件内容
        with open(file_path, 'r', encoding='utf-8') as f:
            original_content = f.read()

        # 删除参考文献部分
        new_content = remove_references_from_content(original_content)

        # 确定输出文件路径
        if overwrite:
            # 覆盖原文件
            output_path = file_path
        else:
            # 另存为新文件：{原文件名}_remove_references.md
            output_path = file_path.parent / f"{file_path.stem}_remove_references.md"

        # 如果内容没有变化（未找到参考文献）
        if new_content == original_content:
            # 如果是覆盖模式，跳过处理
            if overwrite:
                logger.info(f"⊘ {file_path.parent.name}/{file_path.name} - 跳过（未找到参考文献部分）")
                return "skipped"
            else:
                # 另存为模式：即使未找到参考文献，也创建新文件（内容与原文件一致）
                with open(output_path, 'w', encoding='utf-8') as f:
                    f.write(original_content)
                logger.info(f"⊘ {file_path.parent.name}/{file_path.name} - 已另存为 {output_path.name}（未找到参考文献部分，内容与原文件一致）")
                return "skipped"

        # 写入新内容（找到并删除了参考文献）
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(new_content)

        # 计算删除的字符数
        removed_chars = len(original_content) - len(new_content)
        if overwrite:
            logger.info(f"✓ {file_path.parent.name}/{file_path.name} - 已覆盖，删除 {removed_chars} 个字符")
        else:
            logger.info(f"✓ {file_path.parent.name}/{file_path.name} - 已另存为 {output_path.name}，删除 {removed_chars} 个字符")

        return "success"

    except Exception as e:
        logger.error(f"✗ 处理文件失败 {file_path}: {e}")
        return "failed"


def batch_remove_references(paper_md_dir: Path, overwrite: bool = False) -> dict:
    """
    批量处理 batch_pdf_to_md.py 输出的 Markdown 文件，删除参考文献部分

    Args:
        paper_md_dir: paper_md 目录路径（data/paper_md）
        overwrite: 是否覆盖原文件，默认为 False（另存为新文件）

    Returns:
        包含处理结果的字典
    """
    if not paper_md_dir.exists():
        logger.error(f"目录不存在: {paper_md_dir}")
        return {"success": 0, "failed": 0, "skipped": 0}

    # 查找所有子目录（每个 PDF 对应一个子目录）
    subdirs = [d for d in paper_md_dir.iterdir() if d.is_dir()]
    total_dirs = len(subdirs)
    logger.info(f"找到 {total_dirs} 个子目录")

    success_count = 0
    failed_count = 0
    skipped_count = 0

    for subdir in subdirs:
        # 在每个子目录中查找 .md 文件
        # 根据 batch_pdf_to_md.py 的输出结构，文件名应该是 {pdf_file_name}.md
        # 排除已经处理过的文件（以 _remove_references.md 结尾的文件）
        md_files = [f for f in subdir.glob("*.md") if not f.stem.endswith('_remove_references')]

        if not md_files:
            logger.debug(f"跳过 {subdir.name}：未找到原始 .md 文件")
            continue

        # 处理每个 Markdown 文件（通常每个子目录只有一个）
        for md_file in md_files:
            result = process_markdown_file(md_file, overwrite=overwrite)
            if result == "success":
                success_count += 1
            elif result == "skipped":
                skipped_count += 1
            else:  # result == "failed"
                failed_count += 1

    logger.info("=" * 60)
    logger.info(f"处理完成: 成功 {success_count}, 跳过 {skipped_count}, 失败 {failed_count}")
    logger.info("=" * 60)

    return {
        "success": success_count,
        "failed": failed_count,
        "skipped": skipped_count,
        "total": success_count + skipped_count + failed_count
    }


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(
        description="删除 batch_pdf_to_md.py 输出的 Markdown 文件中的参考文献部分"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖原文件（默认会另存为新文件，文件名以 _remove_references.md 结尾）"
    )

    args = parser.parse_args()

    # 获取脚本所在目录
    script_dir = Path(__file__).parent
    project_root = script_dir.parent

    # 设置 Markdown 目录（与 batch_pdf_to_md.py 的输出目录一致）
    paper_md_dir = project_root / "data" / "paper_md"

    # 检查目录是否存在
    if not paper_md_dir.exists():
        logger.error(f"Markdown 目录不存在: {paper_md_dir}")
        sys.exit(1)

    overwrite = args.overwrite

    logger.info("=" * 60)
    logger.info("删除 Markdown 文件中的参考文献部分")
    logger.info("=" * 60)
    logger.info(f"Markdown 目录: {paper_md_dir}")
    logger.info(f"处理模式: {'覆盖原文件' if overwrite else '另存为新文件（_remove_references.md）'}")
    logger.info("=" * 60)

    try:
        # 执行批量处理
        batch_remove_references(
            paper_md_dir=paper_md_dir,
            overwrite=overwrite
        )
    except KeyboardInterrupt:
        logger.warning("用户中断操作")
        sys.exit(0)
    except Exception as e:
        logger.error(f"程序执行出错: {e}")
        logger.exception(e)
        sys.exit(1)


if __name__ == '__main__':
    main()

