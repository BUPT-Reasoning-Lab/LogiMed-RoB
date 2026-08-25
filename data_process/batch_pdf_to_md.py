#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量将 PDF 文件转换为 Markdown 格式
使用 MinerU 进行解析，最大程度保留 PDF 信息（表格、图片、公式等）
"""
import json
import os
import sys
import signal
import atexit
from pathlib import Path

from loguru import logger

# 设置模型源为 modelscope（在导入 mineru 之前设置）
os.environ['MINERU_MODEL_SOURCE'] = "modelscope"

from mineru.cli.common import read_fn, prepare_env
from mineru.data.data_reader_writer import FileBasedDataWriter
from mineru.utils.draw_bbox import draw_layout_bbox
from mineru.utils.enum_class import MakeMode
from mineru.backend.vlm.vlm_analyze import doc_analyze as vlm_doc_analyze
from mineru.backend.vlm.vlm_middle_json_mkcontent import union_make as vlm_union_make
from mineru.utils.guess_suffix_or_lang import guess_suffix_by_path
from mineru.cli.common import convert_pdf_bytes_to_bytes_by_pypdfium2


def is_pdf_processed(pdf_path: Path, output_dir: Path) -> bool:
    """
    检查 PDF 文件是否已被正确处理

    Args:
        pdf_path: PDF 文件路径
        output_dir: 输出目录

    Returns:
        是否已处理
    """
    pdf_file_name = pdf_path.stem
    pdf_output_dir = output_dir / pdf_file_name

    # 检查子目录是否存在
    if not pdf_output_dir.exists() or not pdf_output_dir.is_dir():
        return False

    # 检查必要的输出文件
    required_files = [
        f"{pdf_file_name}.md",  # Markdown 文件
        f"{pdf_file_name}_middle.json",  # 中间 JSON
        f"{pdf_file_name}_content_list.json",  # 内容列表
        f"{pdf_file_name}_origin.pdf",  # 原始 PDF 备份
    ]

    for file_name in required_files:
        file_path = pdf_output_dir / file_name
        if not file_path.exists() or not file_path.is_file():
            return False

    # 所有必要文件都存在，则认为已正确处理
    return True


def batch_convert_pdf_to_md(
    pdf_dir: str,
    output_dir: str,
    backend: str = "vllm-engine",
    lang: str = "en",
    start_page_id: int = 0,
    end_page_id: int = None,
):
    """
    批量将 PDF 文件转换为 Markdown 格式

    Args:
        pdf_dir: PDF 文件所在目录
        output_dir: 输出目录
        backend: 解析后端，默认为 "vllm-engine"（对应 vlm-vllm-engine）
        lang: 语言选项，默认为 "en"（英文），可选值：'ch', 'en', 'korean', 'japan' 等
        start_page_id: 起始页码，默认为 0
        end_page_id: 结束页码，默认为 None（解析到文档末尾）
    """
    pdf_dir = Path(pdf_dir)
    output_dir = Path(output_dir)

    # 确保输出目录存在
    output_dir.mkdir(parents=True, exist_ok=True)

    # 查找所有 PDF 文件
    pdf_suffixes = ["pdf"]
    doc_path_list = []

    logger.info(f"正在扫描目录: {pdf_dir}")
    for doc_path in pdf_dir.glob('*.pdf'):
        if guess_suffix_by_path(doc_path) in pdf_suffixes:
            doc_path_list.append(doc_path)

    total_files = len(doc_path_list)
    logger.info(f"找到 {total_files} 个 PDF 文件")

    if total_files == 0:
        logger.warning(f"在目录 {pdf_dir} 中未找到 PDF 文件")
        return

    # 批量处理每个 PDF 文件
    parse_method = "vlm"
    success_count = 0
    fail_count = 0
    skipped_count = 0

    for idx, pdf_path in enumerate(doc_path_list, 1):
        # 检查是否已经处理过（实现等幂性）
        if is_pdf_processed(pdf_path, output_dir):
            logger.info(f"[{idx}/{total_files}] 跳过已处理: {pdf_path.name}")
            skipped_count += 1
            continue

        try:
            logger.info(f"[{idx}/{total_files}] 正在处理: {pdf_path.name}")

            # 读取 PDF 文件
            pdf_bytes = read_fn(pdf_path)

            # 如果指定了页码范围，进行裁剪
            if start_page_id > 0 or end_page_id is not None:
                pdf_bytes = convert_pdf_bytes_to_bytes_by_pypdfium2(
                    pdf_bytes, start_page_id, end_page_id
                )

            # 准备输出目录：为每个 PDF 创建独立的子目录
            pdf_file_name = str(Path(pdf_path).stem)
            # 创建以 PDF 文件名命名的子目录，所有相关文件都将保存在此目录下
            # 目录结构示例：
            #   output_dir/
            #     {pdf_file_name}/
            #       {pdf_file_name}.md              # Markdown 文件
            #       {pdf_file_name}_middle.json     # 中间 JSON
            #       {pdf_file_name}_content_list.json  # 内容列表
            #       {pdf_file_name}_origin.pdf      # 原始 PDF 备份
            #       {pdf_file_name}_layout.pdf      # 布局可视化
            #       images/                         # 图片目录（由 prepare_env 创建）
            #       ...                             # 其他 MinerU 生成的目录
            pdf_output_dir = output_dir / pdf_file_name
            pdf_output_dir.mkdir(parents=True, exist_ok=True)

            # 使用 prepare_env 准备 MinerU 需要的目录结构
            # prepare_env 会在 pdf_output_dir 下创建子目录结构（如 images 等）
            # 返回的 local_image_dir 和 local_md_dir 是实际使用的目录路径
            local_image_dir, local_md_dir = prepare_env(pdf_output_dir, pdf_file_name, parse_method)
            image_writer = FileBasedDataWriter(local_image_dir)
            md_writer = FileBasedDataWriter(local_md_dir)

            # 使用 VLM 后端进行文档分析
            # 注意：vlm-vllm-engine 会自动处理表格和公式
            middle_json, infer_result = vlm_doc_analyze(
                pdf_bytes,
                image_writer=image_writer,
                backend=backend,
                server_url=None
            )

            pdf_info = middle_json["pdf_info"]

            # 处理输出文件 - 所有文件都保存在 pdf_output_dir 或其子目录下
            # 1. 绘制布局边界框（可选，用于调试）
            draw_layout_bbox(pdf_info, pdf_bytes, str(pdf_output_dir), f"{pdf_file_name}_layout.pdf")

            # 2. 生成 Markdown 文件（包含表格、图片、公式等）
            # 计算图片目录的相对路径（相对于 Markdown 文件位置）
            # local_image_dir 可能是 pdf_output_dir 下的某个子目录，需要计算相对路径
            image_dir = os.path.relpath(local_image_dir, pdf_output_dir)
            md_content_str = vlm_union_make(pdf_info, MakeMode.MM_MD, image_dir)
            # 将 Markdown 文件直接保存到 pdf_output_dir 根目录
            md_file_path = pdf_output_dir / f"{pdf_file_name}.md"
            with open(md_file_path, 'w', encoding='utf-8') as f:
                f.write(md_content_str)

            # 3. 保存中间 JSON（包含完整的结构化信息）
            middle_json_path = pdf_output_dir / f"{pdf_file_name}_middle.json"
            with open(middle_json_path, 'w', encoding='utf-8') as f:
                json.dump(middle_json, f, ensure_ascii=False, indent=4)

            # 4. 保存内容列表 JSON
            content_list = vlm_union_make(pdf_info, MakeMode.CONTENT_LIST, image_dir)
            content_list_path = pdf_output_dir / f"{pdf_file_name}_content_list.json"
            with open(content_list_path, 'w', encoding='utf-8') as f:
                json.dump(content_list, f, ensure_ascii=False, indent=4)

            # 5. 保存原始 PDF（备份）
            origin_pdf_path = pdf_output_dir / f"{pdf_file_name}_origin.pdf"
            with open(origin_pdf_path, 'wb') as f:
                f.write(pdf_bytes)

            logger.success(f"✓ 成功处理: {pdf_path.name}")
            logger.info(f"  输出目录: {pdf_output_dir}")
            success_count += 1

        except Exception as e:
            logger.error(f"✗ 处理失败: {pdf_path.name}")
            logger.exception(e)
            fail_count += 1
            continue

    # 输出统计信息
    logger.info("=" * 60)
    logger.info(f"批量转换完成！")
    logger.info(f"总计: {total_files} 个文件")
    logger.info(f"成功: {success_count} 个")
    logger.info(f"失败: {fail_count} 个")
    logger.info(f"跳过: {skipped_count} 个（已处理）")
    logger.info(f"输出目录: {output_dir}")
    logger.info("=" * 60)


def cleanup_resources():
    """
    清理资源，确保进程组和引擎正确关闭

    注意：
    - 这是防御性清理，用于解决 MinerU vllm-engine 后端的资源清理问题
    - 如果看到 "destroy_process_group() was not called" 警告，这个函数会尝试清理
    - 如果看到 "EngineCore_DP0 died unexpectedly" 错误，这通常不影响输出结果
      但可能表示资源未正确释放，此函数会尝试清理相关资源
    """
    try:
        # 尝试清理 PyTorch 分布式进程组（如果存在）
        import torch
        if torch.distributed.is_initialized():
            logger.debug("正在清理 PyTorch 分布式进程组...")
            torch.distributed.destroy_process_group()
    except ImportError:
        # torch 未安装或不可用，忽略
        pass
    except Exception as e:
        # 忽略清理错误，避免影响主程序退出
        logger.debug(f"清理资源时出现异常（可忽略）: {e}")


def signal_handler(signum, frame):
    """处理中断信号，确保资源清理"""
    logger.warning(f"收到信号 {signum}，正在清理资源并退出...")
    cleanup_resources()
    sys.exit(0)


def main():
    """主函数"""
    # 注册清理函数和信号处理器
    atexit.register(cleanup_resources)
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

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
    logger.info("PDF 批量转换为 Markdown")
    logger.info("=" * 60)
    logger.info(f"PDF 目录: {pdf_dir}")
    logger.info(f"输出目录: {output_dir}")
    logger.info(f"模型源: {os.environ.get('MINERU_MODEL_SOURCE', 'default')}")
    logger.info(f"解析后端: vlm-vllm-engine")
    logger.info("=" * 60)

    try:
        # 执行批量转换
        batch_convert_pdf_to_md(
            pdf_dir=str(pdf_dir),
            output_dir=str(output_dir),
            backend="vllm-engine",  # 对应 vlm-vllm-engine
            lang="en",  # 根据实际 PDF 语言调整，英文论文使用 "en"
            start_page_id=0,
            end_page_id=None,
        )
    except KeyboardInterrupt:
        logger.warning("用户中断操作")
        cleanup_resources()
        sys.exit(0)
    except Exception as e:
        logger.error(f"程序执行出错: {e}")
        logger.exception(e)
        cleanup_resources()
        sys.exit(1)
    finally:
        # 确保资源被清理
        cleanup_resources()


if __name__ == '__main__':
    main()

