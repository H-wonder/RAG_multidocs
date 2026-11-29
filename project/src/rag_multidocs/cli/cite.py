"""``rag-cli cite``：把命中 PDF 页面的 bbox 区域裁剪成 PNG。

bbox 采用与索引/命中一致的归一化坐标 ``[x0, y0, x1, y1]``（0..1000，千分比，
x 相对页宽、y 相对页高）。``source`` 是 PDF 的真实路径（相对当前目录或绝对路径）。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _parse_bbox(value) -> list[float] | None:
    """把 ``x0,y0,x1,y1`` 或 JSON 数组解析成 ``[x0, y0, x1, y1]``（0..1000）。

    空值返回 ``None``，表示不裁剪、渲染整页。
    """
    if value in (None, ""):
        return None
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            box = json.loads(text)
        else:
            box = [float(part) for part in text.split(",")]
    else:
        box = list(value)

    if len(box) != 4:
        raise ValueError(f"bbox 应为 4 个数字 [x0,y0,x1,y1]，收到 {len(box)} 个")
    result = [float(x) for x in box]
    if not (
        0 <= result[0] <= result[2] <= 1000
        and 0 <= result[1] <= result[3] <= 1000
    ):
        raise ValueError("bbox 坐标应在 0..1000 范围内且 x0<=x1、y0<=y1")
    return result


def render_citation(source, page, bbox=None, out=None, *, dpi: int = 150) -> Path:
    """渲染 ``source`` 的第 ``page`` 页并裁剪 bbox 区域，保存 PNG，返回输出路径。

    ``page`` 从 1 起（与命中里的页码一致）。PyMuPDF 只在真正裁剪 PDF 时才导入，
    其余模块不因此依赖它。
    """
    try:
        import pymupdf as fitz  # PyMuPDF 1.24+ 的导入名
    except ImportError:
        try:
            import fitz  # 旧导入名（PyMuPDF < 1.24）
        except ImportError as exc:
            raise RuntimeError("cite 需要 PyMuPDF：pip install PyMuPDF") from exc

    source_path = Path(source)
    if not source_path.is_file():
        raise FileNotFoundError(f"找不到文件: {source_path}")

    box = _parse_bbox(bbox)
    try:
        document = fitz.open(str(source_path))
    except Exception as exc:  # 密码保护 / 损坏 / 非 PDF
        raise RuntimeError(f"无法打开 PDF: {source_path}（{exc}）") from exc

    try:
        if not (1 <= int(page) <= document.page_count):
            raise ValueError(f"页码 {page} 超出范围（共 {document.page_count} 页）")
        pdf_page = document[int(page) - 1]

        clip = None
        if box is not None:
            rect = pdf_page.rect
            clip = fitz.Rect(
                box[0] / 1000 * rect.width,
                box[1] / 1000 * rect.height,
                box[2] / 1000 * rect.width,
                box[3] / 1000 * rect.height,
            )

        pixmap = pdf_page.get_pixmap(clip=clip, dpi=dpi)
        if out:
            output = Path(out)
        else:
            output = (
                Path(tempfile.gettempdir())
                / f"citation-{source_path.stem}-p{page}-{int(time.time())}.png"
            )
        output.parent.mkdir(parents=True, exist_ok=True)
        pixmap.save(str(output))
        return output
    finally:
        document.close()


def _open(path: Path) -> None:
    """尽力用系统默认程序打开生成的图片；打不开不报错。"""
    if sys.platform == "darwin":
        cmd = ["open", str(path)]
    elif os.name == "nt":
        cmd = ["cmd", "/c", "start", "", str(path)]
    else:
        cmd = ["xdg-open", str(path)]
    try:
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        print("已生成图片，但无法自动打开。", file=sys.stderr)


def cmd_cite(args: argparse.Namespace) -> int:
    try:
        output = render_citation(args.source, args.page, bbox=args.bbox, out=args.out)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"[CITE_ERROR] {exc}", file=sys.stderr)
        return 2
    print(str(output))
    if args.open:
        _open(output)
    return 0


__all__ = ["cmd_cite", "render_citation"]
