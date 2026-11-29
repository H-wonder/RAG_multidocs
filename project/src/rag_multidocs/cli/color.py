"""终端着色：命中词高亮、引用编号着色。

统一遵循关闭条件：stdout 非 TTY、设置了 ``NO_COLOR``、或 ``TERM=dumb`` 时
一律返回纯文本（不插 ANSI 转义），保证管道/测试/CI 输出干净。
"""

from __future__ import annotations

import os
import re
import sys

# 引用编号循环使用的 ANSI 前景色码
CITATION_COLORS = ("1;31", "1;32", "1;33", "1;34", "1;35", "1;36")

_CITATION_RE = re.compile(r"\[(\d+)\]")


def enabled() -> bool:
    return (
        sys.stdout.isatty()
        and not os.environ.get("NO_COLOR")
        and os.environ.get("TERM") != "dumb"
    )


def color(text: str, code: str) -> str:
    if not enabled() or not text:
        return text
    return f"\033[{code}m{text}\033[0m"


def highlight(text: str, terms, code: str = "1;33") -> str:
    """把 ``text`` 中出现的 ``terms``（大小写不敏感）用颜色包裹。"""
    if not enabled() or not terms or not text:
        return text
    lowered = text.lower()
    spans: list[tuple[int, int]] = []
    for term in terms:
        term = str(term).lower()
        if not term:
            continue
        start = 0
        while True:
            idx = lowered.find(term, start)
            if idx < 0:
                break
            spans.append((idx, idx + len(term)))
            start = idx + len(term)
    if not spans:
        return text

    spans.sort()
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    parts: list[str] = []
    pos = 0
    for start, end in merged:
        parts.append(text[pos:start])
        parts.append(f"\033[{code}m{text[start:end]}\033[0m")
        pos = end
    parts.append(text[pos:])
    return "".join(parts)


def citation_color(index: int) -> str:
    return CITATION_COLORS[(index - 1) % len(CITATION_COLORS)]


def highlight_citations(text: str) -> str:
    """把形如 ``[1]`` ``[2]`` 的引用标记按编号着色（编号相同则颜色一致）。"""
    if not enabled() or not text:
        return text

    def _repl(match: re.Match) -> str:
        index = int(match.group(1))
        return color(match.group(0), citation_color(index))

    return _CITATION_RE.sub(_repl, text)


def query_terms(query: str) -> list[str]:
    """把查询拆成用于高亮的词项（英文按空格分词，中文整段作为一个词项）。"""
    return [term for term in (query or "").split() if term]


__all__ = [
    "CITATION_COLORS",
    "citation_color",
    "color",
    "enabled",
    "highlight",
    "highlight_citations",
    "query_terms",
]
