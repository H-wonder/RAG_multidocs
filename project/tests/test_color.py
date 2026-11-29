"""终端着色：命中词高亮、引用编号着色、关闭条件。"""

import sys

from rag_multidocs.cli.color import (
    highlight,
    highlight_citations,
    query_terms,
)


def _enable_color(monkeypatch):
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")


def test_highlight_wraps_matching_term(monkeypatch):
    _enable_color(monkeypatch)
    result = highlight("检索增强生成需要检索器", ["检索"])
    assert "\033[1;33m检索\033[0m" in result


def test_highlight_disabled_without_tty(monkeypatch):
    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
    monkeypatch.setenv("TERM", "xterm-256color")
    result = highlight("检索增强", ["检索"])
    assert "\033[" not in result


def test_highlight_citations_colors_each_index(monkeypatch):
    _enable_color(monkeypatch)
    result = highlight_citations("答案见 [1] 和 [2]。")
    assert "\033[1;31m[1]\033[0m" in result  # 编号1 -> 红
    assert "\033[1;32m[2]\033[0m" in result  # 编号2 -> 绿


def test_highlight_citations_disabled_without_tty(monkeypatch):
    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
    monkeypatch.setenv("TERM", "xterm-256color")
    result = highlight_citations("答案 [1]。")
    assert "\033[" not in result
    assert result == "答案 [1]。"


def test_query_terms_splits_whitespace():
    assert query_terms("检索 增强") == ["检索", "增强"]
    assert query_terms("检索增强生成") == ["检索增强生成"]
    assert query_terms("") == []
