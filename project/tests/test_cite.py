import pytest

from rag_multidocs.cli import main
from rag_multidocs.cli.cite import _parse_bbox, render_citation
from rag_multidocs.cli.repl import Session
from rag_multidocs.config import Settings

try:
    import pymupdf as fitz  # PyMuPDF 1.24+
except ImportError:
    fitz = pytest.importorskip("fitz", reason="cite 需要 PyMuPDF")


def _make_pdf(tmp_path):
    """生成一个 200x400 的单页 PDF，供裁剪测试使用。"""
    path = tmp_path / "sample.pdf"
    document = fitz.open()
    page = document.new_page(width=200, height=400)
    page.insert_text((10, 50), "检索增强生成")
    document.save(str(path))
    document.close()
    return path


def test_parse_bbox_formats():
    assert _parse_bbox("100,200,900,500") == [100.0, 200.0, 900.0, 500.0]
    assert _parse_bbox("[100,200,900,500]") == [100.0, 200.0, 900.0, 500.0]
    assert _parse_bbox("") is None
    assert _parse_bbox(None) is None
    with pytest.raises(ValueError):
        _parse_bbox("100,200")
    with pytest.raises(ValueError):
        _parse_bbox("900,200,100,500")  # x0 > x1


def test_render_citation_creates_png(tmp_path):
    pdf = _make_pdf(tmp_path)
    out = render_citation(pdf, 1, bbox="0,0,500,1000", out=str(tmp_path / "c.png"))
    assert out.is_file()
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_cite_cli_renders_and_prints_path(tmp_path, capsys):
    pdf = _make_pdf(tmp_path)
    out = tmp_path / "cite.png"
    code = main(
        [
            "cite", "--source", str(pdf), "--page", "1",
            "--bbox", "0,0,1000,1000", "--out", str(out),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert str(out) in captured.out
    assert out.is_file()


def test_cite_missing_file(tmp_path, capsys):
    code = main(
        [
            "cite", "--source", str(tmp_path / "missing.pdf"),
            "--page", "1", "--bbox", "0,0,1000,1000",
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "[CITE_ERROR]" in captured.err


def test_cite_invalid_bbox(tmp_path, capsys):
    pdf = _make_pdf(tmp_path)
    code = main(
        [
            "cite", "--source", str(pdf), "--page", "1",
            "--bbox", "0,0,2000,1000",
        ]
    )
    assert code == 2
    assert "[CITE_ERROR]" in capsys.readouterr().err


def test_repl_cite_renders_from_last_hit(tmp_path, capsys):
    pdf = _make_pdf(tmp_path)
    config = tmp_path / "config.json"
    Settings(
        data_dir=str(tmp_path / "data"),
        index_backend="keyword",
        credentials_file=str(tmp_path / "creds.json"),
    ).save(config)

    session = Session(str(config))
    session._last_hits = [{"source": str(pdf), "page": 1, "bbox": "[0,0,1000,1000]"}]
    session.dispatch("/cite 1")
    assert ".png" in capsys.readouterr().out
