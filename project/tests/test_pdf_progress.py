"""connector_pdf 的逐页进度：docparse 子进程的 DOCPARSE_EVENT 要流到回调。"""

import sys

from rag_multidocs.cli import main
from rag_multidocs.config import Settings


def _fake_docparse_repo(tmp_path):
    """造一个假 docparse 仓库：运行后往 stdout 吐进度事件 + 写 IR JSON。"""
    repo = tmp_path / "fake_docparse"
    (repo / "docparse").mkdir(parents=True)
    (repo / "docparse" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "docparse" / "__main__.py").write_text(
        """
import json
import pathlib
import sys

argv = sys.argv[1:]
outdir = "."
if "-o" in argv:
    outdir = argv[argv.index("-o") + 1]

print("DOCPARSE_EVENT " + json.dumps({"event": "page_start", "page": 1, "total": 2}), flush=True)
print("DOCPARSE_EVENT " + json.dumps({"event": "page_done", "page": 1, "total": 2, "mode": "native", "warnings": 0}), flush=True)
print("DOCPARSE_EVENT " + json.dumps({"event": "page_done", "page": 2, "total": 2, "mode": "ocr", "warnings": 1}), flush=True)

out = pathlib.Path(outdir)
out.mkdir(parents=True, exist_ok=True)
ir = {"pages": [{"number": 1, "blocks": [{"type": "title", "content": "标题", "reading_order": 0}]}], "sha256": "abc"}
(out / "result.json").write_text(json.dumps(ir), encoding="utf-8")
(out / "result.md").write_text("标题", encoding="utf-8")
""".strip(),
        encoding="utf-8",
    )
    return repo


def test_docparse_connector_relays_page_progress(tmp_path, load_plugin):
    adapter = load_plugin("connector_pdf")
    repo = _fake_docparse_repo(tmp_path)
    source = tmp_path / "doc.pdf"
    source.write_bytes(b"%PDF-1.4 fake")
    outdir = tmp_path / "out"

    engine = adapter.DocparseConnector(
        adapter.DocparseOptions(
            repo=str(repo), python=sys.executable, mode="auto", timeout_s=30
        )
    )
    events = []
    document, ir = engine.parse(source, outdir, progress=events.append)

    assert [e["event"] for e in events] == ["page_start", "page_done", "page_done"]
    assert events[1] == {"event": "page_done", "page": 1, "total": 2, "mode": "native", "warnings": 0}
    assert events[2]["mode"] == "ocr"
    assert document.source == "doc.pdf"
    assert ir["pages"][0]["blocks"][0]["content"] == "标题"


def test_docparse_connector_without_progress_still_works(tmp_path, load_plugin):
    adapter = load_plugin("connector_pdf")
    repo = _fake_docparse_repo(tmp_path)
    source = tmp_path / "doc.pdf"
    source.write_bytes(b"%PDF-1.4 fake")

    engine = adapter.DocparseConnector(
        adapter.DocparseOptions(
            repo=str(repo), python=sys.executable, mode="auto", timeout_s=30
        )
    )
    # 不传 progress 也不该挂：stdout 仍被排空，结果正常产出。
    document, ir = engine.parse(source, tmp_path / "out")
    assert document.source == "doc.pdf"
    assert ir["pages"]


def test_cli_ingest_pdf_shows_page_progress(tmp_path, project_root, capsys, monkeypatch):
    repo = _fake_docparse_repo(tmp_path)
    config = Settings(
        data_dir=str(tmp_path / "data"),
        connectors_dir=str(project_root / "connectors"),
        index_backend="keyword",
    )
    path = tmp_path / "config.json"
    config.save(path)

    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")

    monkeypatch.setenv("DOCPARSE_REPO", str(repo))
    monkeypatch.setenv("DOCPARSE_PYTHON", sys.executable)

    code = main(
        ["ingest", "--source", "pdf", "--path", str(pdf), "--config", str(path)]
    )
    err = capsys.readouterr().err
    assert code == 0
    assert "第 1/2 页" in err
    assert "第 2/2 页" in err
