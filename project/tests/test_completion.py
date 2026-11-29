"""rag-cli completion 子命令：生成 bash/zsh 补全脚本。"""

from rag_multidocs.cli import main


def test_completion_bash(tmp_path, capsys):
    code = main(["completion", "bash"])
    out = capsys.readouterr().out
    assert code == 0
    assert "complete -F _rag_cli" in out
    # 脚本应包含所有子命令与常见选项
    for token in ("cite", "chunks", "ingest", "search", "--source", "--bbox"):
        assert token in out


def test_completion_zsh(tmp_path, capsys):
    code = main(["completion", "zsh"])
    out = capsys.readouterr().out
    assert code == 0
    assert "#compdef rag-cli" in out
    assert "cite" in out
