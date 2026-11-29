"""Interactive REPL for RAG Multidocs (``rag-cli`` with no subcommand)."""

from __future__ import annotations

import argparse
import getpass
import os
import shlex
import sys
from pathlib import Path

from ..config import Settings
from ..credentials import (
    credentials_path,
    mask,
    permission_warning,
    set_key,
    source_of,
    unset_key,
)
from ..providers.discovery import DiscoveryError, discover_models
from ..retrieval.profiles import recommended_policies
from .asking import print_answer, print_trace, trace_summary
from .color import color as _color, highlight, query_terms
from ..providers import (
    chat_provider,
    embedding_provider,
    env_var_for_provider,
    list_chat_providers,
    list_embedding_providers,
    providers_for_env,
)
from .wizard import run_setup

ALIASES = {"?": "help", "q": "quit"}


def _prepare_terminal() -> None:
    """Some terminals advertise TERM=dumb, which disables readline editing."""
    if sys.stdout.isatty() and os.environ.get("TERM", "") in ("", "dumb"):
        os.environ["TERM"] = "xterm-256color"


_prepare_terminal()
try:  # readline is stdlib on Linux/macOS; Windows users just lose history
    import readline
except ImportError:  # pragma: no cover - platform dependent
    readline = None


HELP = """\
直接输入问题 -> 检索 + 生成答案（配置了 chat 时）
命令也可以省略开头的 /（例如 setup 等同 /setup）
/help                         显示帮助
/search <问题>                只检索，不调用 LLM
/ask <问题>                   检索并生成经证据校验的答案
/policy [名称]                查看或切换 stable/lightweight/quality/experimental
/trace                        显示上次问答的诊断摘要
/ingest auto <路径> [...]      自动识别文件，目录递归导入，含空格请加引号
/ingest <source> <路径> [...]  指定 Connector 导入
/docs [<doc_id>]              文档列表；加 doc_id 查看详情
/chunks list [--doc-id <id>]  列出 chunk（可 --page N）
/chunks show <chunk_id>       查看单个 chunk 全文
/last                         查看上次检索/问答的命中
/open <n>                     查看第 n 条命中的来源详情
/cite <n>                     裁剪第 n 条命中的 PDF 页面对应区域
/history                      显示命令历史
/stats                        索引统计
/doctor [--full] [--json]     诊断配置、依赖服务与索引
/connectors                   连接器列表
/models                       模型 provider 列表
/models test [embedding|chat] 真实调用验证 provider（可 --provider X）
/model                        打开 chat/embedding 交互选择菜单
/model <chat|embedding> <provider> [模型名] [--dim N]
                              直接设置模型并写入 config.json；
                              chat 用 none 关闭生成式问答
/keys                         查看已保存的 Key（脱敏）
/keys set <provider>          输入并保存 API Key（不回显）
/keys unset <provider>        删除已保存的 Key
/setup                        两步配置 chat/embedding 模型 + 填 Key
/config                       查看当前配置（不显示 Key）
/config show                  完整分组展示配置
/config validate              校验配置合法性
/config profiles [list|apply] 预设方案查看/切换
/clear                        清屏
/exit, /quit, /q              退出（Ctrl-D 也可以）
"""


def _input_prompt(text: str, code: str) -> str:
    """Colored prompt with readline non-printing markers.

    readline 需要 ``\\001``/``\\002`` 包住 ANSI 转义，否则会把颜色码算进
    光标列数；在长命令、粘贴和退格时会出现错位或粘贴内容异常。
    """
    prompt = _color(text, code)
    if readline is not None and prompt != text:
        return f"\001{prompt}\002"
    return prompt


def _print_hits(
    hits: list[dict],
    snippet_chars: int = 120,
    start_rank: int = 1,
    highlight_terms=None,
) -> None:
    if not hits:
        print("no hits")
        return
    for rank, hit in enumerate(hits, start=start_rank):
        section = f"  §{hit['section_path']}" if hit.get("section_path") else ""
        print(
            f"[{rank}] {hit['score']:.4f}  {hit['source']}"
            f" p{hit.get('page', 0)}{section}"
        )
        snippet = (hit.get("text") or "").replace("\n", " ")
        snippet = highlight(snippet[:snippet_chars], highlight_terms)
        print(f"    {snippet}")


PAGE_SIZE = 10


def _print_hits_paged(
    hits: list[dict], page_size: int = PAGE_SIZE, highlight_terms=None
) -> None:
    """命中分页：交互式且超过一页时才翻页，否则一次性打印。

    非交互（stdout 非 TTY，例如测试/管道）时保持原有的一次性输出，
    不阻塞在 ``input`` 上。
    """
    if not sys.stdout.isatty() or len(hits) <= page_size:
        _print_hits(hits, highlight_terms=highlight_terms)
        return
    total = len(hits)
    shown = 0
    for start in range(0, total, page_size):
        end = min(start + page_size, total)
        _print_hits(
            hits[start:end], start_rank=start + 1, highlight_terms=highlight_terms
        )
        shown = end
        if end < total:
            print(f"—— 共 {total} 条，已显示 {shown} 条，回车看下一页（q 退出）——")
            try:
                reply = input().strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if reply.lower() in ("q", "quit"):
                return


class Session:
    """Holds runtime state for one interactive session."""

    def __init__(self, config_path: str):
        self.config_path = config_path
        self.settings = Settings.load(config_path)
        self._runtime = None
        self._running = True
        self.last_trace = None
        self._last_hits: list[dict] = []
        self._last_query: str = ""

    # -- runtime ---------------------------------------------------------
    @property
    def runtime(self):
        if self._runtime is None:
            if sys.stderr.isatty():
                print(
                    "正在加载索引与嵌入模型（首次可能需要几秒）...",
                    file=sys.stderr,
                )
            from .app import build_runtime

            runtime = build_runtime(self.settings)
            if runtime.warning:
                print(f"[WARN] {runtime.warning}", file=sys.stderr)
            self._runtime = runtime
        return self._runtime

    def close(self) -> None:
        if self._runtime is not None:
            runtime, self._runtime = self._runtime, None
            runtime.close()

    def reload_settings(self, *, rebuild: bool) -> None:
        updated = Settings.load(self.config_path)
        keys = (
            "data_dir", "connectors_dir", "enabled_connectors", "docparse_repo",
            "docparse_python", "docparse_mode", "docparse_timeout_s", "index_backend",
            "fallback_to_keyword", "milvus_uri", "milvus_db", "milvus_collection",
            "milvus_dense_weight", "milvus_sparse_weight", "embed_backend",
            "embed_model", "embed_dim", "embed_base_url",
        )
        if rebuild and any(getattr(self.settings, k) != getattr(updated, k) for k in keys):
            self.close()
        elif self._runtime is not None:
            self._runtime.invalidate_chat()
        self.settings = updated

    # -- dispatch --------------------------------------------------------
    def _command_names(self) -> set[str]:
        return {name[4:] for name in dir(self) if name.startswith("cmd_")}

    def dispatch(self, line: str) -> None:
        if line.startswith("/"):
            self._run_command(line[1:])
            return

        first = line.split(None, 1)[0]
        if first in self._command_names() or first in ALIASES:
            name = ALIASES.get(first, first)
            if name not in ("exit", "quit", "help"):
                print(
                    f"提示：交互命令可以写成 /{name}；本次已按命令执行。",
                    file=sys.stderr,
                )
            rest = line[len(first):]
            self._run_command(f"{name}{rest}")
            return
        self.do_ask(line)

    def _run_command(self, text: str) -> None:
        try:
            parts = shlex.split(text)
        except ValueError as exc:
            print(f"[ERROR] 命令解析失败: {exc}", file=sys.stderr)
            return
        if not parts:
            return
        name = ALIASES.get(parts[0], parts[0])
        handler = getattr(self, f"cmd_{name}", None)
        if handler is None:
            print(f"未知命令: /{parts[0]}（输入 /help 查看）", file=sys.stderr)
            return
        handler(parts[1:])

    # -- commands --------------------------------------------------------
    def cmd_help(self, args: list[str]) -> None:
        print(HELP)

    def cmd_exit(self, args: list[str]) -> None:
        self._running = False

    def cmd_quit(self, args: list[str]) -> None:
        self._running = False

    def cmd_clear(self, args: list[str]) -> None:
        if sys.stdout.isatty():
            print("\033[2J\033[H", end="")

    def cmd_search(self, args: list[str]) -> None:
        query = " ".join(args).strip()
        if not query:
            print("用法: /search <问题>", file=sys.stderr)
            return
        hits = self.runtime.search.search(query, top_k=self.settings.rag_top_k)
        if not hits:
            print("没有检索到相关依据。")
            return
        self._last_query = query
        self._last_hits = hits
        _print_hits_paged(hits, highlight_terms=query_terms(query))

    def cmd_ask(self, args: list[str]) -> None:
        query = " ".join(args).strip()
        if not query:
            print("用法: /ask <问题>", file=sys.stderr)
            return
        self.do_ask(query)

    def cmd_policy(self, args: list[str]) -> None:
        choices = recommended_policies()
        if not args:
            print(f"当前策略 {self.settings.rag_policy}。可选 {', '.join(choices)}")
        elif len(args) == 1 and args[0].lower() in choices:
            self.settings.rag_policy = args[0].lower()
            print(f"当前会话策略 {self.settings.rag_policy}")
        else:
            print(f"用法 /policy [{'|'.join(choices)}]", file=sys.stderr)

    def cmd_trace(self, args: list[str]) -> None:
        if args:
            print("用法 /trace", file=sys.stderr)
        elif self.last_trace is None:
            print("当前会话尚无问答记录。")
        else:
            print_trace(self.last_trace)

    def cmd_ingest(self, args: list[str]) -> None:
        from .app import print_ingest_report

        parser = argparse.ArgumentParser(prog="/ingest", description="auto 自动匹配 Connector，或指定名称")
        parser.add_argument("source")
        parser.add_argument("paths", nargs="+", metavar="PATH", help="文件或目录，支持多个路径")
        parser.add_argument("--mode", choices=["auto", "page", "region"])
        try:
            values = parser.parse_intermixed_args(args)
        except SystemExit:
            return
        options = {"mode": values.mode} if values.mode else {}

        def _progress(index: int, total: int, source: str) -> None:
            if total > 1:
                print(f"[{index}/{total}] {source}", file=sys.stderr)

        def _page_progress(event: dict) -> None:
            if event.get("event") != "page_done":
                return
            page = event.get("page", 0)
            total = event.get("total", 0)
            mode = event.get("mode", "")
            label = "OCR" if mode == "ocr" else (mode or "text")
            if total:
                print(f"    第 {page}/{total} 页（{label}）", file=sys.stderr)
            else:
                print(f"    第 {page} 页（{label}）", file=sys.stderr)

        report = self.runtime.ingest.ingest(
            values.source, values.paths, options,
            progress=_progress, page_progress=_page_progress,
        )
        print_ingest_report(report, self.runtime.backend)

    def cmd_docs(self, args: list[str]) -> None:
        docs = self.runtime.index.list_docs()
        if args:
            self._show_doc(docs, args[0])
            return
        from .app import print_documents

        print_documents(docs)

    def _show_doc(self, docs: list[dict], doc_id: str) -> None:
        for doc in docs:
            if doc["doc_id"] == doc_id:
                print(f"doc_id: {doc['doc_id']}")
                print(f"source: {doc['source']}")
                print(f"chunks: {doc['chunks']}")
                print(f"pages:  {doc.get('pages', '-')}")
                return
        print(f"未找到文档: {doc_id}", file=sys.stderr)

    def cmd_chunks(self, args: list[str]) -> None:
        if not args:
            print("用法: /chunks [list|show] ...", file=sys.stderr)
            return
        if args[0] == "list":
            self._chunks_list(args[1:])
        elif args[0] == "show":
            self._chunks_show(args[1:])
        else:
            print("用法: /chunks [list|show] ...", file=sys.stderr)

    def _chunks_list(self, args: list[str]) -> None:
        doc_id = None
        page = None
        index = 0
        while index < len(args):
            item = args[index]
            if item == "--doc-id" and index + 1 < len(args):
                doc_id = args[index + 1]
                index += 1
            elif item == "--page" and index + 1 < len(args):
                page = int(args[index + 1])
                index += 1
            index += 1
        chunks = self.runtime.index.list_chunks(doc_id=doc_id, page=page)
        if not chunks:
            print("no chunks")
            return
        for chunk in chunks:
            section = (
                f" §{chunk.get('section_path')}"
                if chunk.get("section_path")
                else ""
            )
            snippet = (chunk.get("text") or "").replace("\n", " ")[:80]
            print(
                f"{chunk['id']}  p{chunk.get('page', 0)}"
                f"  {chunk.get('content_type', 'text')}{section}"
            )
            print(f"    {snippet}")

    def _chunks_show(self, args: list[str]) -> None:
        if not args:
            print("用法: /chunks show <chunk_id>", file=sys.stderr)
            return
        chunk = self.runtime.index.get_chunk(args[0])
        if chunk is None:
            print(f"[CHUNK_NOT_FOUND] 未找到 chunk: {args[0]}", file=sys.stderr)
            return
        for key in (
            "id", "doc_id", "source", "index", "content_type",
            "section_path", "page", "page_end", "bbox",
        ):
            value = chunk.get(key)
            if value not in ("", None, 0):
                print(f"{key}: {value}")
        print("text:")
        print(chunk.get("text", ""))

    def cmd_last(self, args: list[str]) -> None:
        if not self._last_hits:
            print("还没有检索过，先 /search 或 /ask。", file=sys.stderr)
            return
        if self._last_query:
            print(f"上次查询：{self._last_query}")
        _print_hits_paged(
            self._last_hits, highlight_terms=query_terms(self._last_query)
        )

    def cmd_history(self, args: list[str]) -> None:
        if readline is None:
            print("当前环境不支持 readline 历史。", file=sys.stderr)
            return
        length = readline.get_current_history_length()
        if length <= 0:
            print("没有历史。")
            return
        for index in range(1, length + 1):
            print(f"{index:4}  {readline.get_history_item(index)}")

    def cmd_open(self, args: list[str]) -> None:
        if not args or not args[0].isdigit():
            print("用法: /open <n>（n 为 /last 里的序号）", file=sys.stderr)
            return
        hits = self._last_hits
        if not hits:
            print("还没有检索过，先 /search 或 /ask。", file=sys.stderr)
            return
        index = int(args[0])
        if not (1 <= index <= len(hits)):
            print(f"序号超出范围：1~{len(hits)}", file=sys.stderr)
            return
        hit = hits[index - 1]
        print(f"source:       {hit.get('source', '')}")
        print(f"page:         {hit.get('page', 0)}")
        if hit.get("section_path"):
            print(f"section_path: {hit['section_path']}")
        if hit.get("content_type"):
            print(f"content_type: {hit['content_type']}")
        if hit.get("bbox"):
            print(f"bbox:         {hit['bbox']}")
        snippet = (hit.get("text") or "").replace("\n", " ")[:200]
        print(f"text:         {snippet}")

    def cmd_cite(self, args: list[str]) -> None:
        if not args or not args[0].isdigit():
            print("用法: /cite <n>（n 为 /last 里的序号）", file=sys.stderr)
            return
        hits = self._last_hits
        if not hits:
            print("还没有检索过，先 /search 或 /ask。", file=sys.stderr)
            return
        index = int(args[0])
        if not (1 <= index <= len(hits)):
            print(f"序号超出范围：1~{len(hits)}", file=sys.stderr)
            return
        hit = hits[index - 1]
        source = hit.get("source", "")
        page = int(hit.get("page", 0) or 0)
        bbox = hit.get("bbox", "")
        if page < 1:
            print(
                f"[CITE_ERROR] 该命中没有页码，无法裁剪（source={source}）",
                file=sys.stderr,
            )
            return
        try:
            from .cite import render_citation

            output = render_citation(source, page, bbox=bbox or None)
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            print(f"[CITE_ERROR] {exc}", file=sys.stderr)
            print(
                "提示：如果 source 不是可直接定位的文件，请改用 "
                "`rag-cli cite --source <完整路径> --page ... --bbox ...`",
                file=sys.stderr,
            )
            return
        print(str(output))

    def cmd_doctor(self, args: list[str]) -> None:
        from .doctor import render, run_checks

        full = "--full" in args
        json_out = "--json" in args
        results = run_checks(self.settings, self.config_path, full=full)
        print(render(results, json_output=json_out))

    def cmd_stats(self, args: list[str]) -> None:
        data = {**self.runtime.index.stats(), "backend": self.runtime.backend}
        for key, value in data.items():
            print(f"{key}: {value}")

    def cmd_connectors(self, args: list[str]) -> None:
        settings = self.settings
        enabled = set(settings.enabled_connectors)
        for name in self.runtime.registry.builtin_names():
            mark = "x" if name in enabled else " "
            print(f"[{mark}] {name:24} builtin")
        for info in self.runtime.registry.plugin_infos():
            mark = "x" if info.enabled else " "
            suffix = f"  {info.description}" if info.description else ""
            print(f"[{mark}] {info.name:24} plugin{suffix}")

    def cmd_models(self, args: list[str]) -> None:
        if args and args[0] == "test":
            self._models_test(args[1:])
            return
        settings = self.settings
        for item in list_embedding_providers():
            name = item["name"]
            mark = "*" if name == settings.embed_backend else " "
            key = self._key_summary(item.get("api_key_env", ""))
            dim = f" dim={item['default_dim']}"
            print(
                f"[{mark}] embedding {name:10} {item['default_model']}{dim}"
                f"  key={key}"
            )
        for item in list_chat_providers():
            name = item["name"]
            mark = "*" if name == settings.chat_provider else " "
            key = self._key_summary(item.get("api_key_env", ""))
            print(
                f"[{mark}] chat      {name:10} {item['default_model']}"
                f"  key={key}"
            )

    def _models_test(self, args: list[str]) -> None:
        from .model_test import render, run_model_tests

        kind = None
        provider = ""
        model = ""
        base_url = ""
        dim = 0
        json_out = False
        index = 0
        while index < len(args):
            item = args[index]
            if item in ("embedding", "chat"):
                kind = item
            elif item == "--provider" and index + 1 < len(args):
                provider = args[index + 1]
                index += 1
            elif item == "--model" and index + 1 < len(args):
                model = args[index + 1]
                index += 1
            elif item == "--base-url" and index + 1 < len(args):
                base_url = args[index + 1]
                index += 1
            elif item == "--dim" and index + 1 < len(args):
                dim = int(args[index + 1])
                index += 1
            elif item == "--json":
                json_out = True
            index += 1

        results = run_model_tests(self.settings, kind, provider, model, base_url, dim)
        for result in results:
            print(render(result, json_output=json_out))

    def _ask_line(self, prompt: str) -> str | None:
        try:
            return input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None

    def _pick_model_kind(self) -> str | None:
        print("选择模型类型：")
        print("  [1] chat       生成答案")
        print("  [2] embedding  向量化入库/检索")
        choice = self._ask_line("编号 [1]: ")
        if choice is None:
            return None
        if choice in ("", "1"):
            return "chat"
        if choice == "2":
            return "embedding"
        print("无效编号", file=sys.stderr)
        return None

    def _pick_model_provider(self, kind: str) -> str | None:
        if kind == "chat":
            rows = list_chat_providers()
            current = self.settings.chat_provider
        else:
            rows = list_embedding_providers()
            current = self.settings.embed_backend
        print(f"选择 {kind} provider：")
        if kind == "chat":
            print("  [0] none       关闭生成式问答")
        for index, item in enumerate(rows, start=1):
            mark = "*" if item["name"] == current else " "
            key = self._key_summary(item.get("api_key_env", ""))
            print(
                f"  [{index}]{mark} {item['name']:10} "
                f"{item['default_model']:28} key={key}"
            )
        choice = self._ask_line(
            f"编号 [回车保持 {current or '未选择'}]: "
        )
        if choice is None:
            return None
        if kind == "chat" and choice == "0":
            return "none"
        if not choice:
            if current:
                return current
            return "none" if kind == "chat" else "local"
        if choice.isdigit():
            index = int(choice)
            if 1 <= index <= len(rows):
                return rows[index - 1]["name"]
            print("编号超出范围", file=sys.stderr)
            return None
        try:
            if kind == "chat":
                chat_provider(choice)
            else:
                embedding_provider(choice)
        except ValueError as exc:
            print(f"[CONFIG_ERROR] {exc}", file=sys.stderr)
            return None
        return choice

    def _pick_model_name(
        self, kind: str, provider: str
    ) -> tuple[str, int | None] | None:
        preset = (
            chat_provider(provider)
            if kind == "chat"
            else embedding_provider(provider)
        )
        try:
            models = discover_models(provider, kind=kind)
        except (DiscoveryError, ValueError) as exc:
            print(f"[WARN] 无法动态获取模型列表: {exc}", file=sys.stderr)
            models = []
        if not models:
            models = [preset.default_model]

        print("可用模型：")
        for index, model in enumerate(models, start=1):
            suffix = "  (默认)" if model == preset.default_model else ""
            print(f"  [{index}] {model}{suffix}")
        print("  [c] 手动输入模型名")
        choice = self._ask_line(
            f"编号或模型名 [默认 {preset.default_model}]: "
        )
        if choice is None:
            return None
        if not choice:
            model = ""
        elif choice.lower() == "c":
            model = self._ask_line("模型名: ") or ""
        elif choice.isdigit() and 1 <= int(choice) <= len(models):
            model = models[int(choice) - 1]
        else:
            model = choice
        if model == preset.default_model:
            model = ""

        dim: int | None = None
        if kind == "embedding":
            dim_text = self._ask_line(f"向量维度 [{preset.default_dim}]: ")
            if dim_text is None:
                return None
            if dim_text:
                if not dim_text.isdigit() or int(dim_text) <= 0:
                    print("维度必须是正整数", file=sys.stderr)
                    return None
                dim = int(dim_text)
        return model, dim

    def _model_picker(self) -> None:
        if not sys.stdin.isatty():
            print(
                "用法: /model <chat|embedding> <provider> [模型名] [--dim N]",
                file=sys.stderr,
            )
            return
        kind = self._pick_model_kind()
        if kind is None:
            return
        provider = self._pick_model_provider(kind)
        if provider is None:
            return
        if kind == "chat" and provider == "none":
            self.cmd_model(["chat", "none"])
            return
        picked = self._pick_model_name(kind, provider)
        if picked is None:
            return
        model, dim = picked
        args = [kind, provider]
        if model:
            args.append(model)
        if kind == "embedding" and dim is not None:
            args.extend(["--dim", str(dim)])
        self.cmd_model(args)

    def cmd_model(self, args: list[str]) -> None:
        if not args:
            self._model_picker()
            return
        if len(args) < 2 or args[0] not in ("chat", "embedding"):
            print("用法: /model <chat|embedding> <provider> [模型名] [--dim N]", file=sys.stderr)
            return
        kind, provider = args[0], args[1]
        if kind == "chat" and provider.lower() in ("none", "off", "clear"):
            self.settings.chat_provider = ""
            self.settings.chat_model = ""
            self.settings.chat_base_url = ""
            path = self.settings.save(self.config_path)
            if self._runtime is not None:
                self._runtime.invalidate_chat()
            print(f"chat -> 已关闭（仅检索）; config -> {path}")
            return
        rest = args[2:]
        model = ""
        dim = None
        index = 0
        while index < len(rest):
            item = rest[index]
            if item == "--dim" and index + 1 < len(rest):
                dim = int(rest[index + 1])
                index += 2
                continue
            if item.startswith("--dim="):
                dim = int(item.split("=", 1)[1])
            elif not item.startswith("-"):
                model = item
            index += 1
        try:
            if kind == "chat":
                preset = chat_provider(provider)
                if self.settings.chat_provider != provider:
                    self.settings.chat_base_url = ""
                self.settings.chat_provider = provider
                self.settings.chat_model = model
                print(
                    f"chat -> {provider} model={model or preset.default_model}"
                )
                rebuild = False
            else:
                preset = embedding_provider(provider)
                self.settings.embed_backend = provider
                self.settings.embed_model = model
                self.settings.embed_dim = dim or 0
                resolved_dim = dim or preset.default_dim
                print(
                    f"embedding -> {provider}"
                    f" model={model or preset.default_model}"
                    f" dim={resolved_dim}"
                )
                if self.settings.index_backend == "milvus":
                    print(
                        f"将使用 Milvus 集合 {self.settings.milvus_collection}"
                        f"（dim={resolved_dim}）；换模型/维度建议新集合 "
                        f"{self.settings.milvus_collection}_d{resolved_dim}"
                    )
                else:
                    print("当前 keyword 模式，暂不涉及 Milvus 集合。")
                rebuild = True
        except ValueError as exc:
            print(f"[CONFIG_ERROR] {exc}", file=sys.stderr)
            return
        path = self.settings.save(self.config_path)
        print(f"config -> {path}")
        if rebuild:
            self.close()
        elif self._runtime is not None:
            self._runtime.invalidate_chat()
        if getattr(preset, "api_key_env", ""):
            print(f"如需填 Key: /keys set {provider}")

    def cmd_keys(self, args: list[str]) -> None:
        action = args[0] if args else "list"
        if action == "list":
            self._keys_list()
        elif action == "set":
            self._keys_set(args[1:])
        elif action in ("unset", "delete", "remove"):
            self._keys_unset(args[1:])
        elif action == "path":
            print(credentials_path(self.settings.credentials_file))
        else:
            print("用法: /keys [list|set <provider>|unset <provider>|path]", file=sys.stderr)

    def _keys_list(self) -> None:
        path = credentials_path(self.settings.credentials_file)
        print(f"凭证文件: {path}")
        warning = permission_warning(self.settings.credentials_file)
        if warning:
            print(f"[WARN] {warning}", file=sys.stderr)
        env_names = sorted(
            {
                item["api_key_env"]
                for item in (*list_chat_providers(), *list_embedding_providers())
                if item.get("api_key_env")
            }
        )
        if not env_names:
            print("没有需要 API Key 的 provider。")
            return
        for name in env_names:
            source = source_of(name)
            value = mask(os.environ.get(name, ""))
            providers = ", ".join(providers_for_env(name))
            state = source or "-"
            shown = value or "-"
            print(f"{name:22} {state:5} {shown:16} ({providers})")

    def _keys_set(self, args: list[str]) -> None:
        if not args:
            print("用法: /keys set <provider>", file=sys.stderr)
            return
        try:
            env_name = env_var_for_provider(args[0])
        except ValueError as exc:
            print(f"[CONFIG_ERROR] {exc}", file=sys.stderr)
            return
        try:
            value = getpass.getpass(f"{env_name}（输入不回显）: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not value:
            print("未输入，已取消。", file=sys.stderr)
            return
        path = set_key(env_name, value, self.settings.credentials_file)
        if self._runtime is not None:
            self._runtime.invalidate_chat()
        print(f"已保存 {env_name}={mask(value)} -> {path}")

    def _keys_unset(self, args: list[str]) -> None:
        if not args:
            print("用法: /keys unset <provider>", file=sys.stderr)
            return
        try:
            env_name = env_var_for_provider(args[0])
        except ValueError as exc:
            print(f"[CONFIG_ERROR] {exc}", file=sys.stderr)
            return
        if unset_key(env_name, self.settings.credentials_file):
            if self._runtime is not None:
                self._runtime.invalidate_chat()
            print(f"已删除 {env_name}")
        else:
            print(f"{env_name} 未保存，无需删除")
        if source_of(env_name) == "env":
            print(f"注意：当前进程仍设置了 {env_name}，环境变量优先。")

    def cmd_setup(self, args: list[str]) -> None:
        code = run_setup(self.settings, self.config_path)
        if code == 0:
            self.reload_settings(rebuild=True)

    def cmd_config(self, args: list[str]) -> None:
        if args:
            sub = args[0]
            if sub == "show":
                self._config_show(args[1:])
            elif sub == "validate":
                self._config_validate(args[1:])
            elif sub == "profiles":
                self._config_profiles(args[1:])
            else:
                print(
                    f"未知 config 子命令: {sub}（show / validate / profiles）",
                    file=sys.stderr,
                )
            return
        settings = self.settings
        print(f"config: {Path(self.config_path)}")
        paths = settings.resolved_connector_settings()
        for name in ("connectors_dir", "docparse_repo", "docparse_python"):
            print(f"{name}: {paths[name] or '未找到'}")
        print(f"index: {settings.index_backend} collection={settings.milvus_collection}")
        print(f"policy: {settings.rag_policy}")
        model = settings.embed_model or embedding_provider(
            settings.embed_backend
        ).default_model
        dim = settings.embed_dim or embedding_provider(settings.embed_backend).default_dim
        print(f"embedding: {settings.embed_backend} model={model} dim={dim}")
        if settings.chat_provider:
            preset = chat_provider(settings.chat_provider)
            print(
                f"chat: {settings.chat_provider}"
                f" model={settings.chat_model or preset.default_model}"
            )
        else:
            print("chat: 未启用（只检索）")
        print(f"credentials: {credentials_path(settings.credentials_file)}")

    def _config_show(self, args: list[str]) -> None:
        from .config_cmd import _SHOW_GROUPS, _format_value

        if "--json" in args:
            import json

            print(json.dumps(self.settings.to_dict(), ensure_ascii=False, indent=2))
            return
        print(f"config: {self.config_path}")
        for title, keys in _SHOW_GROUPS:
            print(f"[{title}]")
            for key in keys:
                print(f"  {key}: {_format_value(getattr(self.settings, key))}")

    def _config_validate(self, args: list[str]) -> None:
        from .config_cmd import validate_settings

        issues = validate_settings(self.settings)
        if "--json" in args:
            import json
            from dataclasses import asdict

            print(json.dumps([asdict(i) for i in issues], ensure_ascii=False, indent=2))
            return
        if not issues:
            print("[PASS] 配置有效")
            return
        for issue in issues:
            tag = "FAIL" if issue.level == "fail" else "WARN"
            print(f"[{tag}] {issue.message}")
            if issue.suggestion:
                print(f"      建议: {issue.suggestion}")

    def _config_profiles(self, args: list[str]) -> None:
        from .config_cmd import PROFILES, _apply_profile

        if not args or args[0] == "list":
            for name, profile in PROFILES.items():
                print(f"{name:8} {profile['description']}")
            return
        if args[0] == "apply" and len(args) >= 2:
            name = args[1]
            if name not in PROFILES:
                print(
                    f"[CONFIG_ERROR] 未知 profile: {name}"
                    f"（可选: {', '.join(PROFILES)}）",
                    file=sys.stderr,
                )
                return
            _apply_profile(self.settings, name)
            path = self.settings.save(self.config_path)
            self.close()
            print(f"已应用 profile {name}：{PROFILES[name]['description']}")
            print(f"config -> {path}")
            return
        print("用法: /config profiles [list|apply <name>]", file=sys.stderr)

    # -- RAG ask ---------------------------------------------------------
    def do_ask(self, question: str) -> None:
        result = self.runtime.ask(self.settings, question)
        self.last_trace = trace_summary(result, self.settings.rag_policy)
        self._last_query = question
        self._last_hits = result.get("evidence", [])
        print_answer(result, _print_hits)
        if result["status"] == "retrieval_only":
            print("未配置聊天模型。输入 /model 选择模型，或继续仅检索。")

    def _key_summary(self, env_name: str) -> str:
        if not env_name:
            return "无需"
        source = source_of(env_name)
        if not source:
            return "不可用"
        return f"可用 {mask(os.environ.get(env_name, ''))} ({source})"


def _setup_readline(history_path: Path) -> None:
    if readline is None:
        return
    try:
        history_path.parent.mkdir(parents=True, exist_ok=True)
        readline.read_history_file(history_path)
    except OSError:
        pass
    readline.set_history_length(1000)


def _save_readline(history_path: Path) -> None:
    if readline is None:
        return
    try:
        history_path.parent.mkdir(parents=True, exist_ok=True)
        readline.write_history_file(history_path)
    except OSError:
        pass


def run_repl(config_path: str = "config.json") -> int:
    session = Session(config_path)
    settings = session.settings
    creds = credentials_path(settings.credentials_file)
    _setup_readline(creds.parent / "history")

    chat = settings.chat_provider or "未配置"
    print(_color("RAG Multidocs CLI", "1"))
    print(
        f"config={Path(config_path)}  index={settings.index_backend}"
        f"  chat={chat}  credentials={creds}"
    )
    warning = permission_warning(settings.credentials_file)
    if warning:
        print(f"[WARN] {warning}", file=sys.stderr)
    print("直接输入问题开始；/help 查看命令，输入 exit 或 Ctrl-D 退出。")

    prompt = _input_prompt("rag> ", "1;32")
    try:
        while session._running:
            try:
                line = input(prompt).strip()
            except EOFError:
                print()
                break
            except KeyboardInterrupt:
                print()
                continue
            if not line:
                continue
            try:
                session.dispatch(line)
            except KeyboardInterrupt:
                print("\n[已取消]")
            except SystemExit:
                break
            except Exception as exc:  # 单条命令失败不应退出会话
                print(f"[ERROR] {exc}", file=sys.stderr)
    finally:
        try:
            session.close()
        finally:
            _save_readline(creds.parent / "history")
    print("bye")
    return 0


__all__ = ["Session", "run_repl"]
