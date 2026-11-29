"""Command line interface for RAG Multidocs."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import shlex
import sys
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from ..config import Settings
from ..contracts import ConnectorError
from ..providers.discovery import DiscoveryError, discover_models
from ..credentials import (
    apply_keys,
    credentials_path,
    load_keys,
    mask,
    permission_warning,
    set_key,
    source_of,
    unset_key,
)
from ..index import KeywordIndex
from ..ingestion.batch import BatchIngestReport
from ..core import RAGCore
from ..rerankers import RerankerRegistry
from ..services import build_connector_registry, configured_chat, configured_chat_budget, create_core
from ..retrieval.profiles import recommended_policies
from .asking import configured_policy, print_answer, print_trace, retrieval_only, trace_summary
from ..providers import (
    chat_provider,
    embedding_provider,
    env_var_for_provider,
    key_available,
    list_chat_providers,
    list_embedding_providers,
    providers_for_env,
)
from ..connectors.registry import ConnectorRegistry
from ..retrieval import SearchService
from .cite import cmd_cite
from .color import highlight, query_terms
from .config_cmd import cmd_config_profiles, cmd_config_show, cmd_config_validate
from .doctor import cmd_doctor
from .errors import classify_error
from .model_test import cmd_models_test
from .wizard import run_setup


def add_config(parser: argparse.ArgumentParser) -> None:
    # SUPPRESS 让子命令未显式传 --config 时保留顶层解析出的值
    parser.add_argument(
        "--config",
        default=argparse.SUPPRESS,
        help="配置文件路径（默认 config.json；不存在则使用默认值）",
    )


@dataclass
class Runtime:
    core: RAGCore
    search: SearchService
    backend: str
    warning: str = ""
    _chat_signature: tuple | None = None

    @property
    def index(self):
        return self.core.index

    @property
    def registry(self):
        return self.ingest.registry

    @property
    def ingest(self):
        return self.core.ingestion

    def invalidate_chat(self):
        self._chat_signature = None
        self.core.chat = None

    def ask(self, settings, query, *, top_k=None, doc_ids=None, no_generate=False):
        generate = bool(settings.chat_provider) and not no_generate
        if top_k is None and not generate:
            top_k = settings.rag_top_k
        policy = configured_policy(settings, top_k=top_k)
        policy.resources(query)  # Report incompatible budgets as configuration errors.
        self.core.controller.policy = policy
        if not generate:
            return retrieval_only(self.core.search(query, doc_ids=doc_ids))
        budget = configured_chat_budget(settings)
        signature = (settings.chat_provider, settings.chat_model, settings.chat_base_url,
                     settings.chat_temperature, budget)
        if signature != self._chat_signature:
            self.core.chat = None
            self.core.chat_factory = partial(configured_chat, settings, budget=budget)
            self.core.chat_budget_factory = lambda: budget
            self._chat_signature = signature
        return self.core.ask(query, doc_ids=doc_ids)

    def close(self):
        self.core.close()


def _keyword_index(settings: Settings) -> KeywordIndex:
    if settings.index_file.exists():
        return KeywordIndex.load(settings.index_file)
    return KeywordIndex(path=settings.index_file)


def _build_index(settings: Settings):
    if settings.index_backend == "keyword":
        return _keyword_index(settings), "keyword", ""

    if settings.index_backend != "milvus":
        raise ValueError(
            f"未知 index_backend: {settings.index_backend}（可选 milvus/keyword）"
        )

    try:
        from ..providers.embedding import build_embedder
        from ..index.milvus import MilvusIndex

        index = MilvusIndex(
            build_embedder(
                settings.embed_backend,
                model=settings.embed_model,
                dim=settings.embed_dim,
                base_url=settings.embed_base_url,
            ),
            uri=settings.milvus_uri,
            db_name=settings.milvus_db,
            collection=settings.milvus_collection,
            dense_weight=settings.milvus_dense_weight,
            sparse_weight=settings.milvus_sparse_weight,
        )
        index.ensure_ready()
        return index, "milvus", ""
    except Exception as exc:
        if not settings.fallback_to_keyword:
            raise
        warning = f"Milvus 后端不可用，已回退 keyword: {exc}"
        return _keyword_index(settings), "keyword", warning


def build_registry(settings: Settings) -> ConnectorRegistry:
    return build_connector_registry(settings)


def build_runtime(settings: Settings) -> Runtime:
    registry = build_registry(settings)
    index, backend, warning = _build_index(settings)
    bundled_crossencoder = Path(__file__).resolve().parents[3] / "rerankers" / "crossencoder"
    rerankers = RerankerRegistry(timeout_s=60, persistent_paths=[bundled_crossencoder])
    try:
        core = create_core(settings, base_dir=Path.cwd(), registry=registry,
                           index=index, rerankers=rerankers)
    except BaseException:
        rerankers.close()
        index.close()
        raise
    return Runtime(core=core, search=SearchService(index), backend=backend, warning=warning)


def _print_issues(issues) -> None:
    for issue in issues:
        location = f" ({issue.source})" if issue.source else ""
        print(f"[{issue.code}] {issue.message}{location}", file=sys.stderr)


def print_ingest_report(report, backend: str) -> None:
    print(f"index: {backend}")
    if isinstance(report, BatchIngestReport):
        summary = report.as_dict()
        print(f"发现 {summary['discovered']} 个文件，成功 {summary['succeeded']}，"
              f"失败 {summary['failed']}（部分成功 {summary['partial']}），跳过 {summary['skipped']}。")
        print(f"文档: {summary['document_count']}，新增 Chunk: {summary['chunks']}")
        for row in report.files:
            print(f"  {row['status']}  {row['connector'] or '-'}  {row['path']}"
                  f"  文档={row['document_count']}  新增 Chunk={row['chunks']}")
            for doc in row["documents"]:
                version = doc.get("version")
                state = "unchanged" if doc["status"] == "unchanged" else (
                    "new_version" if version is not None and version > 1 else "indexed"
                )
                print(f"    {state}  {doc['source']}  v={version}  Chunk={doc['chunks']}")
            for issue in row["issues"]:
                print(f"    [{issue['code']}] {issue['message']}")
        _print_issues(report.input_issues)
        return

    print(f"connector: {report.connector}")
    print(f"documents: {len(report.documents)}")
    print(f"chunks: {report.chunks}")
    print(f"issues: {len(report.issues)}")
    for document in report.documents:
        print(
            f"  + {document['source']}  {document['chunks']} chunks"
            f"  doc_id={document['doc_id']}"
        )
    _print_issues(report.issues)


def cmd_ingest(args: argparse.Namespace) -> int:
    settings = Settings.load(args.config)
    runtime = build_runtime(settings)
    if runtime.warning:
        print(f"[WARN] {runtime.warning}", file=sys.stderr)
    options = {"mode": args.mode} if args.mode else {}

    def _progress(index: int, total: int, source: str) -> None:
        # 单文件不刷进度；目录导入显示 [i/N]
        if total > 1:
            print(f"[{index}/{total}] {source}", file=sys.stderr)

    def _page_progress(event: dict) -> None:
        # docparse 逐页进度事件；只在 page_done 时刷一行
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

    report = runtime.ingest.ingest(
        args.source, args.path, options,
        progress=_progress, page_progress=_page_progress,
    )
    if args.json:
        print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
    else:
        print_ingest_report(report, runtime.backend)

    if getattr(args, "strict", False):
        has_issues = bool(getattr(report, "input_issues", None))
        if hasattr(report, "files"):
            has_issues = has_issues or any(row.get("issues") for row in report.files)
        elif getattr(report, "issues", None):
            has_issues = True
        if has_issues:
            return 1
    return 0 if report.ok else 2


def cmd_search(args: argparse.Namespace) -> int:
    settings = Settings.load(args.config)
    runtime = build_runtime(settings)
    if runtime.warning:
        print(f"[WARN] {runtime.warning}", file=sys.stderr)
    hits = runtime.search.search(args.query, top_k=args.top_k, doc_ids=args.doc_id)

    if args.json:
        print(json.dumps(hits, ensure_ascii=False, indent=2))
        return 0
    if not hits:
        print("no hits")
        return 0

    for rank, hit in enumerate(hits, start=1):
        section = f"  §{hit['section_path']}" if hit.get("section_path") else ""
        print(
            f"[{rank}] {hit['score']:.4f}  {hit['source']}"
            f" p{hit.get('page', 0)}{section}"
        )
        snippet = (hit.get("text") or "").replace("\n", " ")
        snippet = highlight(snippet[:120], query_terms(args.query))
        print(f"    {snippet}")
    return 0


def cmd_docs(args: argparse.Namespace) -> int:
    settings = Settings.load(args.config)
    runtime = build_runtime(settings)
    if runtime.warning:
        print(f"[WARN] {runtime.warning}", file=sys.stderr)
    docs = runtime.index.list_docs()
    if args.json:
        print(json.dumps(docs, ensure_ascii=False, indent=2))
        return 0
    print_documents(docs)
    return 0


def print_documents(docs) -> None:
    if not docs:
        print("no documents")
        return
    print(f"{'source':40} {'chunks':>6} {'pages':>6}  doc_id")
    for doc in docs:
        print(f"{doc['source']:40} {doc['chunks']:6} {doc.get('pages', '-'):>6}  {doc['doc_id']}")


def cmd_docs_show(args: argparse.Namespace) -> int:
    settings = Settings.load(args.config)
    runtime = build_runtime(settings)
    if runtime.warning:
        print(f"[WARN] {runtime.warning}", file=sys.stderr)
    for doc in runtime.index.list_docs():
        if doc["doc_id"] == args.doc_id:
            if args.json:
                print(json.dumps(doc, ensure_ascii=False, indent=2))
            else:
                print(f"doc_id: {doc['doc_id']}")
                print(f"source: {doc['source']}")
                print(f"chunks: {doc['chunks']}")
                print(f"pages:  {doc.get('pages', '-')}")
            return 0
    print(f"[DOC_NOT_FOUND] 未找到文档: {args.doc_id}", file=sys.stderr)
    return 2


def cmd_chunks_list(args: argparse.Namespace) -> int:
    settings = Settings.load(args.config)
    runtime = build_runtime(settings)
    if runtime.warning:
        print(f"[WARN] {runtime.warning}", file=sys.stderr)
    chunks = runtime.index.list_chunks(doc_id=args.doc_id, page=args.page)
    if args.json:
        print(json.dumps(chunks, ensure_ascii=False, indent=2))
        return 0
    if not chunks:
        print("no chunks")
        return 0
    for chunk in chunks:
        section = f" §{chunk.get('section_path')}" if chunk.get("section_path") else ""
        snippet = (chunk.get("text") or "").replace("\n", " ")[:80]
        print(
            f"{chunk['id']}  p{chunk.get('page', 0)}"
            f"  {chunk.get('content_type', 'text')}{section}"
        )
        print(f"    {snippet}")
    return 0


def cmd_chunks_show(args: argparse.Namespace) -> int:
    settings = Settings.load(args.config)
    runtime = build_runtime(settings)
    if runtime.warning:
        print(f"[WARN] {runtime.warning}", file=sys.stderr)
    chunk = runtime.index.get_chunk(args.chunk_id)
    if chunk is None:
        print(f"[CHUNK_NOT_FOUND] 未找到 chunk: {args.chunk_id}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(chunk, ensure_ascii=False, indent=2))
        return 0
    for key in (
        "id", "doc_id", "source", "index", "content_type",
        "section_path", "page", "page_end", "bbox",
    ):
        value = chunk.get(key)
        if value not in ("", None, 0):
            print(f"{key}: {value}")
    print("text:")
    print(chunk.get("text", ""))
    return 0


def cmd_connectors_list(args: argparse.Namespace) -> int:
    settings = Settings.load(args.config)
    registry = build_registry(settings)
    enabled = set(settings.enabled_connectors)
    rows = []
    for name in registry.builtin_names():
        rows.append({"name": name, "kind": "builtin", "enabled": name in enabled})
    for info in registry.plugin_infos():
        rows.append(
            {
                "name": info.name,
                "kind": "plugin",
                "enabled": info.enabled,
                "version": info.version,
                "description": info.description,
                "path": str(info.path),
            }
        )

    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    for row in rows:
        mark = "x" if row["enabled"] else " "
        suffix = f"  {row.get('description', '')}" if row.get("description") else ""
        print(f"[{mark}] {row['name']:24} {row['kind']:8}{suffix}")
    return 0


def cmd_connectors_toggle(args: argparse.Namespace) -> int:
    settings = Settings.load(args.config)
    registry = build_registry(settings)
    known = set(registry.all_names())
    if args.name not in known:
        print(
            f"[CONNECTOR_NOT_FOUND] 未知 Connector: {args.name}"
            f"（可用: {', '.join(sorted(known)) or '无'}）",
            file=sys.stderr,
        )
        return 2

    enabled = set(settings.enabled_connectors)
    if args.action == "enable":
        enabled.add(args.name)
    else:
        enabled.discard(args.name)
    settings.enabled_connectors = sorted(enabled)
    path = settings.save(args.config)
    print(f"{args.action}d {args.name}; config -> {path}")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    settings = Settings.load(args.config)
    runtime = build_runtime(settings)
    if runtime.warning:
        print(f"[WARN] {runtime.warning}", file=sys.stderr)
    data = {**runtime.index.stats(), "backend": runtime.backend}
    if runtime.backend == "keyword":
        data["index_file"] = str(settings.index_file)
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        for key, value in data.items():
            print(f"{key}: {value}")
    return 0


def _print_hits(hits) -> None:
    if not hits:
        print("no hits")
        return
    for rank, hit in enumerate(hits, start=1):
        section = f"  §{hit['section_path']}" if hit.get("section_path") else ""
        print(
            f"[{rank}] {hit['score']:.4f}  {hit['source']}"
            f" p{hit.get('page', 0)}{section}"
        )
        snippet = (hit.get("text") or "").replace("\n", " ")
        print(f"    {snippet[:120]}")


def cmd_ask(args: argparse.Namespace) -> int:
    settings = Settings.load(args.config)
    if args.provider:
        if args.provider != settings.chat_provider:
            settings.chat_base_url = ""
            settings.chat_model = ""
        settings.chat_provider = args.provider
    if args.model:
        settings.chat_model = args.model
    if args.base_url:
        settings.chat_base_url = args.base_url
    if getattr(args, "policy", None):
        settings.rag_policy = args.policy
    try:
        with closing(build_runtime(settings)) as runtime:
            if runtime.warning:
                print(f"[WARN] {runtime.warning}", file=sys.stderr)
            result = runtime.ask(settings, args.query, top_k=args.top_k,
                                 doc_ids=args.doc_id, no_generate=args.no_generate)
            backend = runtime.backend
            model = getattr(runtime.core.chat, "model", "") or settings.chat_model
    except ValueError as exc:
        print(f"[CONFIG_ERROR] {exc}", file=sys.stderr)
        return 2

    trace = trace_summary(result, settings.rag_policy) if getattr(args, "trace", False) else None
    if args.no_generate:
        if args.json:
            print(json.dumps(result["evidence"], ensure_ascii=False, indent=2))
        else:
            print_answer(result, _print_hits)
        if trace is not None:
            print_trace(trace, file=sys.stderr)
    elif args.json:
        output = {key: result[key] for key in ("status", "answer", "used_llm", "citations", "warnings")}
        output.update(question=args.query, provider=settings.chat_provider,
                      model=model, index_backend=backend,
                      policy=settings.rag_policy, hits=result["evidence"])
        if trace is not None:
            output["trace"] = trace
        print(json.dumps(output, ensure_ascii=False, indent=2))
    else:
        if args.stream and settings.chat_provider:
            print("答案将在证据校验完成后整段显示。", file=sys.stderr)
        print_answer(result, _print_hits)
        if trace is not None:
            print_trace(trace, file=sys.stderr)

    if result["status"] == "generation_failed":
        for warning in result.get("warnings", []):
            if not isinstance(warning, dict):
                continue
            if warning.get("code") in ("LLM_INIT_ERROR", "LLM_ERROR") and warning.get("message"):
                _, hint = classify_error(RuntimeError(warning["message"]))
                if hint:
                    print(f"建议: {hint}", file=sys.stderr)
                break
    return 2 if result["status"] in {"generation_failed", "retrieval_failed"} else 0


def cmd_models_list(args: argparse.Namespace) -> int:
    settings = Settings.load(args.config)
    rows = []
    for item in list_embedding_providers():
        provider = item["name"]
        rows.append(
            {
                "category": "embedding",
                "provider": provider,
                "selected": provider == settings.embed_backend,
                "available": key_available(embedding_provider(provider)),
                **item,
            }
        )
    for item in list_chat_providers():
        provider = item["name"]
        rows.append(
            {
                "category": "chat",
                "provider": provider,
                "selected": provider == settings.chat_provider,
                "available": key_available(chat_provider(provider)),
                **item,
            }
        )

    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    for row in rows:
        mark = "*" if row["selected"] else " "
        model = row.get("default_model", "")
        dim = f" dim={row['default_dim']}" if row["category"] == "embedding" else ""
        key = _key_label(row.get("api_key_env", ""))
        print(
            f"[{mark}] {row['category']:9} {row['provider']:10} {model}{dim}"
            f"  key={key}  available={row['available']}"
        )
    return 0


def _key_label(env_name: str) -> str:
    if not env_name:
        return "无需 Key"
    source = source_of(env_name)
    value = mask(os.environ.get(env_name, ""))
    if not source:
        return f"{env_name}[未设置]"
    return f"{env_name}[{source}] {value}"


def cmd_models_discover(args: argparse.Namespace) -> int:
    try:
        models = discover_models(
            args.provider,
            kind=args.kind,
            timeout=args.timeout,
        )
    except (ValueError, DiscoveryError) as exc:
        print(f"[MODEL_DISCOVERY_ERROR] {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(
            {
                "provider": args.provider,
                "kind": args.kind or "",
                "models": models,
            },
            ensure_ascii=False,
            indent=2,
        ))
        return 0
    if not models:
        print("no models")
        return 0
    for model in models:
        print(model)
    return 0


def cmd_models_use(args: argparse.Namespace) -> int:
    settings = Settings.load(args.config)
    if args.kind == "chat" and args.provider.lower() in ("none", "off", "clear"):
        settings.chat_provider = ""
        settings.chat_model = ""
        settings.chat_base_url = ""
        path = settings.save(args.config)
        print("chat -> 已关闭（仅检索，不调用 LLM）")
        print(f"config -> {path}")
        return 0
    try:
        if args.kind == "embedding":
            from ..providers import embedding_provider

            preset = embedding_provider(args.provider)
            settings.embed_backend = args.provider
            # 切换 provider 时重置为 provider 默认，避免沿用旧模型的维度
            settings.embed_model = args.model or ""
            settings.embed_dim = args.dim if args.dim is not None else 0
            settings.embed_base_url = args.base_url or ""
            print(
                f"embedding -> {settings.embed_backend}"
                f" model={settings.embed_model or preset.default_model}"
                f" dim={settings.embed_dim or preset.default_dim}"
            )
            print("注意：换嵌入模型/维度后需要新的 Milvus 集合，旧向量不能复用。")
        else:
            preset = chat_provider(args.provider)
            settings.chat_provider = args.provider
            settings.chat_model = args.model or ""
            settings.chat_base_url = args.base_url or ""
            print(
                f"chat -> {settings.chat_provider}"
                f" model={settings.chat_model or preset.default_model}"
            )
    except ValueError as exc:
        print(f"[CONFIG_ERROR] {exc}", file=sys.stderr)
        return 2

    path = settings.save(args.config)
    preset_key = preset.api_key_env
    if preset_key:
        print(
            f"填入 API Key：rag-cli keys set --provider {preset.name}"
            f"（或 export {preset_key}=...，环境变量优先）"
        )
    else:
        print("该 provider 不需要 API Key。")
    print(f"config -> {path}")
    return 0


def _key_target(args: argparse.Namespace) -> str:
    if getattr(args, "env", None):
        return args.env.strip().upper()
    if getattr(args, "provider", None):
        return env_var_for_provider(args.provider)
    raise ValueError("请用 --provider 或 --env 指定要操作的 Key")


def cmd_keys_list(args: argparse.Namespace) -> int:
    settings = Settings.load(args.config)
    path = credentials_path(settings.credentials_file)
    stored = load_keys(settings.credentials_file)
    env_names = sorted(
        set(stored)
        | {
            item["api_key_env"]
            for item in (*list_chat_providers(), *list_embedding_providers())
            if item.get("api_key_env")
        }
    )
    rows = [
        {
            "env": name,
            "source": source_of(name) or "",
            "masked": mask(os.environ.get(name, "")),
            "providers": providers_for_env(name),
        }
        for name in env_names
    ]
    if args.json:
        print(json.dumps(
            {"credentials_file": str(path), "keys": rows},
            ensure_ascii=False,
            indent=2,
        ))
        return 0

    print(f"credentials: {path}")
    warning = permission_warning(settings.credentials_file)
    if warning:
        print(f"[WARN] {warning}", file=sys.stderr)
    if not rows:
        print("未保存任何 API Key。")
        return 0
    for row in rows:
        providers = ", ".join(row["providers"]) or "-"
        print(
            f"{row['env']:22} {row['source'] or '-':6} {row['masked'] or '-':16}"
            f" ({providers})"
        )
    if not any(row["source"] for row in rows):
        print("提示：rag-cli keys set --provider deepseek 可保存 Key 到本项目。")
    return 0


def cmd_keys_set(args: argparse.Namespace) -> int:
    settings = Settings.load(args.config)
    try:
        env_name = _key_target(args)
    except ValueError as exc:
        print(f"[CONFIG_ERROR] {exc}", file=sys.stderr)
        return 2
    value = args.value
    if value is None:
        if not sys.stdin.isatty():
            print(
                "[CONFIG_ERROR] 非交互环境请用 --value 传入 Key",
                file=sys.stderr,
            )
            return 2
        try:
            value = getpass.getpass(f"{env_name}（输入不回显）: ")
        except (EOFError, KeyboardInterrupt):
            print("\n未输入，已取消。", file=sys.stderr)
            return 2
    try:
        path = set_key(env_name, value, settings.credentials_file)
    except ValueError as exc:
        print(f"[CONFIG_ERROR] {exc}", file=sys.stderr)
        return 2
    print(f"已保存 {env_name}={mask(value.strip())} -> {path}（权限 600）")
    print(
        "提示：环境变量优先于本地凭证；如需当前 shell 也生效，"
        "可运行 eval \"$(rag-cli keys export)\"。"
    )
    return 0


def cmd_keys_unset(args: argparse.Namespace) -> int:
    settings = Settings.load(args.config)
    try:
        env_name = _key_target(args)
    except ValueError as exc:
        print(f"[CONFIG_ERROR] {exc}", file=sys.stderr)
        return 2
    if unset_key(env_name, settings.credentials_file):
        print(f"已删除 {env_name}")
    else:
        print(f"{env_name} 未保存，无需删除")
    if source_of(env_name) == "env":
        print(
            f"注意：当前 shell 仍设置了 {env_name}，环境变量优先于本地凭证。"
        )
    return 0


def cmd_keys_export(args: argparse.Namespace) -> int:
    settings = Settings.load(args.config)
    keys = load_keys(settings.credentials_file)
    if not keys:
        print("# 没有保存的 API Key", file=sys.stderr)
        return 0
    print(
        "# 警告：以下内容是明文 API Key，只应通过 "
        "eval \"$(rag-cli keys export)\" 使用",
        file=sys.stderr,
    )
    for name in sorted(keys):
        print(f"export {name}={shlex.quote(keys[name])}")
    return 0


def cmd_keys_path(args: argparse.Namespace) -> int:
    settings = Settings.load(args.config)
    print(credentials_path(settings.credentials_file))
    return 0


def cmd_setup(args: argparse.Namespace) -> int:
    settings = Settings.load(args.config)
    return run_setup(settings, args.config)


def cmd_repl(args: argparse.Namespace) -> int:
    from .repl import run_repl

    return run_repl(args.config)


def _completion_spec(parser: argparse.ArgumentParser) -> tuple[list[str], list[str]]:
    """从 parser 提取子命令名与所有选项串（含嵌套子命令），供补全脚本使用。"""
    commands: list[str] = []
    opts: set[str] = {"--help"}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, sub in action.choices.items():
                commands.append(name)
                for sub_action in sub._actions:
                    opts.update(sub_action.option_strings)
                    if isinstance(sub_action, argparse._SubParsersAction):
                        opts.update(sub_action.choices.keys())
    return sorted(commands), sorted(opts)


def _bash_completion(commands: list[str], opts: list[str]) -> str:
    names = " ".join(commands)
    flags = " ".join(opts)
    return "\n".join([
        "_rag_cli() {",
        '    local cur sub=""',
        '    cur="${COMP_WORDS[COMP_CWORD]}"',
        "    local i",
        "    for ((i=1; i<COMP_CWORD; i++)); do",
        '        case "${COMP_WORDS[i]}" in -*) continue;; *) sub="${COMP_WORDS[i]}"; break;; esac',
        "    done",
        '    if [[ -z "$sub" ]]; then',
        f'        COMPREPLY=( $(compgen -W "{names}" -- "$cur") )',
        "    else",
        f'        COMPREPLY=( $(compgen -W "{flags}" -- "$cur") )',
        "    fi",
        "}",
        "complete -F _rag_cli rag-cli rag",
        "",
    ])


def _zsh_completion(commands: list[str], opts: list[str]) -> str:
    names = " ".join(commands)
    return "\n".join([
        "#compdef rag-cli rag",
        "_rag_cli() {",
        "    local -a commands",
        f"    commands=( {names} )",
        "    if (( CURRENT == 2 )); then",
        "        _describe 'command' commands",
        "    fi",
        "}",
        "_rag_cli \"$@\"",
        "",
    ])


def cmd_completion(args: argparse.Namespace) -> int:
    commands, opts = _completion_spec(build_parser())
    if args.shell == "bash":
        print(_bash_completion(commands, opts), end="")
    elif args.shell == "zsh":
        print(_zsh_completion(commands, opts), end="")
    else:
        print(f"[CONFIG_ERROR] 未知 shell: {args.shell}（可选 bash/zsh）", file=sys.stderr)
        return 2
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-cli",
        description=(
            "插件化多模态文档接入与检索（RAG Multidocs）。"
            "直接运行 rag-cli 进入交互模式。"
        ),
    )
    parser.add_argument(
        "--config",
        default=os.environ.get("RAG_CONFIG", "config.json"),
        help="配置文件路径（默认 RAG_CONFIG 或 config.json）",
    )
    parser.add_argument(
        "-p", "--print", dest="print_query", metavar="QUERY",
        help="一次性提问并输出答案（等同 ask，可配合 --provider/--model）",
    )
    parser.add_argument("--provider", help="一次性提问的 chat provider")
    parser.add_argument("--model", help="一次性提问的模型名")
    parser.add_argument("--policy", choices=tuple(recommended_policies()), help="一次性提问的 RAG 策略")
    parser.add_argument("--trace", action="store_true", help="输出一次性提问的诊断摘要")
    parser.add_argument(
        "--no-stream", action="store_true", help="一次性提问时关闭流式输出"
    )
    sub = parser.add_subparsers(dest="command")

    ingest = sub.add_parser("ingest", help="导入 TXT/PDF/Markdown 等数据源")
    ingest.add_argument("--source", default="auto", help="auto 按后缀自动匹配，或指定 Connector 名称")
    ingest.add_argument("--path", action="extend", nargs="+", required=True, metavar="PATH",
                        help="文件或目录，可传多个，目录递归扫描；含空格的路径须加引号")
    ingest.add_argument("--mode", choices=["auto", "page", "region"], default=None, help="docparse 解析模式")
    ingest.add_argument("--strict", action="store_true", help="有错误即返回非 0（默认跳过失败文件继续）")
    ingest.add_argument("--json", action="store_true")
    add_config(ingest)
    ingest.set_defaults(func=cmd_ingest)

    search = sub.add_parser("search", help="关键词检索")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=5)
    search.add_argument("--doc-id", action="append", default=None, help="限定文档，可重复")
    search.add_argument("--json", action="store_true")
    add_config(search)
    search.set_defaults(func=cmd_search)

    ask = sub.add_parser("ask", help="检索增强问答（检索 + LLM 生成 + 引用）")
    ask.add_argument("query")
    ask.add_argument("--top-k", type=int, default=None, help="本次问答的证据数上限（Core 上限 6）")
    ask.add_argument("--doc-id", action="append", default=None, help="限定文档，可重复")
    ask.add_argument("--provider", help="chat provider，如 deepseek/dashscope/openai/ollama")
    ask.add_argument("--model", help="chat 模型名")
    ask.add_argument("--base-url", dest="base_url", help="覆盖 chat base URL")
    ask.add_argument("--no-generate", action="store_true", help="只返回检索证据，不调用 LLM")
    ask.add_argument("--stream", action="store_true", help="兼容旧参数，答案在校验完成后显示")
    ask.add_argument("--policy", choices=tuple(recommended_policies()), default=argparse.SUPPRESS)
    ask.add_argument("--trace", action="store_true", default=argparse.SUPPRESS, help="输出诊断摘要")
    ask.add_argument("--json", action="store_true")
    add_config(ask)
    ask.set_defaults(func=cmd_ask)

    models = sub.add_parser("models", help="模型 provider 列表与选择")
    models_sub = models.add_subparsers(dest="models_command", required=True)
    models_list = models_sub.add_parser("list", help="列出 embedding/chat provider")
    models_list.add_argument("--json", action="store_true")
    add_config(models_list)
    models_list.set_defaults(func=cmd_models_list)

    models_use = models_sub.add_parser("use", help="选择 provider/模型并写入 config")
    models_use.add_argument("--kind", choices=["embedding", "chat"], required=True)
    models_use.add_argument("--provider", required=True)
    models_use.add_argument("--model", default="")
    models_use.add_argument("--dim", type=int, default=None, help="embedding 维度（覆盖默认）")
    models_use.add_argument("--base-url", dest="base_url", default="", help="覆盖 base URL")
    add_config(models_use)
    models_use.set_defaults(func=cmd_models_use)

    models_discover = models_sub.add_parser(
        "discover", help="从 provider 动态查询可用模型"
    )
    models_discover.add_argument("--provider", required=True)
    models_discover.add_argument(
        "--kind", choices=["embedding", "chat"], default=None,
        help="同名 provider 区分 chat/embedding；可省略",
    )
    models_discover.add_argument("--timeout", type=float, default=10.0)
    models_discover.add_argument("--json", action="store_true")
    add_config(models_discover)
    models_discover.set_defaults(func=cmd_models_discover)

    models_test = models_sub.add_parser(
        "test", help="真实调用一次 provider，验证配置可用"
    )
    models_test.add_argument(
        "--kind", choices=["embedding", "chat"], default=None,
        help="测哪种；不传则测当前配置的 embedding（+ chat 若已配置）",
    )
    models_test.add_argument("--provider", help="覆盖 provider")
    models_test.add_argument("--model", help="覆盖模型名")
    models_test.add_argument("--base-url", dest="base_url", help="覆盖 base URL")
    models_test.add_argument("--dim", type=int, default=None, help="embedding 维度覆盖")
    models_test.add_argument("--json", action="store_true")
    add_config(models_test)
    models_test.set_defaults(func=cmd_models_test)

    docs = sub.add_parser("docs", help="文档列表与详情")
    docs_sub = docs.add_subparsers(dest="docs_command", required=True)
    docs_list = docs_sub.add_parser("list")
    docs_list.add_argument("--json", action="store_true")
    add_config(docs_list)
    docs_list.set_defaults(func=cmd_docs)

    docs_show = docs_sub.add_parser("show", help="查看文档详情")
    docs_show.add_argument("doc_id", help="文档 id")
    docs_show.add_argument("--json", action="store_true")
    add_config(docs_show)
    docs_show.set_defaults(func=cmd_docs_show)

    chunks = sub.add_parser("chunks", help="浏览 chunk 内容")
    chunks_sub = chunks.add_subparsers(dest="chunks_command", required=True)

    chunks_list = chunks_sub.add_parser("list", help="列出某文档的 chunk")
    chunks_list.add_argument("--doc-id", help="按文档过滤")
    chunks_list.add_argument("--page", type=int, default=None, help="按页过滤")
    chunks_list.add_argument("--json", action="store_true")
    add_config(chunks_list)
    chunks_list.set_defaults(func=cmd_chunks_list)

    chunks_show = chunks_sub.add_parser("show", help="查看单个 chunk")
    chunks_show.add_argument("chunk_id", help="chunk id")
    chunks_show.add_argument("--json", action="store_true")
    add_config(chunks_show)
    chunks_show.set_defaults(func=cmd_chunks_show)

    cite = sub.add_parser("cite", help="把 PDF 页面的 bbox 区域裁剪成 PNG")
    cite.add_argument("--source", required=True, help="PDF 文件路径")
    cite.add_argument("--page", type=int, required=True, help="页码（1 起）")
    cite.add_argument("--bbox", help="x0,y0,x1,y1（0..1000 归一化坐标）")
    cite.add_argument("--out", help="输出 PNG 路径（默认临时目录）")
    cite.add_argument("--open", action="store_true", help="生成后用系统默认程序打开")
    cite.set_defaults(func=cmd_cite)

    connectors = sub.add_parser("connectors", help="Connector 列表与启停")
    connectors_sub = connectors.add_subparsers(dest="connectors_command", required=True)
    connectors_list = connectors_sub.add_parser("list")
    connectors_list.add_argument("--json", action="store_true")
    add_config(connectors_list)
    connectors_list.set_defaults(func=cmd_connectors_list)

    for action in ("enable", "disable"):
        toggle = connectors_sub.add_parser(action)
        toggle.add_argument("name")
        add_config(toggle)
        toggle.set_defaults(func=cmd_connectors_toggle, action=action)

    stats = sub.add_parser("stats", help="索引统计")
    stats.add_argument("--json", action="store_true")
    add_config(stats)
    stats.set_defaults(func=cmd_stats)

    doctor = sub.add_parser("doctor", help="诊断配置、依赖服务与索引")
    doctor.add_argument(
        "--full", action="store_true",
        help="额外检查 Milvus 集合维度（需连接 Milvus）",
    )
    doctor.add_argument("--json", action="store_true")
    add_config(doctor)
    doctor.set_defaults(func=cmd_doctor)

    config = sub.add_parser("config", help="查看/校验配置与预设方案")
    config_sub = config.add_subparsers(dest="config_command", required=True)

    config_show = config_sub.add_parser("show", help="查看当前配置")
    config_show.add_argument("--json", action="store_true")
    add_config(config_show)
    config_show.set_defaults(func=cmd_config_show)

    config_validate = config_sub.add_parser("validate", help="校验配置合法性")
    config_validate.add_argument("--json", action="store_true")
    add_config(config_validate)
    config_validate.set_defaults(func=cmd_config_validate)

    profiles = config_sub.add_parser(
        "profiles", help="预设方案（offline/local/cloud）"
    )
    profiles_sub = profiles.add_subparsers(dest="profiles_command", required=True)

    profiles_list = profiles_sub.add_parser("list", help="列出预设方案")
    profiles_list.add_argument("--json", action="store_true")
    add_config(profiles_list)
    profiles_list.set_defaults(func=cmd_config_profiles)

    profiles_apply = profiles_sub.add_parser("apply", help="应用预设方案")
    profiles_apply.add_argument("name", help="offline / local / cloud")
    add_config(profiles_apply)
    profiles_apply.set_defaults(func=cmd_config_profiles)

    keys = sub.add_parser("keys", help="本地 API Key 管理（0600，gitignored）")
    keys_sub = keys.add_subparsers(dest="keys_command", required=True)

    keys_list = keys_sub.add_parser("list", help="查看已保存的 Key（脱敏）")
    keys_list.add_argument("--json", action="store_true")
    add_config(keys_list)
    keys_list.set_defaults(func=cmd_keys_list)

    key_help = {
        "set": "保存某个 provider 的 API Key",
        "unset": "删除已保存的 API Key",
    }
    for action in ("set", "unset"):
        key_action = keys_sub.add_parser(action, help=key_help[action])
        group = key_action.add_mutually_exclusive_group(required=True)
        group.add_argument("--provider", help="provider 名，如 deepseek/dashscope/openai")
        group.add_argument("--env", help="直接指定环境变量名，如 DEEPSEEK_API_KEY")
        if action == "set":
            key_action.add_argument(
                "--value",
                help="（不推荐，会进入 shell 历史）直接传 Key；省略则隐藏输入",
            )
        add_config(key_action)
        key_action.set_defaults(
            func=cmd_keys_set if action == "set" else cmd_keys_unset
        )

    keys_export = keys_sub.add_parser(
        "export", help="输出 export 语句，供 eval 到当前 shell（含明文）"
    )
    add_config(keys_export)
    keys_export.set_defaults(func=cmd_keys_export)

    keys_path = keys_sub.add_parser("path", help="显示凭证文件路径")
    add_config(keys_path)
    keys_path.set_defaults(func=cmd_keys_path)

    setup = sub.add_parser(
        "setup", help="交互式配置 chat + embedding 模型并填入 API Key"
    )
    add_config(setup)
    setup.set_defaults(func=cmd_setup)

    repl = sub.add_parser("repl", help="进入交互模式（等同直接运行 rag-cli）")
    add_config(repl)
    repl.set_defaults(func=cmd_repl)

    completion = sub.add_parser("completion", help="输出 bash/zsh 补全脚本")
    completion.add_argument("shell", choices=["bash", "zsh"], help="目标 shell")
    completion.set_defaults(func=cmd_completion)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config_path = getattr(args, "config", None) or "config.json"

    try:
        apply_keys(Settings.load(config_path).credentials_file)
    except ValueError as exc:
        print(f"[WARN] {exc}", file=sys.stderr)

    if getattr(args, "print_query", None) is not None:
        ask_args = argparse.Namespace(
            config=config_path,
            query=args.print_query,
            top_k=None,
            doc_id=None,
            provider=args.provider,
            model=args.model,
            base_url=None,
            no_generate=False,
            json=False,
            stream=False,
            policy=args.policy,
            trace=args.trace,
        )
        return cmd_ask(ask_args)

    if args.command is None:
        if not sys.stdin.isatty():
            parser.print_help(sys.stderr)
            return 2
        from .repl import run_repl

        return run_repl(config_path)

    try:
        return args.func(args)
    except ConnectorError as exc:
        print(f"[{exc.code}] {exc.message}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"[FILE_NOT_FOUND] {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"[CONFIG_ERROR] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
