# RAG_multidocs

面向教师、学生和项目组的本地资料检索与问答工具：导入多种格式的文档，经 Connector 解析、统一切块、Milvus/关键词索引和可选重排，输出带原始来源的检索结果与问答答案。

- 仓库：<https://github.com/H-wonder/RAG_multidocs>
- 当前版本：`0.2.0`（发布标签 `v0.2.0`）
- 发布记录：[release/RELEASE.md](release/RELEASE.md)
- 仓库和分工说明：[仓库和分工说明.pdf](仓库和分工说明.pdf)

## 快速开始

### 1. 环境

平台运行在 `rag` conda 环境；PDF、Office、图片 OCR 由 `docparse` 环境通过子进程解析。

```bash
conda create -n rag python=3.11
conda activate rag
python -m pip install -e './project[dev,milvus,embed]'
python -m pip install Pillow

conda create -n docparse python=3.11
conda activate docparse
python -m pip install -r 已有资源/环境/requirements-docparse.txt
conda activate rag
```

Milvus 2.5+（Docker）和 Ollama 可选；没有 Milvus 时回退关键词索引，没有 docparse/Ollama 时 TXT/Markdown/HTML/JSONL 等仍可用。完整环境步骤见 [环境说明](已有资源/文档/07-环境搭建与依赖.md)。

### 2. 配置

```bash
cp project/config.example.json project/config.json
```

本地配置中填写 Milvus、Embedding、`docparse_repo` 和 `docparse_python`；已有配置不要用模板覆盖。API Key 只从环境变量或 `.rag/credentials.json` 读取，不写入 `config.json`。

### 3. 启动

```bash
conda activate rag
rag-cli --config project/config.json
# 或
PYTHONPATH=project/src python -m rag_multidocs --config project/config.json repl
```

常用命令：

```text
/search 检索器
/ingest auto project/samples/notes.txt project/samples/markdown
/policy quality
/ask 文档如何描述检索器？
/trace
/model chat ollama gemma3:4b
/exit
```

也可以使用单条命令：

```bash
rag-cli --config project/config.json ingest auto project/samples/notes.txt
rag-cli --config project/config.json search "检索器"
rag-cli --config project/config.json ask "文档如何描述检索器？" --policy quality --trace
```

## 核心能力

- **Connector 插件**：TXT、Markdown、HTML、JSONL、PDF、图片、Word、Excel/CSV；插件通过 `manifest.json + adapter.py` 接入，核心不按文件类型写分支。
- **RAGCore 共享服务**：CLI、REPL 和上层调用复用导入、检索、问答与来源契约。
- **混合检索**：Milvus dense + 服务端 BM25；没有 Milvus 时使用本地 BM25 关键词索引。
- **四种检索策略**：Stable、Lightweight、Quality、Experimental；可选重排与查询改写。
- **可核对来源**：命中返回 `source/page/section_path/bbox`；问答答案带 `[n]` 引用。
- **结构化证据**：表格保留工作表、行列、空值和原始小数；可靠单元格直接读取，有限运算使用 Decimal。
- **交互体验**：`doctor`、`models test`、`config` 诊断，导入进度、Ctrl-C 取消、分页、shell 补全、`cite` 截图和终端高亮。

## 架构

```mermaid
flowchart TD
  CLI[CLI / REPL] --> Core[RAGCore]
  Core --> Registry[ConnectorRegistry]
  Registry --> Contract[Document / ConnectorResult]
  Contract --> Parse[TXT MD HTML JSONL PDF OCR Word Excel CSV]
  Parse --> Doc[Document / segments]
  Doc --> Chunk[Chunk + source metadata]
  Chunk --> Embed[Embedding Provider]
  Embed --> Milvus[Milvus dense + BM25]
  Core --> Retrieve[检索策略/来源范围]
  Retrieve --> Milvus
  Retrieve --> Rerank[Reranker]
  Rerank --> Context[重排与上下文]
  Context --> QA[问答 / 单元格读取 / 基础计算]
  QA --> LLM[Ollama 或 OpenAI 兼容 API]
  LLM --> Result[答案 + 来源 + Trace]
  Result --> CLI
```

- Connector 与 Reranker 是两个公开扩展点；接入新插件不需要修改 Core。
- Milvus 是主索引；关键词后端是独立离线选项，不是 Milvus 数据的镜像。
- 详细接口见 [Core API](project/docs/RAG_CORE_API.md) 和 [插件协议](project/docs/RAG_PLUGIN_CONTRACTS.md)。

## 支持格式

| 输入 | 入口 | 能力与边界 |
| --- | --- | --- |
| TXT | 内置 `txt` | UTF-8/BOM、常见中文编码；严格解码 |
| Markdown / HTML | `connector.markdown` / `connector.html` | 标题、正文和可见文本；不执行脚本、不抓取远程页面 |
| JSONL | `connector.jsonl` | 每行 `text/source/title`，可带公开 `blocks`；逐行错误反馈 |
| 原生 PDF | `pdf` | 文本、页码和已有表格结构；复杂排版可能误读 |
| 扫描 PDF / 图片 | `pdf` / `connector.image` | 现有 OCR 文字与布局；不保证任意图形/复杂视觉关系 |
| Word | `connector.word` | DOCX 正文、标题和表格；旧 DOC 不在声明范围 |
| Excel / CSV | `connector.excel` | XLSX 多工作表、单元格显示值、空值和表头；CSV 支持常用编码；不执行 Excel 公式引擎 |

`auto` 按 Manifest 后缀和优先级识别文件，支持单文件、多路径和递归目录。

## 检索策略

| 策略 | 实现 | 适用 |
| --- | --- | --- |
| Stable（默认） | 混合召回，无重排，邻近片段补足 | 稳定基线 |
| Lightweight | Stable + 轻量重排插件 | 同进程、低开销 |
| Quality | Stable + CrossEncoder | 质量优先，冷启动有模型加载开销 |
| Experimental | 自适应预算、MMR/覆盖、邻近、可选改写和二次检索 | 复杂问题；不保证每题触发或优于 Quality |

证据预算受模型窗口和输出预留约束；具体行为见 [设计文档](project/docs/DESIGN.md) 和 [最终验收](project/docs/testing/FINAL_ACCEPTANCE.md)。

## 测试与质量

```bash
cd project
python -m pytest -q -m "not integration"
# 400 passed, 6 skipped, 1 deselected

python -m ruff check src tests connectors
# All checks passed
```

CI 包含离线 unit job 和 Milvus integration job；最近一次 `main` 成功记录：

<https://github.com/H-wonder/RAG_multidocs/actions/runs/46280485936>

正常、边界/失败和扩展接入测试见 [最终验收](project/docs/testing/FINAL_ACCEPTANCE.md)；故意引入错误的演示和交付缺口见 [交付准备](project/docs/testing/DELIVERY_PREPARATION.md)。

## 扩展开发

新增 Connector 或 Reranker 时，按 [插件协议](project/docs/RAG_PLUGIN_CONTRACTS.md) 创建独立目录，配置允许列表并重启进程：

```text
project/connectors/<name>/manifest.json
project/connectors/<name>/adapter.py
project/rerankers/<name>/manifest.json
project/rerankers/<name>/adapter.py
```

插件只依赖公开的 `Document`、`ConnectorResult`、`ConnectorIssue` 和重排契约，不 import Core 内部实现。接入/禁用不需要修改 `src/rag_multidocs/`。

## 成员分工

| 成员 | 姓名/学号 | 主要工作 | 主要提交 |
| --- | --- | --- | --- |
| A | 霍建杰 / 2024302111405 | 项目负责人；核心架构、基础 RAG、Connector、Milvus、Provider、CLI 初始实现、文档与集成 | 见 [仓库和分工说明](仓库和分工说明.pdf) |
| B | 李翔天 / 2024302111430 | 多模态 Connector、RAG Core、结构化解析、检索/重写/重排、grounding、评估、CI 隔离 | 见 [仓库和分工说明](仓库和分工说明.pdf) |
| C | 张梓昂 / 2024302111189 | CLI/REPL、doctor、models test、config、导入进度、cite 截图、分页、补全、终端高亮 | 见 [仓库和分工说明](仓库和分工说明.pdf) |

PR #1–#5 的合并记录和 Review/核验填写区见 [仓库和分工说明](仓库和分工说明.pdf)。AI 辅助代码、测试和文档均需成员本地验证；不以 AI 文本代替真实 Review。

## 发布与许可

- 版本：`0.2.0`；标签：`v0.2.0`；发布说明和制品摘要见 [release/RELEASE.md](release/RELEASE.md)。
- 许可证：[MIT](project/LICENSE)。docparse、OCR 模型和其他第三方依赖有独立许可，见 [第三方声明](project/THIRD_PARTY.md)。
- 已知限制：长文档局部事实可能召回不全；跨文档可能漏引用；模型可能漏答或混实体；OCR 不保证复杂版面；基础计算不是通用数学引擎。
- 不包含：用户体系、权限、多租户、插件市场、热加载或复杂 Agent。

## 文档导航

- [文档索引](project/docs/README.md)
- [使用说明](project/docs/USAGE.md)
- [Core API](project/docs/RAG_CORE_API.md) / [插件协议](project/docs/RAG_PLUGIN_CONTRACTS.md)
- [系统设计](project/docs/DESIGN.md) / [设计 DOCX](project/docs/DESIGN.docx)
- [验收演示手册](project/docs/验收演示手册.md)
- [最终验收](project/docs/testing/FINAL_ACCEPTANCE.md) / [任务书追踪](project/docs/RAG_REQUIREMENTS_TRACEABILITY.md)
- [环境搭建](已有资源/文档/07-环境搭建与依赖.md)
