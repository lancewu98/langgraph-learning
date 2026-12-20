# Python LangGraph 学习项目

这个项目用于循序渐进地学习 LangGraph，并结合阿里云百炼平台的大模型和 LangSmith 追踪。示例从最基础的图、条件和循环开始，逐步覆盖工具调用、RAG、MCP、多 Agent、人工审批、长期记忆和时间旅行。

## 能力清单

| 示例 | 主题 | 涉及的核心能力 |
|------|------|----------------|
| `test1_simple.py` | 最简状态图 | `StateGraph`、节点、边、Pydantic 状态 |
| `test2_if.py` | 条件分支 | `add_conditional_edges` |
| `test3_for.py` | 循环与终止条件 | 条件边回环 |
| `test4_model.py` | 接入大模型 | `ChatOpenAI`、消息状态 |
| `test5_memory.py` | 对话记忆 | `MemorySaver`、`thread_id` |
| `test6_streamOutput.py` | 流式输出 | `create_llm()`、`stream()` |
| `test7_rag.py` | RAG | 文档向量化、检索、上下文增强、无资料兜底 |
| `test8_mcp.py` | MCP 工具集成 | MCP stdio 服务端、工具发现、`StructuredTool`、`ToolNode` |
| `test9_multi_agent.py` | 多 Agent 协作 | Supervisor、专家 Agent、`Command(goto=...)`、修订循环 |
| `test10_human_in_loop.py` | 人工参与流程 | `interrupt()`、`Command(resume=...)`、checkpointer |
| `test11_store.py` | 长期记忆 | `InMemoryStore`、`Runtime`、跨 `thread_id` 共享数据 |
| `test12_time_travel.py` | 时间旅行 | `get_state_history()`、重放、`update_state()` 分叉 |

## 项目结构

```text
langgraph-learning/
├── .env.example             # 环境变量模板
├── .gitignore               # Git 忽略文件配置
├── README.md                # 项目说明文档
├── langgraph.json           # LangGraph 图配置（MCP 示例除外）
├── requirements.txt         # 项目依赖列表
└── src/                     # 源码目录
    ├── test1_simple.py      # 最简单的 LangGraph 示例
    ├── test2_if.py          # 条件判断示例
    ├── test3_for.py         # 循环示例
    ├── test4_model.py       # 集成 LLM 的基础示例
    ├── test5_memory.py      # 带有对话记忆的示例
    ├── test6_streamOutput.py # 流式输出示例
    ├── test7_rag.py         # 本地知识库 RAG 示例
    ├── test8_mcp.py         # LangGraph 调用 MCP 工具的客户端示例
    ├── test8_mcp_server.py  # test8 使用的本地 MCP stdio 服务端
    ├── test9_multi_agent.py # Supervisor 多 Agent 协作示例
    ├── test10_human_in_loop.py # interrupt 人工审批示例
    ├── test11_store.py      # 跨线程长期记忆示例
    └── test12_time_travel.py # checkpoint 重放与分叉示例
```

## 环境要求

- Python 3.10+（`langgraph.json` 默认使用 Python 3.11）
- pip

## 快速开始

### 1. 克隆或下载项目

### 2. 创建并激活虚拟环境

```bash
# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1

# Windows (Cmd)
python -m venv .venv
.venv\Scripts\activate.bat
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 配置环境变量

复制 `.env.example` 为 `.env`，并填入你的配置：

```bash
cp .env.example .env
# 然后编辑 .env 文件，填入你的 API key 等信息
```

| 变量 | 说明 | 是否必填 |
|------|------|----------|
| `OPENAI_API_KEY` | 阿里云百炼平台的 API Key | 调用大模型的示例必填 |
| `OPENAI_BASE_URL` | OpenAI 兼容的 API 地址 | 调用大模型的示例必填 |
| `MODEL_NAME` | 使用的模型名称（如 `qwen3.7-plus`） | 调用大模型的示例必填 |
| `LANGSMITH_TRACING` | 是否启用 LangSmith 追踪（true/false） | 否 |
| `LANGSMITH_ENDPOINT` | LangSmith API 地址 | 否 |
| `LANGSMITH_API_KEY` | LangSmith API Key | 否 |
| `LANGSMITH_PROJECT` | LangSmith 项目名称 | 否 |

### 5. 运行示例

推荐在项目根目录使用 `python -m` 运行，避免不同启动目录下的包导入问题。

```bash
# 基础图、条件分支和循环
python -m src.test1_simple
python -m src.test2_if
python -m src.test3_for

# 大模型、对话记忆和流式输出
python -m src.test4_model
python -m src.test5_memory
python -m src.test6_streamOutput

# RAG：本地检索 + 大模型生成
python -m src.test7_rag

# MCP：只验证服务端发现和工具调用，不消耗大模型额度
python -m src.test8_mcp --tools-only

# MCP：由大模型自动决定调用哪些 MCP 工具
python -m src.test8_mcp

# 多 Agent 协作
python -m src.test9_multi_agent

# 人工审批、长期记忆、时间旅行（不需要调用大模型）
python -m src.test10_human_in_loop
python -m src.test11_store
python -m src.test12_time_travel
```

## 新增能力说明

### RAG（`test7_rag.py`）

流程是 `retrieve -> 是否有资料 -> generate / fallback`。检索节点先从知识库取回最相关的文档，生成节点再把文档内容放入提示词交给大模型。示例使用本地哈希向量，便于离线理解完整链路；生产项目可以把 `LocalHashEmbeddings` 替换为 `OpenAIEmbeddings` 等向量模型，把 `InMemoryVectorStore` 替换为持久化向量数据库。

### MCP（`test8_mcp.py`）

`test8_mcp_server.py` 使用 FastMCP 暴露 `search_notes`、`add_note`、`list_notes` 三个工具。客户端通过 stdio 启动服务、完成 MCP 握手、发现工具，并把 MCP Tool 包装为 LangChain `StructuredTool`，再接入 `ToolNode` 和 `tools_condition`。服务端由客户端自动启动，不需要单独开终端。

MCP 客户端需要保持异步连接会话，因此 `test8_mcp.py` 按脚本方式运行，没有注册到 `langgraph.json`。

### 多 Agent（`test9_multi_agent.py`）

Supervisor 使用 `Command(goto=...)` 在研究员、写作者、审稿人之间分派任务。审稿不通过时回到写作者修订；达到最大修订次数后自动收尾，避免无限循环。

### Human-in-the-loop（`test10_human_in_loop.py`）

`review_refund` 节点调用 `interrupt()` 后暂停。外部审批完成后，使用相同的 `thread_id` 调用 `graph.invoke(Command(resume=...), config)` 恢复执行。示例同时演示审批通过和拒绝两条路径。

### 长期记忆与时间旅行（`test11_store.py`、`test12_time_travel.py`）

- Checkpointer 保存单个 `thread_id` 内的短期状态；`InMemoryStore` 保存可以跨 `thread_id` 读取的长期数据。
- `get_state_history()` 可以查看历史 checkpoint；从旧 checkpoint 继续执行就是重放，使用 `update_state()` 修改旧状态后再继续就是分叉。

## LangGraph CLI / Studio（可选）

项目根目录提供了 `langgraph.json`，其中注册了公开的静态图示例。需要时可在虚拟环境中安装 CLI：

```bash
pip install "langgraph-cli[inmem]"
langgraph dev
```

## LangSmith 配置（可选）

LangSmith 可以帮助调试、测试和监控 LangChain 应用。

1. 在 [LangSmith 官网](https://smith.langchain.com) 注册账号
2. 创建 API Key
3. 在 `.env` 文件中配置相关变量
4. 设置 `LANGSMITH_TRACING=true` 即可启用追踪

## 注意事项

1. 不要将 `.env` 文件提交到 Git（已在 `.gitignore` 中配置）
2. `test10`、`test11`、`test12` 使用内存存储，进程退出后数据会丢失；生产环境请替换为数据库实现
3. RAG 示例的检索器完全在本地运行，但生成答案仍需要配置大模型
4. MCP 示例中的笔记保存在服务端进程内存里，服务关闭后会重置
5. 如果只需要验证 MCP 协议和工具调用，可运行 `python -m src.test8_mcp --tools-only`

## 技术栈

- LangGraph：有状态图、多 Agent 工作流、checkpoint 和 Store
- LangChain Core / OpenAI：模型接入、消息、工具和向量存储接口
- MCP：标准化的工具服务协议
- LangSmith：调试、测试和监控
- Pydantic：状态与结构化数据验证
- python-dotenv：环境变量管理
