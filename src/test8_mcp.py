"""LangGraph + MCP 示例：通过 stdio 连接本地 MCP 服务，并把 MCP 工具接入 ToolNode。"""

import asyncio
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Annotated, Sequence

from langchain_core.messages import BaseMessage
from langchain_core.tools import StructuredTool
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, Field

try:
    from src.test4_model import create_llm
except ModuleNotFoundError:  # 允许直接运行 python src/test8_mcp.py
    from test4_model import create_llm

MCP_SERVER_PATH = Path(__file__).with_name("test8_mcp_server.py")


class AgentState(BaseModel):
    messages: Annotated[Sequence[BaseMessage], add_messages] = Field(default_factory=list)


def _mcp_tool_to_langchain(session: ClientSession, tool: Any) -> StructuredTool:
    """把一个 MCP Tool 包装成 LangChain StructuredTool。"""

    async def call_mcp_tool(**arguments: Any) -> str:
        result = await session.call_tool(tool.name, arguments)
        content_parts: list[str] = []
        for block in result.content:
            if getattr(block, "type", None) == "text":
                content_parts.append(block.text)
            else:
                content_parts.append(block.model_dump_json())

        output = "\n".join(content_parts).strip()
        if result.isError:
            return f"MCP 工具执行失败：{output}"
        return output or "MCP 工具执行成功，但没有返回文本内容。"

    return StructuredTool.from_function(
        coroutine=call_mcp_tool,
        name=tool.name,
        description=tool.description or f"Call MCP tool {tool.name}",
        args_schema=tool.inputSchema,
    )


@asynccontextmanager
async def connect_mcp_tools() -> AsyncIterator[list[StructuredTool]]:
    """启动 MCP 服务子进程、发现工具，并在上下文退出时关闭连接。"""
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(MCP_SERVER_PATH)],
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools_result = await session.list_tools()
            tools = [
                _mcp_tool_to_langchain(session, tool)
                for tool in tools_result.tools
            ]
            yield tools


def build_graph(tools: list[StructuredTool]):
    """创建标准的 agent <-> tools 循环图。"""
    llm_with_tools = create_llm().bind_tools(tools)

    async def agent_node(state: AgentState) -> dict[str, list[BaseMessage]]:
        response = await llm_with_tools.ainvoke(state.messages)
        return {"messages": [response]}

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(tools))

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")
    return builder.compile()


async def run_tools_only_demo(tools: list[StructuredTool]) -> None:
    tool_map = {tool.name: tool for tool in tools}
    print("已发现 MCP 工具：", ", ".join(tool_map))

    search_result = await tool_map["search_notes"].ainvoke({"keyword": "interrupt"})
    print("\n[search_notes] 检索 interrupt：")
    print(search_result)

    add_result = await tool_map["add_note"].ainvoke(
        {
            "title": "MCP 学习记录",
            "content": "MCP 工具可以在 LangGraph 中通过 ToolNode 调用。",
        }
    )
    print("\n[add_note] 新增笔记：")
    print(add_result)


async def main() -> None:
    async with connect_mcp_tools() as tools:
        if "--tools-only" in sys.argv or not os.getenv("OPENAI_API_KEY"):
            await run_tools_only_demo(tools)
            return

        print("已发现 MCP 工具：", ", ".join(tool.name for tool in tools))
        app = build_graph(tools)
        question = (
            "请先检索关于 interrupt 的笔记，再新增一条标题为“MCP 学习记录”、"
            "内容为“MCP 工具可以在 LangGraph 中通过 ToolNode 调用”的笔记，最后总结结果。"
        )
        result = await app.ainvoke({"messages": [("user", question)]})
        print("\n回答：")
        print(result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())
