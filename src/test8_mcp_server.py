"""供 test8_mcp.py 使用的本地 MCP stdio 服务端。"""

import json

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("langgraph-learning-notes")

NOTES = [
    {
        "title": "LangGraph interrupt",
        "content": "Human-in-the-loop 使用 interrupt() 暂停，并通过 Command(resume=...) 恢复。",
    },
    {
        "title": "LangGraph checkpointer",
        "content": "Checkpointer 按 thread_id 保存状态，支持多轮对话和中断恢复。",
    },
    {
        "title": "LangGraph multi-agent",
        "content": "Supervisor 可以把任务分配给研究员、写作者、审稿人等专家 Agent。",
    },
]


def _to_json(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)


@mcp.tool()
def search_notes(keyword: str, limit: int = 3) -> str:
    """按关键词检索本地学习笔记，返回匹配的笔记列表。"""
    normalized = keyword.strip().lower()
    matches = [
        note
        for note in NOTES
        if normalized in note["title"].lower() or normalized in note["content"].lower()
    ]
    if not matches:
        return _to_json({"message": f"未找到包含“{keyword}”的笔记", "notes": []})
    return _to_json({"total": len(matches), "notes": matches[:limit]})


@mcp.tool()
def add_note(title: str, content: str) -> str:
    """新增一条学习笔记；如果标题已存在，则更新内容。"""
    for note in NOTES:
        if note["title"] == title:
            note["content"] = content
            return _to_json({"status": "updated", "note": note})

    note = {"title": title, "content": content}
    NOTES.append(note)
    return _to_json({"status": "created", "note": note})


@mcp.tool()
def list_notes() -> str:
    """列出当前 MCP 服务内存中的所有学习笔记。"""
    return _to_json({"total": len(NOTES), "notes": NOTES})


if __name__ == "__main__":
    mcp.run(transport="stdio")
