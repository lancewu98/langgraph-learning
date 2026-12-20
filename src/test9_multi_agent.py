"""LangGraph 多 Agent 示例：Supervisor 调度研究员、写作者和审稿人协作完成任务。"""

from typing import Callable

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

try:
    from src.test4_model import create_llm
except ModuleNotFoundError:  # 允许直接运行 python src/test9_multi_agent.py
    from test4_model import create_llm

MAX_REVISIONS = 2


class TeamState(BaseModel):
    task: str
    research_notes: str = ""
    draft: str = ""
    review_feedback: str = ""
    approved: bool = False
    needs_revision: bool = False
    revision: int = 0
    handoffs: list[str] = Field(default_factory=list)


def _content_to_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                parts.append(str(block.get("text", "")))
            else:
                parts.append(str(block))
        return "\n".join(part for part in parts if part)
    return str(content)


def supervisor(state: TeamState) -> Command:
    """用 Command(goto=...) 完成多 Agent 之间的 handoff。"""
    if not state.research_notes.strip():
        return Command(
            goto="researcher",
            update={"handoffs": [*state.handoffs, "supervisor -> researcher"]},
        )
    if not state.draft.strip() or state.needs_revision:
        return Command(
            goto="writer",
            update={"handoffs": [*state.handoffs, "supervisor -> writer"]},
        )
    if not state.approved:
        return Command(
            goto="reviewer",
            update={"handoffs": [*state.handoffs, "supervisor -> reviewer"]},
        )
    return Command(
        goto=END,
        update={"handoffs": [*state.handoffs, "supervisor -> END"]},
    )


def build_graph(llm_factory: Callable[[], object] = create_llm):
    def researcher(state: TeamState) -> dict[str, str]:
        response = llm_factory().invoke(
            [
                SystemMessage(
                    content=(
                        "你是资料研究员。请为任务列出 3-5 条准确、简洁的关键事实，"
                        "不要编造，也不要直接写最终稿。"
                    )
                ),
                HumanMessage(content=f"任务：{state.task}"),
            ]
        )
        return {"research_notes": _content_to_text(response.content).strip()}

    def writer(state: TeamState) -> dict[str, object]:
        feedback = (
            f"\n需要处理的审稿意见：\n{state.review_feedback}"
            if state.review_feedback
            else ""
        )
        response = llm_factory().invoke(
            [
                SystemMessage(
                    content=(
                        "你是技术写作者。请依据研究笔记写一段结构清晰的中文答案，"
                        "控制在 300 字以内，并覆盖研究笔记中的关键点。"
                    )
                ),
                HumanMessage(
                    content=(
                        f"任务：{state.task}\n\n研究笔记：\n{state.research_notes}"
                        f"{feedback}"
                    )
                ),
            ]
        )
        return {
            "draft": _content_to_text(response.content).strip(),
            "revision": state.revision + 1,
            "needs_revision": False,
        }

    def reviewer(state: TeamState) -> dict[str, object]:
        response = llm_factory().invoke(
            [
                SystemMessage(
                    content=(
                        "你是审稿人。检查答案是否准确、完整并回答了任务。"
                        "第一行只输出 PASS 或 REVISE；如果为 REVISE，从第二行开始给出具体修改建议。"
                    )
                ),
                HumanMessage(
                    content=(
                        f"任务：{state.task}\n\n研究笔记：\n{state.research_notes}"
                        f"\n\n待审稿内容：\n{state.draft}"
                    )
                ),
            ]
        )
        review = _content_to_text(response.content).strip()
        first_line = review.splitlines()[0].strip().upper() if review else "REVISE"
        approved = first_line.startswith("PASS")

        if not approved and state.revision >= MAX_REVISIONS:
            approved = True
            review += "\n[已达到最大修订次数，采用当前草稿作为最终版本。]"

        return {
            "review_feedback": review,
            "approved": approved,
            "needs_revision": not approved,
        }

    builder = StateGraph(TeamState)
    builder.add_node("supervisor", supervisor)
    builder.add_node("researcher", researcher)
    builder.add_node("writer", writer)
    builder.add_node("reviewer", reviewer)

    builder.add_edge(START, "supervisor")
    builder.add_edge("researcher", "supervisor")
    builder.add_edge("writer", "supervisor")
    builder.add_edge("reviewer", "supervisor")
    return builder.compile()


graph = build_graph()


if __name__ == "__main__":
    task = "解释 LangGraph 的 human-in-the-loop 机制，并给出一个适用场景。"
    result = graph.invoke({"task": task})

    print("任务：", task)
    print("\n协作路径：", " | ".join(result["handoffs"]))
    print("\n最终答案：", result["draft"])
    print("修订次数：", result["revision"])
