"""LangGraph 时间旅行示例：读取 checkpoint 历史、重放旧状态并从历史节点分叉。"""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel


class DraftState(BaseModel):
    topic: str
    outline: str = ""
    draft: str = ""
    final: str = ""


def make_outline(state: DraftState) -> dict[str, str]:
    return {
        "outline": f"{state.topic}：1. 核心概念；2. 代码实践；3. 注意事项",
    }


def write_draft(state: DraftState) -> dict[str, str]:
    return {"draft": f"根据大纲生成初稿 -> {state.outline}"}


def polish(state: DraftState) -> dict[str, str]:
    return {"final": f"润色完成 -> {state.draft}；补充了一个示例。"}


builder = StateGraph(DraftState)
builder.add_node("make_outline", make_outline)
builder.add_node("write_draft", write_draft)
builder.add_node("polish", polish)

builder.add_edge(START, "make_outline")
builder.add_edge("make_outline", "write_draft")
builder.add_edge("write_draft", "polish")
builder.add_edge("polish", END)

graph = builder.compile(checkpointer=InMemorySaver())


if __name__ == "__main__":
    config = {"configurable": {"thread_id": "time-travel-demo"}}
    original = graph.invoke({"topic": "LangGraph"}, config=config)
    print("原始执行结果：", original["final"])

    history = list(graph.get_state_history(config))
    print("\nCheckpoint 历史（从新到旧）：")
    for snapshot in history:
        checkpoint_id = snapshot.config["configurable"].get("checkpoint_id", "-")
        print(f"  next={snapshot.next}, checkpoint_id={checkpoint_id}")

    before_write = next(
        snapshot for snapshot in history if snapshot.next == ("write_draft",)
    )

    # 重放：从旧 checkpoint 继续，后续节点会重新执行。
    replay_result = graph.invoke(None, before_write.config)
    print("\n重放结果：", replay_result["final"])

    # 分叉：先修改旧 checkpoint 的状态，再从分叉点继续执行。
    fork_config = graph.update_state(
        before_write.config,
        {"outline": "人工修改的大纲：1. 原理；2. Agent 示例；3. 生产实践"},
    )
    fork_result = graph.invoke(None, fork_config)
    print("分叉结果：", fork_result["final"])
