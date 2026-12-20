"""LangGraph Store 示例：在不同 thread_id 之间共享长期记忆。"""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel, Field


class ProfileState(BaseModel):
    user_id: str
    action: str
    preferences: dict[str, str] = Field(default_factory=dict)
    reply: str = ""


store = InMemoryStore()


def profile_node(state: ProfileState, runtime: Runtime) -> dict[str, object]:
    namespace = ("users", state.user_id, "preferences")

    if state.action == "save":
        runtime.store.put(namespace, "profile", dict(state.preferences))
        return {
            "preferences": state.preferences,
            "reply": f"已保存用户 {state.user_id} 的长期偏好。",
        }

    if state.action == "load":
        item = runtime.store.get(namespace, "profile")
        preferences = dict(item.value) if item else {}
        reply = (
            f"已读取用户 {state.user_id} 的长期偏好：{preferences}"
            if preferences
            else f"用户 {state.user_id} 暂无长期偏好。"
        )
        return {"preferences": preferences, "reply": reply}

    return {"reply": f"不支持的操作：{state.action}"}


builder = StateGraph(ProfileState)
builder.add_node("profile", profile_node)
builder.add_edge(START, "profile")
builder.add_edge("profile", END)

# Checkpointer 保存每个 thread 的短期状态；Store 保存可跨 thread 读取的数据。
graph = builder.compile(store=store, checkpointer=InMemorySaver())


if __name__ == "__main__":
    save_result = graph.invoke(
        {
            "user_id": "alice",
            "action": "save",
            "preferences": {"language": "中文", "answer_style": "简洁", "theme": "dark"},
        },
        config={"configurable": {"thread_id": "conversation-1"}},
    )
    print("[thread conversation-1]", save_result["reply"])

    # 新的 thread 没有上一轮 checkpointer 状态，但仍能从同一个 Store 读取偏好。
    load_result = graph.invoke(
        {"user_id": "alice", "action": "load"},
        config={"configurable": {"thread_id": "conversation-2"}},
    )
    print("[thread conversation-2]", load_result["reply"])

    stored_items = store.search(("users", "alice", "preferences"))
    print("Store 中的记录数：", len(stored_items))
