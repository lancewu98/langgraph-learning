"""LangGraph Human-in-the-loop 示例：interrupt 暂停，等待人工审批后用 Command 恢复。"""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel


class ApprovalState(BaseModel):
    request: str
    amount: float
    decision: str = "pending"
    reviewer_comment: str = ""
    result: str = ""


def review_refund(state: ApprovalState) -> dict[str, str]:
    """执行到这里时暂停图，调用方需要提供 Command(resume=...) 才能继续。"""
    review = interrupt(
        {
            "action": "approve_refund",
            "request": state.request,
            "amount": state.amount,
            "prompt": "请返回 {'approved': True/False, 'comment': '审批意见'} 恢复执行。",
        }
    )

    if isinstance(review, bool):
        approved = review
        comment = ""
    elif isinstance(review, dict):
        approved = bool(review.get("approved", False))
        comment = str(review.get("comment", ""))
    else:
        raise ValueError("审批结果必须是 bool 或包含 approved 字段的字典。")

    return {
        "decision": "approved" if approved else "rejected",
        "reviewer_comment": comment,
    }


def route_after_review(state: ApprovalState) -> str:
    return "execute_refund" if state.decision == "approved" else "reject_refund"


def execute_refund(state: ApprovalState) -> dict[str, str]:
    comment = state.reviewer_comment or "无"
    return {
        "result": f"退款已执行：金额 {state.amount:.2f} 元。审批意见：{comment}",
    }


def reject_refund(state: ApprovalState) -> dict[str, str]:
    comment = state.reviewer_comment or "无"
    return {
        "result": f"退款已拒绝。审批意见：{comment}",
    }


builder = StateGraph(ApprovalState)
builder.add_node("review_refund", review_refund)
builder.add_node("execute_refund", execute_refund)
builder.add_node("reject_refund", reject_refund)

builder.add_edge(START, "review_refund")
builder.add_conditional_edges(
    "review_refund",
    route_after_review,
    {"execute_refund": "execute_refund", "reject_refund": "reject_refund"},
)
builder.add_edge("execute_refund", END)
builder.add_edge("reject_refund", END)

# 学习示例使用内存 checkpointer；生产环境应换成数据库持久化实现。
graph = builder.compile(checkpointer=InMemorySaver())


def run_approval_demo(thread_id: str, approved: bool, comment: str) -> ApprovalState:
    config = {"configurable": {"thread_id": thread_id}}
    paused = graph.invoke(
        {"request": "订单 #2026001 商品损坏，用户申请退款", "amount": 199.0},
        config=config,
    )

    interrupts = paused.get("__interrupt__", [])
    if interrupts:
        print(f"\n[{thread_id}] 图已暂停，等待人工审批：")
        print(interrupts[0].value)
        print("暂停后下一节点：", graph.get_state(config).next)

    resumed = graph.invoke(
        Command(resume={"approved": approved, "comment": comment}),
        config=config,
    )
    print(f"[{thread_id}] 执行结果：{resumed['result']}")
    return resumed


if __name__ == "__main__":
    print("=== 人工审批通过 ===")
    run_approval_demo(
        thread_id="refund-approved-demo",
        approved=True,
        comment="已核对订单和商品照片，同意退款",
    )

    print("\n=== 人工审批拒绝 ===")
    run_approval_demo(
        thread_id="refund-rejected-demo",
        approved=False,
        comment="图片信息不足，请补充凭证",
    )
