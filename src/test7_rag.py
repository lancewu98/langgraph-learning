"""LangGraph RAG 示例：检索本地知识库，再把相关资料交给大模型生成答案。"""

import hashlib
import math
import re
from typing import Callable

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.vectorstores import InMemoryVectorStore
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

try:
    from src.test4_model import create_llm
except ModuleNotFoundError:  # 允许直接运行 python src/test7_rag.py
    from test4_model import create_llm

load_dotenv()


class LocalHashEmbeddings(Embeddings):
    """无需下载模型的本地哈希向量。

    它适合离线学习 RAG 的完整流程。生产环境可替换为 OpenAIEmbeddings
    或其他向量模型，再将 InMemoryVectorStore 替换为持久化向量数据库。
    """

    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions

    @staticmethod
    def _features(text: str) -> list[str]:
        normalized = text.lower()
        ascii_words = re.findall(r"[a-z0-9_]+", normalized)
        chinese_chars = re.findall(r"[\u4e00-\u9fff]", normalized)

        features = ascii_words + chinese_chars
        features.extend(a + b for a, b in zip(chinese_chars, chinese_chars[1:]))
        features.extend(f"{a}_{b}" for a, b in zip(ascii_words, ascii_words[1:]))
        return features or [normalized]

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for feature in self._features(text):
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            index = value % self.dimensions
            sign = 1.0 if (value // self.dimensions) % 2 == 0 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(item * item for item in vector))
        if norm == 0:
            return vector
        return [item / norm for item in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


KNOWLEDGE_BASE = [
    Document(
        page_content=(
            "Human-in-the-loop 使用 interrupt() 暂停图执行，状态会由 checkpointer 保存。"
            "调用者确认后，通过 Command(resume=...) 恢复，并将审批结果作为 interrupt() 的返回值。"
        ),
        metadata={"title": "人工审核与中断恢复"},
    ),
    Document(
        page_content=(
            "Checkpointer 按 thread_id 保存每轮对话状态。不同 thread_id 对应不同的短期记忆，"
            "可用于隔离会话以及恢复中断后的执行。"
        ),
        metadata={"title": "对话记忆与持久化"},
    ),
    Document(
        page_content=(
            "RAG 会先检索与问题相关的文档，再把检索结果作为上下文交给大模型生成答案。"
            "这种方式可以补充模型不知道的私有知识，并减少无依据的回答。"
        ),
        metadata={"title": "检索增强生成"},
    ),
    Document(
        page_content=(
            "多 Agent 协作通常由 supervisor 决定下一步交给哪个专家 Agent，例如研究员、写作者和审稿人。"
            "LangGraph 的 Command(goto=...) 可以在节点执行后直接指定下一跳。"
        ),
        metadata={"title": "多 Agent 与 Supervisor"},
    ),
]

vector_store = InMemoryVectorStore(LocalHashEmbeddings())
vector_store.add_documents(KNOWLEDGE_BASE)
SIMILARITY_THRESHOLD = 0.15


class RAGState(BaseModel):
    question: str
    documents: list[Document] = Field(default_factory=list)
    answer: str = ""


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


def build_graph(llm_factory: Callable[[], object] = create_llm):
    def retrieve_node(state: RAGState) -> dict[str, list[Document]]:
        matches = vector_store.similarity_search_with_score(state.question, k=2)
        documents = [
            document
            for document, score in matches
            if score >= SIMILARITY_THRESHOLD
        ]
        return {"documents": documents}

    def has_documents(state: RAGState) -> bool:
        return bool(state.documents)

    def generate_node(state: RAGState) -> dict[str, str]:
        context = "\n\n".join(
            f"[资料 {index}] {doc.metadata.get('title', '未命名')}\n{doc.page_content}"
            for index, doc in enumerate(state.documents, start=1)
        )
        messages = [
            SystemMessage(
                content=(
                    "你是严谨的知识库问答助手。只能依据提供的资料回答；"
                    "如果资料不足，请明确说明无法确定。回答时标注资料编号。"
                )
            ),
            HumanMessage(
                content=f"问题：{state.question}\n\n检索到的资料：\n{context}"
            ),
        ]
        response = llm_factory().invoke(messages)
        return {"answer": _content_to_text(response.content)}

    def fallback_node(state: RAGState) -> dict[str, str]:
        return {"answer": f"知识库中没有找到与“{state.question}”相关的资料。"}

    builder = StateGraph(RAGState)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("generate", generate_node)
    builder.add_node("fallback", fallback_node)

    builder.add_edge(START, "retrieve")
    builder.add_conditional_edges(
        "retrieve",
        has_documents,
        {True: "generate", False: "fallback"},
    )
    builder.add_edge("generate", END)
    builder.add_edge("fallback", END)
    return builder.compile()


graph = build_graph()


if __name__ == "__main__":
    question = "使用 interrupt 实现 human-in-the-loop 时，如何暂停并恢复执行？"
    result = graph.invoke({"question": question})

    print(f"问题：{question}")
    print("检索到的资料：")
    for index, doc in enumerate(result["documents"], start=1):
        print(f"  {index}. {doc.metadata.get('title', '未命名')}")
    print(f"回答：{result['answer']}")
