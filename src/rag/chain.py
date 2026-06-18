"""LangChain RAG chain wired to the FAISS store.

Usage:
    from src.rag.chain import FIXRagChain
    chain = FIXRagChain()
    result = chain.query("What is tag 49?")
    print(result["answer"])
    print(result["sources"])
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from langchain_core.prompts import ChatPromptTemplate, HumanMessagePromptTemplate, SystemMessagePromptTemplate
from langchain_openai import ChatOpenAI

from src.embeddings.openai_embedder import OpenAIEmbedder
from src.rag.prompts import FEW_SHOT_EXAMPLES, FIX_SYSTEM_PROMPT
from src.vectorstore.faiss_store import FAISSStore


@dataclass
class RAGResult:
    answer: str
    sources: list[dict[str, Any]]


class FIXRagChain:
    def __init__(
        self,
        index_dir: str | None = None,
        model: str | None = None,
        top_k: int | None = None,
    ) -> None:
        self.embedder = OpenAIEmbedder()
        self.store = FAISSStore(index_dir=index_dir)
        self.store.load()

        self.top_k = top_k or int(os.getenv("RAG_TOP_K", "5"))
        temperature = float(os.getenv("RAG_TEMPERATURE", "0"))

        self.llm = ChatOpenAI(
            model=model or os.getenv("OPENAI_CHAT_MODEL", "gpt-4"),
            temperature=temperature,
        )
        self._conversation_history: list[dict[str, str]] = []

    def _build_prompt(self, question: str, context: str) -> list:
        system_content = FIX_SYSTEM_PROMPT.format(context=context)

        # Inject few-shot examples as assistant turns
        messages = [SystemMessagePromptTemplate.from_template(system_content)]
        for ex in FEW_SHOT_EXAMPLES:
            messages.append(HumanMessagePromptTemplate.from_template(ex["question"]))
            from langchain_core.messages import AIMessage
            messages.append(AIMessage(content=ex["answer"]))

        # Add conversation history
        from langchain_core.messages import HumanMessage, AIMessage as AI
        for turn in self._conversation_history:
            if turn["role"] == "user":
                messages.append(HumanMessage(content=turn["content"]))
            else:
                messages.append(AI(content=turn["content"]))

        messages.append(HumanMessage(content=question))
        return messages

    def query(self, question: str) -> RAGResult:
        query_vec = self.embedder.embed_query(question)
        retrieved = self.store.search(query_vec, k=self.top_k)

        context_parts = []
        sources = []
        for text, meta, score in retrieved:
            context_parts.append(f"[score={score:.3f}] {text}")
            sources.append({"text": text, "metadata": meta, "score": score})

        context = "\n\n---\n\n".join(context_parts)
        messages = self._build_prompt(question, context)

        response = self.llm.invoke(messages)
        answer = response.content

        self._conversation_history.append({"role": "user", "content": question})
        self._conversation_history.append({"role": "assistant", "content": answer})

        return RAGResult(answer=answer, sources=sources)

    def reset_history(self) -> None:
        self._conversation_history.clear()
