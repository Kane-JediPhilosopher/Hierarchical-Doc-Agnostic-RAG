"""Optional LangChain model adapters; no provider or API key is hard-coded."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from .agent import ChatTurn, QueryPlan
from .citations import CitationContext
from .hierarchy import SummaryPayload


class _SummarySchema(BaseModel):
    summary: str
    keywords: list[str] = Field(default_factory=list)


class LangChainSummarizer:
    def __init__(self, model) -> None:
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Summarize the supplied portion of {document_title}. Preserve important "
                    "facts and return concise keywords.",
                ),
                ("user", "{text}"),
            ]
        )
        self.chain = prompt | model.with_structured_output(_SummarySchema)

    def summarize(self, text: str, *, document_title: str) -> SummaryPayload:
        result = self.chain.invoke({"text": text, "document_title": document_title})
        return SummaryPayload(result.summary, tuple(result.keywords))


class _QueryPlanSchema(BaseModel):
    compiled_query: str
    chosen_titles: list[str] = Field(default_factory=list)
    routed_keywords: list[str] = Field(default_factory=list)
    search_scope: Literal["auto", "all", "explicit"] = "auto"


class LangChainQueryPlanner:
    def __init__(self, model) -> None:
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Rewrite the current query so it is self-contained and choose a search "
                    "scope. Use 'explicit' only when the user identifies document titles, "
                    "and copy those titles exactly from the supplied list. Use 'all' for "
                    "questions about every/each/all document, the whole collection, common "
                    "information across documents, or a collection-wide comparison. Use "
                    "'auto' for ordinary topical questions; chosen_titles must then be empty. "
                    "Optionally emit relevant keywords.",
                ),
                (
                    "user",
                    "Available titles: {titles}\nHistory: {history}\nCurrent query: {query}",
                ),
            ]
        )
        self.chain = prompt | model.with_structured_output(_QueryPlanSchema)

    def plan(
        self, query: str, history: Sequence[ChatTurn], available_titles: Sequence[str]
    ) -> QueryPlan:
        history_text = "\n".join(f"{turn.role}: {turn.content}" for turn in history)
        result = self.chain.invoke(
            {"query": query, "history": history_text, "titles": list(available_titles)}
        )
        return QueryPlan(
            result.compiled_query,
            tuple(result.chosen_titles),
            tuple(result.routed_keywords),
            result.search_scope,
        )


class LangChainResponder:
    def __init__(self, model) -> None:
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Answer only from the evidence. Cite supporting passages with their exact "
                    "labels, such as [S1]. Never invent a label. If evidence is insufficient, "
                    "say that the documents do not verify the answer.",
                ),
                ("user", "Question: {query}\n\nEvidence:\n{context}"),
            ]
        )
        self.chain = prompt | model | StrOutputParser()

    def answer(
        self, query: str, history: Sequence[ChatTurn], context: CitationContext
    ) -> str:
        del history
        return self.chain.invoke({"query": query, "context": context.text})
