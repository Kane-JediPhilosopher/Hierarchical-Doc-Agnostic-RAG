"""A small, dependency-injected RAG harness with verifiable citation labels."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol, Sequence

from .citations import CitationContext, SourceReference, format_citation_context
from .retrieval import HierarchicalRetriever, SearchScope


@dataclass(frozen=True)
class ChatTurn:
    role: str
    content: str


@dataclass(frozen=True)
class QueryPlan:
    compiled_query: str
    chosen_titles: tuple[str, ...] = ()
    routed_keywords: tuple[str, ...] = ()
    search_scope: SearchScope = "auto"


_COLLECTION_WIDE_PATTERNS = (
    r"\b(?:all|every|each)(?:\s+\d+)?\s+(?:documents?|docs?|pdfs?|files?|sources?)\b",
    r"\b(?:entire|whole)\s+(?:document\s+)?collection\b",
    r"\bacross\s+(?:all\s+)?(?:documents?|docs?|pdfs?|files?|sources?)\b",
    r"\b(?:documents?|docs?|pdfs?|files?|sources?).*\bin common\b",
    r"\b(?:compare|comparison).*\b(?:documents?|docs?|pdfs?|files?|sources?)\b",
)


def is_collection_wide_query(query: str) -> bool:
    text = query.casefold()
    return any(re.search(pattern, text) for pattern in _COLLECTION_WIDE_PATTERNS)


class QueryPlanner(Protocol):
    def plan(
        self, query: str, history: Sequence[ChatTurn], available_titles: Sequence[str]
    ) -> QueryPlan: ...


class Responder(Protocol):
    def answer(
        self, query: str, history: Sequence[ChatTurn], context: CitationContext
    ) -> str: ...


@dataclass
class AgentResponse:
    answer: str
    selected_titles: list[str]
    cited_sources: dict[str, SourceReference]
    warnings: list[str] = field(default_factory=list)


class PassthroughPlanner:
    def plan(
        self, query: str, history: Sequence[ChatTurn], available_titles: Sequence[str]
    ) -> QueryPlan:
        del history
        normalized_query = query.casefold()
        chosen_titles = tuple(
            title for title in available_titles if title.casefold() in normalized_query
        )
        if is_collection_wide_query(query):
            scope: SearchScope = "all"
            chosen_titles = ()
        elif chosen_titles:
            scope = "explicit"
        else:
            scope = "auto"
        return QueryPlan(
            compiled_query=query.strip(),
            chosen_titles=chosen_titles,
            search_scope=scope,
        )


class RAGAgent:
    def __init__(
        self,
        *,
        retriever: HierarchicalRetriever,
        responder: Responder,
        planner: QueryPlanner | None = None,
    ) -> None:
        self.retriever = retriever
        self.responder = responder
        self.planner = planner or PassthroughPlanner()
        self.history: list[ChatTurn] = []

    @staticmethod
    def _remove_unknown_citations(
        answer: str, sources: dict[str, SourceReference]
    ) -> tuple[str, list[str]]:
        warnings: list[str] = []

        def replace(match: re.Match[str]) -> str:
            label = match.group(1)
            if label in sources:
                return match.group(0)
            warnings.append(f"Removed unknown citation [{label}] from the generated answer.")
            return ""

        cleaned = re.sub(r"\[(S\d+)\]", replace, answer)
        return cleaned, warnings

    def invoke(self, query: str) -> AgentResponse:
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")

        normalized_query = query.casefold()
        exact_titles = tuple(
            title
            for title in self.retriever.all_titles
            if title.casefold() in normalized_query
        )
        planner_warnings: list[str] = []
        # Exact-title and collection-wide requests do not need an LLM planner.
        # Besides reducing latency, this avoids broadening an unambiguous scope.
        if is_collection_wide_query(query) or exact_titles:
            plan = PassthroughPlanner().plan(
                query, tuple(self.history), self.retriever.all_titles
            )
        else:
            try:
                plan = self.planner.plan(
                    query, tuple(self.history), self.retriever.all_titles
                )
            except Exception as exc:
                plan = PassthroughPlanner().plan(
                    query, tuple(self.history), self.retriever.all_titles
                )
                planner_warnings.append(
                    f"Query planner failed ({type(exc).__name__}); used deterministic routing."
                )
        compiled_query = plan.compiled_query.strip() or query
        scope = plan.search_scope
        selected_titles = plan.chosen_titles
        # Deterministic guardrails cover collection-wide phrasing even if a
        # model planner misses it. Exact title mentions also take precedence
        # over a model returning the broader automatic scope.
        if is_collection_wide_query(query):
            scope = "all"
            selected_titles = ()
        elif exact_titles:
            scope = "explicit"
            selected_titles = exact_titles
        elif scope == "auto" and selected_titles:
            scope = "explicit"
        retrieval = self.retriever.retrieve(
            compiled_query,
            selected_titles=selected_titles,
            routed_keywords=plan.routed_keywords,
            search_scope=scope,
        )
        context = format_citation_context(retrieval.documents)
        answer = self.responder.answer(compiled_query, tuple(self.history), context).strip()
        answer, citation_warnings = self._remove_unknown_citations(answer, context.sources)
        cited_labels = set(re.findall(r"\[(S\d+)\]", answer))
        cited_sources = {
            label: source
            for label, source in context.sources.items()
            if label in cited_labels
        }

        self.history.append(ChatTurn("user", query))
        self.history.append(ChatTurn("assistant", answer))
        return AgentResponse(
            answer=answer,
            selected_titles=retrieval.selected_titles,
            cited_sources=cited_sources,
            warnings=planner_warnings + retrieval.warnings + citation_warnings,
        )
