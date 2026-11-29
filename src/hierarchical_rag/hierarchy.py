"""Ordered, bounded-fanout summarization for the three-tier index."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Protocol

from langchain_core.documents import Document

from .metadata import (
    chunk_key,
    keywords_from_metadata,
    summary_key,
    top_level_key,
    with_keywords,
)


@dataclass(frozen=True)
class SummaryPayload:
    text: str
    keywords: tuple[str, ...] = ()


class Summarizer(Protocol):
    def summarize(self, text: str, *, document_title: str) -> SummaryPayload: ...


@dataclass
class HierarchyResult:
    chunks: list[Document]
    leaf_summaries: list[Document]
    top_level_summaries: list[Document]
    # Retained for inspection only. These are not indexed by default.
    intermediate_summaries: list[Document] = field(default_factory=list)

    def index_documents(self, *, include_intermediate: bool = False) -> list[Document]:
        documents = self.chunks + self.leaf_summaries + self.top_level_summaries
        if include_intermediate:
            documents += self.intermediate_summaries
        return documents


@dataclass(frozen=True)
class _Node:
    text: str
    keywords: tuple[str, ...]
    first_chunk: int
    last_chunk: int


def _ordered_chunks(chunks: Sequence[Document]) -> list[Document]:
    def key(document: Document) -> tuple[int, int]:
        return (int(document.metadata["doc_id"]), int(document.metadata["chunk_id"]))

    return sorted(chunks, key=key)


def _merge_keywords(nodes: Sequence[_Node]) -> tuple[str, ...]:
    seen: set[str] = set()
    merged: list[str] = []
    for node in nodes:
        for keyword in node.keywords:
            normalized = keyword.casefold()
            if normalized not in seen:
                seen.add(normalized)
                merged.append(keyword)
    return tuple(merged)


def _batch_text(nodes: Sequence[_Node]) -> str:
    return "\n\n".join(
        f"[chunks {node.first_chunk}-{node.last_chunk}]\n{node.text}" for node in nodes
    )


def _bounded_map(
    calls: Sequence[Callable[[], SummaryPayload]],
    max_concurrency: int,
) -> list[SummaryPayload]:
    workers = max(1, max_concurrency)
    if workers == 1:
        return [call() for call in calls]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        # executor.map preserves input order even when calls finish out of order.
        return list(executor.map(lambda call: call(), calls))


def build_hierarchy(
    chunks: Sequence[Document],
    summarizer: Summarizer,
    *,
    batch_size: int = 10,
    max_concurrency: int = 10,
) -> HierarchyResult:
    """Create leaf and top-level summaries from numeric, non-overlapping batches.

    Intermediate reductions are returned as a diagnostic trace but are excluded
    from :meth:`HierarchyResult.index_documents` unless explicitly requested.
    """

    if batch_size < 2:
        raise ValueError("batch_size must be at least 2")
    ordered = _ordered_chunks(chunks)
    if not ordered:
        return HierarchyResult([], [], [])

    leaf_calls: list[Callable[[], SummaryPayload]] = []
    for chunk in ordered:
        title = str(chunk.metadata["title"])
        text = chunk.page_content
        leaf_calls.append(
            lambda text=text, title=title: summarizer.summarize(
                text, document_title=title
            )
        )
    leaf_payloads = _bounded_map(leaf_calls, max_concurrency)

    enriched_chunks: list[Document] = []
    leaf_summaries: list[Document] = []
    grouped_nodes: dict[int, list[_Node]] = defaultdict(list)
    document_titles: dict[int, str] = {}

    for chunk, payload in zip(ordered, leaf_payloads, strict=True):
        doc_id = int(chunk.metadata["doc_id"])
        chunk_id = int(chunk.metadata["chunk_id"])
        title = str(chunk.metadata["title"])
        parent_key = str(chunk.metadata.get("record_key", chunk_key(doc_id, chunk_id)))
        document_titles[doc_id] = title

        chunk_metadata = with_keywords(chunk.metadata, payload.keywords)
        chunk_metadata.update({"record_key": parent_key, "type": "chunk"})
        enriched_chunks.append(Document(page_content=chunk.page_content, metadata=chunk_metadata))

        summary_metadata = with_keywords(chunk_metadata, payload.keywords)
        summary_metadata.update(
            {
                "record_key": summary_key(parent_key),
                "parent_chunk_key": parent_key,
                "type": "summary",
            }
        )
        leaf_summaries.append(Document(page_content=payload.text, metadata=summary_metadata))
        grouped_nodes[doc_id].append(
            _Node(payload.text, payload.keywords, chunk_id, chunk_id)
        )

    top_level: list[Document] = []
    intermediate: list[Document] = []

    for doc_id in sorted(grouped_nodes):
        title = document_titles[doc_id]
        nodes = grouped_nodes[doc_id]
        level = 0

        if len(nodes) == 1:
            final_node = nodes[0]
        else:
            while len(nodes) > 1:
                level += 1
                batches = [nodes[i : i + batch_size] for i in range(0, len(nodes), batch_size)]
                calls = [
                    (
                        lambda batch=batch, title=title: summarizer.summarize(
                            _batch_text(batch), document_title=title
                        )
                    )
                    for batch in batches
                ]
                payloads = _bounded_map(calls, max_concurrency)
                next_nodes: list[_Node] = []
                for batch_index, (batch, payload) in enumerate(
                    zip(batches, payloads, strict=True)
                ):
                    keywords = payload.keywords or _merge_keywords(batch)
                    node = _Node(
                        payload.text,
                        tuple(keywords),
                        batch[0].first_chunk,
                        batch[-1].last_chunk,
                    )
                    next_nodes.append(node)
                    # A final singleton is represented only as the top-level node.
                    if len(batches) > 1:
                        metadata = with_keywords(
                            {
                                "title": title,
                                "doc_id": doc_id,
                                "type": "intermediate_summary",
                                "hierarchy_level": level,
                                "batch_index": batch_index,
                                "first_chunk": node.first_chunk,
                                "last_chunk": node.last_chunk,
                                "record_key": (
                                    f"doc:{doc_id}:level:{level}:batch:{batch_index}"
                                ),
                            },
                            node.keywords,
                        )
                        intermediate.append(Document(page_content=node.text, metadata=metadata))
                nodes = next_nodes
            final_node = nodes[0]

        metadata = with_keywords(
            {
                "title": title,
                "doc_id": doc_id,
                "type": "top_level_summary",
                "hierarchy_level": level,
                "first_chunk": final_node.first_chunk,
                "last_chunk": final_node.last_chunk,
                "record_key": top_level_key(doc_id),
            },
            final_node.keywords,
        )
        top_level.append(Document(page_content=final_node.text, metadata=metadata))

    return HierarchyResult(enriched_chunks, leaf_summaries, top_level, intermediate)
