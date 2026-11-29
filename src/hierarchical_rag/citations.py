"""Stable evidence labels for targeted citations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document


@dataclass(frozen=True)
class SourceReference:
    label: str
    title: str
    page: str
    chunk_id: str
    record_key: str


@dataclass(frozen=True)
class CitationContext:
    text: str
    sources: dict[str, SourceReference]


def _display_page(metadata: dict[str, Any]) -> str:
    if metadata.get("page_number") is not None:
        return str(metadata["page_number"])
    if metadata.get("page_label") is not None:
        return str(metadata["page_label"])
    if metadata.get("page") is not None:
        try:
            return str(int(metadata["page"]) + 1)
        except (TypeError, ValueError):
            return str(metadata["page"])
    return "unknown"


def format_citation_context(documents: list[Document]) -> CitationContext:
    blocks: list[str] = []
    sources: dict[str, SourceReference] = {}
    for index, document in enumerate(documents, start=1):
        label = f"S{index}"
        metadata = document.metadata
        title = str(metadata.get("title") or "Unknown source")
        page = _display_page(metadata)
        chunk_id = str(metadata.get("chunk_id", "unknown"))
        record_key = str(metadata.get("record_key", ""))
        sources[label] = SourceReference(label, title, page, chunk_id, record_key)
        blocks.append(
            f"[{label}] {title} — page {page}, chunk {chunk_id}\n{document.page_content}"
        )
    return CitationContext("\n\n---\n\n".join(blocks), sources)
