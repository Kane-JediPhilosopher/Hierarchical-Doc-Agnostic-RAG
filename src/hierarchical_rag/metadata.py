"""Metadata helpers shared by ingestion, indexing, and retrieval.

Chroma versions differ in how they handle collection metadata.  This module
keeps document metadata portable by storing structured values as JSON strings.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

Scalar = str | int | float | bool


def document_title(filename: str | Path) -> str:
    """Return a filename without only its final extension."""

    return Path(filename).stem


def chunk_key(doc_id: int, chunk_id: int) -> str:
    """Return an ID unique across the whole collection."""

    return f"doc:{doc_id}:chunk:{chunk_id}"


def summary_key(parent_chunk_key: str) -> str:
    return f"{parent_chunk_key}:summary"


def top_level_key(doc_id: int) -> str:
    return f"doc:{doc_id}:top"


def normalize_keywords(value: Any) -> list[str]:
    """Decode keywords from new JSON metadata or legacy list/string values."""

    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError:
            decoded = [part.strip() for part in text.replace(";", ",").split(",")]
        value = decoded
    if not isinstance(value, Iterable) or isinstance(value, (bytes, Mapping)):
        value = [value]

    seen: set[str] = set()
    result: list[str] = []
    for item in value:
        keyword = str(item).strip()
        normalized = keyword.casefold()
        if keyword and normalized not in seen:
            seen.add(normalized)
            result.append(keyword)
    return result


def keywords_from_metadata(metadata: Mapping[str, Any]) -> list[str]:
    return normalize_keywords(metadata.get("keywords_json", metadata.get("keywords")))


def with_keywords(metadata: Mapping[str, Any], keywords: Iterable[str]) -> dict[str, Any]:
    result = dict(metadata)
    result.pop("keywords", None)
    result["keywords_json"] = json.dumps(normalize_keywords(list(keywords)), ensure_ascii=False)
    return result


def scalar_metadata(metadata: Mapping[str, Any]) -> dict[str, Scalar]:
    """Convert metadata into values accepted by conservative Chroma versions."""

    result: dict[str, Scalar] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            result[key] = value
        else:
            result[f"{key}_json"] = json.dumps(value, ensure_ascii=False, default=str)
    return result


def index_safe_document(document: Document) -> Document:
    """Copy a document without mutating the caller's metadata."""

    return Document(
        page_content=document.page_content,
        metadata=scalar_metadata(document.metadata),
    )
