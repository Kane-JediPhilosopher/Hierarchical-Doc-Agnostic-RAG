"""Vector-store creation and idempotent document indexing."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from .metadata import index_safe_document


def add_documents(vector_store: Any, documents: Sequence[Document]) -> list[str]:
    safe_documents = [index_safe_document(document) for document in documents]
    ids = [str(document.metadata["record_key"]) for document in safe_documents]
    vector_store.add_documents(safe_documents, ids=ids)
    return ids


def create_chroma(
    *,
    embedding: Any,
    persist_directory: str | Path,
    collection_name: str = "hierarchical_docs",
    distance_metric: str | None = None,
) -> Any:
    try:
        from langchain_chroma import Chroma
    except ImportError as exc:  # pragma: no cover - depends on optional runtime
        raise RuntimeError("Install the 'runtime' extra to create a Chroma index") from exc

    options = {}
    if distance_metric:
        options["collection_metadata"] = {"hnsw:space": distance_metric}
    return Chroma(
        collection_name=collection_name,
        embedding_function=embedding,
        persist_directory=str(persist_directory),
        **options,
    )
