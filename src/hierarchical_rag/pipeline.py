"""Thin orchestration helpers suitable for a notebook entry point."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .agent import RAGAgent
from .hierarchy import HierarchyResult, build_hierarchy
from .indexing import add_documents, create_chroma
from .ingestion import load_pdf_directory
from .langchain_adapters import (
    LangChainQueryPlanner,
    LangChainResponder,
    LangChainSummarizer,
)
from .retrieval import HierarchicalRetriever


@dataclass(frozen=True)
class BuiltIndex:
    vector_store: Any
    hierarchy: HierarchyResult
    indexed_ids: list[str]


def build_index(
    *,
    chat_model: Any,
    embedding_model: Any,
    documents_directory: str | Path,
    persist_directory: str | Path,
    collection_name: str = "hierarchical_docs",
    include_intermediate: bool = False,
) -> BuiltIndex:
    """Ingest, summarize, and upsert the deterministic three-tier index."""

    chunks = load_pdf_directory(documents_directory)
    hierarchy = build_hierarchy(chunks, LangChainSummarizer(chat_model))
    vector_store = create_chroma(
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )
    indexed_ids = add_documents(
        vector_store,
        hierarchy.index_documents(include_intermediate=include_intermediate),
    )
    return BuiltIndex(vector_store, hierarchy, indexed_ids)


def create_agent(*, chat_model: Any, vector_store: Any) -> RAGAgent:
    retriever = HierarchicalRetriever(vector_store)
    return RAGAgent(
        retriever=retriever,
        planner=LangChainQueryPlanner(chat_model),
        responder=LangChainResponder(chat_model),
    )
