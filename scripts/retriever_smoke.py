"""Reopen the persisted smoke index and test retrieval without rebuilding it."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from langchain_chroma import Chroma

from hierarchical_rag.local_embeddings import HashEmbeddings
from hierarchical_rag.retrieval import HierarchicalRetriever


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    persistence = project_root / "live_smoke" / "vector_store"
    if not persistence.exists():
        print(json.dumps({"ok": False, "error": "Persisted smoke index not found."}))
        return 2

    try:
        vector_store = Chroma(
            collection_name="sample_docs_smoke",
            embedding_function=HashEmbeddings(),
            persist_directory=str(persistence),
        )
        count = vector_store._collection.count()
        retriever = HierarchicalRetriever(vector_store, top_title_k=1)
        explicit = retriever.retrieve(
            "mental illness and mental health",
            selected_titles=["Mental Health Handbook"],
            search_scope="explicit",
        )
        collection_wide = retriever.retrieve(
            "Give an overview of every document",
            search_scope="all",
        )
    except Exception as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:1000],
                }
            )
        )
        return 1

    print(
        json.dumps(
            {
                "ok": count > 0 and bool(explicit.documents),
                "record_count": count,
                "catalog_title_count": len(retriever.all_titles),
                "explicit_titles": explicit.selected_titles,
                "explicit_evidence_count": len(explicit.documents),
                "all_scope_title_count": len(collection_wide.selected_titles),
                "all_scope_evidence_titles": sorted(
                    {str(doc.metadata.get("title")) for doc in collection_wide.documents}
                ),
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
