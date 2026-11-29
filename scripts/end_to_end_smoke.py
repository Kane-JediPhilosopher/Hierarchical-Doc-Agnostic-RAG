"""Live, bounded smoke test across ingestion, NIM, Chroma, retrieval, and citations."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from langchain_chroma import Chroma

from hierarchical_rag.hierarchy import build_hierarchy
from hierarchical_rag.indexing import add_documents
from hierarchical_rag.ingestion import load_pdf_directory
from hierarchical_rag.langchain_adapters import LangChainSummarizer
from hierarchical_rag.local_embeddings import HashEmbeddings
from hierarchical_rag.nim import create_nim_chat_model
from hierarchical_rag.pipeline import create_agent
from hierarchical_rag.retrieval import HierarchicalRetriever


def representative_chunks(chunks, per_title: int = 2):
    grouped = defaultdict(list)
    for chunk in chunks:
        if chunk.metadata.get("ocr"):
            continue
        if len(chunk.page_content.strip()) < 500:
            continue
        grouped[str(chunk.metadata["title"])].append(chunk)
    selected = []
    for title in sorted(grouped):
        selected.extend(grouped[title][:per_title])
    return selected


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    documents = project_root.parent / "Old Files" / "Sample Docs"
    persistence = project_root / "live_smoke" / "vector_store"
    persistence.mkdir(parents=True, exist_ok=True)
    try:
        vector_store = Chroma(
            collection_name="sample_docs_smoke",
            embedding_function=HashEmbeddings(),
            persist_directory=str(persistence),
        )
        existing_count = vector_store._collection.count()
        reused_index = existing_count > 0

        model = create_nim_chat_model(env_file=project_root / ".env")
        if not reused_index:
            chunks = load_pdf_directory(
                documents,
                page_ocr=lambda path, page: (
                    f"[No extractable text on {path.name}, page {page + 1}]"
                ),
            )
            sample = representative_chunks(chunks)
            sample_titles = {str(chunk.metadata["title"]) for chunk in sample}
            if len(sample) != 6 or len(sample_titles) != 3:
                raise RuntimeError(
                    f"Expected two substantive chunks from each of three PDFs; got {len(sample)}"
                )
            hierarchy = build_hierarchy(
                sample,
                LangChainSummarizer(model),
                batch_size=10,
                max_concurrency=2,
            )
            indexed_ids = add_documents(vector_store, hierarchy.index_documents())
        else:
            raw = vector_store.get(include=["metadatas"])
            metadatas = raw.get("metadatas", []) or []
            indexed_ids = list(raw.get("ids", []) or [])
            sample_titles = {
                str(metadata.get("title"))
                for metadata in metadatas
                if metadata.get("title")
            }

        raw = vector_store.get(include=["metadatas"])
        metadatas = raw.get("metadatas", []) or []
        type_counts = {
            kind: sum(metadata.get("type") == kind for metadata in metadatas)
            for kind in ("chunk", "summary", "top_level_summary")
        }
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

        agent = create_agent(chat_model=model, vector_store=vector_store)
        response = agent.invoke(
            "According to the Mental Health Handbook, what is mental illness?"
        )
        result = {
            "ok": True,
            "reused_index": reused_index,
            "persist_directory": str(persistence),
            "source_document_count": len(sample_titles),
            "sample_chunk_count": type_counts["chunk"],
            "leaf_summary_count": type_counts["summary"],
            "top_summary_count": type_counts["top_level_summary"],
            "indexed_record_count": len(indexed_ids),
            "chroma_record_count": vector_store._collection.count(),
            "catalog_title_count": len(retriever.all_titles),
            "explicit_titles": explicit.selected_titles,
            "explicit_evidence_count": len(explicit.documents),
            "all_scope_title_count": len(collection_wide.selected_titles),
            "all_scope_evidence_titles": sorted(
                {str(doc.metadata.get("title")) for doc in collection_wide.documents}
            ),
            "agent_answer_nonempty": bool(response.answer.strip()),
            "agent_selected_titles": response.selected_titles,
            "agent_citation_count": len(response.cited_sources),
            "agent_warning_count": len(response.warnings),
        }
    except Exception as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:1500],
                }
            )
        )
        return 1

    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
