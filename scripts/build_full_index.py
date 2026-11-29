"""Build a resumable, versioned full-corpus hierarchical Chroma index."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.documents import Document

from hierarchical_rag.hierarchy import SummaryPayload, build_hierarchy
from hierarchical_rag.indexing import add_documents, create_chroma
from hierarchical_rag.ingestion import load_pdf_directory, pdf_corpus_manifest
from hierarchical_rag.langchain_adapters import LangChainSummarizer
from hierarchical_rag.local_embeddings import MiniLMEmbeddings
from hierarchical_rag.local_summarizer import ExtractiveSummarizer
from hierarchical_rag.nim import create_nim_chat_model


INDEX_VERSION = "v1"


def document_record(document: Document) -> dict:
    return {"page_content": document.page_content, "metadata": document.metadata}


def document_from_record(record: dict) -> Document:
    return Document(page_content=record["page_content"], metadata=record["metadata"])


def write_jsonl(path: Path, records) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def cache_key(title: str, text: str) -> str:
    return hashlib.sha256(f"{title}\0{text}".encode("utf-8")).hexdigest()


class CheckpointingSummarizer:
    def __init__(self, delegate, cache_path: Path) -> None:
        self.delegate = delegate
        self.cache_path = cache_path
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.cache: dict[str, SummaryPayload] = {}
        self.new_calls = 0
        if cache_path.exists():
            for record in read_jsonl(cache_path):
                self.cache[record["key"]] = SummaryPayload(
                    record["summary"], tuple(record.get("keywords", []))
                )

    def summarize(self, text: str, *, document_title: str) -> SummaryPayload:
        key = cache_key(document_title, text)
        with self.lock:
            cached = self.cache.get(key)
        if cached is not None:
            return cached

        last_error = None
        for attempt in range(3):
            try:
                payload = self.delegate.summarize(
                    text, document_title=document_title
                )
                break
            except Exception as exc:
                last_error = exc
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        else:  # pragma: no cover - loop either breaks or raises
            raise last_error  # type: ignore[misc]

        record = {
            "key": key,
            "title": document_title,
            "kind": "aggregate" if text.startswith("[chunks ") else "leaf",
            "summary": payload.text,
            "keywords": list(payload.keywords),
        }
        with self.lock:
            existing = self.cache.get(key)
            if existing is not None:
                return existing
            self.cache[key] = payload
            with self.cache_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            self.new_calls += 1
            if self.new_calls % 10 == 0:
                print(
                    json.dumps(
                        {
                            "progress": "summaries",
                            "new_calls": self.new_calls,
                            "cached_total": len(self.cache),
                        }
                    ),
                    flush=True,
                )
        return payload


def ensure_source_chunks(
    documents_dir: Path, source_path: Path, source_manifest_path: Path
) -> list[Document]:
    current_manifest = pdf_corpus_manifest(documents_dir)
    if source_path.exists():
        if not source_manifest_path.exists():
            raise RuntimeError(
                "The persisted source chunks have no corpus manifest and cannot be "
                "safely matched to the requested PDFs. Choose a new --output-directory."
            )
        saved_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
        if saved_manifest != current_manifest:
            raise RuntimeError(
                "The requested PDFs do not match the persisted source chunks. "
                "Choose a new --output-directory instead of reusing this index."
            )
        return [document_from_record(record) for record in read_jsonl(source_path)]

    chunks = load_pdf_directory(documents_dir)
    write_jsonl(source_path, (document_record(chunk) for chunk in chunks))
    write_json(source_manifest_path, current_manifest)
    return chunks


def ensure_hierarchy(
    project_root: Path,
    chunks: list[Document],
    hierarchy_path: Path,
    cache_path: Path,
    max_concurrency: int,
    summary_backend: str,
) -> list[Document]:
    if hierarchy_path.exists():
        return [document_from_record(record) for record in read_jsonl(hierarchy_path)]

    if summary_backend == "nim":
        model = create_nim_chat_model(env_file=project_root / ".env")
        summarizer = CheckpointingSummarizer(LangChainSummarizer(model), cache_path)
    else:
        summarizer = ExtractiveSummarizer()
    hierarchy = build_hierarchy(
        chunks,
        summarizer,
        batch_size=10,
        max_concurrency=max_concurrency,
    )
    documents = hierarchy.index_documents()
    write_jsonl(hierarchy_path, (document_record(document) for document in documents))
    return documents


def write_manifest(
    path: Path,
    *,
    chunks: list[Document],
    documents: list[Document],
    vector_count: int,
    summary_backend: str,
    collection_name: str,
    distance_metric: str,
) -> None:
    type_counts = {
        kind: sum(document.metadata.get("type") == kind for document in documents)
        for kind in ("chunk", "summary", "top_level_summary")
    }
    manifest = {
        "index_version": INDEX_VERSION,
        "collection_name": collection_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "distance_metric": distance_metric,
        "summary_backend": summary_backend,
        "source_chunk_count": len(chunks),
        "indexed_record_count": vector_count,
        "record_types": type_counts,
        "titles": sorted({str(chunk.metadata.get("title")) for chunk in chunks}),
        "ocr_chunk_count": sum(bool(chunk.metadata.get("ocr")) for chunk in chunks),
    }
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=("chunks", "hierarchy", "all"), default="all"
    )
    parser.add_argument("--max-concurrency", type=int, default=2)
    parser.add_argument(
        "--summary-backend", choices=("local", "nim"), default="local"
    )
    parser.add_argument(
        "--distance-metric", choices=("cosine", "l2"), default="cosine"
    )
    parser.add_argument(
        "--documents-directory",
        type=Path,
        default=Path("documents"),
        help="Directory containing user-supplied PDF files (default: ./documents)",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        help="Persisted index directory (default: ./full_index/v1)",
    )
    parser.add_argument(
        "--collection-name",
        help="Chroma collection name (default: full_docs_v1_<backend>_<metric>)",
    )
    return parser.parse_args()


def main() -> int:
    warnings.filterwarnings("ignore", message="Pydantic serializer warnings")
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    documents_dir = args.documents_directory
    if not documents_dir.is_absolute():
        documents_dir = project_root / documents_dir
    root = args.output_directory or Path("full_index") / INDEX_VERSION
    if not root.is_absolute():
        root = project_root / root
    source_path = root / "source_chunks.jsonl"
    source_manifest_path = root / "source_manifest.json"
    suffix = args.summary_backend
    cache_path = root / f"summary_cache_{suffix}.jsonl"
    hierarchy_path = root / f"hierarchy_documents_{suffix}.jsonl"
    metric_suffix = args.distance_metric
    manifest_path = root / f"manifest_{suffix}_{metric_suffix}.json"
    vector_path = root / f"vector_store_{suffix}_{metric_suffix}"
    collection_name = args.collection_name or (
        f"full_docs_{INDEX_VERSION}_{suffix}_{metric_suffix}"
    )

    try:
        chunks = ensure_source_chunks(
            documents_dir, source_path, source_manifest_path
        )
        if args.stage == "chunks":
            print(json.dumps({"ok": True, "stage": "chunks", "count": len(chunks)}))
            return 0

        documents = ensure_hierarchy(
            project_root,
            chunks,
            hierarchy_path,
            cache_path,
            args.max_concurrency,
            args.summary_backend,
        )
        if args.stage == "hierarchy":
            print(
                json.dumps(
                    {"ok": True, "stage": "hierarchy", "count": len(documents)}
                )
            )
            return 0

        embedding = MiniLMEmbeddings()
        vector_store = create_chroma(
            embedding=embedding,
            persist_directory=vector_path,
            collection_name=collection_name,
            distance_metric=args.distance_metric,
        )
        add_documents(vector_store, documents)
        vector_count = vector_store._collection.count()
        write_manifest(
            manifest_path,
            chunks=chunks,
            documents=documents,
            vector_count=vector_count,
            summary_backend=args.summary_backend,
            collection_name=collection_name,
            distance_metric=args.distance_metric,
        )
    except Exception as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:2000],
                }
            )
        )
        return 1

    print(
        json.dumps(
            {
                "ok": True,
                "stage": "all",
                "source_chunks": len(chunks),
                "hierarchy_documents": len(documents),
                "vector_records": vector_count,
                "path": str(root),
                "summary_backend": args.summary_backend,
                "distance_metric": args.distance_metric,
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
