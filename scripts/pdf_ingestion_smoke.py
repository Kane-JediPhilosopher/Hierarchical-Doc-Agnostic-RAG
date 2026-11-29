"""Load the real sample PDFs and report non-sensitive ingestion diagnostics."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from hierarchical_rag.ingestion import load_pdf_directory


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    documents = project_root.parent / "Old Files" / "Sample Docs"
    try:
        chunks = load_pdf_directory(
            documents,
            # Exercise the fallback path without requiring system Tesseract/Poppler.
            page_ocr=lambda path, page: (
                f"[No extractable text on {path.name}, page {page + 1}]"
            ),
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

    by_title = Counter(str(chunk.metadata["title"]) for chunk in chunks)
    ocr_chunks = sum(bool(chunk.metadata.get("ocr")) for chunk in chunks)
    page_numbers = [int(chunk.metadata["page_number"]) for chunk in chunks]
    record_keys = [str(chunk.metadata["record_key"]) for chunk in chunks]
    print(
        json.dumps(
            {
                "ok": bool(chunks),
                "document_count": len(by_title),
                "chunk_count": len(chunks),
                "chunks_by_title": dict(sorted(by_title.items())),
                "ocr_fallback_chunks": ocr_chunks,
                "min_page_number": min(page_numbers, default=None),
                "unique_record_keys": len(record_keys) == len(set(record_keys)),
            }
        )
    )
    return 0 if chunks else 1


if __name__ == "__main__":
    sys.exit(main())
