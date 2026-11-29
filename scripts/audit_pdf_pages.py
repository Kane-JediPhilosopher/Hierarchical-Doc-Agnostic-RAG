"""Identify PDF pages that need OCR before full-corpus indexing."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from pypdf import PdfReader


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    documents = project_root.parent / "Old Files" / "Sample Docs"
    report = {}
    try:
        for path in sorted(documents.glob("*.pdf"), key=lambda item: item.name.casefold()):
            reader = PdfReader(path)
            empty_pages = []
            for index, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                if text.strip():
                    continue
                try:
                    image_count = len(page.images)
                except Exception:
                    image_count = -1
                empty_pages.append(
                    {
                        "page_number": index + 1,
                        "image_count": image_count,
                    }
                )
            report[path.stem] = {
                "page_count": len(reader.pages),
                "empty_pages": empty_pages,
            }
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

    print(json.dumps({"ok": True, "documents": report}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
