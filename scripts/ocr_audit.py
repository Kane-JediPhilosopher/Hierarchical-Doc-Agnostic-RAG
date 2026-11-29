"""Render and OCR every page that lacks extractable PDF text."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw
from pypdf import PdfReader

from hierarchical_rag.ingestion import rapid_page_ocr


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    source = project_root.parent / "Old Files" / "Sample Docs" / "Mental Health Handbook.pdf"
    tmp_dir = project_root / "tmp" / "pdfs"
    results_dir = project_root / "eval_results"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    reader = PdfReader(source)
    empty_indices = [
        index
        for index, page in enumerate(reader.pages)
        if not (page.extract_text() or "").strip()
    ]
    records = []
    thumbnails = []

    with pymupdf.open(source) as document:
        for page_index in empty_indices:
            text = rapid_page_ocr(source, page_index)
            records.append(
                {
                    "page_number": page_index + 1,
                    "line_count": len([line for line in text.splitlines() if line.strip()]),
                    "character_count": len(text),
                    "text": text,
                }
            )

            pixmap = document[page_index].get_pixmap(
                matrix=pymupdf.Matrix(0.75, 0.75), alpha=False
            )
            image = Image.frombytes("RGB", [pixmap.width, pixmap.height], pixmap.samples)
            image.thumbnail((300, 400))
            tile = Image.new("RGB", (320, 440), "white")
            tile.paste(image, ((320 - image.width) // 2, 30))
            ImageDraw.Draw(tile).text((10, 8), f"Page {page_index + 1}", fill="black")
            thumbnails.append(tile)

    columns = 4
    rows = (len(thumbnails) + columns - 1) // columns
    contact = Image.new("RGB", (columns * 320, rows * 440), "#dddddd")
    for index, tile in enumerate(thumbnails):
        contact.paste(tile, ((index % columns) * 320, (index // columns) * 440))
    contact_path = tmp_dir / "handbook_ocr_pages_contact.png"
    contact.save(contact_path)

    report = {
        "source": source.name,
        "page_count": len(reader.pages),
        "ocr_page_count": len(records),
        "nonempty_ocr_pages": sum(record["character_count"] > 0 for record in records),
        "pages": records,
    }
    report_path = results_dir / "ocr_audit.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ok": True,
                "ocr_page_count": len(records),
                "nonempty_ocr_pages": report["nonempty_ocr_pages"],
                "total_ocr_characters": sum(r["character_count"] for r in records),
                "contact_sheet": str(contact_path),
                "report": str(report_path),
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
