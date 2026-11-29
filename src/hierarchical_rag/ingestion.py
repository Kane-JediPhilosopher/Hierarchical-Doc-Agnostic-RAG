"""Deterministic PDF ingestion with page-local OCR fallback."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .metadata import chunk_key, document_title

PageOcr = Callable[[Path, int], str]


def discover_pdfs(directory: str | Path) -> list[Path]:
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError(root)
    return sorted(
        (
            path
            for path in root.iterdir()
            if path.is_file() and path.suffix.casefold() == ".pdf"
        ),
        key=lambda path: path.name.casefold(),
    )


def pdf_corpus_manifest(directory: str | Path) -> dict:
    """Return a stable content manifest for the PDFs in ``directory``."""

    files = discover_pdfs(directory)
    if not files:
        raise ValueError(f"No PDF files found in {Path(directory)}")

    records = []
    for path in files:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        records.append(
            {
                "name": path.name,
                "bytes": path.stat().st_size,
                "sha256": digest.hexdigest(),
            }
        )
    return {"schema_version": 1, "files": records}


@lru_cache(maxsize=1)
def _rapid_ocr_engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def rapid_page_ocr(path: Path, zero_based_page: int) -> str:
    """Render and OCR one page with Python-only local dependencies."""

    try:
        import numpy as np
        import pymupdf
    except ImportError as exc:  # pragma: no cover - depends on optional runtime
        raise RuntimeError("Install the 'ocr' extra to use local RapidOCR") from exc

    with pymupdf.open(path) as document:
        page = document[zero_based_page]
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
        image = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
            pixmap.height, pixmap.width, pixmap.n
        )
    result, _ = _rapid_ocr_engine()(image)
    if not result:
        return ""
    return "\n".join(
        str(line[1]).strip()
        for line in result
        if len(line) >= 3 and float(line[2]) >= 0.5 and str(line[1]).strip()
    )


def tesseract_page_ocr(path: Path, zero_based_page: int) -> str:
    """OCR one page with system Tesseract and Poppler."""

    try:
        import pytesseract
        from pdf2image import convert_from_path
    except ImportError as exc:  # pragma: no cover - depends on optional runtime
        raise RuntimeError(
            "OCR dependencies are missing; install the 'runtime' extra or pass page_ocr"
        ) from exc

    images = convert_from_path(
        str(path), first_page=zero_based_page + 1, last_page=zero_based_page + 1
    )
    return pytesseract.image_to_string(images[0]) if images else ""


def default_page_ocr(path: Path, zero_based_page: int) -> str:
    """Prefer local RapidOCR, then fall back to system OCR tools."""

    try:
        return rapid_page_ocr(path, zero_based_page)
    except (ImportError, RuntimeError):
        return tesseract_page_ocr(path, zero_based_page)


def enrich_pages(
    pages: Sequence[Document],
    *,
    path: Path,
    doc_id: int,
    page_ocr: PageOcr = default_page_ocr,
) -> list[Document]:
    """Fill blank pages and normalize source/page metadata."""

    enriched: list[Document] = []
    title = document_title(path.name)
    for page_index, page in enumerate(pages):
        text = page.page_content
        used_ocr = not text or not text.strip()
        if used_ocr:
            text = page_ocr(path, page_index)
        metadata = dict(page.metadata)
        metadata.update(
            {
                "doc_id": doc_id,
                "title": title,
                "source_file": path.name,
                "page_index": page_index,
                "page_number": page_index + 1,
                "ocr": used_ocr,
            }
        )
        enriched.append(Document(page_content=text, metadata=metadata))
    return enriched


def chunk_pages(
    pages: Sequence[Document],
    *,
    doc_id: int,
    splitter: RecursiveCharacterTextSplitter | None = None,
) -> list[Document]:
    splitter = splitter or RecursiveCharacterTextSplitter(
        separators=["\n\n# ", "\n\n", "\n", " "],
        chunk_size=2500,
        chunk_overlap=100,
    )
    chunks = splitter.split_documents(list(pages))
    result: list[Document] = []
    for chunk_id, chunk in enumerate(chunks):
        metadata = dict(chunk.metadata)
        metadata.update(
            {
                "doc_id": doc_id,
                "chunk_id": chunk_id,
                "record_key": chunk_key(doc_id, chunk_id),
                "type": "chunk",
            }
        )
        result.append(Document(page_content=chunk.page_content, metadata=metadata))
    return result


def load_pdf_directory(
    directory: str | Path,
    *,
    page_ocr: PageOcr = default_page_ocr,
    splitter: RecursiveCharacterTextSplitter | None = None,
) -> list[Document]:
    """Load PDFs in stable filename order and return collection-unique chunks."""

    try:
        from langchain_community.document_loaders import PyPDFLoader
    except ImportError as exc:  # pragma: no cover - depends on optional runtime
        raise RuntimeError("Install the 'runtime' extra to load PDFs") from exc

    all_chunks: list[Document] = []
    for doc_id, path in enumerate(discover_pdfs(directory)):
        pages = PyPDFLoader(str(path)).load()
        enriched = enrich_pages(pages, path=path, doc_id=doc_id, page_ocr=page_ocr)
        all_chunks.extend(chunk_pages(enriched, doc_id=doc_id, splitter=splitter))
    return all_chunks
