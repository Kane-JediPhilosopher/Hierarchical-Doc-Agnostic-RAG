from pathlib import Path

from langchain_core.documents import Document

from hierarchical_rag.ingestion import discover_pdfs, enrich_pages


def test_pdf_discovery_is_case_insensitive_and_stable(tmp_path):
    for name in ["zeta.pdf", "Alpha.PDF", "notes.txt"]:
        (tmp_path / name).touch()

    assert [path.name for path in discover_pdfs(tmp_path)] == ["Alpha.PDF", "zeta.pdf"]


def test_ocr_runs_only_for_blank_pages_and_page_numbers_are_human_facing():
    calls = []

    def page_ocr(path: Path, page_index: int) -> str:
        calls.append((path.name, page_index))
        return "recovered text"

    pages = [Document(page_content="native"), Document(page_content="   ")]
    result = enrich_pages(
        pages,
        path=Path("Policy.Toolkit.v2.pdf"),
        doc_id=7,
        page_ocr=page_ocr,
    )

    assert calls == [("Policy.Toolkit.v2.pdf", 1)]
    assert [page.page_content for page in result] == ["native", "recovered text"]
    assert [page.metadata["page_number"] for page in result] == [1, 2]
    assert all(page.metadata["title"] == "Policy.Toolkit.v2" for page in result)
