import re

from langchain_core.documents import Document

from hierarchical_rag.hierarchy import SummaryPayload, build_hierarchy
from hierarchical_rag.metadata import keywords_from_metadata


class RecordingSummarizer:
    def __init__(self):
        self.calls = []

    def summarize(self, text, *, document_title):
        self.calls.append((document_title, text))
        return SummaryPayload(f"summary::{text[:30]}", ("shared", document_title))


def make_chunks(count, *, doc_id=0, title="Policy.v2.pdf"):
    return [
        Document(
            page_content=f"raw-{index}",
            metadata={
                "title": title,
                "doc_id": doc_id,
                "chunk_id": index,
                "page_number": index + 1,
                "type": "chunk",
            },
        )
        for index in reversed(range(count))
    ]


def marker_ids(text):
    return [int(value) for value in re.findall(r"\[chunks (\d+)-\d+\]", text)]


def test_reduction_uses_disjoint_numeric_batches_and_preserves_title():
    summarizer = RecordingSummarizer()
    result = build_hierarchy(
        make_chunks(23), summarizer, batch_size=10, max_concurrency=4
    )

    aggregate_calls = [text for _, text in summarizer.calls if "[chunks " in text]
    first_level = aggregate_calls[:3]
    assert marker_ids(first_level[0]) == list(range(0, 10))
    assert marker_ids(first_level[1]) == list(range(10, 20))
    assert marker_ids(first_level[2]) == list(range(20, 23))

    assert [doc.metadata["chunk_id"] for doc in result.chunks] == list(range(23))
    assert result.top_level_summaries[0].metadata["title"] == "Policy.v2.pdf"
    assert len(result.index_documents()) == 23 + 23 + 1
    assert all(
        doc.metadata["type"] != "intermediate_summary"
        for doc in result.index_documents()
    )
    assert result.intermediate_summaries


def test_single_chunk_becomes_top_level_without_extra_model_call():
    summarizer = RecordingSummarizer()
    result = build_hierarchy(make_chunks(1), summarizer)

    assert len(summarizer.calls) == 1
    assert len(result.top_level_summaries) == 1
    assert result.top_level_summaries[0].page_content == result.leaf_summaries[0].page_content
    assert keywords_from_metadata(result.chunks[0].metadata) == ["shared", "Policy.v2.pdf"]
