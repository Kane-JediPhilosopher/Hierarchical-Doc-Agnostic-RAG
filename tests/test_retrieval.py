from langchain_core.documents import Document

from hierarchical_rag.metadata import with_keywords
from hierarchical_rag.retrieval import HierarchicalRetriever


def doc(content, *, title, kind, record_key, parent=None, chunk_id=None):
    metadata = with_keywords(
        {
            "title": title,
            "type": kind,
            "record_key": record_key,
            "doc_id": 0 if title == "Document A" else 1,
        },
        ["ethics" if title == "Document A" else "health"],
    )
    if parent is not None:
        metadata["parent_chunk_key"] = parent
    if chunk_id is not None:
        metadata["chunk_id"] = chunk_id
    return Document(page_content=content, metadata=metadata)


class FakeVectorStore:
    def __init__(self, documents, *, reject_filters=False):
        self.documents = documents
        self.reject_filters = reject_filters

    def similarity_search(self, query, k, filter=None):
        del query
        if filter is not None and self.reject_filters:
            raise ValueError("unsupported filter")
        # Deliberately ignore filters to verify local safety checks.
        return self.documents[:k]

    def get(self, where=None):
        documents = self.documents
        if where:
            allowed = set(where["record_key"]["$in"])
            documents = [d for d in documents if d.metadata.get("record_key") in allowed]
        return {
            "documents": [d.page_content for d in documents],
            "metadatas": [d.metadata for d in documents],
        }


class ScoredFakeVectorStore(FakeVectorStore):
    def similarity_search_with_score(self, query, k, filter=None):
        kind = (filter or {}).get("type")
        candidates = [d for d in self.documents if d.metadata.get("type") == kind]
        if query == "unrelated":
            distances = {d.metadata["record_key"]: 0.8 for d in candidates}
        else:
            distances = {
                "doc:1:top": 0.25,
                "doc:0:top": 0.50,
                "doc:1:chunk:0:summary": 0.55,
                "doc:0:chunk:0:summary": 0.05,
            }
        return sorted(
            ((d, distances[d.metadata["record_key"]]) for d in candidates),
            key=lambda pair: pair[1],
        )[:k]


def fixture_documents():
    chunk_a_key = "doc:0:chunk:0"
    chunk_b_key = "doc:1:chunk:0"
    return [
        doc("top B", title="Document B", kind="top_level_summary", record_key="doc:1:top"),
        doc("summary B", title="Document B", kind="summary", record_key=f"{chunk_b_key}:summary", parent=chunk_b_key, chunk_id=0),
        doc("wrong document evidence", title="Document B", kind="chunk", record_key=chunk_b_key, chunk_id=0),
        doc("top A", title="Document A", kind="top_level_summary", record_key="doc:0:top"),
        doc("summary A", title="Document A", kind="summary", record_key=f"{chunk_a_key}:summary", parent=chunk_a_key, chunk_id=0),
        doc("correct evidence", title="Document A", kind="chunk", record_key=chunk_a_key, chunk_id=0),
    ]


def test_summary_expansion_cannot_cross_document_boundaries():
    retriever = HierarchicalRetriever(FakeVectorStore(fixture_documents()))
    result = retriever.retrieve("ethics", selected_titles=["Document A"])

    assert result.selected_titles == ["Document A"]
    assert [d.page_content for d in result.documents] == ["correct evidence"]
    assert all(d.metadata["title"] == "Document A" for d in result.documents)


def test_filter_failure_fallback_remains_title_and_type_scoped():
    retriever = HierarchicalRetriever(
        FakeVectorStore(fixture_documents(), reject_filters=True)
    )
    result = retriever.retrieve("ethics", selected_titles=["Document A"])

    assert [d.page_content for d in result.documents] == ["correct evidence"]
    assert any("strict local fallback" in warning for warning in result.warnings)


def test_hallucinated_title_is_not_used_as_a_filter():
    retriever = HierarchicalRetriever(FakeVectorStore(fixture_documents()))
    result = retriever.retrieve("health", selected_titles=["Invented.pdf"])

    assert "Invented.pdf" not in result.selected_titles
    assert any("not present" in warning for warning in result.warnings)


def test_all_scope_queries_every_document_despite_auto_cap():
    retriever = HierarchicalRetriever(
        FakeVectorStore(fixture_documents()), top_title_k=1
    )
    result = retriever.retrieve("Give an overview", search_scope="all")

    assert result.search_scope == "all"
    assert set(result.selected_titles) == {"Document A", "Document B"}
    assert {d.metadata["title"] for d in result.documents} == {
        "Document A",
        "Document B",
    }


def test_auto_scope_keeps_configured_routing_cap():
    retriever = HierarchicalRetriever(
        FakeVectorStore(fixture_documents()), top_title_k=1
    )
    result = retriever.retrieve("A normal topical question", search_scope="auto")

    assert result.search_scope == "auto"
    assert result.selected_titles == ["Document B"]


def test_multiple_selected_titles_each_keep_evidence():
    retriever = HierarchicalRetriever(FakeVectorStore(fixture_documents()))
    result = retriever.retrieve(
        "Compare the documents",
        selected_titles=["Document A", "Document B"],
        search_scope="explicit",
    )

    assert {document.metadata["title"] for document in result.documents} == {
        "Document A",
        "Document B",
    }


def test_leaf_summary_can_override_a_misleading_top_summary_route():
    retriever = HierarchicalRetriever(ScoredFakeVectorStore(fixture_documents()))
    result = retriever.retrieve("narrow detail", search_scope="auto")

    assert result.selected_titles == ["Document A"]
    assert {document.metadata["title"] for document in result.documents} == {
        "Document A"
    }


def test_weak_cosine_routes_are_rejected():
    retriever = HierarchicalRetriever(ScoredFakeVectorStore(fixture_documents()))
    result = retriever.retrieve("unrelated", search_scope="auto")

    assert result.selected_titles == []
    assert result.documents == []


def test_non_cosine_routing_is_rejected_explicitly():
    try:
        HierarchicalRetriever(FakeVectorStore(fixture_documents()), distance_metric="l2")
    except ValueError as exc:
        assert "requires cosine" in str(exc)
    else:
        raise AssertionError("Expected non-cosine routing to be rejected")
