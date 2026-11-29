from langchain_core.documents import Document

from hierarchical_rag.indexing import add_documents
from hierarchical_rag.metadata import (
    document_title,
    keywords_from_metadata,
    scalar_metadata,
    with_keywords,
)


class CapturingStore:
    def add_documents(self, documents, ids):
        self.documents = documents
        self.ids = ids


def test_title_removes_only_final_extension():
    assert document_title("Policy.Toolkit.v2.pdf") == "Policy.Toolkit.v2"


def test_keywords_are_chroma_safe_and_reversible():
    metadata = with_keywords({"title": "Doc"}, ["AI", "Ethics", "ai"])
    safe = scalar_metadata(metadata)
    assert all(isinstance(value, (str, int, float, bool)) for value in safe.values())
    assert keywords_from_metadata(safe) == ["AI", "Ethics"]


def test_indexing_uses_stable_record_keys():
    store = CapturingStore()
    document = Document(
        page_content="evidence",
        metadata={"record_key": "doc:0:chunk:0", "keywords": ["AI"]},
    )
    ids = add_documents(store, [document])
    assert ids == ["doc:0:chunk:0"]
    assert store.ids == ids
    assert isinstance(store.documents[0].metadata["keywords_json"], str)
