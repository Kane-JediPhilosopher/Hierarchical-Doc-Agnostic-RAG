from langchain_core.documents import Document

from hierarchical_rag.agent import QueryPlan, RAGAgent
from hierarchical_rag.citations import format_citation_context
from hierarchical_rag.retrieval import HierarchicalRetriever

from test_retrieval import FakeVectorStore, fixture_documents


class FixedPlanner:
    def plan(self, query, history, available_titles):
        del history, available_titles
        return QueryPlan(query, ("Document A",), ("ethics",))


class HallucinatingResponder:
    def answer(self, query, history, context):
        del query, history, context
        return "Grounded point [S1]. Invented point [S99]."


class FailingPlanner:
    def plan(self, query, history, available_titles):
        del query, history, available_titles
        raise RuntimeError("provider planning failure")


class IncorrectAutoPlanner:
    def plan(self, query, history, available_titles):
        del history, available_titles
        return QueryPlan(query, search_scope="auto")


def test_context_uses_human_page_number_and_exact_title():
    context = format_citation_context(
        [
            Document(
                page_content="text",
                metadata={
                    "title": "Policy Toolkit",
                    "page": 0,
                    "chunk_id": 4,
                    "record_key": "doc:0:chunk:4",
                },
            )
        ]
    )
    assert "[S1] Policy Toolkit — page 1, chunk 4" in context.text
    assert context.sources["S1"].title == "Policy Toolkit"


def test_agent_removes_citations_that_are_not_in_evidence_map():
    agent = RAGAgent(
        retriever=HierarchicalRetriever(FakeVectorStore(fixture_documents())),
        planner=FixedPlanner(),
        responder=HallucinatingResponder(),
    )
    response = agent.invoke("What is the policy?")

    assert "[S1]" in response.answer
    assert "[S99]" not in response.answer
    assert list(response.cited_sources) == ["S1"]
    assert any("unknown citation" in warning for warning in response.warnings)


def test_collection_wide_wording_overrides_automatic_title_cap():
    agent = RAGAgent(
        retriever=HierarchicalRetriever(
            FakeVectorStore(fixture_documents()), top_title_k=1
        ),
        responder=HallucinatingResponder(),
    )
    response = agent.invoke("Give me an overview of each document in the collection")

    assert set(response.selected_titles) == {"Document A", "Document B"}


def test_planner_failure_uses_deterministic_routing():
    agent = RAGAgent(
        retriever=HierarchicalRetriever(FakeVectorStore(fixture_documents())),
        planner=FailingPlanner(),
        responder=HallucinatingResponder(),
    )
    response = agent.invoke("What does the collection say about ethics?")

    assert response.selected_titles
    assert any("deterministic routing" in warning for warning in response.warnings)


def test_exact_title_overrides_incorrect_automatic_model_scope():
    agent = RAGAgent(
        retriever=HierarchicalRetriever(FakeVectorStore(fixture_documents())),
        planner=IncorrectAutoPlanner(),
        responder=HallucinatingResponder(),
    )
    response = agent.invoke("What does Document A say about ethics?")

    assert response.selected_titles == ["Document A"]
