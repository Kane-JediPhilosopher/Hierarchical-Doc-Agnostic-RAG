"""Core building blocks for the refactored hierarchical RAG assistant."""

from .citations import CitationContext, format_citation_context
from .hierarchy import HierarchyResult, SummaryPayload, build_hierarchy
from .pipeline import BuiltIndex, build_index, create_agent
from .retrieval import HierarchicalRetriever, RetrievalResult

__all__ = [
    "BuiltIndex",
    "CitationContext",
    "HierarchyResult",
    "HierarchicalRetriever",
    "RetrievalResult",
    "SummaryPayload",
    "build_hierarchy",
    "build_index",
    "create_agent",
    "format_citation_context",
]
