"""Three-tier retrieval with strict client-side scoping as a safety net."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import ceil
import re
from typing import Any, Literal

from langchain_core.documents import Document

from .metadata import keywords_from_metadata

SearchScope = Literal["auto", "all", "explicit"]


@dataclass
class RetrievalResult:
    documents: list[Document]
    selected_titles: list[str]
    warnings: list[str] = field(default_factory=list)
    search_scope: SearchScope = "auto"


class HierarchicalRetriever:
    """Retrieve top-level routes, leaf summaries, and evidence chunks.

    The vector store is injected rather than read from a notebook global. This
    makes retrieval testable and prevents one agent from accidentally using a
    different collection.
    """

    def __init__(
        self,
        vector_store: Any,
        *,
        top_title_k: int = 3,
        summary_k: int = 8,
        chunk_k: int = 10,
        final_k: int = 12,
        routing_summary_k: int = 24,
        route_min_score: float = 0.40,
        route_score_margin: float = 0.12,
        lexical_k_per_title: int = 2,
        distance_metric: str = "cosine",
    ) -> None:
        if distance_metric != "cosine":
            raise ValueError(
                "Score-aware hierarchical routing requires cosine distance"
            )
        collection = getattr(vector_store, "_collection", None)
        metadata = getattr(collection, "metadata", None)
        stored_metric = metadata.get("hnsw:space") if isinstance(metadata, Mapping) else None
        if stored_metric and stored_metric != distance_metric:
            raise ValueError(
                f"Vector store uses {stored_metric!r}; expected {distance_metric!r}"
            )
        self.vector_store = vector_store
        self.distance_metric = distance_metric
        self.top_title_k = top_title_k
        self.summary_k = summary_k
        self.chunk_k = chunk_k
        self.final_k = final_k
        self.routing_summary_k = routing_summary_k
        self.route_min_score = route_min_score
        self.route_score_margin = route_score_margin
        self.lexical_k_per_title = lexical_k_per_title
        self.all_titles: list[str] = []
        self.title_keywords: dict[str, set[str]] = {}
        self.catalog_chunks: list[Document] = []
        self.catalog_chunk_terms: list[list[str]] = []
        self.refresh_catalog()

    def refresh_catalog(self) -> None:
        try:
            raw = self.vector_store.get()
            metadatas = raw.get("metadatas", []) if isinstance(raw, Mapping) else []
            contents = raw.get("documents", []) if isinstance(raw, Mapping) else []
        except Exception:
            metadatas = []
            contents = []

        self.all_titles = []
        self.title_keywords = {}
        self.catalog_chunks = []
        self.catalog_chunk_terms = []
        for position, metadata in enumerate(metadatas or []):
            if not isinstance(metadata, Mapping):
                continue
            title = str(metadata.get("title", "")).strip()
            if not title:
                continue
            if title not in self.all_titles:
                self.all_titles.append(title)
            self.title_keywords.setdefault(title, set()).update(
                keyword.casefold() for keyword in keywords_from_metadata(metadata)
            )
            if metadata.get("type") == "chunk" and position < len(contents or []):
                document = Document(
                    page_content=str(contents[position]), metadata=dict(metadata)
                )
                self.catalog_chunks.append(document)
                self.catalog_chunk_terms.append(self._terms(document.page_content))

    def _validated_titles(self, titles: Sequence[str]) -> list[str]:
        lookup = {title.casefold(): title for title in self.all_titles}
        result: list[str] = []
        for title in titles:
            canonical = lookup.get(str(title).strip().casefold())
            if canonical and canonical not in result:
                result.append(canonical)
        return result

    @staticmethod
    def _matches(document: Document, types: set[str], titles: set[str]) -> bool:
        metadata = document.metadata
        return (
            str(metadata.get("type", "")) in types
            and (not titles or str(metadata.get("title", "")) in titles)
        )

    @staticmethod
    def _filter(types: Sequence[str], titles: Sequence[str]) -> dict[str, Any]:
        conditions: list[dict[str, Any]] = []
        conditions.append(
            {"type": types[0]} if len(types) == 1 else {"type": {"$in": list(types)}}
        )
        if titles:
            conditions.append(
                {"title": titles[0]}
                if len(titles) == 1
                else {"title": {"$in": list(titles)}}
            )
        return conditions[0] if len(conditions) == 1 else {"$and": conditions}

    def _search(
        self,
        query: str,
        *,
        k: int,
        types: Sequence[str],
        titles: Sequence[str] = (),
        warnings: list[str],
    ) -> list[Document]:
        type_set, title_set = set(types), set(titles)
        used_fallback = False
        try:
            results = self.vector_store.similarity_search(
                query, k=k, filter=self._filter(types, titles)
            )
        except Exception as exc:
            warnings.append(f"Filtered search failed; used a strict local fallback: {exc}")
            used_fallback = True
            try:
                results = self.vector_store.similarity_search(query, k=max(k * 4, k))
            except Exception as fallback_exc:
                warnings.append(f"Similarity search failed: {fallback_exc}")
                return []

        # Always validate locally. Some adapters silently ignore unsupported filters.
        validated = [
            document
            for document in results
            if isinstance(document, Document)
            and self._matches(document, type_set, title_set)
        ][:k]
        if validated or used_fallback:
            return validated

        # A silently ignored filter can fill the result window with out-of-scope
        # records. Retry with a broader window, then enforce scope locally.
        try:
            broad_results = self.vector_store.similarity_search(query, k=max(k * 4, 50))
        except Exception:
            return []
        validated = [
            document
            for document in broad_results
            if isinstance(document, Document)
            and self._matches(document, type_set, title_set)
        ][:k]
        if validated:
            warnings.append("The vector-store filter appeared to be ignored; enforced it locally.")
        return validated

    def _search_each_title(
        self,
        query: str,
        *,
        total_k: int,
        types: Sequence[str],
        titles: Sequence[str],
        warnings: list[str],
    ) -> list[Document]:
        """Guarantee that collection-wide retrieval queries every title."""

        per_title_k = max(1, ceil(total_k / max(1, len(titles))))
        results: list[Document] = []
        for title in titles:
            results.extend(
                self._search(
                    query,
                    k=per_title_k,
                    types=types,
                    titles=[title],
                    warnings=warnings,
                )
            )
        return results

    def _choose_titles(
        self,
        query: str,
        routed_keywords: Sequence[str],
        warnings: list[str],
    ) -> list[str]:
        # Narrow concepts are often absent from a single document-level
        # summary. Blend top-level and leaf-summary scores so detailed queries
        # (for example, a named questionnaire) still reach their source.
        try:
            top_scored = self.vector_store.similarity_search_with_score(
                query,
                k=max(self.top_title_k, len(self.all_titles)),
                filter={"type": "top_level_summary"},
            )
            leaf_scored = self.vector_store.similarity_search_with_score(
                query,
                k=max(self.routing_summary_k, len(self.all_titles) * 4),
                filter={"type": "summary"},
            )
        except (AttributeError, NotImplementedError):
            top_scored = leaf_scored = None
        except Exception as exc:
            warnings.append(f"Score-aware routing failed; used rank routing: {exc}")
            top_scored = leaf_scored = None

        if top_scored is not None and leaf_scored is not None:
            route_scores: dict[str, float] = {}
            for document, distance in [*top_scored, *leaf_scored]:
                if not isinstance(document, Document):
                    continue
                kind = str(document.metadata.get("type", ""))
                title = str(document.metadata.get("title", ""))
                if kind not in {"top_level_summary", "summary"} or title not in self.all_titles:
                    continue
                # Chroma cosine distance is 1 - cosine similarity.
                score = 1.0 - float(distance)
                route_scores[title] = max(score, route_scores.get(title, -1.0))

            routed = {keyword.casefold() for keyword in routed_keywords}
            for title in route_scores:
                overlap = len(self.title_keywords.get(title, set()) & routed)
                route_scores[title] += min(0.09, 0.03 * overlap)

            if route_scores:
                best_score = max(route_scores.values())
                floor = max(self.route_min_score, best_score - self.route_score_margin)
                return [
                    title
                    for title, score in sorted(
                        route_scores.items(), key=lambda item: item[1], reverse=True
                    )
                    if score >= floor
                ][: self.top_title_k]

        top_documents = self._search(
            query,
            k=max(self.top_title_k, len(self.all_titles)),
            types=["top_level_summary"],
            warnings=warnings,
        )
        routed = {keyword.casefold() for keyword in routed_keywords}
        ranked: list[tuple[int, int, str]] = []
        for position, document in enumerate(top_documents):
            title = str(document.metadata.get("title", ""))
            overlap = len(self.title_keywords.get(title, set()) & routed)
            ranked.append((-overlap, position, title))
        ranked.sort()

        selected: list[str] = []
        for _, _, title in ranked:
            if title and title not in selected:
                selected.append(title)
            if len(selected) >= self.top_title_k:
                break
        if not selected:
            selected = self.all_titles[: self.top_title_k]
        return selected

    def _associated_chunks(
        self,
        summaries: Sequence[Document],
        titles: Sequence[str],
        warnings: list[str],
    ) -> list[Document]:
        parent_keys = [
            str(document.metadata["parent_chunk_key"])
            for document in summaries
            if document.metadata.get("parent_chunk_key") is not None
        ]
        parent_keys = list(dict.fromkeys(parent_keys))
        if not parent_keys:
            return []

        try:
            raw = self.vector_store.get(where={"record_key": {"$in": parent_keys}})
        except Exception as exc:
            warnings.append(f"Summary expansion failed: {exc}")
            return []

        documents = raw.get("documents", []) if isinstance(raw, Mapping) else []
        metadatas = raw.get("metadatas", []) if isinstance(raw, Mapping) else []
        result: list[Document] = []
        allowed_titles = set(titles)
        for content, metadata in zip(documents or [], metadatas or []):
            if not isinstance(metadata, Mapping):
                continue
            document = Document(page_content=str(content), metadata=dict(metadata))
            if self._matches(document, {"chunk"}, allowed_titles):
                result.append(document)
        return result

    @staticmethod
    def _terms(value: str) -> list[str]:
        stopwords = {
            "about", "address", "are", "can", "documents", "does", "each",
            "for", "from", "how", "important", "into", "should", "that",
            "the", "these", "they", "this", "what", "when", "which", "while",
            "why", "with",
        }
        normalized = value.casefold().replace("‑", "-").replace("–", "-")
        terms = re.findall(r"[a-z0-9]+", normalized)
        return [term[:-1] if term.endswith("s") and len(term) > 4 else term for term in terms if term not in stopwords]

    def _lexical_chunks(
        self, query: str, titles: Sequence[str]
    ) -> list[Document]:
        """Add a bounded exact-term complement within already-routed titles."""

        query_terms = self._terms(query)
        if not query_terms or self.lexical_k_per_title <= 0:
            return []
        allowed_titles = set(titles)
        by_title: dict[str, list[tuple[int, int, Document]]] = {
            title: [] for title in titles
        }
        query_set = set(query_terms)
        query_pairs = set(zip(query_terms, query_terms[1:]))
        for position, (document, content_terms) in enumerate(
            zip(self.catalog_chunks, self.catalog_chunk_terms)
        ):
            metadata = document.metadata
            if not self._matches(document, {"chunk"}, allowed_titles):
                continue
            content_set = set(content_terms)
            overlap = len(query_set & content_set)
            pair_hits = len(query_pairs & set(zip(content_terms, content_terms[1:])))
            score = overlap + 2 * pair_hits
            if score:
                by_title[str(metadata.get("title"))].append((-score, position, document))

        result: list[Document] = []
        for title in titles:
            ranked = sorted(by_title.get(title, []))
            result.extend(item[2] for item in ranked[: self.lexical_k_per_title])
        return result

    @staticmethod
    def _keyword_rank(
        documents: Sequence[Document], routed_keywords: Sequence[str]
    ) -> list[Document]:
        routed = {keyword.casefold() for keyword in routed_keywords}
        if not routed:
            return list(documents)
        scored = []
        for position, document in enumerate(documents):
            overlap = len(
                {keyword.casefold() for keyword in keywords_from_metadata(document.metadata)}
                & routed
            )
            scored.append((-overlap, position, document))
        scored.sort(key=lambda item: (item[0], item[1]))
        return [item[2] for item in scored]

    def retrieve(
        self,
        query: str,
        *,
        selected_titles: Sequence[str] = (),
        routed_keywords: Sequence[str] = (),
        search_scope: SearchScope | None = None,
    ) -> RetrievalResult:
        query = query.strip()
        if not query:
            return RetrievalResult([], [], ["The retrieval query was empty."])

        warnings: list[str] = []
        scope: SearchScope = search_scope or (
            "explicit" if selected_titles else "auto"
        )
        if scope not in {"auto", "all", "explicit"}:
            warnings.append(f"Unknown search scope {scope!r}; used automatic routing.")
            scope = "auto"

        if scope == "all":
            titles = list(self.all_titles)
        elif scope == "explicit":
            titles = self._validated_titles(selected_titles)
            if selected_titles and not titles:
                warnings.append("The proposed document titles were not present in the index.")
            if not titles:
                warnings.append("Explicit scope had no valid titles; used automatic routing.")
                scope = "auto"
                titles = self._choose_titles(query, routed_keywords, warnings)
        else:
            titles = self._choose_titles(query, routed_keywords, warnings)
        if not titles:
            message = (
                "The index contains no document titles."
                if not self.all_titles
                else "No document met the automatic routing threshold."
            )
            return RetrievalResult(
                [], [], warnings + [message], scope
            )

        if scope == "all" or len(titles) > 1:
            summaries = self._search_each_title(
                query,
                total_k=self.summary_k,
                types=["summary"],
                titles=titles,
                warnings=warnings,
            )
            direct_chunks = self._search_each_title(
                query,
                total_k=self.chunk_k,
                types=["chunk"],
                titles=titles,
                warnings=warnings,
            )
        else:
            summaries = self._search(
                query,
                k=self.summary_k,
                types=["summary"],
                titles=titles,
                warnings=warnings,
            )
            direct_chunks = self._search(
                query,
                k=self.chunk_k,
                types=["chunk"],
                titles=titles,
                warnings=warnings,
            )
        associated = self._associated_chunks(summaries, titles, warnings)
        lexical_chunks = self._lexical_chunks(query, titles)

        merged: list[Document] = []
        seen: set[str] = set()
        for document in lexical_chunks + direct_chunks + associated:
            key = str(
                document.metadata.get("record_key")
                or (
                    document.metadata.get("doc_id"),
                    document.metadata.get("chunk_id"),
                    document.page_content[:120],
                )
            )
            if key not in seen:
                seen.add(key)
                merged.append(document)

        ranked = self._keyword_rank(merged, routed_keywords)
        if scope == "all" or len(titles) > 1:
            # Preserve at least one evidence chunk per selected document before
            # filling the remaining relevance-ranked context window.
            representatives: list[Document] = []
            representative_keys: set[str] = set()
            for title in titles:
                match = next(
                    (d for d in ranked if d.metadata.get("title") == title), None
                )
                if match is not None:
                    representatives.append(match)
                    representative_keys.add(str(match.metadata.get("record_key")))
            remainder = [
                d
                for d in ranked
                if str(d.metadata.get("record_key")) not in representative_keys
            ]
            limit = max(self.final_k, len(representatives))
            ranked = (representatives + remainder)[:limit]
        else:
            ranked = ranked[: self.final_k]
        return RetrievalResult(ranked, titles, warnings, scope)
