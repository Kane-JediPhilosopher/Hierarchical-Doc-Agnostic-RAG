"""Inspect top-level semantic scores before choosing routing thresholds."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from langchain_chroma import Chroma

from hierarchical_rag.local_embeddings import MiniLMEmbeddings


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    queries = json.loads((project_root / "evaluation" / "queries.json").read_text())
    store = Chroma(
        collection_name="full_docs_v1_local_cosine",
        embedding_function=MiniLMEmbeddings(),
        persist_directory=str(
            project_root / "full_index" / "v1" / "vector_store_local_cosine"
        ),
    )
    output = []
    for item in queries:
        if item["scope"] != "auto":
            continue
        top_scored = store.similarity_search_with_score(
            item["query"],
            k=3,
            filter={"type": "top_level_summary"},
        )
        leaf_scored = store.similarity_search_with_score(
            item["query"],
            k=24,
            filter={"type": "summary"},
        )
        leaf_by_title = {}
        for document, distance in leaf_scored:
            title = document.metadata.get("title")
            score = 1.0 - float(distance)
            leaf_by_title[title] = max(score, leaf_by_title.get(title, -1.0))
        output.append(
            {
                "id": item["id"],
                "relevant_titles": item["relevant_titles"],
                "top_scores": [
                    {
                        "title": document.metadata.get("title"),
                        "score": round(1.0 - float(distance), 4),
                    }
                    for document, distance in top_scored
                ],
                "leaf_scores": [
                    {"title": title, "score": round(score, 4)}
                    for title, score in sorted(
                        leaf_by_title.items(), key=lambda pair: pair[1], reverse=True
                    )
                ],
            }
        )
    destination = project_root / "eval_results" / "title_scores_cosine.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({"ok": True, "queries": output}, indent=2))
    print(json.dumps({"ok": True, "queries": len(output), "path": str(destination)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
