"""Evaluate routing and evidence retrieval against the checked-in query set."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from langchain_chroma import Chroma

from hierarchical_rag.local_embeddings import MiniLMEmbeddings
from hierarchical_rag.retrieval import HierarchicalRetriever


def scores(expected: set[str], actual: set[str]) -> tuple[float, float, float]:
    if not expected:
        value = 1.0 if not actual else 0.0
        return value, value, value
    true_positive = len(expected & actual)
    precision = true_positive / len(actual) if actual else 0.0
    recall = true_positive / len(expected)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round((len(ordered) - 1) * fraction))]


def normalized_text(value: str) -> str:
    value = value.casefold().replace("‑", "-").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", value)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="current")
    parser.add_argument("--mode", choices=("hierarchical", "raw"), default="hierarchical")
    parser.add_argument(
        "--queries",
        type=Path,
        default=Path("evaluation/queries.json"),
        help="Query-set JSON path relative to the project root",
    )
    parser.add_argument(
        "--index-directory",
        type=Path,
        default=Path("full_index/v1/vector_store_local_cosine"),
        help="Chroma persistence path relative to the project root",
    )
    parser.add_argument(
        "--collection-name",
        default="full_docs_v1_local_cosine",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Report path relative to the project root",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    queries_path = args.queries if args.queries.is_absolute() else root / args.queries
    index_path = (
        args.index_directory
        if args.index_directory.is_absolute()
        else root / args.index_directory
    )
    queries = json.loads(queries_path.read_text(encoding="utf-8"))
    store = Chroma(
        collection_name=args.collection_name,
        embedding_function=MiniLMEmbeddings(),
        persist_directory=str(index_path),
    )
    retriever = HierarchicalRetriever(store)
    rows = []
    latencies = []
    for item in queries:
        started = time.perf_counter()
        if args.mode == "raw":
            documents = store.similarity_search(
                item["query"], k=12, filter={"type": "chunk"}
            )
            titles = list(
                dict.fromkeys(str(doc.metadata.get("title")) for doc in documents)
            )
            result = SimpleNamespace(
                documents=documents, selected_titles=titles, warnings=[]
            )
        else:
            result = retriever.retrieve(item["query"], search_scope=item["scope"])
        latency = (time.perf_counter() - started) * 1000
        latencies.append(latency)
        expected = set(item.get("relevant_titles", item.get("expected_titles", [])))
        selected = set(result.selected_titles)
        evidence_titles = {str(doc.metadata.get("title")) for doc in result.documents}
        route_precision, route_recall, route_f1 = scores(expected, selected)
        evidence_precision, evidence_recall, evidence_f1 = scores(expected, evidence_titles)
        content = normalized_text("\n".join(doc.page_content for doc in result.documents))
        terms = [normalized_text(term) for term in item.get("evidence_terms", [])]
        term_hit = (
            sum(term in content for term in terms) / len(terms) if terms else None
        )
        rows.append(
            {
                "id": item["id"],
                "scope": item["scope"],
                "expected_titles": sorted(expected),
                "selected_titles": result.selected_titles,
                "evidence_titles": sorted(evidence_titles),
                "document_count": len(result.documents),
                "route_precision": route_precision,
                "route_recall": route_recall,
                "route_f1": route_f1,
                "evidence_precision": evidence_precision,
                "evidence_recall": evidence_recall,
                "evidence_f1": evidence_f1,
                "term_hit": term_hit,
                "latency_ms": round(latency, 2),
                "warnings": result.warnings,
            }
        )

    auto = [row for row in rows if row["scope"] == "auto"]
    positive = [row for row in auto if row["expected_titles"]]
    negative = [row for row in auto if not row["expected_titles"]]
    term_rows = [row for row in rows if row["term_hit"] is not None]
    report = {
        "label": args.label,
        "mode": args.mode,
        "index": args.collection_name,
        "query_count": len(rows),
        "metrics": {
            "auto_route_precision_macro": statistics.fmean(row["route_precision"] for row in auto),
            "auto_route_recall_macro": statistics.fmean(row["route_recall"] for row in auto),
            "auto_route_f1_macro": statistics.fmean(row["route_f1"] for row in auto),
            "positive_route_recall_macro": statistics.fmean(row["route_recall"] for row in positive),
            "positive_evidence_recall_macro": statistics.fmean(row["evidence_recall"] for row in positive),
            "negative_rejection_accuracy": statistics.fmean(not row["selected_titles"] for row in negative),
            "evidence_term_hit_rate": (
                statistics.fmean(row["term_hit"] for row in term_rows)
                if term_rows
                else None
            ),
            "exact_route_set_accuracy": statistics.fmean(set(row["selected_titles"]) == set(row["expected_titles"]) for row in rows),
            "latency_ms_p50": percentile(latencies, 0.5),
            "latency_ms_p95": percentile(latencies, 0.95),
        },
        "queries": rows,
    }
    destination = args.output or Path(
        "eval_results", f"retriever_eval_{args.label}.json"
    )
    if not destination.is_absolute():
        destination = root / destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "path": str(destination), **report["metrics"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
