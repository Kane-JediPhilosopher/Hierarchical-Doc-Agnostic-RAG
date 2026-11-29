"""Exercise the live model through the refactor's LangChain adapters."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from hierarchical_rag.agent import ChatTurn
from hierarchical_rag.citations import CitationContext, SourceReference
from hierarchical_rag.langchain_adapters import (
    LangChainQueryPlanner,
    LangChainResponder,
    LangChainSummarizer,
)
from hierarchical_rag.nim import create_nim_chat_model


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    try:
        model = create_nim_chat_model(env_file=project_root / ".env")
        summary = LangChainSummarizer(model).summarize(
            "The policy requires human oversight for high-risk AI systems.",
            document_title="Test Policy",
        )
        plan = LangChainQueryPlanner(model).plan(
            "Compare every document in the collection",
            [ChatTurn("user", "We are reviewing the collection")],
            ["Document A", "Document B"],
        )
        context = CitationContext(
            "[S1] Test Policy — page 2, chunk 0\nHuman oversight is required.",
            {
                "S1": SourceReference(
                    "S1", "Test Policy", "2", "0", "doc:0:chunk:0"
                )
            },
        )
        answer = LangChainResponder(model).answer(
            "What is required?", (), context
        )
    except Exception as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:1000],
                }
            )
        )
        return 1

    print(
        json.dumps(
            {
                "ok": True,
                "summary_nonempty": bool(summary.text.strip()),
                "keyword_count": len(summary.keywords),
                "planned_scope": plan.search_scope,
                "planned_title_count": len(plan.chosen_titles),
                "answer_nonempty": bool(answer.strip()),
                "answer_has_citation": "[S1]" in answer,
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
