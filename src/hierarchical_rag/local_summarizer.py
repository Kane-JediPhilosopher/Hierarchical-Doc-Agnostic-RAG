"""Deterministic, private extractive summaries for offline index construction."""

from __future__ import annotations

import math
import re
from collections import Counter

from .hierarchy import SummaryPayload


_STOPWORDS = {
    "about", "after", "again", "against", "also", "among", "because", "been",
    "before", "being", "between", "both", "could", "does", "doing", "during",
    "each", "from", "further", "have", "having", "into", "more", "most", "other",
    "over", "same", "should", "some", "such", "than", "that", "their", "them",
    "then", "there", "these", "they", "this", "those", "through", "under", "very",
    "what", "when", "where", "which", "while", "with", "would", "your", "will",
    "were", "shall", "must", "may", "can", "and", "are", "for", "not", "the",
    "you", "its", "has", "had", "was", "who", "how", "why", "our", "any",
}


def _words(text: str) -> list[str]:
    return [
        token.casefold()
        for token in re.findall(r"[A-Za-z][A-Za-z'-]{2,}", text)
        if token.casefold() not in _STOPWORDS
    ]


class ExtractiveSummarizer:
    """Select high-signal source sentences and frequent content terms."""

    def __init__(
        self,
        *,
        max_sentences: int = 6,
        max_characters: int = 1800,
        keyword_count: int = 12,
    ) -> None:
        self.max_sentences = max_sentences
        self.max_characters = max_characters
        self.keyword_count = keyword_count

    def summarize(self, text: str, *, document_title: str) -> SummaryPayload:
        del document_title
        cleaned = re.sub(r"[ \t]+", " ", text).strip()
        words = _words(cleaned)
        frequencies = Counter(words)
        keywords = tuple(word for word, _ in frequencies.most_common(self.keyword_count))

        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+|\n{2,}", cleaned)
            if len(sentence.strip()) >= 35
        ]
        if not sentences:
            return SummaryPayload(cleaned[: self.max_characters], keywords)

        scored = []
        for index, sentence in enumerate(sentences):
            sentence_words = _words(sentence)
            if not sentence_words:
                continue
            score = sum(frequencies[word] for word in sentence_words) / math.sqrt(
                len(sentence_words)
            )
            scored.append((score, index, sentence))

        selected = sorted(
            sorted(scored, key=lambda item: (-item[0], item[1]))[: self.max_sentences],
            key=lambda item: item[1],
        )
        parts: list[str] = []
        length = 0
        for _, _, sentence in selected:
            if parts and length + len(sentence) + 1 > self.max_characters:
                break
            parts.append(sentence)
            length += len(sentence) + 1
        summary = " ".join(parts) or cleaned[: self.max_characters]
        return SummaryPayload(summary, keywords)
