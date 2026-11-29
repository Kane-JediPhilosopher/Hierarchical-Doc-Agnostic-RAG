from hierarchical_rag.local_summarizer import ExtractiveSummarizer


def test_extractive_summary_is_deterministic_and_bounded():
    text = (
        "Artificial intelligence policy should protect human rights and public welfare. "
        "Human oversight is important for high-risk artificial intelligence systems. "
        "Public institutions should assess risks before deployment. "
        "Independent monitoring supports accountability and public trust."
    )
    summarizer = ExtractiveSummarizer(max_sentences=2, max_characters=180)

    first = summarizer.summarize(text, document_title="Policy")
    second = summarizer.summarize(text, document_title="Policy")

    assert first == second
    assert len(first.text) <= 180
    assert "artificial" in first.keywords
