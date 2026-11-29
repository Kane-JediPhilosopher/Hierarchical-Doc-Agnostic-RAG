# Curated demo corpus

This directory contains a small, redistribution-friendly PDF collection for
trying the retriever on a fresh checkout. It is intentionally curated rather
than random:

- the Creative Commons style guide is a narrow brand and communications
  document;
- the Creative Commons annual report overlaps with the style guide at the
  organization and licensing level, but covers programs, history, and
  operations; and
- the NIST AI Risk Management Framework is a longer technical-policy document
  from a different publisher and domain.

That mix supports useful retrieval checks: a narrow question should stay in one
document, a Creative Commons-wide question may reasonably use two documents,
an AI-risk question should route to NIST, and an unrelated question should be
rejected.

## Contents

| Document | Pages | Why it is included |
| --- | ---: | --- |
| Creative Commons Style Guide (2019) | 18 | Narrow, visually rich brand guidance |
| State of the Commons 2022 | 14 | Related publisher, broader organizational scope |
| NIST AI RMF 1.0 | 48 | Distinct technical-policy domain and longer source |

The current ingestion pipeline produces 105 chunks from this set: 18 from the
style guide, 17 from the annual report, and 70 from the AI RMF. No model or API
call is needed for ingestion or for the default local hierarchy.

On a fresh checkout, build an index with:

```powershell
$env:PYTHONPATH = "src"
python scripts/build_full_index.py --documents-directory examples/demo_corpus/pdfs `
  --output-directory examples/demo_corpus/generated/index/v1 `
  --collection-name demo_corpus_v1_local_cosine
```

The generated directory persists extracted chunks, deterministic summaries,
the hierarchy, and the vector store. It is intentionally ignored by Git.

The PDFs retain their original notices and have not been modified. See
[`ATTRIBUTION.md`](ATTRIBUTION.md) for licensing and credit, and
[`manifest.json`](manifest.json) for source URLs and checksums. The repository's
MIT License does not replace the documents' own terms.

[`retrieval_cases.json`](retrieval_cases.json) provides nine starter cases:
single-document exact and paraphrased questions, a related-document query, a
collection-wide query, and an out-of-domain negative. They define expected
document routing. [`example_retrieval_results.json`](example_retrieval_results.json)
records an offline hierarchical-versus-raw run on this corpus; it is a small
demonstration set, not a blind benchmark.
