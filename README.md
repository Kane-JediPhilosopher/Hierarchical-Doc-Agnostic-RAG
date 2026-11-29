# Hierarchical RAG refactor

[![Tests](https://github.com/Kane-JediPhilosopher/Hierarchical-Doc-Agnostic-RAG/actions/workflows/tests.yml/badge.svg)](https://github.com/Kane-JediPhilosopher/Hierarchical-Doc-Agnostic-RAG/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A deterministic, document-agnostic hierarchical RAG assistant for PDF
collections. It combines source chunks, chunk-level summaries, document-level
summaries, adaptive document routing, and verifiable evidence labels without
depending on document-specific heading patterns.

```mermaid
flowchart LR
    PDF[User-supplied PDFs] --> INGEST[Text extraction + page-local OCR]
    INGEST --> CHUNKS[Source chunks]
    CHUNKS --> LEAF[Chunk summaries]
    LEAF --> TOP[Document summaries]
    CHUNKS & LEAF & TOP --> STORE[(Cosine vector store)]
    QUERY[Query] --> ROUTE[Adaptive title routing]
    STORE --> ROUTE
    ROUTE --> EVIDENCE[Semantic + lexical evidence]
    EVIDENCE --> CITE[Stable source labels]
```

## Authors

- Agnes Tan An Heng
- Chong Jin An
- Eunice Tan Xuan Xuan

All team members contributed equally to this project.

This software is released under the [MIT License](LICENSE). The license applies
to the project code, not to the separately licensed third-party documents in
the optional [`examples/demo_corpus`](examples/demo_corpus) collection.

The implementation refactors an earlier university prototype while preserving
its intended three-tier architecture. The default index remains tractable and
contains only three record types:

1. `chunk`: source evidence;
2. `summary`: one summary linked to one source chunk;
3. `top_level_summary`: one routing summary per document.

The reduction can expose intermediate summaries for debugging, but
`HierarchyResult.index_documents()` excludes them unless
`include_intermediate=True` is explicitly requested.

## What was broken in the notebook

The inspection found multiple independent bugs rather than one LangChain bug:

- Hierarchy batches were cumulative (`[:10]`, then `[:20]`, and so on) instead
  of disjoint. Earlier summaries were repeatedly included while later grouping
  did not represent numeric batches correctly.
- Each hierarchy batch was a generator. The prompt's summary and keyword
  branches could consume the same generator, leaving one branch empty or
  making the outcome scheduling-dependent.
- `log_extractor_prompt.partial(doc_name=...)` returned a new prompt but its
  return value was discarded. The document name was therefore not bound.
- The runnable input lambdas returned whole input dictionaries where a field
  value was intended, producing malformed prompt values.
- Top-level titles lost four characters twice: `.pdf` was removed, then the
  already-clean title was sliced again. This directly damaged title routing and
  citations.
- `os.listdir()` made document IDs dependent on filesystem order. Re-indexing
  could assign different IDs to the same files.
- List-valued keyword metadata is rejected by conservative Chroma versions.
  Keywords are now JSON-encoded scalar metadata and decoded centrally.
- Vector-store inserts had no stable IDs, so rerunning the notebook could add
  duplicates.
- Summary expansion joined on `chunk_id` alone. Because every PDF starts at
  chunk zero, a summary from one PDF could retrieve same-numbered chunks from
  every other PDF.
- Summary ID zero was discarded by a truthiness check.
- Retrieval fallbacks dropped title filters, so an adapter/filter error could
  silently return unrelated documents or even summary records as evidence.
- Citation formatting looked only for `page_label`, while ingestion normally
  supplied the zero-based `page` field. Most citations therefore displayed
  `NA`.
- The compressor was asked to rewrite evidence while preserving free-form
  titles. That made citations depend on another model transformation. Evidence
  now receives stable labels (`[S1]`, `[S2]`), with an exact source map, and
  unknown generated labels are removed.
- Broad exception handlers hid all of the above. The refactor uses narrow
  fallbacks and returns warnings with the response.

## Layout

- `ingestion.py`: sorted PDF discovery, page-local OCR, normalized page numbers,
  and collection-unique chunk IDs.
- `hierarchy.py`: ordered leaf summarization and non-overlapping bounded-fanout
  reduction.
- `metadata.py` / `indexing.py`: Chroma-safe metadata and stable index IDs.
- `retrieval.py`: strict three-tier retrieval with unique summary-to-chunk
  links, explicit/automatic/all-document scopes, and client-side validation.
- `citations.py`: deterministic evidence labels and source records.
- `agent.py`: provider-neutral harness with injected planner/responder.
- `langchain_adapters.py`: optional adapters for any compatible LangChain chat
  model. No provider, model name, or API key is embedded.

## Quick start

Python 3.10 or newer is required. You can place your own permitted PDFs in a
local `documents/` directory, or use the small, separately licensed
[`examples/demo_corpus`](examples/demo_corpus) collection included for a quick
trial.

```powershell
git clone https://github.com/Kane-JediPhilosopher/Hierarchical-Doc-Agnostic-RAG.git
cd Hierarchical-Doc-Agnostic-RAG
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[runtime,ocr,embedding,test]"
python -m pytest
```

Build a complete local cosine index:

```powershell
$env:PYTHONPATH = "src"
python scripts/build_full_index.py --documents-directory documents
```

For the bundled demo corpus on a fresh checkout:

```powershell
$env:PYTHONPATH = "src"
python scripts/build_full_index.py --documents-directory examples/demo_corpus/pdfs `
  --output-directory examples/demo_corpus/generated/index/v1 `
  --collection-name demo_corpus_v1_local_cosine
```

Generated indexes, extracted source text, credentials, and user-provided PDFs
are ignored by Git. The curated demo PDFs are tracked intentionally and retain
their original notices.

## Offline verification

The tests use fake summarizers and a fake vector store. They never call OpenAI,
NVIDIA NIM, or any network service.

```powershell
cd refactored_project
python -m pytest
```

## Minimal runtime assembly

```python
from pathlib import Path

from hierarchical_rag.pipeline import build_index, create_agent

# Supply your own LangChain-compatible chat and embedding models.
built = build_index(
    chat_model=chat_model,
    embedding_model=embedding_model,
    documents_directory=Path("documents"),
    persist_directory=Path("vector_store"),
)
agent = create_agent(chat_model=chat_model, vector_store=built.vector_store)
response = agent.invoke("What does the collection say about AI ethics?")

print(response.answer)
print(response.cited_sources)
```

Provider setup is deliberately outside the package. A NIM-backed model can be
plugged in later without changing ingestion, hierarchy, retrieval, or citation
logic.

## NVIDIA NIM configuration

Place a `.env` file in this directory with:

```text
MODEL_ID=...
MODEL_API_KEY=...
MODEL_URL=...
```

`create_nim_chat_model()` configures the OpenAI-compatible endpoint with
`temperature=0`, `top_p=0.1`, and thinking disabled. It does not send a
`max_tokens` value, so the client does not impose an output-token cap. A
120-second request timeout remains in place to prevent a stalled request from
hanging the agent indefinitely.

The bounded live integration test persists its Chroma collection under
`live_smoke/vector_store`:

```powershell
python scripts/end_to_end_smoke.py
```

The first run ingests representative chunks, calls NIM for summaries, and
creates the index. Later runs reopen that collection. Retrieval can be tested
without PDF ingestion, summarization, or a model call:

```powershell
python scripts/retriever_smoke.py
```

The smoke collection intentionally contains two substantive chunks per sample
PDF rather than the complete 175-chunk corpus. It validates persistence and the
full control flow without spending tokens to summarize the entire assignment
dataset.

## Full local index and retrieval evaluation

The full build uses local OCR, deterministic extractive summaries, the cached
`all-MiniLM-L6-v2` embedding model, and a cosine Chroma collection. Source
chunks and hierarchy documents are checkpointed before embedding, so later
retriever tests do not repeat PDF parsing or OCR.

```powershell
$env:PYTHONPATH = "src"
python scripts/build_full_index.py --summary-backend local --distance-metric cosine
python scripts/evaluate_retriever.py --label final
python scripts/evaluate_retriever.py --label raw_chunks_cosine --mode raw
```

The persisted collection and manifest are under
`full_index/v1/vector_store_local_cosine` and
`full_index/v1/manifest_local_cosine.json`. Evaluation reports are written to
`eval_results/`.

## Retrieval scopes

The query plan makes document scope explicit:

- `explicit`: search only validated titles named by the user;
- `all`: query every indexed document and retain at least one evidence chunk
  per document when available;
- `auto`: blend document-level and leaf-summary cosine scores, reject weak
  out-of-domain matches, and retain every title within the configured score
  margin up to the `top_title_k` safety cap. When multiple titles are selected,
  evidence capacity is reserved for each title before the remaining context
  window is filled. A bounded lexical complement (two candidates per selected
  title by default) catches exact terminology that semantic search can miss.

Deterministic phrase checks recognize collection-wide requests such as “each
document,” “all three documents,” “across all sources,” and collection-wide
comparisons even if the model planner returns `auto`.

## Reference evaluation

The checked-in evaluation uses 19 labeled queries over a three-document
reference corpus. The final configuration achieved 100% relevant-document
routing recall, 100% relevant-document evidence coverage, 100% exact
evidence-term hits, and rejection of both out-of-domain probes. Automatic
routing precision was 94.1%; two questions included an additional plausible
document without missing the expected source.

See `evaluation/queries.json`, `eval_results/retriever_eval_final.json`, and
`eval_results/retriever_eval_raw_chunks_cosine.json` for the reproducible inputs
and results.

## Limitations

- The published evaluation is small and was also used while calibrating routing
  thresholds; a blind holdout set is still needed.
- Only two out-of-domain queries were tested.
- The reference corpus contains three documents, so large-collection scaling
  remains unmeasured.
- The distributed full-index path defaults to deterministic extractive
  summaries. NIM-generated summaries are optional and require user credentials.
- OCR can introduce spacing or character errors on image-only pages.
- Retrieval and citation plumbing are tested, but generated-answer completeness
  and citation entailment do not yet have a systematic benchmark.
- Score-aware automatic routing requires a cosine vector collection and rejects
  incompatible metrics explicitly.

## Data and licensing

This repository does not distribute the private PDFs used in the reference
evaluation. It does include a separate curated demo corpus whose sources,
checksums, licenses, and attributions are documented in
[`examples/demo_corpus`](examples/demo_corpus). Users remain responsible for
ensuring they have permission to process any additional documents. The MIT
License covers the project code only, not third-party documents or their
extracted contents.
