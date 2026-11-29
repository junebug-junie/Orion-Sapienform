# Reference RAG for research organs

Date: 2026-11-29  
Status: PROPOSAL — design only; no implementation authorized by this document  
Decision owner: Juniper  
Scope: Curiosity, Reading, and Visual Reverie

## Purpose

Give Orion a conventional, source-grounded retrieval capability for external reference material: books, papers, articles, technical documentation, and other intentionally ingested research sources.

This is a searchable reference library. It is **not** a replacement or extension of Orion's personal memory system.

The library should let an organ ask a question, find relevant passages, inspect their source locations, and decide what to do with the evidence. Retrieval does not itself create a belief, concept, memory, curiosity question, or narrative.

## Why this is separate from Orion's memory

Recent memory work has focused on making Orion's own experience and retained knowledge retrievable: temporal validity, historical access, correction and supersession, first-person memory pages, and cross-organ experience references.

Reference RAG has a different job:

- Its records are documents and passages, not events in Orion's life.
- Its authority comes from the source and its provenance, not from personal salience or memory reinforcement.
- Its index is disposable and rebuildable.
- A retrieval hit is evidence encountered, not evidence learned or remembered.

Do not index personal episode memory, core memory pages, Temporal Self records, chat transcripts, or reverie/curiosity outputs into this corpus by default. A future, explicit curation step may publish a derived artifact as a reference document; that is outside this proposal.

## Framework and components

### Proposed stack

- **Haystack** for composing the ingestion and retrieval pipeline.
- **Qdrant** for dense-vector indexing.
- **BM25 lexical retrieval** for exact terms, names, identifiers, and quoted phrases.
- **Hybrid fusion**, initially Reciprocal Rank Fusion (RRF), to combine lexical and dense candidates.
- **A reranker** as a replaceable final ranking stage, introduced only after a baseline evaluation.
- **Existing Orion PostgreSQL infrastructure** for canonical source metadata, ingestion state, chunk identity, and provenance. Do not add a new database until repository preflight demonstrates a concrete need.

These are proposed implementation choices, not permission to deploy new infrastructure. Keep the service behind a narrow Orion adapter so framework, vector store, embedding model, and reranker can be changed independently.

## Boundary and ownership

One shared capability is exposed to organs as **Reference Retrieval**. It is not a new cognitive organ and does not own an agenda.

The capability owns:
- source registration and ingestion status;
- normalized document and passage identifiers;
- chunking and index construction;
- lexical and vector search;
- candidate fusion and optional reranking;
- source-location resolution;
- retrieval-run and passage-use receipts.

The calling organ owns:
- why it searched;
- the query and any organ-specific constraints;
- interpretation, skepticism, and follow-up;
- whether a passage materially influenced its work;
- whether to create an output through its existing pathway.

No global retrieval schedule, automatic search on every thought, chat prompt assembly, or central agent loop is introduced.

## Organ touchpoints

### Curiosity

Curiosity may search when an investigation needs outside evidence, a concept needs grounding, or a finding raises a concrete question.

Flow:
1. Curiosity forms its own inquiry.
2. It requests reference passages with that inquiry and optional filters.
3. It evaluates the retrieved material, including disagreement and source quality.
4. Its existing finding/register and continuation mechanisms record the result.

A retrieval result must not automatically enqueue another curiosity run or populate the focus slot. A follow-up question remains Curiosity's decision.

### Reading

Reading may use retrieval to:
- locate related passages across the library;
- resume or deepen a reading thread;
- compare a claim with another source;
- retrieve exact passages for quotation or citation;
- find supporting and conflicting material.

Reading remains responsible for its reading state, notes, and conclusions. The RAG index is not a reading journal and does not replace source documents or Reading's existing artifacts.

### Visual Reverie

Visual Reverie may optionally request reference material when a scene, image, or visual question would benefit from external descriptive, artistic, historical, or scientific grounding.

Retrieval is an optional input to the scene/question being explored. It must not run on every image or every generation step, and must not replace perception, image understanding, or the visual pipeline. The organ decides whether the material is relevant and how it is used.

## API contract

The eventual adapter should provide a small interface equivalent to:

- `ingest(source)` — register or refresh a permitted source.
- `search(query, filters, limit)` — return ranked passage candidates.
- `resolve_source(passage_id)` — return canonical source and location metadata.
- `record_use(retrieval_run_id, passage_ids, use_kind)` — record which passages an organ actually used.

Exact function names, schemas, transport, and service location are implementation decisions. Before coding, inspect the current service registry, bus schemas, ingestion conventions, database ownership, and organ call sites. Prefer existing Orion bus/service patterns; do not add an HTTP surface or new orchestration layer by default.

### Result shape

Each candidate should carry:

- stable `source_id` and `passage_id`;
- passage text;
- source title and author/publisher when available;
- source type and publication date when available;
- section, page, timestamp, or other source locator;
- canonical source URI or repository-relative path;
- retrieval scores and retrieval method;
- ingestion/version identifier;
- retrieval-run identifier.

The caller must be able to trace a statement back to the source passage. A score is a ranking signal, not a truth or confidence value.

## Ingestion and indexing

1. **Source allowlist:** ingest only configured, intentional reference sources. Record source provenance and license/access notes where applicable.
2. **Canonical source:** retain the original file or stable source reference. Never treat chunks as the source of record.
3. **Extraction:** preserve headings, page boundaries, tables, code blocks, and document structure where the parser supports them. Mark extraction failures rather than silently indexing broken text.
4. **Chunking:** use structure-aware chunks with overlap only where needed. Store parent/section relationships. Avoid arbitrary fixed-size splitting as the sole strategy.
5. **Embeddings:** use a locally deployable embedding model selected by a measured evaluation. Keep embedding model/version in index metadata.
6. **Indexes:** build dense and lexical indexes from the same canonical passage set. Indexes are rebuildable artifacts.
7. **Updates:** source changes produce a new version; remove stale chunks from the active index while preserving source/version audit information.
8. **Deletion:** removing a source from the configured corpus removes its active passages and vectors. Do not retain deleted content in a hidden retrieval cache.

No model training or fine-tuning is part of this design.

## Retrieval behavior

Initial search:
1. Normalize the query without discarding meaningful names, identifiers, or quoted terms.
2. Retrieve lexical and dense candidates independently.
3. Fuse candidate rankings with RRF.
4. Optionally rerank a bounded candidate set.
5. Return a small, configurable top set with source metadata and passage text.

Do not add query rewriting, multi-hop retrieval, agentic search, graph expansion, or automatic synthesis in the first version. Add complexity only when evaluation identifies a specific failure that a simple pipeline cannot address.

## Provenance and use

Track these as distinct events:

- **retrieved** — a passage was returned to an organ;
- **opened/resolved** — the organ requested the source or a larger surrounding context;
- **used** — the organ marked the passage as materially used in an output or finding.

A retrieval hit alone must not count as learning, corroboration, or endorsement.

When an organ produces a durable result and the existing Temporal Self / experience pathway is appropriate, it may cite the source IDs through that pathway. The retrieval service does not write Temporal Self, memory pages, concepts, or episode memory directly.

## Non-goals and explicit exclusions

This proposal does not:
- alter `orion-recall` or conversational memory retrieval;
- inject passages into chat prompts or chat grounding;
- replace personal memory, temporal memory, core pages, or concept induction;
- create a universal knowledge graph;
- make Graphiti a dependency;
- turn Curiosity, Reading, or Visual Reverie into agents managed by Haystack;
- create automatic concept/memory/question writes;
- replace Reading's source archive or Visual Reverie's perception stack;
- select or deploy hardware, models, containers, or new services.

## Evaluation before implementation

Build a small, representative, human-reviewed reference set from the intended corpus. Include exact lookup, semantic lookup, source-location, and conflicting-source queries.

Measure:
- Recall@5 and Recall@10;
- MRR or nDCG for ranking;
- source/locator correctness;
- citation-to-passage correctness;
- retrieval latency and resource cost;
- ingestion coverage and extraction errors.

Compare lexical-only, dense-only, and hybrid retrieval. Add reranking only if it improves the agreed evaluation without unacceptable latency or resource use. Report failure examples, not just aggregate scores.

## Implementation sequence

1. **Preflight:** inspect repository conventions and current organ interfaces; identify existing document stores, service/bus patterns, and available embedding/reranking infrastructure. Produce a source-verified implementation plan.
2. **Offline corpus prototype:** ingest a small curated subset; evaluate lexical, dense, and hybrid retrieval without connecting organs.
3. **Adapter and receipts:** implement the narrow shared contract and provenance tracking using existing Orion conventions.
4. **First consumer:** connect Reading or Curiosity behind an explicit opt-in call. Validate that retrieval results reach the organ and do not leak into chat.
5. **Second consumer:** add the other research organ after the first consumer passes evaluation.
6. **Visual Reverie:** add its optional retrieval call only after a concrete use case and evaluation are defined.

Each step should be a separately reviewable change. No broad memory refactor is bundled with this work.

## Acceptance criteria

- A passage can be retrieved and traced to its canonical source and exact location.
- Hybrid retrieval beats the best single retrieval method on the agreed test set, or the simpler method is retained.
- The index can be rebuilt from canonical sources and metadata.
- Organ usage is recorded separately from retrieval.
- Only the explicitly connected research organ receives results.
- No chat prompt, chat memory path, or personal-memory store is changed.
- No automatic learning, memory, concept, or curiosity-focus write occurs from a retrieval hit.
- Service, schema, and deployment choices are verified against repository conventions before implementation.

## Open decisions

- Which curated source collection should be used for the first evaluation?
- Which local embedding model meets quality and resource constraints?
- Which reranker, if any, is justified by measured results?
- Which organ is the first consumer: Reading or Curiosity?
- What is the canonical source-storage location for files not already held in an existing source library?
