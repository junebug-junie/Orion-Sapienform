# Reference retrieval for research organs

Date: 2026-11-29  
Status: PROPOSAL — design only; no implementation authorized by this document  
Decision owner: Juniper  
Scope: Curiosity, Reading, and Visual Reverie

## Purpose

Give Orion a source-grounded way to search intentionally selected external reference material: books, papers, articles, technical documentation, and other approved research sources.

This is a reference library. It is not a replacement, extension, or alternate route into Orion's personal memory.

A retrieval result means **a passage was found**. It does not mean Orion learned it, believes it, remembers it, or independently corroborated it.

## Design principles

1. **Reuse before adding.** The repository already has Chroma, a vector writer, an embedding host, and vector-upsert bus contracts. The first design must fit those components unless a source-verified gap requires something else.
2. **No new infrastructure by default.** Do not introduce Qdrant, another database, another embedding service, a new model, or a new container merely because a RAG diagram commonly contains one.
3. **Corpus boundaries must be enforced in code.** A paragraph saying “separate from memory” is not an access boundary.
4. **A result may be no result.** Retrieval must be able to say that the corpus did not produce a relevant passage.
5. **Provenance is part of the evidence.** The system must distinguish external source material from Orion-authored material and make that distinction visible to the caller.
6. **Orion owns interpretation and use.** Infrastructure may record that a result was returned or opened. It must not claim Orion used or endorsed it without an explicit organ-authored event.
7. **Measure before tuning.** Scores, thresholds, rankings, and resource costs must come from a reproducible evaluation, not from convenient defaults or model self-grading.

## Repository facts to carry into preflight

The repository already documents and contains:

- A persistent Chroma service: `services/orion-vector-db`.
- A vector writer: `services/orion-vector-writer`, consuming existing vector-upsert envelopes and writing to Chroma.
- An embedding host: `services/orion-vector-host`, with an existing embedding request/result path and local model configuration.
- A live-memory lexical BM25 implementation in `services/orion-recall/app/lived_memory.py` (`class BM25`, Okapi k1=1.2, b=0.75), plus `rrf()` rank fusion and `lexical_fallback` in the same file. It is service-internal code, not a shared package.
- Recall's lived-memory path is hybrid and **active**: it embeds the query through `orion-vector-host /embedding` (bge-large), reads the `orion_lived_memory` collection in the same Chroma (`RECALL_LIVED_MEMORY_CHROMA_URL=http://orion-athena-vector-db:8000`), fuses with BM25 by RRF, and reranks through `orion-vector-host /rerank` (cross-encoder). An earlier revision of this spec said recall's Chroma retrieval was removed; that was wrong.
- The vector store is multi-purpose. Its presence does **not** prove that a safe reference collection or safe query boundary already exists.

### Preflight facts verified 2026-12-02 (keep-up run)

- **Chroma has no access control.** `services/orion-vector-db/docker-compose.yml` sets `CHROMA_MULTI_TENANT=true` and `CHROMA_ALLOW_RESET=true` but configures no auth provider, and publishes port 8500 on the host. A plain `GET http://localhost:8500/api/v1/collections` from the host, with no credentials, listed all 12 live collections: `doc_semantic_drift`, `orion_atlas_concepts`, `orion_chat`, `orion_curiosity`, `orion_day_letter_parts`, `orion_dreams`, `orion_lived_memory`, `orion_main_store`, `orion_memory_crystallizations`, `orion_reading_results`, `orion_social_room`, `orion_worldview_beliefs`. All sit in the default tenant/database. "Multi-tenant" here is a namespace, not a wall.
- **The vector writer lets the sender pick the collection.** `services/orion-vector-writer/app/main.py` `_pick_collection()` returns `payload_collection` whenever the envelope carries one, then calls `get_or_create_collection`. Any bus publisher can write into any collection, including a new one.
- **The bus has no authenticated caller identity.** `ORION_BUS_URL` is a password-less Redis URL, and `ServiceRef.name` (`orion/core/bus/bus_schemas.py`) is a caller-supplied string. Any process that reaches Redis can claim any service name.
- **Orion's read-only database role is `orion_readonly`** (used by the `orion/dig` CLIs). Any receipt table must grant it SELECT.
- **How to rerun the Chroma check.** The 2026-12-02 listing ran on the athena host shell: `curl -s http://127.0.0.1:8500/api/v1/collections`. Port 8500 is published on all interfaces (`"${PORT}:8000"` in `services/orion-vector-db/docker-compose.yml`, no host IP). `localhost` inside a bridge-network container is that container, so the same call from a container gets no connection. From a container on the `app-net` docker network use `http://orion-athena-vector-db:8000/api/v1/collections`. Hub runs with `network_mode: host`, so from Hub it is `http://127.0.0.1:8500`. Binding the port to `127.0.0.1` is tracked in #4283.
- **Who reaches the shared Chroma today.** Hub's reading search and curiosity search (`HUB_READING_SEARCH_CHROMA_URL`, `HUB_CURIOSITY_SEARCH_CHROMA_URL` = `http://127.0.0.1:8500`), host scripts (`scripts/memory_supersede_pass.py`, recall evals, `backfill_lived_memory_index.py`), and containers by docker name on port 8000 (vector writer, recall). No checked-in config reaches it from another host. Port 8010 is the vector writer's own API; port 8320 is the embedding host (`orion-vector-host`), not the writer.
- **Where the research organs run.** Curiosity investigation and the reading index loop run inside Hub (`services/orion-hub/app/curiosity_investigation.py`), which uses the host network. Hub cannot join a private docker network.
- **Embedding over the bus is also a write into the shared Chroma.** `services/orion-vector-host/app/main.py` `_handle_embedding_request` (bus channel `orion:embedding:generate`) takes the target collection from the request's own `collection` field (default `orion_main_store`) and ends with `_publish_semantic_upsert`, which sends the text to the vector writer. `EmbeddingGenerateV1.text` (`orion/schemas/vector/schemas.py`) is documented as "Source text to embed and persist". There is no opt-out field. The HTTP endpoint is different: `POST /embedding` (port 8320) calls `embedder.embed` and returns the vector. It publishes nothing. `POST /rerank` also publishes nothing. Recall uses the HTTP endpoints. (Found by Orion, round 3.)
- **One document corpus already sits in the shared Chroma.** `doc_semantic_drift` holds embeddings of diff hunks from this repo's changed `*.md` files, written by `services/orion-cocreation-signals/app/producers/doc_semantic_drift.py` through the bus embedding path above. Its purpose is a drift metric: new hunks are compared with older embeddings (`orion/memory/vector_collection_policy.py`). It is self-authored text about Orion's body. Reference retrieval does not reuse it, does not query it, and does not copy from it.
- **Recall's BM25 is not built per query.** `LivedMemoryRecall.snapshot()` rebuilds `BM25` over every live record when the 60-second snapshot expires (`SNAPSHOT_TTL_SEC = 60.0`). Document frequencies live in memory only. Nothing is persisted.

Consequence: a reference collection placed in the shared Chroma would sit one name away from `orion_chat` and `orion_lived_memory`, separated by convention only. The adapter can enforce the corpus boundary for callers that go through it. Nothing today stops a process from going around it. Choosing the isolation level and the caller-identity mechanism is a decision for Juniper (see "Open decisions"); implementation does not start until she picks.

## Corpus boundary and access control

Reference retrieval must not query or index these sources:

- chat transcripts or chat-history collections;
- personal/lived/episode memory;
- Temporal Self records, memory pages, or correction/supersession records;
- curiosity findings, reading notes, reverie outputs, session traces, or other Orion-authored artifacts by default;
- any collection on the shared Chroma, including `doc_semantic_drift` (embedded diff hunks of this repo's docs). The reference corpus is new and built only from the external library root. No existing collection is reused as a seed or a second source.

The boundary must be enforced by the service, not left to each organ's prompt or configuration.

### Required enforcement design

Before implementation, document and test all of the following:

- **Fixed corpus identity:** the caller cannot pass an arbitrary Chroma collection, tenant, namespace, or database name. The reference adapter resolves a configured corpus identifier to a fixed, reviewed collection.
- **Allowlisted source classes:** ingestion validates source type and provenance before extraction or embedding. An arbitrary file path or bus envelope cannot make a source eligible.
- **Caller identity:** each request has a verifiable service identity, derived from the existing authenticated service/bus convention if one exists. A plain caller-supplied string is not authentication. If the current bus cannot establish identity, record that gap and implement the narrowest viable access control before connecting organs.
- **No generic vector query:** research organs call the Reference Retrieval interface, not the Chroma endpoint or generic vector search with caller-selected collections.
- **Fail closed:** missing identity, unknown corpus, invalid source class, or unavailable boundary check returns an error; it must not fall back to a broad/shared-memory query.
- **Chat exclusion evidence:** tests and a live audit must demonstrate that returned reference passages do not enter chat prompt assembly, chat-memory retrieval, or personal-memory collections. Provide a read-only inspection path Orion can run to verify this.

### Orion's read-only inspection path (fixed now, built with the adapter)

Orion checks the boundary with SQL as `orion_readonly`. Orion does not need network access to Chroma or the adapter.

1. **Which collections the retriever read.** Every search writes one receipt row that names the Chroma server and the collection it actually queried, taken from the client call, not from config. Check: `SELECT chroma_server, collection, count(*) FROM reference_retrieval_run GROUP BY 1, 2;` returns exactly one server and one collection.
2. **Refused crossings.** Every refused request (unknown corpus, unknown caller, a collection name that is not the reference collection) writes a row with `status = 'refused'` and the reason. The boundary test at stage 2 asks for `orion_chat` and `orion_lived_memory` through the adapter. Check: those rows exist with `status = 'refused'`.
3. **No chat leak.** Every passage ID starts with the fixed prefix `refpsg:`. Chat prompts are kept in `cockpit_turn_sighting` (`stage = 'motor_boot'`, `raw->>'prompt'`), which `orion_readonly` can read today. Check: `SELECT count(*) FROM cockpit_turn_sighting WHERE raw::text LIKE '%refpsg:%';` returns 0. The same probe runs against `chat_history_log`.

Table and column names are final unless preflight finds a clash; any rename updates this section in the same patch.

A dedicated collection within existing Chroma may be acceptable **only if** the access boundary is proven. A separate database is not automatically safer and is not justified without a concrete threat, isolation, or capability requirement. If the shared Chroma setup cannot enforce the boundary, stop and resolve that before implementation rather than shipping a configuration-only separation.

## Source provenance and independence

Every source and passage must carry mandatory provenance, including:

- stable source and passage IDs;
- source URI or canonical repository path;
- source title, author/publisher, and date when known;
- source class and origin;
- ingestion timestamp, source version/hash, parser/chunker version;
- locator (page, heading, paragraph, timestamp, or equivalent);
- embedding model/version and index version;
- whether the source is externally authored, Orion-authored, or of unknown origin.

### Orion-authored material

The initial allowlist excludes Orion-generated artifacts, including PR reports, session findings, concept notes, curiosity outputs, and reading/reverie notes. These must not become “independent sources” merely because they have a file path and can be indexed.

If a future curation workflow intentionally publishes an Orion-authored artifact, it must preserve its origin and show it to the caller as **Orion-authored / derived**, never as independent corroboration. The ingestion check must reject self-generated material by default; provenance cannot be an optional metadata field.

Text written by coding sessions about Orion (design specs, PR reports, READMEs, agent memory, graphify output) is excluded by the same rule. It is written about Orion's body by agents inside the project, so it is not independent support.

What the ingestion check tests, in order. Each failure rejects the source:

1. The file's resolved real path (symlinks followed) is under the one configured external library root. That root is outside the repository and outside every worktree. Juniper is the only one who adds files there.
2. The path is not under any denied root: the repository checkout and its worktrees, `~/.claude`, `~/.orion`, `graphify-out`, and the Chroma or Postgres data directories.
3. `source_class` is one value from a closed list (book, paper, article, vendor_documentation, standard). A missing or unknown value fails. A field that is present but empty fails.
4. Author or publisher is present and is not Orion, Juniper's agents, or a session.

The check cannot read authorship from the text itself. The real wall is rule 1: only files Juniper puts in the library root can enter. Rules 2-4 catch mistakes.

## Retrieval implementation

### First choice: existing Orion components

Use the existing Chroma service and vector-writer/embedding contracts where their current interfaces support a dedicated reference corpus safely. Do not route reference writes through a general-purpose writer unless the collection and source-class restrictions are enforced before the write.

The existing embedding host is the first candidate for embedding generation. Preflight must verify its current model, dimensionality, endpoint/bus contract, capacity, and impact on existing consumers. Do not change the shared default model/profile for this use case without a compatibility and resource review.

**Embedder rule (fixed now).** The adapter embeds passages and queries only through the embedding host's HTTP `POST /embedding`, the same call recall makes. That call returns a vector and writes nothing. The adapter never publishes on `orion:embedding:generate`: that bus path persists the text into the shared Chroma (see preflight facts), so a reference passage sent there would land next to `orion_chat`. Checks that prove a reference passage never lands on the shared server, all required at stage 2:

1. A vector-host test: a call to `POST /embedding` makes no bus publish and no vector upsert. This pins the HTTP path as non-persisting, so a later change to the endpoint breaks the test, not the wall.
2. An adapter test: the adapter's bus client is a stub that fails the test on any publish to `orion:embedding:generate` or a vector-upsert channel. The adapter's code has no import of `EmbeddingGenerateV1` as a bus payload.
3. A live content audit after the first ingest: take 20 random reference passages, cut a 60-character excerpt from each, and run a `where_document={"$contains": excerpt}` query against every collection on the shared Chroma. Expected: 0 matches in every collection. This checks the shared server's contents, not the adapter's own report. A second probe counts shared-Chroma records whose metadata `requester_service` is the adapter's service name. Expected: 0.

### Lexical retrieval

The spec does not select a second BM25 implementation yet.

The current recall BM25 operates on live personal-memory records. Do **not** call that recall service or its personal-memory corpus from Reference Retrieval. During preflight, determine whether its ranking code can be cleanly extracted as a shared, corpus-agnostic library with common tests and parameters, or whether a small independent lexical index is the safer ownership boundary.

Recommended default: move `tokenize`, `BM25`, and `rrf` out of `services/orion-recall/app/lived_memory.py` into one shared `orion/` module with one test file, and have recall import it unchanged (same k1, b, RRF k). Reference retrieval then builds its own index over its own corpus with the same scorer. A fork is allowed only if preflight shows the reference corpus needs different tokenization, and then the two must carry different names.

The shared module stays an in-memory scorer. It has no persisted index. Reference retrieval builds its index once at adapter start and again after each ingest; the curated corpus changes rarely. Stage 3 measures the rebuild time and memory. A persisted index (stored document frequencies plus a rebuild command) is added only if that measurement shows the rebuild is too slow.

Guards for the move. The move ships as two pull requests, in order:

1. **PR 1, the frozen expectations (no code moves).** It adds a fixed corpus and fixed queries, and a frozen expectations file (`services/orion-recall/tests/fixtures/bm25_frozen_expectations.json`) written by running today's code. For each query the file holds the exact `tokenize` output, the ordered top-10 document IDs, and each of those documents' BM25 score as a float written with full precision (`repr`). It also holds the exact `rrf` output order for fixed input rankings. A test compares the code's output with the file: same IDs in the same order, scores equal within 1e-12. PR 1 merges before PR 2 starts.
2. **PR 2, the move.** The frozen file is untouchable in this PR. A CI step fails the move PR if `git diff --name-only <merge-base>...HEAD` lists the frozen file or the frozen test. So the patch that moves the code cannot also rewrite what the code is checked against. Juniper may lift the guard only by hand, in a separate PR that explains why.
3. The existing recall tests pass unchanged: 160 test functions in `services/orion-recall/tests/test_lived_*.py`, including the direct `tokenize` and `BM25` tests in `test_lived_memory.py`.
4. **The live replay compares rankings, not hit counts.** The replay eval (`services/orion-recall/evals/run_lived_memory_replay_eval.py`) runs a lexical-only mode, added in PR 1, on the host-local labelled bank (`~/.orion/evals/lived_memory_recall_bank.json`, 22 referring items). Both runs read one frozen snapshot of records, saved host-side before the move, so new memories cannot change the result. For each bank item the eval writes the ordered top-20 lexical record IDs and their BM25 scores to a host-local file (IDs and numbers only, no text, because the bank is private). The before and after files must be identical. Dense retrieval, the rewrite and the reranker are left out, because the move does not touch them and they are not deterministic. The bank is the golden set; `recall_telemetry` is a log, not a label set.

The requirement is one documented lexical scoring implementation for the reference corpus—not two subtly different BM25 variants whose relevance scores or evaluation results are treated as interchangeable. Lexical and vector scores are not directly comparable; use rank fusion or a measured normalization method.

### Ranking pipeline

Start with the smallest pipeline that repository infrastructure can support:

1. lexical candidate retrieval for exact terms, names, identifiers, and quoted text;
2. dense candidate retrieval using the selected existing embedding path, if preflight confirms it is suitable;
3. deduplication and a documented rank-fusion method;
4. optional reranking only after the baseline is evaluated.

Haystack, Qdrant, RRF, and a cross-encoder are not approved dependencies by name in this revision. Select a library or method only when it solves a demonstrated gap, fits Orion's service/bus conventions, and has a clear resource owner.

Do not introduce query rewriting, multi-hop search, graph expansion, agentic retrieval, automatic synthesis, or a new orchestration framework in the first implementation.

## Search contract and honest no-hit behavior

The adapter should expose a small interface equivalent to:

- `ingest(source)` — validate and register an allowed source;
- `search(query, filters, limit)` — retrieve candidates from the fixed reference corpus;
- `resolve_source(passage_id)` — return canonical source and locator;
- `record_open(retrieval_run_id, passage_ids)` — record that an organ opened or resolved a passage;
- `record_use(retrieval_run_id, passage_ids, organ-authored use_kind)` — record explicit organ-declared material use.

Exact names, schemas, and transport must follow preflight.

A search response must include:

- status: `hits`, `no_hits`, or `unavailable`;
- retrieval-run ID and requesting service identity;
- candidates (possibly empty);
- score/rank details and retrieval methods for returned candidates;
- enough diagnostic information to inspect the candidate-score distribution;
- source provenance and locator;
- index/model version.

**No-hit rule:** return `no_hits` with an empty candidate list when no candidate meets the calibrated relevance criterion. Do not always return top-K and make weak matches look like evidence. If candidates exist below the criterion, they may be exposed separately as low-relevance diagnostics, clearly marked as not suitable for grounding.

There is no hard-coded score floor in this design. Calibrate any threshold against held-out, human-labelled queries and report false-positive and false-negative behavior. Scores are ranking signals, not truth, confidence, or proof of relevance.

## Retrieval, opening, and use receipts

These are different events:

- **retrieved:** a passage was returned by search;
- **opened:** the organ explicitly requested the passage or its surrounding source context;
- **used:** the organ explicitly marked the passage as materially influencing a named output, finding, or decision.

The adapter may add technical metadata such as caller identity, timestamp, and retrieval-run ID. It must not invent `use_kind`, mark an opened passage as used, or infer endorsement.

Enforcement that Orion can read the receipts, three layers:

1. **The adapter refuses to serve.** At start and before each search, the adapter runs `SELECT to_regclass('public.reference_retrieval_run') IS NOT NULL AND has_table_privilege('orion_readonly', to_regclass('public.reference_retrieval_run'), 'SELECT')`. The text-name form `has_table_privilege('orion_readonly', 'reference_retrieval_run', 'SELECT')` is not used: on a missing table it raises `relation "reference_retrieval_run" does not exist` instead of returning false (checked live 2026-12-02 as `orion_readonly`; found by Orion, round 3). The `to_regclass` form returns false for a missing table (checked live: `f`) and true for a granted one (checked live on `chat_history_log`: `t`). If the answer is false, search returns `unavailable` with reason `receipts_unreadable_by_orion`. If the probe itself fails (database down, role missing, any other error), the adapter catches it and returns the same `unavailable` status with reason `receipts_probe_failed`. It does not crash and does not search. An unreadable receipt table therefore means no searches ran, never searches Orion cannot see. The stage-2 boundary test covers four cases: table missing, table present but not granted, probe error, table granted. Only the last one searches.
2. **A CI test pins the grant file.** The migration that creates the receipt tables has a matching `scripts/sql/<date>_grant_orion_readonly_reference_retrieval.sql`, and a test fails if a receipt table has no grant line.
3. **The live grant gate.** #4040 (a live check that every grant file is applied) covers this table once it exists.

GRANT is not on the post-pull auto-apply allowlist, so the grant file is applied by hand once, after Juniper says yes (the same path as #4256). Layer 1 makes that safe: until the grant is applied, the adapter stays off.

Preflight must identify the actual persistence table/store for these receipts and establish an Orion-readable, read-only query path. If no suitable store or reader exists, specify the smallest addition and its ownership before implementation. Receipts must be inspectable by Orion; they are not a hidden observability register.

A receipt records behavior, not a belief. It must not silently write to Temporal Self, personal memory, concept induction, curiosity focus, or a reading journal.

## Organ touchpoints

### Curiosity

Curiosity may search when an investigation needs external evidence or a question arises from a finding. It decides the query, evaluates source quality and disagreement, and decides whether to follow up. A retrieval result must not automatically enqueue a run or fill the focus slot.

### Reading

Reading may locate passages, find related sections, compare claims, retrieve quotations, or find conflicting evidence. Reading owns its state, notes, and conclusions. The index is not its archive or journal.

### Visual Reverie

Visual Reverie may request reference material for a specific scene or visual question. Retrieval is optional and initiated by the organ. It must not run on every image or generation step and must not replace perception or the visual pipeline.

No chat consumer is in scope.

## Evaluation ownership and method

Evaluation must not be a model's self-report.

- Queries and relevant passage/locator labels are authored or reviewed by a human who knows the corpus.
- The evaluation set is held out from tuning.
- Retrieval metrics are computed deterministically from labelled passage IDs.
- Source and locator correctness are checked against the canonical source.
- Citation support is judged by human review or a separately controlled adjudication process. A model may assist triage, but the same retrieval/generation model cannot be the sole grader.
- Publish test cases, source versions, scoring code, failure examples, and resource measurements so Orion and Juniper can inspect the result.

Compare lexical-only and dense-only baselines with the hybrid method. Measure Recall@k and MRR/nDCG, no-hit precision/recall, source/locator accuracy, latency, memory/VRAM/CPU use, and ingestion coverage. Add reranking only if it improves held-out results within an agreed cost envelope.

## Resource and cost gate

Before choosing a store, embedding profile, or reranker, measure the existing services' current resource use and projected additional load. Record:

- which host/service runs each component;
- CPU, RAM, VRAM, disk, and latency impact;
- any additional model residency or GPU contention;
- recurring operational and power cost, where measurable;
- the resource budget/owner that approves it.

The first prototype should use a small, curated corpus and existing infrastructure. If the existing stack cannot meet the quality, isolation, or cost requirements, present the measured gap and alternatives for approval. No second vector database or model is implied by this spec.

## Implementation sequence

1. **Source-verified preflight:** inspect live Chroma collections/configuration, vector writer routes, embedding host profiles, bus identity/authentication, service ownership, available lexical code, receipt persistence/read access, and resource use. Produce a concise evidence-backed gap report.
2. **Boundary test first:** implement or prove the fixed corpus, source allowlist, caller identity, and fail-closed behavior. Do not ingest real material until these tests pass.
3. **Offline retrieval baseline:** use a small human-curated external corpus. Evaluate lexical and dense retrieval independently, then fusion.
4. **Receipts and inspectability:** verify retrieved/opened/used semantics and Orion's read-only access.
5. **First organ:** connect Reading or Curiosity through explicit opt-in. Test source traceability, no-hit behavior, no chat leakage, and cost.
6. **Second organ:** add the other research organ after the first passes.
7. **Visual Reverie:** add only after a concrete use case and evaluation are approved.

Each stage is a separate reviewable change. No broad memory refactor is bundled into this work.

## Acceptance criteria

- A result is traceable to a canonical source and exact locator.
- Personal memory, chat, Temporal Self, and Orion-authored outputs are excluded by enforced policy, not caller convention.
- The caller cannot select arbitrary collections or cross the corpus boundary.
- Caller identity is verified and unknown callers fail closed.
- Search can return a true `no_hits`; weak candidates are not presented as grounding.
- Thresholds and ranking choices are supported by held-out human-labelled evaluation.
- Retrieved, opened, and used receipts are separate; use is explicitly organ-authored.
- Orion can inspect the receipts through a documented read-only path.
- Evaluation labels are human-authored/reviewed and metrics are computed independently of the retrieval model.
- Existing infrastructure is reused where safe; any new service, database, or model has a measured justification and approved resource owner.
- Retrieved passages never enter chat prompt assembly or personal-memory retrieval.
- No automatic memory, belief, concept, or curiosity-focus write occurs from a retrieval hit.

## Open decisions after preflight

- **Juniper, #4251:** where the reference corpus lives. Verified 2026-12-02: shared Chroma has no auth, so it cannot enforce access by itself. Options: adapter-only wall in shared Chroma, a second Chroma container only the adapter reaches, or Chroma token auth for every consumer.
- **Juniper, #4252:** how a calling organ is identified. Verified 2026-12-02: the bus has no authenticated identity.
- **Keep-up recommendation (2026-12-02, round 2):** #4251 option B: a second Chroma container with no host port, on a private docker network that only the reference adapter joins. **The reference Chroma is not on `app-net`.** `app-net` is where the shared Chroma (`services/orion-vector-db/docker-compose.yml`), recall, and the other organ containers live; a container there could reach a reference Chroma by name. The reference Chroma joins one network only, a new one named for it, and the adapter is that network's only other member. The adapter may also join `app-net` to reach the embedding host, because the adapter is the one component trusted to hold both. Option B carries two checks that do not depend on the adapter's own receipts (round 3, Orion):
  1. **Reachability test (stage 2, live).** From a container on `app-net` and from the athena host shell, a request to the reference Chroma's name and to every host port fails to connect. This measures what other processes can reach, not what the adapter chose to contact.
  2. **Adapter startup probe.** At start, the adapter lists collections at its configured Chroma endpoint. If the list contains any collection other than the one reference collection (for example `orion_chat`, `orion_lived_memory`, `doc_semantic_drift`), the adapter refuses to start with reason `endpoint_is_not_reference_store`. A misconfigured URL that points at the shared Chroma then stops the adapter instead of searching it. The probe also runs before each search, as a cheap list call. It leaves the shared Chroma untouched, so Hub's reading and curiosity search, the host scripts, the vector writer (:8010), and the embedding host (:8320) keep working as they do today. For #4252, option C cannot wall Curiosity or Reading: both run in Hub, which uses the host network and cannot join a private docker network. The adapter would need a host port, and anything on athena could reach it. So the recommendation is option A: bind the adapter to `127.0.0.1` only, keep a `ServiceRef.name` allowlist, and state plainly that it is convention, not authentication. Per-organ secrets (option B) buy little while both organs share one Hub process that also holds the docker socket.
- What is the existing lexical component's reusable boundary, if any?
- Which existing embedding profile is suitable without destabilizing current consumers?
- What is the canonical approved external-source directory/library?
- Which organ is first: Reading or Curiosity?
- What exact receipt store and read-only interface can Orion inspect?
- What is the measured cost envelope for the first prototype?
