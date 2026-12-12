# Reference shelf for Juniper and Orion

Date: 2026-11-29. Revised 2026-12-07.
Status: Juniper approved this cut on 2026-12-07. The earlier Qdrant / Haystack draft is withdrawn.
Decision owner: Juniper
Pull request: PR #4027

## Arsonist summary

Juniper and Orion need one shelf of books, papers, and notes that Juniper chose. Either of them can list every document on it, and either of them can search it, from a shell, from a chat turn, or from a curiosity run.

A hit is a document. It is not a memory, a belief, or proof. The shelf does not write into lived memory, chat history, or the shared vector store.

The first build is lexical search over text Juniper put in one directory. The dig command reads that directory, so a missing database grant cannot hide the shelf. Postgres holds a copy of the same documents, passages, and receipts once the migration is applied. No second vector database, no new embedding model, and no move of the chat recall scorer.

## Current architecture

There is no reference shelf today. Graph walk and the dig kit confirm it.

What exists, and stays as it is:

- `python -P -m orion.dig` is the kit Orion already runs from a chat turn and from a curiosity run. `dig help` lists the commands. `dig digs <date>` records each command, the time, and whether it ran from chat or a workflow.
- `dig know <words>` searches lived memory through orion-recall. That command stays the memory lookup. The shelf is a different command.
- The chat turn learns dig commands from one line, `DIG_BRIEF_LINE` in `orion/dig/brief.py`. That line is 841 characters. The cap is 850 (`MAX_BRIEF_CHARS`). A new sentence has to raise the cap in the same patch, with a dated reason, the way `know` and `look` did.
- A curiosity kickoff lists a few dig commands and then says to run `python -P -m orion.dig help` before picking one (`DIG_RECENT_WORK_LINES` in `orion/curiosity/kickoff_prompt.py`).
- Chat recall's Okapi BM25 lives in `services/orion-recall/app/lived_memory.py` (`k1=1.2`, `b=0.75`), rebuilt in memory on a 60-second snapshot. It scores lived memories. This work does not move that file.
- The shared Chroma (`orion-athena-vector-db`, port 8500, no auth) holds Orion's own collections, including `orion_chat`, `orion_lived_memory`, and `doc_semantic_drift`. The shelf does not read or write that server. Embedding through the bus (`orion:embedding:generate`) also writes into that server. The shelf does not call it.

## Missing questions

1. **Where the directory sits on disk.** Answered 2026-12-08. `REFERENCE_LIBRARY_ROOT` is `/mnt/orion-fcc/reference-library`, on the FCC mount the harness already has. It sits outside this repo, every worktree, `~/.claude`, `~/.orion`, and `graphify-out`. Ingest follows symlinks and refuses a path that resolves inside those trees. That mount is writable by a turn, so Orion can also place a file there. A later move to a read-only directory outside that tree is still open.
2. **Which files go in first.** Juniper fills the directory. The first patch reads UTF-8 text and Markdown. PDF and EPUB wait until she says those are the files she actually has.
3. **How big the first shelf is.** Passages are scored in memory at search time. If a rebuild is slow on the real shelf, that measurement decides a stored index. It is not decided here.
4. **Labelled queries.** Before anyone changes the ranker, Juniper labels a frozen set: queries, the passage ids that answer them, and queries that should hit nothing. The first patch does not wait on that set. It only has to find the passages a fixture planted.

Closed on 2026-12-07:

- **Issue #4251.** The shelf lives in Postgres. Not a second Chroma, and not a collection on the shared one.
- **Issue #4252.** There is no bus caller to authenticate. Juniper and Orion both run one dig command. Chat and curiosity already run dig commands. That is the whole caller list.

## Proposed schema / API changes

One module, `orion/reference_library`. Three dig forms, all read-only:

```text
python -P -m orion.dig library
python -P -m orion.dig library <words>
python -P -m orion.dig library open <passage_id>
```

`library` with no words lists every document: title, author, and document id. The printed page follows the dig cap (`MAX_LINES` / `MAX_CHARS`). The result file holds the full list, and the printed page states the total count, so a short page is not the whole shelf.

`library <words>` searches every passage in every document. A passage is a hit only when its BM25 score is above zero (the query and the passage share a term). The response is `hits` plus passages, each with passage id, document id, title, locator, score, and text. When every score is zero, the response is `no_hits` and an empty passage list. Scores for that search can be stored on the receipt row. Passage text for a miss is not returned and not stored.

`library open <passage_id>` prints that passage and its source locator. That is an open. It is not a use.

Ingest is not a dig. Juniper runs:

```text
python -P -m orion.reference_library ingest
```

Ingest walks `REFERENCE_LIBRARY_ROOT`, refuses anything outside it, and replaces the shelf's rows for files whose bytes changed. A missing, empty, or unreadable root does not ingest the repo as a fallback.

### Tables

```text
reference_document
  document_id     text primary key          -- refdoc:<stable id>
  title           text not null
  author          text not null
  source_class    text not null             -- book | paper | article | technical_doc | note
  source_path     text not null             -- relative to the library root
  content_sha256  text not null
  ingested_at     timestamptz not null

reference_passage
  passage_id      text primary key          -- refpsg:<stable id>
  document_id     text not null references reference_document
  locator         text not null             -- file plus passage number; a page marker when the file has one
  text            text not null
  ordinal         int not null

reference_library_receipt
  receipt_id      bigint generated always as identity primary key
  dig_id          text not null
  kind            text not null             -- retrieved | opened | used
  passage_id      text
  document_id     text
  query           text
  score           double precision
  use_kind        text                       -- set only when kind = used, and only by the caller
  created_at      timestamptz not null
```

`orion_readonly` gets `SELECT` on all three. The grant file is applied by hand once Juniper says yes, same as the other dig grants. Search does not refuse when the grant is missing: the command output is the result Orion sees. A test fails if the migration has no grant line.

`used` is written only when the caller says so, in a later patch. Ingest, search, and open must not invent it.

### Scoring

The shelf uses Okapi BM25 with `k1=1.2` and `b=0.75`, and the same token rules as recall (lowercase, apostrophes, stopwords, minimum length). The code lives in `orion/reference_library`, not in `lived_memory.py`. A fixture test tokenizes one fixed sentence with both implementations and requires the same tokens. The two indexes still score different corpora. A shelf score is not a memory score.

### What a chat turn or a curiosity run does

They run the same command. Nothing is inserted into the prompt unless that turn runs the command and reads the result.

The chat brief gains one sentence, and `MAX_BRIEF_CHARS` is raised in that patch with a dated reason. The sentence has to say three things: the command, that it lists the whole shelf, and that a hit is a document rather than a memory. Curiosity's dig list (`DIG_RECENT_WORK_LINES`) gains the same command. The abilities catalog (`services/orion-hub/static/catalog/orion-abilities.json`) gains an entry, or the catalog test fails.

### Off switch

`REFERENCE_LIBRARY_ENABLED=0` makes every shelf command return `unavailable` and ingest refuse. The harness example ships it on: `REFERENCE_LIBRARY_ENABLED=1` and `REFERENCE_LIBRARY_ROOT=/mnt/orion-fcc/reference-library`. The code default when the key is absent stays off. Unset `REFERENCE_LIBRARY_ROOT` is the same as off: `unavailable`, reason `library_root_unset`. No search of another corpus.

`REFERENCE_LIBRARY_DSN` stays empty in the example. Search reads the directory either way. The copy and the receipts land only when that DSN is a role that can write. `orion_readonly` cannot. The harness bash inherits this env, so the DSN must not be the database superuser.

Rollback is `REFERENCE_LIBRARY_ENABLED=0`. The tables can stay. Dropping them is a later manual step, not part of the flag.

### Experience contract

This is a dig command, not a new organ. It adds no bus channel, no `TemporalSourceKind`, and no write to Temporal Self, lived memory, or Chroma. The integration registry does not gain an exemption, because nothing new emits experience. A later patch that emits a channel has to register it then.

A curiosity note or a chat reply that actually uses a passage keeps the `refpsg:` id and the document title in the note or the reply. The shelf does not copy that note into a vector collection.

## Files likely to touch

First patch:

- `orion/reference_library/` — ingest, list, search, open, BM25
- `orion/reference_library/tests/` — fixture shelf, no-hit, path refusal, token parity with recall
- `orion/dig/__main__.py` — help text and dispatch
- `orion/dig/brief.py` — one sentence and the cap
- `orion/dig/tests/` — command tests, brief length
- `orion/curiosity/kickoff_prompt.py` and its dig-list test
- `services/orion-hub/static/catalog/orion-abilities.json`
- `services/orion-sql-db/manual_migration_reference_library_v1.sql`
- `scripts/sql/2026-12-07_grant_orion_readonly_reference_library.sql`
- `services/orion-harness-governor/.env_example` — the three shelf keys. Dig runs in that container, so this is the env the command sees. `REFERENCE_LIBRARY_DSN` stays empty.

Not in the first patch: `services/orion-recall/app/lived_memory.py`, Chroma, the vector writer, the embedding host, chat prompt assembly beyond the one brief sentence.

The vector-writer README change already on this branch stays. It removes a Qdrant claim. There is no Qdrant code.

## Non-goals

- A second Chroma, Qdrant, Haystack, or any new embedding model.
- Moving or sharing the recall BM25 class.
- Searching lived memory, chat transcripts, Temporal Self, the repo, session notes, or `doc_semantic_drift`.
- Automatic memory writes, belief updates, concept writes, or curiosity-focus writes from a hit.
- Returning weak passages as "diagnostics" on a no-hit.
- A private Docker network or a bus identity scheme for this shelf.
- PDF, EPUB, reranking, query rewriting, and multi-hop search.
- Visual Reverie. It can call the same command later if a real use appears. It is not a reason to shape this shelf.

## Acceptance checks

- `library` lists every ingested document. The printed total is the number of files. A matching table count stays unverified until a writer role exists (issue #4732).
- `library <words>` returns the planted passage for a fixture query, with its locator and `refpsg:` id.
- A query that shares no terms returns `no_hits` and no passage text.
- Ingest refuses a path that resolves inside the repo, a worktree, `~/.claude`, `~/.orion`, or `graphify-out`.
- With the flag off, or with no root, the command returns `unavailable` and does not read another store.
- The shelf module does not import recall's retrieval path, the vector writer, or a Chroma client.
- `used` is absent unless a caller passed it.
- `orion_readonly` grant lines exist for the three tables.
- Token output for one fixed sentence matches recall's `tokenize`.
- The dig brief names the command, stays within the raised cap, and the abilities catalog includes it.
- A chat turn that does not run the command does not gain a passage in its prompt. The brief may name the command.

## Recommended next patch

The shelf command is on main. A retained read now writes one markdown file into the shelf directory, one file per content hash. The heading is the reading's title on the seed page. A sibling page keeps the heading from its own URL. A `Form:` line says `tool_digest` for a web fetch and `source_text` for a page Hub read itself. A file with no `Form:` line lists as `unknown`. `dig library` prints that form. `Source:` stays in the header, so a search does not quote the URL as a passage. A path inside the repo, a worktree, a session directory, or the shelf is refused. The shelf root is refused when it sits in those trees. Hub mounts that directory at `/var/lib/orion/reference-library` and leaves the rest of `/mnt/orion-fcc` read-only. The harness still reads `/mnt/orion-fcc/reference-library`. A failed write does not fail the read. Journals and chat are not inputs. Search counts the files in the directory. A matching table row stays unverified until a writer role exists (issue #4732).

PageIndex is not this patch. It still needs its own design.
