# Reference shelf for Juniper and Orion

Date: 2026-11-29. Revised 2026-12-09.
Status: Juniper set who fills the shelf on 2026-12-09. The 2026-12-07 cut (lexical search, one directory, no second vector database) still stands. PageIndex is named below and is not designed. The earlier Qdrant / Haystack draft stays withdrawn.
Decision owner: Juniper
Pull request: PR #4027

## Arsonist summary

Juniper and Orion need one shelf of outside documents. Juniper can put files in the directory. Orion routes every textual source they gain into the same directory: articles, documents, and any other text they come to hold. Either of them can list every document, and either of them can search it, from a shell, from a chat turn, or from a curiosity run.

A hit is a document. It is not a memory, a belief, or proof. Orion's own notes, journals, and chat stay off the shelf. The shelf does not write into lived memory, chat history, or the shared vector store.

Search is lexical over the files in that directory. The dig command reads the directory, so a missing database grant cannot hide the shelf. Postgres holds a copy of the same documents, passages, and receipts. No second vector database in this design, and no move of the chat recall scorer. PageIndex is a later way to search this same folder. It needs its own design. It is not built here.

## Current architecture

The shelf command is live, and the directory `/mnt/orion-fcc/reference-library` is empty (2026-12-08). Nothing yet writes a fetched article into that directory.

What exists, and stays as it is:

- `python -P -m orion.dig` is the kit Orion already runs from a chat turn and from a curiosity run. `dig help` lists the commands. `dig digs <date>` records each command, the time, and whether it ran from chat or a workflow.
- `dig know <words>` searches lived memory through orion-recall. That command stays the memory lookup. The shelf is a different command.
- The chat turn learns dig commands from one line, `DIG_BRIEF_LINE` in `orion/dig/brief.py`. It already holds the shelf sentence. PR #4027 raised `MAX_BRIEF_CHARS` from 850 to 1040 for it, and the projects pointer raised it to 1270 on 2026-12-08. The line is 1260 characters (checked 2026-12-10). A new sentence has to raise the cap in the same patch, with a dated reason.
- A curiosity kickoff lists a few dig commands and then says to run `python -P -m orion.dig help` before picking one (`DIG_RECENT_WORK_LINES` in `orion/curiosity/kickoff_prompt.py`).
- Chat recall's Okapi BM25 lives in `services/orion-recall/app/lived_memory.py` (`k1=1.2`, `b=0.75`), rebuilt in memory on a 60-second snapshot. It scores lived memories. This work does not move that file.
- The shared Chroma (`orion-athena-vector-db`, port 8500, no auth) holds Orion's own collections, including `orion_chat`, `orion_lived_memory`, and `doc_semantic_drift`. The shelf does not read or write that server. Embedding through the bus (`orion:embedding:generate`) also writes into that server. The shelf does not call it.

## Missing questions

1. **Where the directory sits on disk.** Answered 2026-12-08. `REFERENCE_LIBRARY_ROOT` is `/mnt/orion-fcc/reference-library`. It sits outside this repo, every worktree, `~/.claude`, `~/.orion`, and `graphify-out`. Ingest follows symlinks and refuses a path that resolves inside those trees. The harness mounts the whole FCC tree writable, so a turn can also place a file there. Hub mounts that same tree read-only (`services/orion-hub/docker-compose.yml`). The route below needs Hub to write this one directory. A fully read-only shelf would block the route. That tension is issue #4756.
2. **Which files go on the shelf.** Answered 2026-12-09. Juniper can put UTF-8 text and Markdown in the directory. Orion routes every textual source they gain into the same directory. The file is the text that was fetched, not Orion's note about it. PDF and EPUB are still unread, so a paper lands as the fetched text. Journals, chat episodes, and Orion's own notes do not become shelf files.
3. **How big the first shelf is.** Passages are scored in memory at search time. If a rebuild is slow on the real shelf, that measurement decides a stored index. It is not decided here.
4. **Labelled queries.** Before anyone changes the ranker, Juniper labels a frozen set: queries, the passage ids that answer them, and queries that should hit nothing. The first patch does not wait on that set. It only has to find the passages a fixture planted. Until that set exists, ranking quality on real articles is unmeasured. The set is worth labelling once the shelf holds about 20 real articles, not before.

Closed on 2026-12-07:

- **Issue #4251.** The shelf lives in Postgres. Not a second Chroma, and not a collection on the shared one.
- **Issue #4252.** There is no bus caller to authenticate. Juniper and Orion both run one dig command. Chat and curiosity already run dig commands. That is the whole caller list.

## Proposed schema / API changes

Everything in this section through "Experience contract" is live on main (PR #4027, PR #4710, PR #4754). Do not rebuild it. The new work is the route under "Who puts a file on the shelf".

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

Ingest walks `REFERENCE_LIBRARY_ROOT`, refuses anything outside it, and replaces the shelf's rows for files whose bytes changed. A missing, empty, or unreadable root does not ingest the repo as a fallback. Search reads the directory, so a file is findable before ingest. Ingest is the Postgres copy.

### Who puts a file on the shelf

Juniper can add a file by hand.

Orion's route writes a file when a textual source is retained. The first source is `retain_fetch_texts` in `orion/world_pulse_read/fetch_text.py`, called from `services/orion-hub/scripts/world_pulse_read_pipeline.py`. That function already stores the fetched text in `reading_document_snapshot` and keeps the hash. The shelf file is a second copy of that same text, in the directory, so `dig library` can find the article.

What the file holds:

- The text the fetch actually kept. For a web fetch that is the tool's digest of the page, often the first slice, not the whole PDF. A Hub document snapshot is the source text Hub read. The route does not upgrade either one.
- Title from the fetch when there is one, otherwise the file name.
- Author from the source when there is one, otherwise `unspecified`. The file must not say the author is Orion. Ingest already refuses author `Orion` and `Orion Sapienform` (`orion/reference_library/shelf.py`). That refusal stays, so Orion's own writing cannot be ingested as a source.
- Class `paper` when the URL is an arXiv id, otherwise `article`.
- One file per content hash, so the same text retained twice does not become two documents. A re-fetch of the same text finds the file and writes nothing. A re-fetch whose text changed writes a second file. The old file stays.

File owner. The directory is `athena` (uid 1000), mode `755`, no sticky bit. Hub runs as root. The writer writes a temporary name in the directory, renames it into place, then sets the file's owner to the directory's owner (uid and gid read from the directory). So every shelf file is owned by uid 1000, the same as a file Juniper drops by hand. Without that step a uid-1000 process could still delete a root-owned file (deleting needs write on the directory, not on the file), but it could not edit one in place. If the owner change fails, the file stays and the reason is logged.

Nothing prunes the shelf. The route does not delete files. Juniper deletes a file by hand. A changed article keeps both versions on the shelf until someone deletes one (issue #4955).

World pulse's own rows stay headlines and abstracts. They are not the article. The article lands when a fetch retains the text.

Hub cannot write `/mnt/orion-fcc` today. The route adds a writable mount of only `/mnt/orion-fcc/reference-library` on Hub. The rest of Hub's FCC mount stays read-only. The harness does not need a new mount. It can already write that path.

Journals (`journal_entries`), chat episodes, and the day letter are not inputs to this route.

### PageIndex, design still needed

PageIndex was not in the 2026-12-07 cut. The service is running (`services/orion-pageindex`). It indexes two corpora, journals and chat episodes, through `POST /corpora/journals/query` and `POST /corpora/chat_episodes/query`. Both corpora are Orion's own writing. They stay off this shelf. This spec does not add a corpus and does not point those two queries at the shelf.

A third corpus, built from the shelf directory and queried the same way, is the candidate. It is not designed here. A later spec has to answer:

- Who rebuilds the corpus, and how soon after a new file lands.
- Whether `dig library` stays the word search Orion runs, and PageIndex is a second query, or one of them replaces the other. This spec keeps the word search.
- What a PageIndex hit returns. It has to stay a document citation (path, and `refpsg:` once the passage exists). It is not a memory id.
- Whether the corpus is worth building before the shelf holds long articles. Do not build it while the directory is empty.
- How a rebuild failure leaves the word search working. PageIndex being down must not hide the shelf.

Until that spec exists, no shelf code imports PageIndex, and no shelf file is written into the journal corpus or the chat-episode corpus.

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

`orion_readonly` gets `SELECT` on all three. The grant was applied live on 2026-12-08. Search does not refuse when the grant is missing: the command output is the result Orion sees. A test fails if the migration has no grant line.

What a receipt proves today: a dig with this id handed out the passage at this file path and paragraph number, for this query, at this time. It does not prove which words, because `passage_id` is path + paragraph number (issue #4733, point 4). After an edit, the same id names different words. Fixing that waits on Juniper's choice for the Postgres copy (issue #4950). Live, all three tables hold 0 rows (2026-12-10).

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

First patch. Shipped on main in PR #4027, PR #4710 and PR #4754. Listed as a record, not as work to do:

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

Not in the first patch: `services/orion-recall/app/lived_memory.py`, Chroma, the vector writer, the embedding host, chat prompt assembly beyond the one brief sentence, PageIndex.

Dig output patch. It ships before the route, because a file dropped by hand already reaches all three gaps (issue #4939):

- `orion/dig/library.py` and `orion/reference_library/shelf.py` — at most 10 hits, the fence, the docstring wording
- the wording in `orion/dig/__main__.py` (help lines for `library` and `shelf`), `orion/dig/brief.py` (the shelf sentence and its cap comment), `orion/curiosity/kickoff_prompt.py` (the `library` line) and `orion/reference_library/__init__.py` (docstring)
- tests for the cap, the fence on both paths, and the receipt count

Where the cap and the fence apply:

- The cap applies to the search result, not only to the printed lines. The payload (the result file) holds the top 10 hits by score, plus `hits_total` and `hits_left_out`. Receipts get one row per payload hit, so the receipt count equals the hits in the result file, at most 10. A hit past the tenth was scored but never handed to the reader, so it gets no receipt.
- The dig 4000-character cut (`capped()` in `orion/dig/__main__.py`) can still drop hit lines from the printed page. It says so in a line, and the result file holds the rest. Those hits keep their receipts, because the run can read that file.
- The fence sits on both paths. The printed lines put each passage between a start line and an end line that say it is quoted outside text, not Orion's words and not a memory. In the payload, each hit and the `opened` result carry `"quoted": "outside_text"`, and their `text` field holds the same fence lines around the passage. A run that reads the result file sees the fence the terminal shows. Tests check the fence in the lines and in the payload, for search and for open.
- The wording says what is true today and after the route: the shelf holds outside documents, added by Juniper or by Orion, and not Orion's own writing. A turn can already write the directory (issue #4756), so "Juniper chose" is not exact even before the route exists. The brief sentence must not grow past `MAX_BRIEF_CHARS`.

Route patch, after the dig output patch:

- `orion/world_pulse_read/fetch_text.py` and `services/orion-hub/scripts/world_pulse_read_pipeline.py` — after a fetch text is retained, write the shelf file
- `orion/reference_library/` — the file writer (one file per content hash, author not Orion)
- `services/orion-hub/docker-compose.yml` — writable mount of only the shelf directory
- tests that a retained article becomes a shelf file, and that a journal row does not

PageIndex is not in the route patch. It waits on the design section above.

The vector-writer README change already on this branch stays. It removes a Qdrant claim. There is no Qdrant code.

## Non-goals

- A second Chroma, Qdrant, Haystack, or any new embedding model.
- A PageIndex corpus, or writing shelf files into the journal corpus or the chat-episode corpus.
- Copying journals, chat episodes, or Orion's notes onto the shelf.
- Moving or sharing the recall BM25 class.
- Searching lived memory, chat transcripts, Temporal Self, the repo, session notes, or `doc_semantic_drift`.
- Automatic memory writes, belief updates, concept writes, or curiosity-focus writes from a hit.
- Returning weak passages as "diagnostics" on a no-hit.
- A private Docker network or a bus identity scheme for this shelf.
- PDF, EPUB, reranking, query rewriting, and multi-hop search.
- Visual Reverie. It can call the same command later if a real use appears. It is not a reason to shape this shelf.

## Acceptance checks

First patch. These are covered by fixture tests. Live, on 2026-12-10, only two were seen: `dig library` printed "library: 0 document(s)." and a search printed "no hits. The shelf is empty: 0 document(s)." The planted-passage check has not run on the live shelf, because the shelf is empty.

- `library` lists every document in the directory. The printed total comes from the directory scan, never from the table. The table count matches it only after `python -P -m orion.reference_library ingest` runs with a writer DSN. No writer role exists today, so that half is UNVERIFIED live (issue #4732). Today both are 0.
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

Route patch:

- A retained fetch becomes one markdown file under the shelf root, named by its content hash. A second retain of the same text does not add a second file.
- That file's author is the source author or `unspecified`, and ingest accepts it.
- A file whose author is Orion is still refused.
- A journal row and a chat episode do not become shelf files.
- With Hub's shelf mount missing, or with a write that the directory refuses (permission denied), the fetch still retains the snapshot. The shelf file is skipped, the reason is logged, and the reading does not fail.
- Live, before the route patch is called done: Hub writes one real retained article into `/mnt/orion-fcc/reference-library`, and `python -P -m orion.dig library <words>` from a harness turn finds it and `library open` reads it. The report names the owner and mode the file lands with. Hub's image has no `USER` line, so it writes as root, and a file from Python lands `0644` under the default umask. That is UNVERIFIED until the live test. The directory is `athena 1000 755` on local ext4 today.
- A shelf file is owned by the directory's owner (uid 1000), not root. A re-fetch of the same text leaves the file count unchanged.

Dig output patch:

- Shelf passage text sits inside a fence that says it is quoted outside text, not Orion's words and not a memory. A test checks the fence in the printed lines and in the payload `text`, on `library <words>` and `library open`.
- `library <words>` returns at most 10 hits in the payload and the lines, then one line with the count of hits it left out. Each hit line keeps its score (it prints `score 0.1234` today).
- The receipt rows equal the payload hits: 11 scoring passages give 10 receipt rows and `hits_left_out: 1`.
- `dig help`, the brief, the curiosity kickoff list and both module docstrings stop saying the shelf is what Juniper chose. They say the shelf holds outside documents, added by Juniper or by Orion, not Orion's own writing.

## Recommended next patch

Ship the dig output patch first: the cap, the fence on both paths, and the wording. Then write the route. When Hub retains a fetch text, write one markdown file into `/mnt/orion-fcc/reference-library`, and give Hub a writable mount of that directory only. Leave journals, chat, and PageIndex untouched.

PageIndex gets a separate spec before any corpus is built. Do not build that corpus while the directory is empty.
