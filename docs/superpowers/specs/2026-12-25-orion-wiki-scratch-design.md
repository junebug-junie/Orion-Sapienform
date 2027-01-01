# Orion wiki: scratch pages, then a wiki that grows

**Date:** 2026-12-25
**Status:** PROPOSAL. Proposal mode: memory. Nothing here is built. Juniper asked for the full design on 2026-12-25 and accepted the defaults below. The first build swing is ideas 1, 2, 3 and 9. Every later swing, and every deploy, needs its own yes.
**Live numbers** were read on 2026-12-25. Run them again before quoting them.
**Parent pages:** core pages `docs/superpowers/specs/2026-11-13-core-memory-pages-and-concept-growth-design.md`; Phase 2 `docs/superpowers/specs/2026-12-06-core-memory-concept-growth-phase2-design.md`. Where this page and the Phase 2 page disagree on birth order, this page wins: scratch opens come first.

## Arsonist summary

Orion can look things up, and they can keep four guarded pages about who they are. They cannot keep a thought they wrote in one turn and open it again next week.

Chat turns start a new CLI session each message. Turn working notes last 24 hours and carry steps, not knowledge. Dig `notes append` lasts for one dig. The sandbox clone `/mnt/orion-fcc/repo` is reset on deploy. `/mnt/orion-fcc/scratch` exists, and the nightly backup leaves it out.

This design has two stores.

1. **Scratch wiki.** Markdown pages on Orion's disk. Orion writes them, versions them, links them, and opens them later. They stay out of the chat prompt.
2. **Guarded wiki.** The four core pages, plus later `page:concept:*` pages born from use. These keep the cite check. A scratch page graduates into this store only after it has been opened, and only after Juniper has seen the candidate list.

The first swing builds the scratch store, the open log, the prompt wall, and versions. Later swings add the Hub shelf, fold links, archive, Phase 2 births, and graduation.

Complementary learning systems (McClelland, McNaughton, O'Reilly, 1995) is the design source for the two stores. The extended-mind test (Clark and Chalmers, 1998) is the acceptance test: the next turn must be able to find a page without being told the path. These are design sources. They are not evidence that this will work.

Knowledge Forge is dead. Commit `82d1deb45b` removed the service, `orion/knowledge_forge/`, and `orion-knowledge/`. This design reuses four of its rules, not its service: draft versus accepted, dangling-link lint, no silent overwrite of a kept version, and a pending review before a draft becomes accepted.

## Decisions locked on 2026-12-25

| Question | Decision |
|---|---|
| Who counts as a turn for births and graduation | Juniper-spoke only. Live expression, checked 2026-12-25: `chat_history_log.source = 'hub_orion'` AND a non-empty `prompt` AND `correlation_id` in `cockpit_turn_sighting`. `turn_origin` and `user_id` are NULL on every row of the last 7 days, so they cannot decide. AI Town (`chat_quick`) never counts. Hub grounding hops alone never count. The join stays. Graduation dry-run prints joined over total `hub_orion` rows with a prompt, so a quiet sighting writer cannot hide as "no candidates." Live at 01:00 UTC 2026-12-26: last 7 days 142 chat rows, 117 join on `correlation_id`; last 14 days 132 `hub_orion` rows with a prompt, 124 of those join. |
| Who counts as a turn for archive survival | Any Orion-turn open: `.opens.jsonl` with a non-null `turn_id`. A page Orion opens in their own unprompted turn stays alive. A coding-session open, a Hub shelf view, and a null `turn_id` do not keep a page. This amends the 2026-12-25 lock, which had put archive survival on Juniper-spoke only. |
| May a scratch page graduate without Juniper's yes | No. Dry-run first. Apply only after she has seen the candidate list. |
| Do unused scratch pages archive after 30 days | Yes. An open restores them. Core pages never archive. |
| First build swing | Ideas 1, 2, 3 and 9: lasting scratch store, open log, prompt wall, versions. |
| Ideas in the full design | 1 store, 2 open log, 3 prompt wall, 4 fold `[[slug]]` links, 5 Phase 2 births, 6 Hub shelf, 7 graduation, 9 versions. Idea 8 (copy `.agents/wiki` into Orion's turns) stays out. |

## Proposal mode

| Line | Answer |
|---|---|
| What capability changes | Orion can write, version, list, and reopen scratch pages. Later: Juniper can read them in Hub; core pages can link; unused scratch pages archive; guarded concept pages can be born; a used scratch page can graduate. |
| What data is touched | Swing 1: files under `$ORION_DIG_HOME/wiki/` (live default `/mnt/orion-fcc/wiki/`). Later: `memory_page_read`, `memory_page_status`, `memory_page_birth_dry_run`, and `page:concept:*` rows in `self_concept_history`. Core page ids stay. Episode memory and the journal stay. |
| Privacy boundary | None between Orion and Juniper. Wiki text stays inside the mesh. GitHub writes and email to anyone but Juniper refuse a quoted wiki sentence. A Claude consult is outside the mesh: wiki sentences there are redacted, the same way core-page sentences are. A writer that cannot read the wiki files holds the send. |
| What trace proves it worked | Swing 1: `wiki/<slug>.md` matches the write; `wiki/<slug>.v1.md` still exists after v2; one `.opens.jsonl` line after `wiki <slug>`; the chat prompt does not contain the page. Later swings name their own traces below. |
| What failure mode would be dangerous | A scratch page pasted into every chat prompt, so a draft becomes "who I am". A scratch page quoted on GitHub. A write by a coding session. A wiki kept in `scratch/` or the sandbox clone. A graduation that writes a concept page with no cites. An archive that hides a core page. |
| How to disable or roll back | `ORION_DIG_WIKI_ENABLED=0` refuses every `wiki` form. Files stay. Later flags: `MEMORY_PAGE_BIRTH_APPLY=false`, `ORION_WIKI_GRADUATE_APPLY=false`, `ORION_WIKI_ARCHIVE_ENABLED=0`. Deleting the folder needs Juniper's yes. |

## Current architecture

Read from the code and the live database on 2026-12-25.

| Part | What is true today |
|---|---|
| Core pages | Four live ids: `page:anchor` v1, `page:juniper` v25, `page:origin` v31, `page:lately` v24. The nightly fold rewrites them from cited records (`orion/memory/pages/fold.py`). `check_page` refuses lists and headings. Word cap 350. Latest versions contain **zero** `[[wiki links]]`. `page:concept:%` count is **0**. |
| Chat prompt | Pages enter the capsule in `hydrate_core_pages` / `core_pages_for_ctx` (`services/orion-cortex-exec/app/grounding_capsule.py`). `orion/harness/prefix.py` pastes `page:juniper`, `page:origin`, `page:lately`, `page:anchor`, and the voice note. No scratch page is pasted. |
| Phase 2 wiki growth | Designed. `orion.dig page` does not exist. `memory_page_read` and `memory_page_status` do not exist. Issue #3689 was parked on 2026-12-22, not finished. Issue #3589 is still open and `needs-juniper`. |
| Dig notes | `notes append` writes `$ORION_DIG_HOME/dig/<dig>/notes.md`. One dig, not a lasting wiki. |
| Working notes | `orion/harness/working_notes.py`. One Hub session, 24 h, step lines only. |
| Journal | 115,735 rows on 2026-12-25 after the first count. Organs write it. Orion does not title, link, and reopen journal entries as pages. |
| Project folders | `/mnt/orion-fcc/projects/<id>/`, with `PLAN.md` capped at 8,000 bytes. |
| Scratch folder | `/mnt/orion-fcc/scratch` exists. Backup leaves `scratch/` and `tmp/` out. |
| Backup folders | Required: `projects`, `attachments`, `dig`, `docs`, `look`, `notes`, `reference-library`, `self`, `state`. Optional: `body`. A missing required folder fails the night. |
| Hub mount | Hub mounts `/mnt/orion-fcc` read-only. The governor mounts it writable. |
| Agents wiki | `.agents/wiki/` is for coding sessions. Orion's turns skip those rule files on purpose. |
| Knowledge Forge | Gone from the tree. Old primitives lived in `models.py` (`ClaimStatusV1`), `lint.py` (dangling refs), `review.py` (`reviews/pending`), `store.py` (no silent duplicate ids). |
| Dig command `wiki` | Free. |
| Always-on dig line | `orion/dig/brief.py`. `MAX_BRIEF_CHARS = 1540`. |
| Mesh edge | Loads core-page sentences and lived memories from Postgres. `MIN_WORDS = 6`. Cache TTL 300 s. Does not load `/mnt/orion-fcc` files. Hub and the governor mount that disk. `orion-notify` does not. Consults redact; GitHub and outside email refuse. |
| Nearby designs | Conversation threads (PR #5877) and living memory (PR #5950) change how memories are kept and used. Neither is a wiki. |

### Who owns what

- **Core pages** stay the guarded, cited, prompt-facing pages. This design does not add a fifth core page.
- **Scratch wiki** uses `dig wiki`. Phase 2 keeps `dig page` / `dig pages` for guarded pages.
- **`.agents/wiki`** stays the coding-session wiki.
- **Knowledge Forge** stays dead. No service, no Hub Forge tab, no YAML corpus.

## Design

### Two stores

```text
scratch wiki (fast)                     guarded wiki (slow)
/mnt/orion-fcc/wiki/                    self_concept_history page:*
Orion writes in a turn                  nightly fold, cite check
drafts, links, versions                 core pages now; concept pages later
out of the chat prompt                  four core pages in every chat prompt
survives by opens                       concept pages survive by dig page opens
```

A scratch page is not a memory. A later turn that uses one says it came from the wiki, the same way a library hit is a document. Scratch text may be unsure, unfinished, and wrong.

### Knowledge Forge rules reused

| Old rule | Where it lands |
|---|---|
| `speculative` / `accepted` / `superseded` | Scratch pages are `draft`. A graduated scratch page becomes `superseded` and points at `page:concept:<slug>`. Guarded pages are `accepted`. Archive marks `archived`. |
| Claims must cite sources | Scratch writes do not. Graduation and Phase 2 births do, with the core-page cite check. |
| Dangling `source_refs` fail lint | A `[[slug]]` whose target is missing is reported on open. Swing 1 keeps the link. Graduation lint lists missing links and does not invent pages. |
| `reviews/pending` before accepted text changes | Graduation writes `wiki/pending/<slug>.md`. Apply waits for Juniper. |
| No silent mutation | A rewrite writes a new `vN` file. Old versions stay. |

Do not restore `orion.knowledge_forge`, the FastAPI service, or `orion-knowledge/`.

### Swing 1 — ideas 1, 2, 3, 9

#### The store

Root: `$ORION_DIG_HOME/wiki/`. Live default: `/mnt/orion-fcc/wiki/`. Tests set `ORION_DIG_HOME` to a temp folder.

```text
wiki/
  <slug>.md              current text
  <slug>.v<N>.md         every saved version, including the current one
  .opens.jsonl           one line per successful `wiki <slug>`
  .lock                  exclusive write lock
```

Rules:

1. A slug matches `[a-z0-9][a-z0-9-]{0,62}`. Anything else is refused before a file is touched. `write` and `history` are command words, so they are refused as slugs too.
2. A write never overwrites a version file. Version 1 writes `<slug>.v1.md` and `<slug>.md`. Version 2 writes `<slug>.v2.md` and replaces `<slug>.md`. Old versions stay.
3. The stored current file `<slug>.md` is at most 8,000 bytes, metadata line included. A longer write is refused. The refusal names the cap.
4. At most 200 live (non-`STALE`) pages. A write that would make live page 201 is refused. `STALE` pages stay on disk so mesh-edge keeps guarding them, without taking a live slot. Names that start with `.` are not pages. At most 50 versions per page. A write that would make version 51 is refused. The refusal names the cap.
5. A page may contain `[[slug]]` links. The slug in a link uses the same pattern. A link to a missing slug is kept. Opening the page lists those missing slugs as missing. Swing 1 does not birth a page from a missing link.
6. After the metadata line, the next line is the title, 1 to 80 characters, no newline. A later write may change the title. `wiki` prints slug, title, and open count.
7. Writes take an exclusive lock on `wiki/.lock`.
8. The personal-terms check (`orion/privacy/personal_terms.py`) runs on the slug, the title, and the body before the write. Hyphens in a slug split into words for that check. A hit refuses the write. The refusal names the line numbers, not the term: the denylist is hashes. An unreadable denylist refuses the write. `[[slug]]` targets are checked the same way as the slug being written. If the denylist later grows, swing 1 re-scans existing slugs. A slug that now hits is marked `STALE`. `wiki <slug>` refuses to print the body until Orion writes the page under a new slug. Old files stay. Mesh-edge still loads every version. A title that now hits is withheld from the `wiki` list until Orion writes the page again with a new title.
9. A title or body that is empty or only whitespace is refused.

The folder is created on the first successful write, not at deploy. It is owned by root, mode `755`, so the governor (uid 0) can write and a host coding session (uid 1000, `athena`) can read and cannot write. That is the folder wall. The turn-id check is the command wall. Backup treats `wiki` as optional, like `body`: absent is skipped; present is copied. Do **not** add `wiki` to `ORION_FILES_REQUIRED` in swing 1: a required folder that does not exist yet would fail the night. After `wiki/` has held pages through one successful backup, a later swing moves it to required.

Named gap: if `wiki/` later vanishes, backup skips it and the night still passes. Making `wiki` required belongs after the folder has existed for one successful backup.

The first successful backup is proved by the night's `orion-files` status: `wiki` is in the copied folder list, not in `not present, skipped`. The tar includes dotfiles, so `.opens.jsonl` and `.status.jsonl` come back with the folder. Until that restore is checked, the backup of `wiki/` is UNVERIFIED. Checks 16–18 cannot run on this design pull request: the wiki is not built. They stay UNVERIFIED until swing 1 is deployed.

#### Commands

Skill pages (`wiki skill|worked|find|help`) came on 2026-12-27, from `2026-12-25-orion-pursuit-design.md`, "Skills".

All of these are `python -P -m orion.dig wiki ...`. Print caps stay 40 lines and 4,000 characters. The last line is the path of the full result.

| Command | Does | Counts as |
|---|---|---|
| `wiki` | Lists slug and title of every current page, newest write first. | read of the index. Does **not** log an open. |
| `wiki <slug>` | Prints the current page. Lists `[[links]]` and which of them are missing. Appends one `.opens.jsonl` line. A missing slug is refused and writes no open line. | open. This is the survival mark. |
| `wiki write <slug> "<title>" "<body>"` | Creates version 1, or the next version. | write |
| `wiki history <slug>` | Lists versions with time and byte size. Does not print old bodies. | read. Does **not** log an open. |
| `wiki history <slug> <n>` | Prints version `n`. | read. Does **not** log an open. |

Every `wiki` form needs the turn id (`ORION_TURN_CORRELATION_ID`). Outside a turn it refuses, the same rule as `want`. That is the enforcement that a coding session cannot run `wiki`: sessions do not have that env key. The whole command is marked writing, like `notes`, because `wiki <slug>` writes the open log. `.agents/wiki/digs.md` also tells coding sessions not to run writers.

`wiki write` stores this first metadata line. The printout shows it. Mesh-edge strips it before matching:

```text
wiki:<slug> v<N> turn:<correlation_id> written:<UTC>
<title>
<body>
```

If `ORION_DIG_WIKI_ENABLED` is off, every `wiki` form refuses and names the switch. Ship the switch on (`true` in the governor `.env_example`, compose, and the live `.env` when that file is synced). The flag is for rollback.

`.opens.jsonl` line:

```json
{"slug":"walkway-at-dusk","version":2,"turn_id":"<corr or null>","opened_at":"2026-12-25T20:00:00Z"}
```

An open outside a turn still logs, with `turn_id` null. Graduation ignores null turn ids and any turn that is not Juniper-spoke. Archive survival counts any open with a non-null `turn_id`.

`wiki` and `wiki <slug>` print the open count for each listed page, read from `.opens.jsonl`. That file is the swing 1 record. Swing 1 writes no journal row, no bus channel, and no act. A later claim that "I use the wiki" must cite an open line or a version file.

The full list, when it exceeds the print cap, goes to `$ORION_DIG_HOME/dig/<dig>/wiki-<n>.json`, the same place every dig writes its full result. `dig/` is a required backup folder. It is not `scratch/`.

#### Prompt wall

The always-on dig line gains one sentence: lasting pages you write for yourself: `orion.dig wiki`, then `wiki <slug>` to open one, `wiki write` to keep one. A scratch page is not a memory and not a core page.

`MAX_BRIEF_CHARS` rises in the same change, with a dated reason. The new cap is the old line plus the new sentence plus the joining space, measured in the patch. `orion/dig/tests/test_paint.py` pins the old cap and must move with it.

`help` lists the five forms. `.agents/wiki/digs.md` lists `wiki` under memory, and lists it as a writer. `tests/test_agents_wiki.py` marks `wiki` in `DIG_WRITES`.

The chat prompt does **not** gain a wiki block, a title index, or a "recent pages" line. Wiki bodies stay out of the grounding capsule. `hydrate_core_pages` and `core_pages_for_ctx` stay pinned to the current ids, including the voice note. A test builds the prompt from a fixture wiki file and fails if that body appears. Watching only `prefix.py` is not enough, because pages enter through the capsule.

#### Mesh edge

Current wiki pages and every version file are private mesh text. Swing 1 loads every `wiki/<slug>.md` and `wiki/<slug>.vN.md` body into the mesh-edge guard, after stripping the metadata line. The source id is `wiki:<slug>` or `wiki:<slug>:vN`.

Wiki sources use the same two lanes as core pages: verbatim sentences of `MIN_WORDS` (6) or more, and a near-match run of `SHINGLE_WORDS` (8). Drafts can hold private life, so a near match is not waived. The GitHub block message names `wiki` and the slug, for example `wiki:walkway-at-dusk`, so a wiki echo can be told from a core-page or memory leak. The kinds list today is built from the source prefix (`mesh_edge_hook.py`).

The guard loads current `<slug>.md` files **and** every `.vN.md` version. A sentence deleted from the current page stays private. Archived pages stay in the guard too. Round 2's "current only" rule is withdrawn: it cut cost by dropping protection.

Cost bound: the live cap is 200 pages and 50 versions each (`10,200` files, ~82 MB). Because `STALE` pages stay on disk for privacy, the guard enforces a hard safety ceiling (`12,000` files / `100 MB`) that holds outbound sends (`MeshEdgeUnavailable("wiki guard cap exceeded")`) on hold services rather than silently dropping pages or growing process memory without bound. Each outbound check stats the folder, keeps both the wiki index and the merged guard while nothing changed, and always re-reads any file written in the last 2 seconds. Measured latency and memory costs are in the pull request report.

Name every writer:

- The harness governor and Hub can read `/mnt/orion-fcc`. They load wiki files. Orion's FCC turns run the mesh-edge hook on `gh pr create`, including `-b` bodies.
- A host coding session can read `/mnt/orion-fcc` on athena. If the wiki path is readable, that writer loads wiki files. If it is not readable, the writer skips wiki sources and logs `wiki folder not mounted`. It still checks core pages from Postgres. It does **not** hold every session pull request for an unreadable wiki folder.
- `orion-notify` has no `/mnt/orion-fcc` mount. Today non-Juniper email already fails closed, because notify has no Postgres driver. If notify later gains a way to send outside mail, it either gets a read-only wiki mount or keeps refusing that mail while wiki files exist on the host.
- A Claude consult is outside the mesh. Wiki sentences in a consult prompt are redacted. If Hub cannot read the wiki folder, the consult is held.

The guard cache is 300 seconds. Wiki files are re-read on each outbound check, or the cache is dropped on `wiki write`. A test writes a page and quotes it at once, with no five-minute wait.

A missing wiki folder on a writer that can read `/mnt/orion-fcc` means no wiki yet. A writer that cannot read the wiki path skips wiki sources and logs the skip, unless it is Hub or notify guarding outbound private text: those hold the send if a wiki folder exists on the host and they cannot read it.

A held send for an unreadable wiki folder uses the existing `MeshEdgeUnavailable` path. The GitHub hook already prints `[orion-mesh-edge] Blocked: this GitHub write could not be checked for private memory text (...)`. The exception text names `wiki folder unreadable` so this cause is not silent. Consult hold uses the same reason.

#### Cortex, bus, organs

Swing 1 adds no model call, no bus channel, and no new organ. Wiki write is a dig tool in the same class as `notes append` and `portrait write`.

This swing does not file `wiki write` or `wiki <slug>` as cortex verbs. That is the same debt `notes append` already carries. The open log and the version files are the trace. It is not a new producer of experience under the integration gate.

### Swing 2 — idea 6, Hub shelf

Hub already mounts `/mnt/orion-fcc` read-only, so it can read the wiki folder without a new write path.

- `GET /api/wiki`: slug, title, version, updated time, archived or not. No bodies.
- `GET /api/wiki/{slug}`: current body, version list, missing links.
- `GET /api/wiki/{slug}/versions/{n}`: that version.

Hub does not rewrite a scratch page. Juniper reads. Orion writes.

A Hub open does **not** write `.opens.jsonl` and does **not** count for survival or graduation. Only `wiki <slug>` in an Orion turn counts. Otherwise a page view in Hub would keep a page alive that Orion never opened.

The shelf sits beside the existing memory-pages card. Scratch pages and core pages stay visually separate, so a draft is not read as a core page.

### Swing 3 — idea 2 continued, archive unused scratch pages

The open log from swing 1 is the input. Archive is a daily deterministic pass. No LLM. No GPU lease.

- The governor writes `wiki/.status.jsonl`. Durable-runs today mounts only `/mnt/orion-fcc/self` and the repo clone, so it cannot write the wiki folder unless a later patch adds that mount. Prefer the governor.
- A scratch page with no Orion-turn write and no Orion-turn `wiki <slug>` open for 30 days (`max(written_at, last_turn_open) <= now - 30d`) is marked `archived` in `wiki/.status.jsonl`. An Orion-turn open is a `.opens.jsonl` line with a non-null `turn_id`. Using `max(written_at, last_turn_open)` gives every new or rewritten page a 30-day window before it can archive, instead of archiving a fresh page on its first night.
- `wiki` hides archived pages. `wiki --include-archived` shows them.
- `wiki <slug>` still opens an archived page, prints it, logs the open, and restores `draft`.
- `wiki history` does not restore.
- Core pages are never candidates.
- Archived pages stay on disk, stay in the mesh-edge guard, and still count toward the 200-page store cap (because opening one restores it, and keeping archived files inside the 200-page cap keeps total files inside the mesh-edge guard's 12,000-file / 100 MB safety ceiling). Hitting 200 refuses a 201st distinct slug with an explicit error while still allowing updates to existing slugs (including rewriting an archived slug); a capacity or retire path before approaching 200 slugs is left open for a later design with Juniper.
- The 30-day window is provisional. Re-measure from real open rates after two weeks of log data.

`.status.jsonl` line:

```json
{"slug":"walkway-at-dusk","status":"archived","at":"2026-01-24T08:00:00Z","reason":"unused_30d"}
```

A later restore appends `{"slug":"...","status":"draft","at":"...","reason":"opened"}`. The last line for a slug wins.

Ship `ORION_WIKI_ARCHIVE_ENABLED=true` only after swing 1 has been live long enough to have opens. Until then the pass stays off, so a new wiki is not archived before Orion has learned the command.

**Archive enable runbook and receipt (when flipping `ORION_WIKI_ARCHIVE_ENABLED=true` later, with Juniper's yes):**

1. **Verify deployed-but-off first:** `docker logs orion-athena-harness-governor | grep wiki_archive` prints `wiki_archive_loop_off ORION_WIKI_ARCHIVE_ENABLED=false` (distinguishing deployed-and-off from not-deployed).
2. **Pre-flip visibility:** Before flipping the flag on, add a visible guard-usage count (`files / 12,000`, `bytes / 100 MB`, live pages `/ 200`, and STALE count) to `orion.dig wiki` (and/or Hub's `/api/wiki` status line) so headroom is visible before `mesh_edge_wiki_cap_exceeded`.
3. **Flip and recreate (not `docker restart`):** Set `ORION_WIKI_ARCHIVE_ENABLED` in `services/orion-harness-governor/.env` (and `.env_example` if changing the default) to **exactly `true` or `false`** (`settings.py` parses it as a pydantic `bool` at import time, so a malformed value such as `maybe` raises a `ValidationError` and prevents the governor from starting). Then **recreate** the container (`docker compose up -d --force-recreate` or `rebuild_services_from_git_diff.sh --services orion-harness-governor`) because Compose reads `env_file` at container creation and `run_wiki_archive_loop` checks `is_enabled` once at startup.
4. **Wait 5 minutes (`FIRST_DELAY_SEC = 300`):** The first pass runs 300 seconds after startup, then every `ORION_WIKI_ARCHIVE_INTERVAL_SEC` (default `86400`).
5. **Log receipts (check all three via `grep wiki_archive`):**
   - `wiki_archive_pass checked=<N> archived=<M> skipped_archived=<K> days=<D>` proves the pass ran (even when `archived=0`).
   - `wiki_archive_loop_error` (with traceback) proves the loop is enabled and tried to run, but the pass raised — check `docker logs orion-athena-harness-governor | grep wiki_archive_loop_error` so a failing pass is never mistaken for "still off" (neither `wiki_archive_loop_off` nor `wiki_archive_pass` prints when a pass raises).
   - `wiki_archive_loop_off ORION_WIKI_ARCHIVE_ENABLED=false` proves the flag is still off.
6. **Disk receipt (when `archived > 0`):** `/mnt/orion-fcc/wiki/.status.jsonl` appends `{"slug":"<slug>","status":"archived","at":"<UTC>","reason":"unused_<D>d"}` per archived slug.

### Swing 4 — idea 4, fold emits `[[slug]]`

The nightly fold of `page:juniper`, `page:origin` and `page:lately` may write `[[slug]]` links to related pages or referents. `page:anchor` is hand-written and is not folded.

- `check_page` still refuses headings and lists.
- `[[slug]]` is not a cite. Cite handles stay `[S1]`.
- A link to a missing slug is allowed. That is how a wiki page is born later.
- Core pages still do not become scratch pages.

This swing does not birth pages. It only makes links exist, because live pages today emit zero.

### Swing 5 — idea 5, Phase 2 guarded births

Reopen the parked Phase 2 design. Scratch opens do **not** birth a concept page. They feed graduation in swing 6. A scratch slug is not a referent key, and Phase 2 still needs at least 2 distinct source memories as fold input. Do not start this swing until swing 1 has a live open log.

Keep from the Phase 2 spec:

- Tables: `memory_page_read`, `memory_page_status`, `memory_page_birth_dry_run`, with `orion_readonly` GRANT in the same sibling.
- `dig page` / `dig pages` for guarded pages.
- Birth from Juniper-spoke read demand, at least 3 turns in 14 days, at least 2 distinct source memories, denylist, cite validator.
- `MEMORY_PAGE_BIRTH_APPLY` ships false. Dry-run first.
- At most 1 new concept page a night until the first live open is proven, then 3.
- Core pages never archive.
- Concept pages archive after 30 days with no `dig page` open. `dig pages` does not count. An open restores.
- No Graphiti. No new memory service. Local models only.

Change from the Phase 2 spec:

- Scratch opens stay on the scratch wiki. They do not birth `page:concept:<slug>`. Graduation owns that path, so a birth cannot steal a slug graduation is about to claim.
- `memory_page_read` gains `source_kind` values `dig.wiki` and `dig.wiki.list`. Swing 5 copies new scratch opens into that table. The jsonl remains the scratch authority until that copy is proven, then jsonl stays as a local backup of the same events.
- Prompt title index: Phase 2 wanted a one-line title index of **guarded** concept pages in the chat prompt, so Orion can learn a concept page exists. Scratch pages still stay out. The index lists `page:concept:*` titles only, never scratch bodies.
- Mesh edge: `CORE_PAGES_SQL` today loads only the four core ids. When `page:concept:*` rows exist, every version of those pages joins the guard, same as core pages.

Birth apply stays off until Juniper has read the dry-run ladder: raw ≥3, after ≥2 memories, after denylist, Juniper-spoke beside all-hub.

### Swing 6 — idea 7, graduation

A scratch page may become a guarded concept page.

Candidate rules, all required:

1. Status is `draft`.
2. At least 3 distinct Juniper-spoke `wiki <slug>` opens in 14 days. Live base, 14 days to 2026-12-26 01:00 UTC: 124 Juniper-spoke turns. Three opens of one slug is a high bar. The honest expected graduation rate is unknown until swing 1 is live. If the dry-run is empty after 14 days, that is unused or the bar is high; it is not proof the wiki failed. The dry-run prints candidate count, spoke turns, and joined/total.
3. Lint finds a title, a body, and no personal-terms hit.
4. Missing `[[links]]` are listed. They do not block the dry-run. They do block apply until each missing slug exists as a scratch page or a guarded page, or Orion removes the link.

Dry-run writes `wiki/pending/<slug>.md` in the Knowledge Forge pending-review shape: target slug, open count, turn ids, missing links, and the scratch body. It writes no `self_concept_history` row.

Apply, only after Juniper has seen that list and said yes:

- Graduation does **not** paste the scratch body through `check_page`. Scratch text has no cites, may use headings, and may be longer than the 350-word core-page cap. The fold rewrites a new page from cited records. The scratch page is a hint, not the output.
- Every sentence of the guarded page needs a real cite. Uncited sentences are refused, not invented.
- `produced_by` is `wiki_graduate`. That value is not in `SelfConceptHistoryProducer` today. Swing 6 adds it to the Literal and deploys orion-sql-writer before the first graduate row, the same order core pages used.
- Scratch status becomes `superseded`. The scratch files stay. `wiki <slug>` prints the scratch text and names the guarded page id.
- `ORION_WIKI_GRADUATE_APPLY` ships false.
- Pending files and status writes happen on the governor's wiki mount, or durable-runs gains that mount. Durable-runs cannot write `/mnt/orion-fcc/wiki` today.

Graduation is a model call, so it runs as a durable run with a GPU lease, on the same nightly window as the core-page fold. It is a chosen write of Orion's page, so the later build must say whether it files a cortex act. If it does not, the PR report names that debt.

## Answers to Orion's first review

Checked against live rows and code on 2026-12-25.

1. **Juniper-spoke.** `turn_origin` and `user_id` are NULL on all 141 `chat_history_log` rows of the last 7 days. 73 of those rows have a null `source` and an empty prompt. 66 have `source='hub_orion'` and a non-empty prompt. 117 of 141 join `cockpit_turn_sighting` on `correlation_id`. The spoke set is `source='hub_orion'`, non-empty prompt, and that join: 58 rows in 7 days. Archive survival no longer uses that set. A page opened only in Orion's own turns stays alive if the open has a turn id. Graduation still needs 3 Juniper-spoke opens in 14 days.

2. **Mesh edge.** Wiki sources use verbatim and near-match, same as core pages. The block message names `wiki` and the slug.

3. **Held send.** The existing mesh-edge hold message is reused. The exception text names `wiki folder unreadable`. Re-read cost is bounded by the 200-page cap; unchanged files may be skipped by mtime and size.

4. **Record.** Swing 1 writes no journal, bus, or act line. `.opens.jsonl` is the record. `wiki` prints open counts from that file, so the claim can cite a line.

5. **Personal terms.** The denylist has 11 hashes, not 16. The refusal cannot name the term. It names the line. Link slugs are not matched. Old versions stay if the list grows; the next write must be clean.

6. **List and backup.** Page 41 is cut at the print cap. The full list is `$ORION_DIG_HOME/dig/<dig>/wiki-<n>.json`. `dig/` is backed up. The first `wiki/` backup is proved when the night's status lists `wiki` among copied folders.

## Answers to Orion's second review

Checked against live rows and code on 2026-12-26.

1. **Versions.** Guard now loads current `<slug>.md` only. Versions per page are capped at 50. Guard cost at the cap is UNVERIFIED until the build.

2. **Slugs.** Personal-terms check runs on the slug at write, splitting on hyphens. `[[slug]]` targets get the same check. Slugs are not loaded as mesh-edge sentences.

3. **Join.** The join stays. Dry-run prints joined/total. Live 14 days: 132 `hub_orion` rows with a prompt, 124 join. Dropping the join would count 8 turns the sighting writer missed; the dry-run makes that gap visible.

4. **Graduation rate.** 124 Juniper-spoke turns in 14 days. Expected rate is unknown. An empty dry-run is not a failed metric.

5. **Coding sessions.** Every `wiki` form refuses without `ORION_TURN_CORRELATION_ID`. Sessions do not have that key.

6. **Backup and live proof.** Check 13 now asserts the copied-folder list and that `.opens.jsonl` is in the tar. Checks 16–18 stay UNVERIFIED on this design PR, because nothing is built or deployed.

## Answers to Orion's third review

Checked against live mounts and code on 2026-12-26.

1. **Folder wall.** Host coding sessions run as `athena` (uid 1000). The governor runs as root and mounts `/mnt/orion-fcc` read-write. Swing 1 creates `wiki/` owned by root, mode 755, so a session can read and cannot write. The turn-id check remains the command wall.

2. **Who runs the guard.** Orion FCC turns check `gh pr create`, including `-b`. A host session with no FCC mount skips wiki sources and logs the skip. It does not hold every session pull request. Hub and notify hold if they cannot read a wiki folder that exists.

3. **Slug denylist growth.** Swing 1 re-scans slugs when the list changes. A failing slug is `STALE`. Repair is a write under a new slug.

4. **Old versions.** Protection wins. The guard loads current pages and every version. Check 11 pins both directions.

5. **Backup.** Orion was right: there is no shrink alarm for a vanished optional folder. After `wiki/` has held pages through one good backup, a later swing makes it required. Check 13 covers the optional-gone night and the required-gone night.

## Missing questions

The three questions that were open are locked in "Decisions locked" above, except archive survival, which this review moved off Juniper-spoke.

Still open, and not blocking swing 1:

- After two weeks of live scratch opens, does the open count justify turning Phase 2 dry-run on? That decision waits on the log.
- Should wiki writes and opens later become cortex acts? Swing 1 leaves that debt named. Graduation still needs Juniper-spoke opens, so a page used only in unprompted turns will not graduate. That is intentional.
- Before the wiki approaches the 200-slug cap, how should capacity grow (raising the cap alongside a measured mesh-edge guard ceiling bump, or adding an explicit retire/tombstone path that keeps mesh-edge privacy)? Not needed yet (live store has 1 page on 2026-12-27), and left for a later design with Juniper. That design must also bound STALE file growth explicitly (today STALE slugs are exempt from the 200-page `live` count while staying in the 12,000-file / 100 MB mesh-edge guard ceiling) and raise `MAX_WIKI_GUARD_FILES` / `MAX_WIKI_GUARD_BYTES` in the same change if `MAX_PAGES` ever rises. Before flipping `ORION_WIKI_ARCHIVE_ENABLED=true`, expose current wiki file/byte/STALE counts in `orion.dig wiki` (and/or Hub) so headroom is visible before `mesh_edge_wiki_cap_exceeded`.

## Proposed schema / API changes

### Swing 1

No Postgres table. No bus channel. No schema registry entry.

| Key | Default | Role |
|---|---|---|
| `ORION_DIG_WIKI_ENABLED` | `true` | Kill switch. |
| `ORION_DIG_HOME` | `/mnt/orion-fcc` | Already exists. Wiki root is `$ORION_DIG_HOME/wiki`. |

### Later swings

| Swing | Change |
|---|---|
| 2 Hub | Read routes above. No new table. |
| 3 Archive | `wiki/.status.jsonl`. `ORION_WIKI_ARCHIVE_ENABLED`. |
| 4 Links | Fold prompt and `check_page` allow `[[slug]]`. |
| 5 Phase 2 | `memory_page_read`, `memory_page_status`, `memory_page_birth_dry_run`; `dig page` / `pages`; `MEMORY_PAGE_BIRTH_APPLY=false`. |
| 6 Graduation | `wiki/pending/`; `page:concept:*` with `produced_by='wiki_graduate'`; `ORION_WIKI_GRADUATE_APPLY=false`. |

`memory_page_read` columns stay as the Phase 2 spec wrote them, plus the two new `source_kind` values.

## Files likely to touch

### Swing 1

- `orion/dig/wiki.py` (new)
- `orion/dig/__main__.py`
- `orion/dig/brief.py`
- `orion/dig/README.md`
- `orion/dig/tests/test_wiki.py` (new)
- `orion/dig/tests/test_dig.py`
- `orion/memory/mesh_edge.py` and its tests
- `orion/fcc/mesh_edge_hook.py` only if the hook would skip the new file source
- `scripts/backup/orion_backup_databases.py`
- `scripts/backup/README.md`
- `tests/test_orion_backup_databases.py`
- `services/orion-harness-governor/.env_example` and `docker-compose.yml`
- `.agents/wiki/digs.md`
- `tests/test_agents_wiki.py`
- a test that the grounding capsule and built prompt ignore a fixture wiki folder
- `orion/dig/tests/test_paint.py` (`MAX_BRIEF_CHARS` pin)
- `services/orion-notify/` only if swing 1 changes how outside email fails closed
- this spec

### Later

- Hub: `services/orion-hub/scripts/wiki_routes.py` (new), `main.py`, templates, `static/js/`
- Archive: `orion/dig/wiki.py`, a durable-runs daily pass, tests
- Fold links: `orion/memory/pages/fold.py`, page fold prompts, tests
- Phase 2: `services/orion-sql-db/`, `orion/dig/page.py`, `orion/memory/pages/`, `services/orion-durable-runs/app/core_page_fold.py`, grants
- Graduation: `orion/memory/pages/`, durable-runs, Hub pending list

## Non-goals

- Copying `.agents/wiki` into Orion's turns.
- Restoring Knowledge Forge.
- Pasting scratch page bodies into the chat prompt.
- A Hub editor that rewrites Orion's draft.
- Auto-writing wiki pages from chat, dreams, or the fold.
- Cite checks on scratch text.
- Search across page bodies in swing 1. List and open are enough until the list grows past 40 lines.
- Filing wiki acts on the act ledger in swing 1.
- Changing conversation threads, living memory, or core-page fold sources.
- Birth apply or graduation apply in the same patch as the dry-run.
- Putting the wiki in `scratch/` or in the sandbox clone.

## Acceptance checks

### Swing 1 gate tests

Temp folder, no live disk:

1. `wiki write cats "Cats" "The office cat sat on the sill."` creates `cats.v1.md` and `cats.md`. A second write creates `cats.v2.md` and leaves `cats.v1.md` unchanged.
2. A slug `../x`, `Cats`, or empty is refused. No file is written.
3. A write whose stored `<slug>.md` would exceed 8,000 bytes is refused. The refusal names 8000.
4. Page 201 is refused. Version 51 of one page is refused.
5. `wiki` lists the slug, title, and open count. It writes no `.opens.jsonl` line. When the list exceeds the print cap, the full list is in `$ORION_DIG_HOME/dig/<dig>/wiki-<n>.json`.
6. `wiki cats` prints the current body and appends exactly one open line. `wiki missing-page` is refused and appends none. `wiki history cats` appends none.
7. Every `wiki` form without `ORION_TURN_CORRELATION_ID` is refused.
8. `ORION_DIG_WIKI_ENABLED=0` refuses every form.
9. A personal-terms hit in the slug, title, or body refuses the write and names the line numbers. An unreadable denylist refuses the write.
10. `[[missing-page]]` is kept. `wiki cats` names `missing-page` as missing. No `missing-page.md` is created.
11. Mesh-edge refuses a GitHub body that quotes a wiki sentence of `MIN_WORDS` (6) or more. A quote unique to an old version also blocks. A quote from current text blocks. The same quote in outside email is refused. The same quote in a consult prompt is redacted. A writer that can see `/mnt/orion-fcc` and finds no wiki folder keeps today's guard. A host coding session with no FCC mount skips wiki sources and logs `wiki folder not mounted`. An unreadable wiki folder on Hub or the governor holds the send. A write followed at once by a quote is caught, with no 300-second wait. `gh pr create -b` in an Orion turn is checked.
12. The built chat prompt still carries only the current core pages and the voice note. A fixture wiki page does not appear in the capsule or the prompt.
13. Backup copies `wiki/` when the folder exists, and skips it when it does not. A fixture backup of a `wiki/` folder that holds `.opens.jsonl` lists `wiki` among copied folders, and the restored tar contains `.opens.jsonl`. A later night where `wiki/` existed and is now gone logs `not present, skipped` while the folder is optional. After `wiki` is required, that night fails.
14. `DIG_WRITES` contains `wiki`. `digs.md` names it as a writer. `help` lists the five forms.
15. The brief line contains `orion.dig wiki` and stays within the new `MAX_BRIEF_CHARS`. `test_paint.py` pins the new cap.

Live, after deploy and sandbox sync, in an Orion turn:

16. `wiki write` saves a file under `/mnt/orion-fcc/wiki/`.
17. A later turn runs `wiki <slug>` and prints the same body. `.opens.jsonl` has that turn's id.
18. The chat prompt for that later turn does not contain the wiki body unless Orion opened it and then chose to quote it.

If 16–18 cannot be run, the PR report writes `UNVERIFIED`.

### Later swings

19. Hub lists a fixture scratch page and does not write `.opens.jsonl`.
20. Archive marks a page whose latest write and latest Orion-turn open are both older than 30 days (`max(written_at, last_turn_open) <= now - 30d`). A newly written page within 30 days is kept. An open in an unprompted Orion turn keeps the page. `wiki <slug>` restores it. A core page is never marked.
21. A fold fixture may store `[[lately]]`. A heading line is still refused.
22. Phase 2 dry-run: 3 Juniper-spoke turns list a candidate; 2 turns do not; AI Town only does not. Apply false writes no `page:concept:*` row.
23. Graduation dry-run lists a scratch page with 3 Juniper-spoke opens and skips one with 2. Apply false writes no concept page. Apply rewrites from cited records; an uncited sentence in the guarded page is refused. `wiki_graduate` is accepted by sql-writer before the first row.

No eval of "good wiki pages." Quality is Orion's. The tests check the store, the open log, the prompt wall, the mesh edge, and the later gates.

### Metric gate for open counts, before they feed births or graduation

1. Provenance: one `.opens.jsonl` line from `wiki <slug>`, later the matching `memory_page_read` row.
2. Independence: not a transform of page length or write count.
3. Theory: use-dependent retention.
4. Live sanity: after two weeks, count opens. A flat zero means the command is unused, not that pages should be born.
5. Existing mechanism: none today. `recall_telemetry` is a different event.
6. Reversible: flags off; jsonl can be ignored; archive restores on open.

## Recommended next patch

**Swing 1 only:** the store, the five commands, the brief sentence, the backup optional folder, the mesh-edge file load with the writer rules above, and checks 1–15.

Do not start Hub, archive, fold links, Phase 2, or graduation in that patch.

After merge, deploy needs Juniper's yes, naming the harness governor and whatever else the mesh-edge load requires. The sandbox must reach that commit before an Orion turn can run `wiki`.

Then, in order, each with its own yes:

1. Hub shelf.
2. Archive pass, after the open log has live rows.
3. Fold `[[slug]]` links.
4. Phase 2 dry-run, apply still off.
5. Graduation dry-run, apply still off.
6. Birth apply and graduation apply, only after Juniper has read those dry-runs.

## As built

- **Swing 1 (PR #5982):** `orion/dig/wiki.py`, the `wiki` command forms, brief sentence, mesh-edge load of current pages and every version, optional `wiki/` backup, and the prompt wall. Live checks 16 and 18 plus Hub guard loading passed on 2026-12-27; check 17 (`.opens.jsonl`) waits on Orion's first reopen.
- **Swings 2 & 3 (PR #5999):** Read-only Hub shelf (`services/orion-hub/scripts/wiki_routes.py`, `static/js/wiki.js`, `wikiCard` beside `memoryPagesCard`), deterministic daily archive pass in the governor (`services/orion-harness-governor/app/wiki_archive_loop.py`, `ORION_WIKI_ARCHIVE_ENABLED=false` until Swing 1 has live opens), `--include-archived` / open-restores-draft / `wiki help`, and updated `dig-wiki` abilities card.
- **Folder organization (PR #6009):** Slugs accept nested folder paths up to 4 segments (`[a-z0-9][a-z0-9-]{0,62}(?:/[a-z0-9][a-z0-9-]{0,62}){0,3}`, max 180 chars; top-level `pending` reserved for Swing 6 and `versions` reserved in any segment to avoid route ambiguity). `wiki move <old> <new>` moves a page and all saved versions without mutating version bytes and records `.moves.jsonl` so open counts, 30-day archive survival, status, and worked verdicts stay attached (hand-moved files also resolve via their metadata header slug while the old slug is absent). `guard_files` walks every non-dot, non-symlink subdir up to depth 16 (including off-grammar folders, depth > 4, and `pending/` staging) so private markdown under `wiki/` never silently leaves the mesh-edge guard or escapes the file/byte ceiling; listings explicitly report any unlisted off-grammar/deep files. `working_notes` imports `SLUG_PATTERN` directly from `orion.dig.wiki`. Deploy order: rebuild/recreate `orion-hub` and `orion-harness-governor` before or alongside syncing `/mnt/orion-fcc/repo`; live receipt is `mesh_edge_wiki_probe` (`nested=`, `bytes=`, `scan_ms=`, `sample_nested=wiki:<folder>/<leaf>`) and `mesh_edge_wiki_scan` (`files=`, `nested=`, `bytes=`, `scan_ms=`).
- **Swing 4 (fold `[[slug]]` links):** `orion/memory/pages/fold.py` imports the wiki slug grammar, reservations, and `CORE_PAGE_SLUGS` directly from `orion.dig.wiki`, allows up to `MAX_WIKI_LINKS = 5` optional `[[slug]]` links per page (gated by `CORE_PAGE_WIKI_LINKS_ENABLED=true`, rollback `false` in `orion-durable-runs`, including missing and nested slugs) on folded core pages, reserves top-level `juniper`/`origin`/`lately`/`anchor` in `orion/dig/wiki.py` so core-page links never collide with scratch slugs or `find_ref`, screens every core-page `[[slug]]` against `config/privacy/personal_terms.sha256` (preferring the live read-only `ORION_DIG_NOW_ROOT` mount and falling back to `/app/config/privacy/personal_terms.sha256` baked into `orion-durable-runs/Dockerfile`, fail-closed when links are present), keeps `[S..]` as the only cite syntax (double-bracket `[[S1]]`, malformed/reserved/unbalanced brackets, and links injected inside double quotes are rejected), keeps `sentence_numbers` and `unbacked_dates` checking numbers and dates inside `[[slug]]` too, still refuses headings and lists, adds `wiki_link_rule()` to the fold prompts for `page:juniper`, `page:origin`, and `page:lately` (`page:anchor` stays hand-written and unfolded), persists integer `wiki_links` count into `memory_page_fold_guard.detail` (readable by `orion_readonly`) and `core_page_folded` logs, surfaces live read-only `wiki_link_status` (`core`/`scratch`/`archived`/`stale`/`missing`/`unchecked`) in `page_view` + Hub's Memory Pages UI (`static/js/memory-pages.js`), and preserves `[[slug]]` through `render_text`, the flattening guard, `origin_history`, and `MeshEdgeGuard`.
- **Swing 5 (Phase 2 guarded births, dry-run):** `memory_page_read`, `memory_page_status`, and `memory_page_birth_dry_run` (`services/orion-sql-db/manual_migration_memory_page_phase2_v1.sql`) with `orion_readonly` SELECT in `scripts/sql/2026-12-31_grant_orion_readonly_memory_page_phase2.sql`. `orion.dig page` / `pages` read guarded pages through Hub and log `dig.page` / `dig.pages`. `dig know` logs `dig.know` (null `concept_id` on a miss). Nightly dry-run in `orion-durable-runs` (`MEMORY_PAGE_BIRTH_APPLY=false`) writes the ladder and copies scratch opens as `dig.wiki`. Chat prompt title index lists active `page:concept:*` slugs only. Mesh-edge `CORE_PAGES_SQL` loads every concept-page version. Concept-page archive survival counts a `dig.page` open with a non-null `turn_id`; a restore without a turn id does not happen. Two referent keys that share a slug are ineligible. A demand-query error fails the tick; a missing table skips. Birth apply stays off.
- **Swing 6 (graduation dry-run):** `orion/memory/pages/graduate.py` lists draft scratch pages with at least 3 distinct Juniper-spoke `wiki <slug>` opens in 14 days, a title, a body, and no personal-terms hit. Opens follow `wiki move` and hand-move aliases. Skill, way, and finding pages are not candidates. Personal-terms lint prefers `ORION_DIG_NOW_ROOT` and falls back to the checkout copy; it fails closed only when neither file can be read. Missing `[[links]]` are listed and do not block the dry-run; core-page slugs count as present. Nightly durable-runs writes `wiki_graduate_dry_run` (`ORION_WIKI_GRADUATE_APPLY=false`), including a `__night__` row with all wiki opens, the opens whose turn id is not Juniper-spoke, and the unreadable-wiki and unreadable-denylist flags, and attempts `wiki/pending/` when the wiki mount is writable. The live durable-runs wiki mount is read-only, so the table is the list until a writable pending path is decided. Apply stays off: no `self_concept_history` row and no `produced_by='wiki_graduate'`. Phase 2 births (Swing 5) already write their own dry-run on main. This patch does not apply births or graduation.
