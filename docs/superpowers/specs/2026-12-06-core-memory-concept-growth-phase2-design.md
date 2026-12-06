# Core memory Phase 2: concept growth

Date: 2026-12-06
Status: DESIGN (draft PR). No runtime code in this PR.
Parent: `docs/superpowers/specs/2026-11-13-core-memory-pages-and-concept-growth-design.md`
Issues: issue #3689 (owner/shape), issue #3589 (who counts as a turn)
Branch: `docs/concept-growth-phase2`

Public-repo rule: this doc uses ids and counts only. No memory text, family, health, or city names.

## Arsonist summary

Phase 1 gave Orion three foldable core pages (`page:juniper`, `page:origin`, `page:lately`) plus a host-only `page:anchor`. Those pages sit in the chat prompt. Everything else Orion has learned still has no page, or lives in stores that nothing opens.

Phase 2 grows more pages the way a wiki grows:

1. **Birth from demand.** A topic that keeps getting pulled into Juniper chat turns earns a page.
2. **Birth from splits.** A page that hits its size cap two nights in a row sheds its largest section into a new page and leaves a link behind.
3. **Birth from missing links (later).** Once pages start writing `[[slug]]` links, repeated links to a missing slug also birth a page. Live pages today emit **zero** wiki links, so this channel cannot run yet.
4. **Survival from opens.** A non-core page stays only if turns open it. Thirty days with no open archives it. An open brings it back.

This replaces the dead concept pile: thousands of stored concept ids that never reach a chat turn. The test is the same as Phase 1's theory: **no reader means no proof the concept is good**.

## Current architecture

### What Phase 1 left live (checked 2026-12-06)

| Id | Latest version | Words (cites stripped) | Word cap | Fold ticks (14d) |
|---|---|---|---|---|
| `page:anchor` | 1 | 20 | n/a (hand-written) | — |
| `page:juniper` | 17 | 331 | 350 | folded 3, rejected 2, llm_failed 2 |
| `page:lately` | 13 | 336 | 350 | folded 3, rejected 2, llm_failed 2 |
| `page:origin` | 19 | 281 | 350 | folded 5, llm_failed 2 |

- Store: `self_concept_history` with `concept_id` prefix `page:`. **50** rows across the four ids.
- Writer: nightly `core_page_fold` in `services/orion-durable-runs/app/core_page_fold.py`, shared fold/check/guard in `orion/memory/pages/`.
- Guard tables live: `memory_page_fold_attempt`, `memory_page_fold_tick`, `memory_page_fold_guard`, `memory_page_veto`, `memory_page_review`. Active vetoes: **0**. Reviews: **0**.
- Chat path: grounding capsule loads core pages into RELATIONSHIP / WHO YOU ARE. UNVERIFIED this turn whether every mesh surface still hydrates them; Phase 1a was verified earlier.

### What Phase 2 needs and does not have

| Piece | Spec | Live 2026-12-06 |
|---|---|---|
| `memory_page_read` | Proposed table for `dig page` / `dig know` opens | **Missing** (`information_schema` = false) |
| `orion.dig page` / `pages` | Open a page by slug; list titles | **Missing** (`orion.dig` commands include `know`, not `page`/`pages`) |
| `orion.dig know` | Thin client of orion-recall | **Live.** 100 rows / 68 distinct `corr_id` in 14d; 66 join to `cockpit_turn_sighting` |
| Wiki `[[slug]]` links in page text | Birth channel + navigation | **0** matches on latest versions of all four pages; **0** `page:` id mentions in page body |
| Page birth step | Selection at start of `core_page_fold` (issue #3689) | **Not built** |
| Archive pass | Deterministic daily, no LLM | **Not built** |
| Mention ledger `memory_page_mention` | Dropped by Recall rev 2 | Correctly absent |

### Read demand already measurable (proxy for births)

Recall writes `recall_telemetry`. Juniper Hub turns are the ones that join `cockpit_turn_sighting` on `corr_id` (issue #3589). Full-path lived serves only (`lived_status = 'ok'`).

Over the last 14 days (read-only query, 2026-12-06):

- **3,198** distinct Juniper turns served at least one `episode_memory:*` id.
- Those serves touch **286** distinct `episode_memory_referent.referent_key` values.
- **181** keys were served in **≥3** distinct turns (the birth threshold in Recall rev 2).
- **178** of those remain after dropping `person:juniper` / `person:orion` (core pages already cover them).
- Prefix mix among the ≥3 set: `concept` 81, `pr` 27, `project` 16, `service` 15, `person` 13, `event` 12, `file` 10, `place` 7.
- Top keys by turn count include noisy meta/status and single-memory PR keys (example shapes: `concept:grounding-status` at 817 turns / 4 memories; several `pr:*` keys with 1–2 memories). A denylist / quality filter is required before any birth writes.
- `dig.know`: **66** distinct turn ids in 14d. Opens of pages cannot be counted yet (`memory_page_read` missing).

Referent ledger size (all time): **2,260** rows, **665** distinct keys.

### Dead concept pile (what Phase 2 replaces)

| Store | Distinct ids | Notes |
|---|---|---|
| `self_concept_history` non-`page:` | **3,687** | `self_atlas_cluster` 3,557; `curiosity_self_inquiry` 121; `layer3_reflect` 9 |
| Falkor `orion_worldview` `Concept` nodes | **119** | Curiosity coined concepts; reuse fix still a one-file prompt change |
| World-pulse entities / article clusters | 1,510 / 3,616 | Separate news layer; salience re-rank is Phase 2b in the parent spec |

The 2026-11-13 design's "~6.5k news concepts at flat salience 0.5" figure is **UNVERIFIED today** as a single live census (the stores above sum differently). The failure mode still holds: large concept sets with no turn-open proof.

### Parent-spec birth rule (reconciled)

- **Original Phase 2 (2026-11-13):** birth from repeated links to missing pages, and from splits. Survive by opens.
- **Recall rev 2 (2026-11-16):** the mention-ledger bullet is **SUPERSEDED**. Births come from **read demand** (served or opened in ≥3 Juniper turns within 14 days). Splits and curiosity reuse stay. `memory_page_mention` dropped.
- **Issue #3689 (2026-11-18, open):** births are a selection step at the start of `core_page_fold` (same lease, same cite validator). Archive is a daily deterministic pass. `memory_page_read` logs `dig page` opens.

This Phase 2 design follows Recall rev 2 + issue #3689 as the **primary** birth path, keeps **splits**, and treats **missing-page wiki links** as a **second birth channel** that needs the fold to emit links first.

## Missing questions

Decisions for Juniper (plain English, one recommendation each):

1. **Who counts as a turn for birth and survival?** (issue #3589, still `needs-juniper`)
   - Rec: only Hub turns that join `cockpit_turn_sighting`. AI Town (`chat_quick`) is logged apart and never births or keeps a page.

2. **What is the first birth signal?**
   - Rec: **read-demand on referents** first (181 candidates live). Do **not** wait on wiki links; they are currently zero. Add wiki-link birth only after the fold is taught to emit `[[slug]]`.

3. **How many new concept pages may birth per night?**
   - Rec: **1** until the first live open is proven, then raise to **3**. Caps GPU and review load.

4. **Which referents are blocked from birth?**
   - Rec: block `person:juniper`, `person:orion`, any key already covered by a core page, keys with fewer than **2** distinct source memories, and a small denylist of meta/status prefixes (`concept:grounding-status`, `concept:reading-status`, `concept:meta-discussion`, and similar). Revisit the denylist from a weekly dry-run report, not from vibes.

5. **Do served memories count as survival, or only explicit `dig page` opens?**
   - Rec: **birth** from serves + opens (Recall rev 2). **Archive survival** from **explicit opens only** (`memory_page_read`), so a page that is never deliberately opened dies even if its old episode rows keep getting recalled. That is the use-dependent test.

6. **When may the dead concept writers be killed?**
   - Rec: after two weeks with `dig page`/`dig know` live, any source with **zero** lookups goes on the retirement list (parent acceptance check 8). Kill means kill: stop the producer, do not leave a partial exclusion.

7. **Veto / review scope for concept pages** (ties to issue #4145, issue #3749)
   - Rec: same Hub veto and review tools as core pages. Orion may flag a sentence about themselves only on `page:origin` and on `page:concept:*` pages that are about Orion, as a review mark, not a silent rewrite.

## Proposed schema / API changes

### Tables

1. **`memory_page_read`** (new; Phase 2 blocker)

   | Column | Type | Notes |
   |---|---|---|
   | `read_id` | text PK | uuid |
   | `concept_id` | text | e.g. `page:concept:local-ai-hardware` |
   | `version` | int | version opened; null for `dig know` |
   | `turn_id` | text | caller's turn / correlation id |
   | `read_at` | timestamptz | |
   | `source_kind` | text | `dig.page` \| `dig.pages` \| `dig.know` \| `prompt_slot` (core only) |
   | `ref_id` | text null | for `dig.know`, the looked-up ref if any |

   Indexes: `(concept_id, read_at)`, `(turn_id)`, `(source_kind, read_at)`.
   Grant: `orion_readonly` SELECT (hand-applied GRANT, same pattern as the guard grant).

2. **Archive marker** (pick one; recommendation below)

   - Rec: small table `memory_page_status(concept_id PK, status text, archived_at timestamptz null, restored_at timestamptz null)`.
   - Status values: `active` \| `archived`. Core pages (`page:juniper|origin|lately|anchor`) are never archived.
   - Alternative (rejected): a new `self_concept_history` version with empty content. That pollutes the version chain the Hub diff shows.

3. **No `memory_page_mention`.** Still dropped (Recall rev 2).

4. **`self_concept_history`:** no column change. New ids use prefix `page:concept:<slug>`. `produced_by` stays `core_page_fold` for fold-born pages; splits use the same.

### APIs / commands

- `python -P -m orion.dig page <slug>` — print one page (active only) and insert `memory_page_read`.
- `python -P -m orion.dig pages` — one-line title index of active non-core pages (and core), no full text; optionally log `dig.pages`.
- Birth dry-run / apply: selection function inside `core_page_fold` (issue #3689), env `MEMORY_PAGE_BIRTH_APPLY` default **false** until the first dry-run report is reviewed (same spirit as `MEMORY_SUPERSEDE_APPLY`; do not turn apply on without Juniper).
- Archive cron: deterministic SQL/Python daily pass; no LLM; no GPU lease.
- Fold prompt change (separate small patch): allow and prefer `[[slug]]` links to related pages/referents so the missing-link channel can turn on later.

### Contracts

- Additive migration only (post-pull allowlist shape).
- No new bus channel required for v1. Opens are Postgres writes from dig / fold.
- If a turn-effect trace is wanted later, emit through the experience contract then — not in the first patch.

### Metric gate (before wiring birth counts into any other model)

1. Provenance: birth score = `count(distinct turn_id)` from the join documented in issue #3589 + `memory_page_read`.
2. Independence: not a transform of page length or fold success.
3. Theory: use-dependent retention (parent spec).
4. Live sanity: the 14d proxy above already moves (181 keys ≥3); re-check after denylist that the candidate set is not dominated by one meta key.
5. Existing mechanism: `episode_memory_referent` + `recall_telemetry` + proposed `memory_page_read`.
6. Reversible: apply flag off leaves only dry-run logs; archive is restorable by open.

## Files likely to touch

First implementation patches (not this design PR):

- `services/orion-sql-db/` — migration for `memory_page_read`, `memory_page_status`; grant SQL sibling.
- `orion/dig/` — `page.py`, `pages` wiring in `__main__.py`; write path for `memory_page_read`.
- `orion/dig/know.py` — also log to `memory_page_read` (source_kind `dig.know`) so one ledger holds every trial.
- `services/orion-durable-runs/app/core_page_fold.py` — birth selection step (dry-run first).
- `orion/memory/pages/` — concept-page fold spec (sources from referent's memories), split helper, link extractor.
- `orion/memory/pages/page_view.py` / Hub routes — show `page:concept:*` in the existing page card.
- `orion/curiosity/kickoff_prompt.py` — MATCH-before-CREATE Concept reuse (can ship any time; independent).
- Tests under `orion/memory/pages/tests/`, `orion/dig/tests/`, `services/orion-durable-runs/tests/`.
- Docs: this file + a short status note in the parent spec.

## Non-goals

- No Graphiti. Tried twice; NO-GO (parent Recall rev 2).
- No new memory service, vector store, or concept taxonomy.
- No turning on `MEMORY_SUPERSEDE_APPLY` (waits on issue #4147 / Juniper).
- No external LLM for memory pipelines. Local models only.
- No deploy from this design PR. Tell Juniper before any later deploy.
- No personality rev 4 changes (PR #3298 owns choice-based growth).
- No rewriting core pages into concept pages. Core pages stay hand-scheduled folds.
- No AI Town birth or archive credit (issue #3589).
- No bulk backfill that births all 181 candidates on day one.

## Acceptance checks

Gate tests (deterministic):

1. Fixture: 3 Juniper turns serving memories that share referent `concept:example` → dry-run birth lists it; 2 turns → not listed; AI Town-only serves → not listed.
2. `dig page` writes exactly one `memory_page_read` row with that turn id and version.
3. Archive pass marks a non-core page archived after 30 days with no `memory_page_read`; a new open restores `active`.
4. Core pages never appear in archive candidates.
5. Split: a page over `WORD_CAP` two nights running produces a child `page:concept:*` and a `[[slug]]` left on the parent (unit test with fixtures; may wait until link emission ships).

Live (after apply is on, ids/counts only in public notes):

6. Within two weeks: ≥1 `page:concept:*` born from the read-demand rule; ≥1 opened by ≥3 distinct Juniper turns (`memory_page_read`).
7. Curiosity Concepts with ≥2 links rises from the prior baseline once reuse is fixed (parent check 7; re-measure on `orion_worldview`, live count today **119** Concepts).
8. `dig know` and `dig page` each show nonzero lookup counts; any source at zero after a fair trial goes on the retirement list.
9. Wiki-link birth (optional channel): after fold emits links, ≥1 missing slug with ≥3 distinct source pages births a page — or the channel stays off with a written reason if links remain zero.

## Recommended next patch

**Patch 2.0 — ledger and reader only (no births written).**

1. Migration: `memory_page_read` + `memory_page_status`.
2. `orion.dig page` / `pages` that read `self_concept_history` and log opens.
3. `dig know` also writes `memory_page_read`.
4. Dry-run birth reporter (SQL or a durable-runs tick flag) that prints **counts and referent ids only** for keys that clear the ≥3-turn / denylist rules. `MEMORY_PAGE_BIRTH_APPLY=false`.
5. Tests for (1)–(4). Grant script for `orion_readonly`.
6. Close the design loop on issue #3689 by pointing at this doc; keep issue #3589 open until Juniper answers.

**Then, in order:**

- **2.1** Birth apply for **one** page/night behind the flag, same cite validator as core pages.
- **2.2** Archive daily pass.
- **2.3** Fold prompt: emit `[[slug]]` links; missing-link birth channel.
- **2.4** Splits when a page hits the cap two nights running (live pages are already near the 350-word cap: juniper 331, lately 336).
- **2.5** Curiosity Concept reuse prompt fix.
- **2.6** News-concept salience from readings (Phase 2b); retire flat producers that fail the lookup trial.

## Live evidence appendix (2026-12-06, read-only)

Queries ran via `docker exec orion-athena-sql-db psql -U postgres -d conjourney`. Counts only.

```text
page ids: page:anchor, page:juniper, page:lately, page:origin
self_concept_history page rows: 50
memory_page_read exists: false
wiki [[links]] on latest pages: 0
episode_memory_referent: 2260 rows, 665 distinct keys
Juniper turns with episode serve (14d): 3198
referents with ≥3 turns (14d): 181 (178 excluding person:juniper/orion)
dig.know rows (14d): 100 (68 corr_id; 66 join to cockpit_turn_sighting)
non-page self_concept_history distinct ids: 3687
orion_worldview Concept nodes: 119
```

## Pointer

Parent spec Phase 2 sections remain historical. Where they conflict, this document + Recall rev 2 + issue #3689 win for implementation.
