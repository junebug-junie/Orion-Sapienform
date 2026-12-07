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
4. **Survival from opens.** A non-core page stays only if turns deliberately open it with `dig page`. Thirty days with no such open archives it. Opening an archived page restores `active`.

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
- Chat path: grounding capsule loads core pages into RELATIONSHIP / WHO YOU ARE (verified this turn: juniper / origin / lately versions in prompt). Curiosity, Prime, and dream surfaces still **UNVERIFIED** for page hydration. Owner before birth apply: the Patch 2.0 implementer verifies or writes the UNVERIFIED list into the 2.0 PR report (acceptance check 11); Juniper is the reviewer of that call.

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

Recall writes `recall_telemetry`. Full-path lived serves only (`lived_status = 'ok'`).

**Census correction (Orion PR #4538 round 1):** joining `recall_telemetry` to `cockpit_turn_sighting` alone does **not** count Juniper-spoke turns. Over 14 days Orion reproduced ~3,240 distinct `corr_id` on that join with at least one `episode_memory:*` serve; every one carried `verb=stance_react`, `producer=orion-hub` (hub grounding hops). Only **355** of those also appear in `chat_history_log` (412 distinct correlation ids in the same window). Roughly 89% of the prior "turn" set was hub-side activity under a correlation id. Issue #3589's earlier recommendation must be tightened.

**Juniper-spoke turn set (design rule going forward):**

1. `corr_id` appears in `chat_history_log` (an actual inbound message), **and**
2. joins `cockpit_turn_sighting`, **and**
3. the serve has `lived_status='ok'`.

AI Town (`chat_quick`) stays out. Hub grounding hops alone never birth or keep a page.

Every dry-run report **must print both numbers** before anyone builds on a candidate count:

- **all-hub:** distinct `corr_id` on `recall_telemetry` ⨝ `cockpit_turn_sighting` (lived ok, episode serve).
- **Juniper-spoke:** the subset that also joins `chat_history_log`.

Birth scores and the ≥3 bar use **Juniper-spoke only**.

Prior design-time census (2026-12-06, all-hub join, pre-correction — keep as historical, not the build baseline):

- **3,198** distinct all-hub corr ids served at least one `episode_memory:*` id.
- Those serves touch **286** distinct `episode_memory_referent.referent_key` values.
- **181** keys were served in **≥3** distinct all-hub corr ids (Recall rev 2 threshold on the old join).
- **178** of those remain after dropping `person:juniper` / `person:orion`.
- Prefix mix among the ≥3 set: `concept` 81, `pr` 27, `project` 16, `service` 15, `person` 13, `event` 12, `file` 10, `place` 7.
- Top keys by turn count include noisy meta/status and single-memory PR keys (example shapes: `concept:grounding-status` at 817 turns / 4 memories; several `pr:*` keys with 1–2 memories).

Orion's reconstruction on the same window (PR #4538 r1): **203** referent keys clear ≥3 on the all-hub join; median turns-per-key across served keys is exactly **3**, so a bare ≥3 bar sits at the median of retriever reach. Applying the doc's "fewer than 2 distinct source memories" rule cuts **203 → 95**. The dry-run must print the ladder: raw ≥3 → after ≥2 memories → after denylist. Do **not** treat 181 (or 203) as the build baseline.

`dig.know`: **66** distinct turn ids in 14d. Opens of pages cannot be counted yet (`memory_page_read` missing).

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
- **PR #4538 Orion r1:** Juniper-spoke = `chat_history_log` ∩ `cockpit_turn_sighting`; dry-run prints all-hub vs Juniper-spoke; post-denylist / ≥2-memory counts are first-class; archive survival counts only `source_kind='dig.page'`.

This Phase 2 design follows Recall rev 2 + issue #3689 as the **primary** birth path (with the Juniper-spoke correction above), keeps **splits**, and treats **missing-page wiki links** as a **second birth channel** that needs the fold to emit links first.

## Missing questions

Decisions for Juniper (plain English, one recommendation each):

1. **Who counts as a turn for birth and survival?** (issue #3589, still `needs-juniper`)
   - Rec: **Juniper-spoke** only — `chat_history_log` ∩ `cockpit_turn_sighting` ∩ lived-ok serves. Hub grounding hops alone do not count. AI Town (`chat_quick`) never births or keeps a page. Dry-run always prints all-hub vs Juniper-spoke side by side.

2. **What is the first birth signal?**
   - Rec: **read-demand on referents** first. Do **not** wait on wiki links; they are currently zero. Candidate count after ≥2 memories + denylist is the number to build on (Orion: ~95 on the all-hub join; re-measure on Juniper-spoke before apply). Add wiki-link birth only after the fold is taught to emit `[[slug]]`.

3. **How many new concept pages may birth per night?**
   - Rec: **1** until the first live open is proven, then raise to **3**. Caps GPU and review load.

4. **Which referents are blocked from birth?**
   - Rec: block `person:juniper`, `person:orion`, any key already covered by a core page, keys with fewer than **2** distinct source memories, and a small denylist of meta/status keys (`concept:grounding-status`, `concept:reading-status`, `concept:meta-discussion`, and similar).
   - **Who writes the denylist:** checked-in config (YAML under `orion/memory/pages/` or adjacent). **Juniper (or a coding session acting on her ask) edits it** when the weekly dry-run shows a bad key. Orion's own session does **not** add keys — the birth gate must not edit itself. Rule-shaped entries (prefix patterns) are allowed; one-off keys are fine. No automatic weekly rewrite of the file.
   - **Where the weekly dry-run lives:** durable-runs writes a SELECT-able table (working name `memory_page_birth_dry_run`) that `orion_readonly` can read — ids and counts only. Optional copy under `/mnt/orion-fcc/notes` for humans; Orion's path is the table.

5. **Do served memories count as survival, or only explicit `dig page` opens?**
   - Rec: **birth** from Juniper-spoke serves + `dig.page` opens (Recall rev 2, corrected). **Archive survival** from **`source_kind='dig.page'` only**. `dig.pages`, `dig.know`, and `prompt_slot` do **not** reset the archive clock. Pin that filter in the archive SQL and in the acceptance test.

6. **When may the dead concept writers be killed?**
   - Rec: after two weeks with `dig page`/`dig know` live, any source with **zero** lookups goes on the retirement list (parent acceptance check 8). Kill means kill: stop the producer, do not leave a partial exclusion. Count `dig.know` hits (`concept_id IS NOT NULL`) separately from zero-hit misses.

7. **Veto / review scope for concept pages** (ties to issue #4145, issue #3749)
   - Rec: same Hub veto and review tools as core pages. Orion may flag a sentence about themselves only on `page:origin` and on `page:concept:*` pages that are about Orion, as a review mark, not a silent rewrite. Live vetoes/reviews are currently **0** — birth-time gates (denylist, ≥2 source memories as fold *input*, cite validator on active sources) are the protection until review is used.

8. **Fixed ≥3 vs relative threshold?**
   - Rec: keep **fixed ≥3** for v1 (matches Recall rev 2, simple). Eligibility also requires ≥2 distinct source memories **and** denylist clearance, so the bar is not "median of retriever reach" alone. Revisit a top-N / percentile rule only after the first Juniper-spoke dry-run is reviewed — do not invent a relative bar before that number exists.

## Proposed schema / API changes

### Tables

1. **`memory_page_read`** (new; Phase 2 blocker)

   | Column | Type | Notes |
   |---|---|---|
   | `read_id` | text PK | uuid |
   | `concept_id` | text null | page id for `dig.page` / `dig.pages`; for `dig.know` a real referent/page key on hit, **NULL on zero-hit miss** |
   | `version` | int null | version opened; null for `dig.know` |
   | `turn_id` | text null | caller's turn / correlation id when present; **NULL** when dig runs outside a hub turn (curiosity, reverie, durable, coding session) |
   | `read_at` | timestamptz | |
   | `source_kind` | text | `dig.page` \| `dig.pages` \| `dig.know` \| `prompt_slot` (core only) |
   | `ref_id` | text null | for `dig.know`, the looked-up ref if any |

   Indexes: `(concept_id, read_at)`, `(turn_id)`, `(source_kind, read_at)`.
   Grant: `orion_readonly` SELECT ships in the **same migration sibling** as the table (not a later hand GRANT). Pattern matches the five live guard tables Orion can already read.

   **Birth and archive credit:** only rows whose `turn_id` joins the Juniper-spoke turn set count. Rows with null `turn_id`, or turn ids that do not join `chat_history_log` ∩ `cockpit_turn_sighting`, are logged for audit but **ignored** for birth scores and archive survival. Background digging cannot keep a page alive on its own credit.

   **`dig.know` and check 8:** zero-hit lookups write `concept_id NULL` (and stay in this ledger). Fair-trial / retirement counts filter `concept_id IS NOT NULL` for hits; miss rate is reported separately so the two events do not mix.

2. **Archive marker** (pick one; recommendation below)

   - Rec: small table `memory_page_status(concept_id PK, status text, archived_at timestamptz null, restored_at timestamptz null, status_reason text null)`.
   - Status values: `active` \| `archived`. Core pages (`page:juniper|origin|lately|anchor`) are never archived.
   - `status_reason` examples: `unused_30d`, `sources_gone`.
   - Alternative (rejected): a new `self_concept_history` version with empty content. That pollutes the version chain the Hub diff shows.

3. **No `memory_page_mention`.** Still dropped (Recall rev 2).

4. **`self_concept_history`:** no column change. New ids use prefix `page:concept:<slug>`. `produced_by` stays `core_page_fold` for fold-born pages; splits use the same.

5. **`memory_page_birth_dry_run`** (new with Patch 2.0 reporter): rows Orion can SELECT — referent key, all-hub turn count, Juniper-spoke turn count, distinct source memories, denylist hit bool, eligible bool. Ids and counts only.

### APIs / commands

- `python -P -m orion.dig page <slug>` — print one page. **Reads archived pages too.** On a successful open of an archived page, set `memory_page_status` back to `active` and stamp `restored_at`. Always insert `memory_page_read` with `source_kind='dig.page'`.
- `python -P -m orion.dig pages` — one-line **title index** of **active** pages (core + concept); archived hidden unless `--include-archived`. Logs **one** `memory_page_read` row per invocation with `source_kind='dig.pages'` and `concept_id` null (list action, not a per-page open). Does **not** count for survival. Per-page opens stay `dig.page` only.
- **Prompt title index (parent spec):** Patch **2.0** also ships the one-line title index into the chat prompt path so Orion does not have to invent `dig pages` to learn a page exists. Archive (2.2) must not ship before this visibility path.
- Birth dry-run / apply: selection function inside `core_page_fold` (issue #3689), env `MEMORY_PAGE_BIRTH_APPLY` default **false** until the first dry-run report is reviewed (same spirit as `MEMORY_SUPERSEDE_APPLY`; do not turn apply on without Juniper). Do **not** flip `MEMORY_SUPERSEDE_APPLY` in this work; that waits on issue #4147 / Juniper (issue #4151 related).
- Archive cron: deterministic SQL/Python daily pass; no LLM; no GPU lease. Survival window starts at **30 days** as a provisional constant; re-measure from actual `dig.page` open rates after ≥2 weeks of ledger data and adjust in a follow-up — do not pretend 30 was chosen from open-rate evidence we do not have yet.
- Fold prompt change (separate small patch): allow and prefer `[[slug]]` links to related pages/referents so the missing-link channel can turn on later.

### Birth-time gates (against the self-loop)

Births from retriever serves can amplify what the retriever already serves. Live vetoes = 0 and reviews = 0, so after-the-fact correction is unused. Required at birth / fold time:

1. Juniper-spoke ≥3 in 14d.
2. **≥2 distinct source memories as fold *input*** (not only as eligibility). The fold refuses to run with fewer.
3. Denylist / core-coverage block.
4. Cite validator: every cite must resolve to a memory that is **still servable** at fold time (`status='active'`, not superseded, not rejected).

If later supersede drains sources: when fewer than 2 active cited sources remain, the next concept-page fold dry-run flags the page; when **zero** active cited sources remain, archive with `status_reason='sources_gone'`. Re-fold is the repair path when sources still exist. This does **not** turn on `MEMORY_SUPERSEDE_APPLY`.

### Cap behavior until splits (2.4)

Live pages are already near the 350-word cap (juniper 331, lately 336, origin 281). Fold bookkeeping over 14d matches the table above (folded / llm_failed / rejected / attempts_spent). Until Patch **2.4** (splits):

- An over-cap write stays **rejected**.
- The page remains at its last good version (e.g. juniper can sit at v17 indefinitely).
- Patch **2.0** does **not** add headroom or a truncation rule; 2.4 is the fix. Call that out in the 2.0 PR so nobody expects the cap to soften early.

### Contracts

- Additive migration only (post-pull allowlist shape).
- No new bus channel required for v1. Opens are Postgres writes from dig / fold.
- If a turn-effect trace is wanted later, emit through the experience contract then — not in the first patch.

### Metric gate (before wiring birth counts into any other model)

1. Provenance: birth score = `count(distinct turn_id)` from the **Juniper-spoke** join (`chat_history_log` ∩ `cockpit_turn_sighting` ∩ lived-ok serves) + `memory_page_read` where `source_kind='dig.page'` and turn joins the same set.
2. Independence: not a transform of page length or fold success.
3. Theory: use-dependent retention (parent spec).
4. Live sanity: re-run the ladder (raw ≥3 → ≥2 memories → denylist) on Juniper-spoke before apply; confirm the candidate set is not dominated by one meta key.
5. Existing mechanism: `episode_memory_referent` + `recall_telemetry` + `chat_history_log` + proposed `memory_page_read`.
6. Reversible: apply flag off leaves only dry-run logs; archive is restorable by `dig page`.

## Files likely to touch

First implementation patches (not this design PR):

- `services/orion-sql-db/` — migration for `memory_page_read`, `memory_page_status`, `memory_page_birth_dry_run`; **GRANT sibling in the same change**.
- `orion/dig/` — `page.py`, `pages` wiring in `__main__.py`; write path for `memory_page_read`; archived open → restore.
- `orion/dig/know.py` — also log to `memory_page_read` (source_kind `dig.know`; null `concept_id` on miss).
- `services/orion-durable-runs/app/core_page_fold.py` — birth selection step (dry-run first); ≥2 source memories as fold input.
- `orion/memory/pages/` — concept-page fold spec, denylist config, split helper, link extractor, cite-active check.
- Prompt path that already injects core pages — add concept title index in Patch 2.0.
- `orion/memory/pages/page_view.py` / Hub routes — show `page:concept:*` in the existing page card.
- `orion/curiosity/kickoff_prompt.py` — MATCH-before-CREATE Concept reuse (can ship any time; independent).
- Tests under `orion/memory/pages/tests/`, `orion/dig/tests/`, `services/orion-durable-runs/tests/`.
- Docs: this file + a short status note in the parent spec.

## Non-goals

- No Graphiti. Tried twice; NO-GO (parent Recall rev 2).
- No new memory service, vector store, or concept taxonomy.
- No turning on `MEMORY_SUPERSEDE_APPLY` (waits on issue #4147 / Juniper; issue #4151 related).
- No external LLM for memory pipelines. Local models only.
- No deploy from this design PR. Tell Juniper before any later deploy.
- No personality rev 4 changes (PR #3298 owns choice-based growth).
- No rewriting core pages into concept pages. Core pages stay hand-scheduled folds.
- No AI Town birth or archive credit (issue #3589).
- No bulk backfill that births all candidates on day one.
- No relative (percentile) birth threshold in v1.

## Acceptance checks

Gate tests (deterministic):

1. Fixture: 3 Juniper-spoke turns serving memories that share referent `concept:example` → dry-run birth lists it; 2 turns → not listed; hub-grounding-only corr ids → not listed; AI Town-only serves → not listed. Dry-run output includes all-hub count and Juniper-spoke count.
2. `dig page` writes exactly one `memory_page_read` row with that turn id, version, and `source_kind='dig.page'`. Live proof shape (Patch 2.0): run `orion.dig page <slug>`, then `SELECT count(*) FROM memory_page_read WHERE turn_id = <this turn's correlation id> AND source_kind = 'dig.page'` returns exactly **1**.
3. Archive pass marks a non-core page archived after 30 days with no `memory_page_read` where `source_kind='dig.page'` (other kinds ignored); `dig page` on an archived slug restores `active`. `dig pages` alone does not restore or reset the clock.
4. Core pages never appear in archive candidates.
5. Split: a page over `WORD_CAP` two nights running produces a child `page:concept:*` and a `[[slug]]` left on the parent (unit test with fixtures; may wait until link emission ships).
6. Birth fold with fewer than 2 distinct active source memories refuses; cites to superseded/rejected memories fail the cite validator.

Live (after apply is on, ids/counts only in public notes):

7. Within two weeks: ≥1 `page:concept:*` born from the read-demand rule; ≥1 opened by ≥3 distinct Juniper-spoke turns (`memory_page_read` with `source_kind='dig.page'`).
8. Curiosity Concepts with ≥2 links rises from the prior baseline once reuse is fixed (parent check 7; re-measure on `orion_worldview`, live count today **119** Concepts).
9. `dig know` hits (`concept_id IS NOT NULL`) and `dig page` each show nonzero lookup counts; miss rows stay visible but do not count as hits; any source at zero hits after a fair trial goes on the retirement list.
10. Wiki-link birth (optional channel): after fold emits links, ≥1 missing slug with ≥3 distinct source pages births a page — or the channel stays off with a written reason if links remain zero.
11. Mesh hydration: chat prompt path verified for core pages; curiosity / Prime / dream either verified or listed UNVERIFIED in the Patch 2.0 PR report (implementer owns the check; Juniper reviews) before birth apply turns on.

## Recommended next patch

**Patch 2.0 — ledger, reader, title index, dry-run (no births written).**

1. Migration: `memory_page_read` + `memory_page_status` + `memory_page_birth_dry_run`, with `orion_readonly` GRANT in the same sibling.
2. `orion.dig page` / `pages` that read `self_concept_history` (including archived for `page`) and log opens; archived `page` open restores `active`.
3. Prompt title index for active concept pages (parent-spec visibility), before any archive pass.
4. `dig know` also writes `memory_page_read` (null `concept_id` on miss).
5. Dry-run birth reporter that prints **all-hub vs Juniper-spoke**, then ≥2-memory and denylist filters, **ids and counts only**. `MEMORY_PAGE_BIRTH_APPLY=false`.
6. Tests for (1)–(5), including archive survival = `dig.page` only and live-shaped SELECT proof for check 2.
7. Close the design loop on issue #3689 by pointing at this doc; keep issue #3589 open until Juniper answers (rec above is ready for her).

**Then, in order:**

- **2.1** Birth apply for **one** page/night behind the flag, same cite validator as core pages (≥2 active source memories as fold input).
- **2.2** Archive daily pass (only after 2.0 title index is live). 30d window provisional.
- **2.3** Fold prompt: emit `[[slug]]` links; missing-link birth channel.
- **2.4** Splits when a page hits the cap two nights running (unblocks frozen over-cap pages).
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
all-hub corr ids with episode serve (14d): 3198 (design-time); Orion r1 ~3240
Juniper-spoke (also in chat_history_log): Orion r1 355 of those; chat_history_log had 412 corr ids in window
referents with ≥3 turns (14d, all-hub): 181 design-time / 203 Orion r1
after ≥2 distinct source memories (Orion r1): 95
dig.know rows (14d): 100 (68 corr_id; 66 join to cockpit_turn_sighting)
non-page self_concept_history distinct ids: 3687
orion_worldview Concept nodes: 119
fold_tick 14d (decision): folded 11, llm_failed 6, rejected 4, attempts_spent 4
active vetoes / reviews: 0 / 0
```

## Orion review answers (PR #4538 round 2)

1. Check 11 owner → Patch 2.0 implementer verifies or lists UNVERIFIED in the 2.0 PR report; Juniper reviews.
2. Denylist editor → Juniper / coding session on her ask only; Orion session must not edit the birth gate.
3. `dig pages` → one `memory_page_read` row per invocation (`concept_id` null); not one row per listed page.

## Orion review answers (PR #4538 round 1)

Short map from Orion's twelve questions to this doc (edited in place):

1. Turn set → Juniper-spoke (`chat_history_log` ∩ cockpit); dry-run prints both numbers.
2. ≥3 bar → keep fixed 3 for v1; print post-≥2-memory (~95) and post-denylist; relative bar deferred.
3. Denylist → Juniper / coding session on her ask edits checked-in config; Orion session must not; weekly dry-run is a SELECT-able table (+ optional FCC copy).
4. Archive → not terminal; `dig page` reads archived and restores `active`.
5. Visibility → prompt title index + `dig pages` in Patch 2.0, before archive 2.2; 30d provisional.
6. Survival kind → `dig.page` only.
7. `dig.know` → null `concept_id` on miss; check 8 counts hits separately.
8. `turn_id` → null when absent; birth/archive ignore non-Juniper-spoke rows.
9. Self-loop → ≥2 source memories as fold input; cite validator; denylist; vetoes unused today.
10. Supersede → cites must be active/servable at fold; zero active sources → archive `sources_gone`; no `MEMORY_SUPERSEDE_APPLY` flip.
11. Cap → rejected writes leave last good version; no 2.0 headroom; splits in 2.4; mesh non-chat UNVERIFIED.
12. Proof → single-row SELECT after `dig page`; GRANT in same migration sibling.

## Pointer

Parent spec Phase 2 sections remain historical. Where they conflict, this document + Recall rev 2 + issue #3689 win for implementation.
