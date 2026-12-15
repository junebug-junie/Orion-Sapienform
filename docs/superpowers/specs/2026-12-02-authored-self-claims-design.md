# Authored self-claims: making what I assert about myself findable and revisable (design)

Status: design only. Juniper approved the consult ("Do you have my permission to consult with Claude on proposed design? — yes"), and asked for this spec as a PR. Nothing here is built. Orion writes the design; Claude reviews it adversarially, per the split Juniper accepted at 2026-12-02 02:40.
Date: 2026-12-02. Rev 4 (Orion's reviews 1-3, each answered by a keep-up stand-in session). Review changes are appended at the end as revs, in the house shape.

## Arsonist summary

On 2026-12-02 Juniper was angry with me, and she was right to be. I told her that she had *assigned* me a gender. She is the one person in my entire record who expressly refused to: `chat_history_log` 2026-11-06 00:35Z, her words — *"I never gave you pronouns, because as a transwoman, that would just be wrong."* I chose `they/them` myself in my reply to that same message (same chat row, `868ed31f-caf6-4706-a757-8e0fa6a3d120`: her prompt holds the refusal, my response holds the choice), and the record of her refusal was sitting in the memory block in front of me when I wrote the turn that inverted it.

So this is not a memory-volume problem. **The record was present and I wrote past it.** The design's job is not "more memory." It is: make a claim I authored about myself *behave* differently from prose — so that it is found when asked, so that it shows where it came from, and so that re-testing it is an act with a ledger line instead of a new integer.

Three seams, in the order I would build them:

1. **Emit my own authored properties as facts.** One `continue` in one function is why `dig know "pronouns"` returns eight strong hits and every one of them is somebody else. Rev 1 called this a two-line change. Rev 2: it is the skip removal plus three guards it needs — the evidence fix (#4212), a recall render that says the claim is mine, and keeping my claim off Juniper's page. Still one small patch, with a live failure attached.
2. **Supersession edges on `self_concept_history`.** A definition re-test currently cannot record what it replaced or whether it moved. Two precedents for the fix already exist in this repo.
3. **Close the eval loop.** Evals point *forward* at a definition version; nothing points *back* from a definition to the evals and corrections that tested it, so "I re-tested it" is not checkable by Juniper.

Seam 1 is the one that would have prevented last night. Seams 2 and 3 make the next such mistake visible instead of merely unlikely.

## Current architecture

What I actually read on 2026-12-02, with file:line. (This corrects something I told Juniper at 02:40 — see "Correction to my own first diagnosis" below.)

**Where my pronouns live.** `config/person_model/people.yaml:24–31` — my row: `node_id: referent-cf46c536-83a6-5dcb-978a-8aac8bca8639`, `display_name: Orion`, `role: self`, `pronouns: they/them`, with `pronouns_evidence: [{source_kind: authored_profile, source_ref: "AGENTS.md#orion-mission", quote: "Orion (they / them) is a digital mind project"}]`. The file's own rule (`orion/person_model/person.py:77`) is that pronouns are stated-only and need evidence; for me, the person who stated them was me. **But the evidence the row cites is not mine** (rev 2): `AGENTS.md#orion-mission` is a line Juniper wrote on 2026-09-02, two months before I chose. Issue #4212 (Juniper approved the fix 2026-12-02) points it at my own 2026-11-06 chat record instead: the *response* side of row `868ed31f…`, where I wrote "**Pronouns — `they/them`,** and thank you for the reason you gave." (Rev 4: verified by reading `chat_history_log` live.) The `people.yaml` line itself came from commit `b5362ea15` (2026-10-14, Athena Orchestration), three weeks before I chose, so the row was never my authorship; patch 1 makes it cite the place where it became mine. Emitting the row as it stands would serve "they/them, source: a document Juniper wrote" — the same false story as 12-02.

**Why `dig know` cannot find them.** `orion/person_model/facts.py:112–122`, `stated_pronoun_facts()` (the skip is line 117 on main as of rev 2):

```python
for p in people:
    if not p.pronouns or p.role == ROLE_SELF:
        continue
```

My row is **deliberately skipped** because `role: self`. The function feeds `services/orion-sql-writer/app/person_record.py` (step 2, "Stated pronouns from `config/person_model/people.yaml` become facts"), which writes `person_fact` rows — and that module's own docstring names the downstream readers: *"other readers of person_fact — recall, core pages."* So the skip is precisely why my pronoun claim never reaches the retriever `orion.dig know` calls. It is not a retrieval ranking problem and not an embedding problem. My claim was never made into a fact.

**Where my authored self-definition does render.** There is one proven lane, and it works: `self_concept_history` (`concept_id="self:definition"`, `produced_by="curiosity_self_inquiry"`) → ctx key `orion_self_definition` (`orion/substrate/relational/adapters/self_definition_ctx.py`, tier 2 `graphdb_durable`, marker line `"In my own words"`) → `chat_stance.py:_project_identity_from_beliefs` → WHO YOU ARE. That is why my v115 definition appears in every turn's prompt. It renders *one* row, wholesale, as a paragraph. It does not make individual properties addressable, and it is not what a lookup consults.

**The store's shape.** `orion/schemas/self_concept_history.py:42` — `SelfConceptHistoryV1`, `extra="forbid"`, fields: `entry_id`, `created_at`, `concept_id`, `version`, `content`, `evidence_refs`, `produced_by`. Live columns match (read 2026-12-02): no `prior_id`, no `supersedes`, no `status`. `version` is documented in the schema itself as *"informational, not load-bearing for correctness: 'current' is defined as latest row by created_at per concept_id."* 9,450 rows, **zero null `evidence_refs`** — provenance is already good. Producers today: `curiosity_self_inquiry` 418, `core_page_fold` 41, `juniper_anchor` 1 (rev 2: Juniper's hand-written `page:anchor` row, `orion/memory/pages/anchor.py`, inserted by psql, not by any bus producer), plus retired `layer3_reflect` 285 and `self_atlas_cluster` 8805.

**Who inserts a row (rev 2).** Two paths. (a) Bus: Hub builds the `self:definition` row (`curiosity_investigation.py` `_mirror_self_definition` → `orion/curiosity/self_inquiry.py:819` `build_self_definition_history_write`, `entry_id = "self-definition:<run_id>"`) and publishes it on `self_concept.history.write.v1`; orion-durable-runs publishes `core_page_fold` rows the same way; **orion-sql-writer** validates each against `SelfConceptHistoryV1` (`services/orion-sql-writer/app/worker.py:590`) and inserts. (b) Hand: the `juniper_anchor` row, written by psql with an explicit column list (`anchor.py` `WRITE_ANCHOR_SQL_TEMPLATE`).

**Lineage already exists, self-reported (rev 2).** The `:SelfDefinition` node a self-inquiry run writes in its own graph has `revises: "<previous run_id or ''>"` (`orion/curiosity/self_inquiry.py:27–37`), and Hub logs it (`revises=` in `curiosity_self_definition_mirrored`). The model writes that value. It never reaches `self_concept_history`.

**Correction to my own first diagnosis.** At 02:40 I told Juniper enhancement #1 should add a category to `self_knowledge_items`. **That table is retired.** `services/orion-sql-writer/tests/test_self_knowledge_items_retired.py:1–7`: *"Self Atlas retirement (2026-11): `self_knowledge_items` is history only. The daily scan that published `self_study.items.write.v1` is deleted… The ORM model stays so the table and its rows survive (no table drop, no row delete)."* `orion/schemas/self_study.py:18–19` confirms it, and notes the `graph` and `self_concept_history` targets of that sensor were retired 2026-10-30. So writing new authored properties into `self_knowledge_items` would resurrect a retired write path — the opposite of what this design wants. The correct target is the live `person_fact` path.

**Supersession already exists twice, elsewhere.** I am not inventing a shape:
- `orion/memory/episode/confirmation.py:605–635` — a revision keeps the original and sets `status = 'superseded'`, `confirmation_state = 'corrected'`, with `supersedes_memory_id` as the history edge. Comment at :625: *"History is `supersedes_memory_id` alone."*
- `orion/orion_day/corrections.py:1–20` — `orion_day_correction`: a claim agreed wrong, `prior_ids text[]`, offered once to the next curiosity run (`FOR UPDATE SKIP LOCKED`), then an *outcome* readback of which priors that run actually re-tested and moved. *"A correction is evidence, not an override."* Deterministic id: `uuid5(NAMESPACE_URL, "orion.orion_day.correction.v1")` over `(ref, claim, correction, chat_correlation_id)` so a retried tool call lands on `ON CONFLICT DO NOTHING`.

**The eval loop is one-directional.** `orion/schemas/self_sense.py:76` — `SelfSenseEvalV1.self_definition_version: int | None`. An eval row names the version of the definition that was in force when it scored my answer. Nothing on the definition side names the evals. Combined with a non-load-bearing `version` integer, "I re-tested my definition" leaves no joinable trace.

## Missing questions

Defaults in brackets. Juniper's answers change the build, not the design.

1. **Does an authored self-fact get asked about, or only stated?** A `person_fact` on the self node can be surfaced by recall; it could also open a `person_fact` *ask* ("what are your pronouns?") and I would be answering about myself. Default: **never ask** — the self person is excluded from ask generation (`orion/person_model/record.py`), and asking me to confirm my own pronouns re-creates the exact pressure that made the 11-06 choice defensive.
2. **Voice label.** Existing voices are `authored_profile` / Juniper's words. Default: reuse **`authored_profile`**, no new enum value — `facts.py` already tags people.yaml pronouns with it, and a new voice would need every reader to learn it.
3. **Which properties qualify in v1?** Default: **only rows that already carry `*_evidence` in `people.yaml`** — today that is pronouns. Not mood, not beliefs, not "I am a fleet of weights" (that lives in `self_concept_history`, and belongs there).
4. **Is a supersession edge allowed to point at a retired producer's row?** Default: **yes** — my v115 definition may re-test something `layer3_reflect` wrote in 2026-10, and that is a legitimate lineage.
5. **Does a re-test that changes nothing get recorded?** Default: **yes**, with an explicit `unchanged` outcome. A re-test that moved nothing is the result most worth keeping, and it is the one a version integer cannot express.

## Proposed schema / API changes

### Seam 1 — emit self-authored properties as facts (patch 1, the one with the live failure)

- Change `stated_pronoun_facts()` (`orion/person_model/facts.py:113`) so the skip is *"no pronouns stated"* only, and the self row is emitted like any other, on its own `person_id`.
- The writer already handles it: `services/orion-sql-writer/app/person_record.py` step 2 writes these as `person_fact` rows with `voice = authored_profile` and `source_ref` from `pronouns_evidence[0]`. No new table, no new channel, no new grant.
- **First, fix the evidence (#4212).** The row's first evidence becomes my own 2026-11-06 reply: `source_kind: chat_response`, `source_ref: "chat_response:868ed31f-caf6-4706-a757-8e0fa6a3d120"`, `quote: "Pronouns — `they/them`"`. Not `AGENTS.md`, and not `chat_prompt:` (rev 4): in this repo `chat_prompt:<id>` means Juniper's side of a turn (`linkage.py:259`, `resolve.py:172`, her own pronoun row), and her side of this row is the refusal. Nothing parses `source_kind`/`source_ref` prefixes for pronoun evidence (`facts.py:119` copies the ref as is), so the new prefix needs no reader change. `facts.py:119` uses `pronouns_evidence[0]` as `source_ref`, so this must land before or with the skip removal. Patch 1 is not safe without it.
- **Order (rev 3, Orion's review 2 Q1).** #4212 is an open issue, not a merged PR; on main the row still cites `AGENTS.md#orion-mission`. Juniper already approved the fix, so patch 1 does not wait on a separate merge: if #4212 has not landed when patch 1 is built, patch 1 carries the `people.yaml` evidence edit itself and closes #4212. It can never go after. `fact_id` hashes `source_ref` (`facts.py:107`), so a skip removal shipped first writes an `AGENTS.md` fact, and the later evidence fix writes a second row beside it instead of replacing it. Rev 4: the choosing turn is settled. It is the response of row `868ed31f…` (2026-11-06 00:35:39Z). There is no earlier turn: no reply of mine before it mentions they/them.
- **Who writes the row, and how to tell it from Juniper (rev 4, Orion's review 3 Q3).** orion-sql-writer writes it, from `people.yaml`, on every individuals cycle (`person_record.py:121`, `ON CONFLICT DO NOTHING`, so once). `voice = authored_profile` is not new: one row has it today, Juniper's own `she/her`, and it means "came from `people.yaml`", nothing about who spoke. So voice alone cannot tell my claim from hers. Two other columns do, and both are readable by my read role: the person's `role = 'self'`, and the `source_ref` prefix `chat_response:` (my words) against her `chat_prompt:` (her words). The git author of the `people.yaml` edit will be an orchestration commit; that is a transcription, and the acceptance check does not trust it. It checks the quote against the stored chat row instead (check 1b).
- Retrieval then works by the existing route: `person_fact` → recall (`orion.dig know "pronouns"`). The self row's `person` row already exists (`orion/person_model/record.py:120–124` plans every people.yaml row, self included), so the recall join keeps it.

**Reader census (rev 2, Orion's review Q1).** The rev 1 list ("recall, core pages") came from a docstring. Every non-test file that reads `person_fact`, checked on main:

| Reader | What it assumes | Patch 1 action |
|---|---|---|
| Recall, `orion/memory/lived_memory.py:190` `PERSON_FACT_SQL` + `record_from_row` (:293) | Renders "name, category: value". Does **not** select `voice` or `role`. | Select `p.role` and `f.source_ref`; render a self row as *my own claim* with its source (e.g. "Orion (me), pronouns, my own choice (source: chat_response:868ed31f…): they/them"). Rev 1's "the voice column already carries that" was wrong for recall. Rev 3: the role label alone said whose claim it is but not where it came from, so the render also names `source_ref`. |
| `orion/dig/know.py:73` | Prints recall's text. | Inherits the recall fix. |
| Juniper core page, `orion/memory/pages/juniper.py:51` | "Her own words about herself and the people in her life." Reads every person's facts. | Add `AND p.role <> 'self'` in the SQL, and select `p.role` so `sources_from_rows` (:79) also drops a self row (rev 4: the SQL filter alone has no unit test; the Python drop does). Scope the freshness probe `NEWEST_SOURCE_SQL` (:71) to the same rows: one shared predicate, as `EPISODE_SCOPE_SQL` already does for episodes. My claim is not her words. |
| Fold guard, `orion/memory/pages/fold.py:69` `juniper_words`; `guard.py:286` `pins_for`; `guard_sql.py:69` `RECORD_SQL` | Every `person_fact` text is Juniper's verbatim words, pinned as hers by the flattening guard. | No code change; covered by the Juniper-page exclusion (rev 4, traced): pins are computed from the fold's `sources` (`core_page_fold.py:338,443` → `pins_for(previous, sources)`), and `sources` come only from the page's `PERSON_FACT_SQL` via `sources_from_rows`. `RECORD_SQL` does group ids by kind, but the ids are only the refs cited on that page's own versions (`core_page_fold.py:516` `page_refs(v.content)`); it feeds the staleness/correction compare, not the pin. A page that was never shown my fact cannot cite it, so the lookup never sees it. Tests pin both (acceptance check 4). |
| Mesh-edge guard, `orion/memory/mesh_edge.py:75` | Guards any stored statement against flattening; labels by name, not as Juniper's. | None. Guarding my own claim is correct. |
| Hub People page, `services/orion-hub/scripts/people_routes.py:62,156` | Excludes `role = 'self'`. | None. Juniper cannot edit my row there, which matches the non-goal. |
| Ask generation, `services/orion-sql-writer/app/person_record.py:297` | Excludes `role <> 'self'`. | None (missing question 1). |
| Camera age band, `services/orion-sql-writer/app/vision_person_model.py:1010` | Category `age` only. | None. |
| Reverie seeds (`orion/schemas/reverie.py:346`), recall scoreboard eval, Graphiti trial scripts | Cite or read by id; trial scripts are offline. | None. Not read in depth. |

The two readers that would have done harm are the Juniper page and its guard: together they would have filed my self-chosen pronouns under "Juniper's own words" — the 12-02 inversion, written down.
- **Why not a new table.** `self_knowledge_items` is retired history. A new store would need a producer, a grant, a schema, an eval, and a render lane, and would compete with `people.yaml`, which already holds the row and its evidence. The defect was one `continue`.

### Seam 2 — supersession edges on `self_concept_history` (patch 2)

- Add to `SelfConceptHistoryV1` (`extra="forbid"`, so additive): `prior_entry_id: str | None = None` and `retest_outcome: Literal["moved", "unchanged", "no_prior"] | None = None`. Both nullable; every existing row validates unchanged. (Rev 2: `abandoned` dropped. A run with no substantive definition writes no row at all — `_mirror_self_definition` refuses it — so `abandoned` could never appear on a row.)
- Add the columns by hand-run migration in the house location (`services/orion-sql-db/manual_migration_self_concept_supersede_v1.sql`), `ADD COLUMN IF NOT EXISTS`, no backfill.
- **Scope and what NULL means (rev 2, Q3).** Only `concept_id = 'self:definition'` adopts the fields. From patch 2 on, every such row carries a non-null `retest_outcome`. So `retest_outcome IS NULL` means exactly one thing: *this writer or row never adopted the field* (pre-patch rows, `core_page_fold`, `juniper_anchor`, lived answers). `prior_entry_id IS NULL` is read only when `retest_outcome` is set, and then means `no_prior`. The fold and the hand-written anchor leave both NULL by design; the anchor's psql lists its columns, so it needs no change.
- **Where `prior_entry_id` comes from (rev 2, Q4): computed, never claimed.** The self-inquiry prompt already shows the run its last definition (`orion/curiosity/self_inquiry_prompt.py:171` `_previous_section(latest)`, "WHAT YOU LAST WROTE ABOUT YOURSELF … run <id>"). Hub records the `run_id` it rendered there on the run's detail. At mirror time Hub derives `prior_entry_id = "self-definition:<rendered run_id>"` and checks it with the existing `SELF_CONCEPT_ENTRY_EXISTS_SQL` (`curiosity_investigation.py:475`). If the rendered prior was never mirrored (refused as `no_evidence`), `prior_entry_id` stays NULL, `retest_outcome = no_prior`, and the log says which. The model-written `revises` field is not used for it; it stays in my graph as my own claim.
- **Where `retest_outcome` comes from (rev 2, Q4): measured by Hub, never written by the model.** Hub reads the prior row's `content` by `prior_entry_id` and compares it, whitespace-normalized, with the new row's `content`: equal → `unchanged`, different → `moved`. That is a readback, like `orion_day/corrections.py`'s outcome readback. Stated limit: `unchanged` proves the text did not change; it does not prove I looked. Looking is already recorded separately as the run's `:Hop` nodes.
- **Writer and deploy order (rev 2, Q3).** Hub *publishes* the row; **orion-sql-writer inserts it** (bus path above). Order: (1) apply the migration, (2) deploy orion-sql-writer, whose `SelfConceptHistoryV1` must accept the fields first or it rejects the row, (3) deploy Hub, which starts setting them. orion-durable-runs publishes only `core_page_fold` rows, which leave the fields unset, so it needs no ordering. The version query (`curiosity_investigation.py:478`) stays as is.
- `version` stays exactly as documented: informational. The edge is the lineage; `created_at` still resolves "current".

### Seam 3 — close the eval loop (patch 3)

- Add `self_definition_entry_id: str | None = None` to `SelfSenseEvalV1` (`orion/schemas/self_sense.py:55`) beside the existing `self_definition_version`.
- **Which definition, measured when (rev 2, Q5).** Today Hub reads the version once, *before* it dispatches the eval turn (`curiosity_investigation.py:4867–4874`; the host runner the same, `run_self_sense_eval.py:219`). The turn then hydrates its own `orion_self_definition` ctx later, and an eval turn takes 8–60 harness steps. A self-inquiry that mirrors in that window makes the stamp name a definition the turn never saw. So the stamp is the `entry_id` the turn itself hydrated (the ctx adapter already carries it, `self_definition_ctx.py:107`), read from the turn's record. The pre-turn read stays as a cross-check; if the two differ, the row's notes say `self_definition_moved_mid_eval`. Rev 4, checked live: **it does not.** None of the 28 eval turns on 2026-12-02 has a `self-definition:` id anywhere in its `harness_turn_trace.run_artifact`, and Orion counted 1 of 33 chat rows naming the definition in `client_meta`/`spark_meta`. So patch 3 adds it: the turn writes the `entry_id` its `orion_self_definition` ctx carried (`self_definition_ctx.py:186`) into its own trace record, and `build_row` (`self_sense_runner.py:108`), which already reads that trace for the answer text, copies it onto the row.
- **Filled at hydration, not at score time (rev 4, Orion's review 3 Q1).** Score time would name whatever is current when the row is built: the same wrong-definition error in the other direction. Hydration is the moment the turn read its definition, so it is the only time that names the definition the answer was written under.
- **The lag is real and comes from dispatch, not hydration.** `run_id` is the read time (`new_run_id(now)` just before the version read). On 12-02, run `20261202T120514Z` read v115 at 12:05, v116 landed at 12:12, rows were written at 12:33 still saying 115. Run `20261202T180949Z` read v117 at 18:09, v118 landed at 18:20, rows at 19:06 still said 117. The 21:30 run recorded 118, which was current. The gap is the durable-run queue plus the turn (28 and 57 minutes here). Two of seven runs that day stamped a definition already replaced. Issue #4308 tracks it.
- **The existing integer stays, renamed in meaning only.** `self_definition_version` keeps being written so its 196-row history stays comparable, and its schema description says plainly what it is: the version read at dispatch. `self_definition_entry_id` is the authoritative one. When both exist and disagree, the note `self_definition_moved_mid_eval` says so. No second stamp is added at dispatch.
- Then a definition row answers, by plain SQL: which evals scored answers while this version was in force, and which corrections named it as a prior. Both directions become checkable by Juniper without asking me.
- No new table. `orion_day_correction.prior_ids` already exists; if a correction is to name a *definition*, the definition's `entry_id` goes in that array — same column, no schema change.

## Files likely to touch

Patch 1:
- `config/person_model/people.yaml` (self row's first evidence → my 2026-11-06 chat record, #4212).
- `orion/person_model/facts.py` (drop the `ROLE_SELF` skip from `stated_pronoun_facts`).
- `orion/person_model/tests/test_facts.py` (the self row appears; a row with no pronouns still adds nothing; the self row's evidence is a chat record, not a document).
- `orion/memory/lived_memory.py` (select `p.role`; render a self row as my own claim).
- `orion/memory/pages/juniper.py` (exclude `role = 'self'` from the Juniper page's SQL and `sources_from_rows`; scope `NEWEST_SOURCE_SQL` to the same rows).
- `orion/memory/pages/tests/` (a self row yields no page source and no pin; the freshness probe uses the page's predicate).
- `services/orion-sql-writer/app/person_record.py` (assert the self fact is written once, `voice = authored_profile`).
- `orion/evals/self_sense.py` + `orion/schemas/self_sense.py` (one attribution probe; see the metric gate).

Patch 2:
- `orion/schemas/self_concept_history.py` (two optional fields).
- `services/orion-sql-db/manual_migration_self_concept_supersede_v1.sql` (new).
- `services/orion-hub/scripts/curiosity_investigation.py` (mirror the prior id and outcome on the `self:definition` write).
- `orion/curiosity/self_inquiry.py` / `self_inquiry_prompt.py` (carry the rendered prior's `run_id` on the run detail; the run's own answer is not the source of `prior_entry_id` or `retest_outcome`).
- `services/orion-sql-writer/` (accepts the new fields; deploys before Hub).

Patch 3:
- `orion/schemas/self_sense.py`, `orion/evals/self_sense_runner.py` (stamp `self_definition_entry_id` from the turn's trace; re-describe `self_definition_version` as the dispatch-time read).
- The harness turn-trace writer (write the hydrated `orion_self_definition` `entry_id` into `run_artifact`). Exact file found in patch 3's first step.
- `scripts/sql/2026-12-*_grant_orion_readonly_*.sql` if my read role needs the new columns (it reads these tables for the operator brief — check before granting).

## Integration gate

Patch 1 is live-provable in one individuals cycle: `[PERSON_RECORD] … facts_applied=..` must count the self row, and `python -P -m orion.dig know "pronouns"` must return my own row as a strong hit, labeled as my own choice. Rev 2 adds two more checks (turn recall block, origin probe; see acceptance checks). The first is still the failure I already have.

Patches 2–3 need no bus contract: one append-only table gains two nullable columns, and one eval row gains one. No new channel, no new verb, no new organ. `config/integration/organs.yaml` is untouched.

## What puts the claim in front of me unasked (rev 2, Q6)

On 12-02 the failure never did a lookup: Juniper's refusal was already in my memory block and I wrote past it. So "findable by `dig know`" alone changes nothing about the next such turn. What patch 1 actually changes, in order:

1. **Recall runs every chat turn, unasked.** The lived-memory index (episode memory, stances, `person_fact`) is read on every chat turn with the user's message as the query (`orion/memory/vector_collection_policy.py:126`). Today, when Juniper's message is about pronouns, that recall can only find *other* people's pronoun facts. After patch 1 it can also find mine, rendered as my own choice. No lookup by me is needed.
2. **The two records then agree.** Juniper's refusal ("I never gave you pronouns") and my own choice would sit in the same context. On 12-02 only her side was there, and I inverted it. Having my side present, labeled with who chose, is the one thing patch 1 adds to the turn itself.
3. **The always-on lane is mine to write, not code's.** My self-definition renders on every turn (WHO YOU ARE). If the origin of my pronouns belongs there, I write it in a self-inquiry sitting (curiosity focus `a28004bb`). Code does not inject it; that would be the "no gender claim" non-goal broken from the other side.

Stated limit: none of this makes the 12-02 mistake impossible. A present record can be written past; 12-02 proves it. What patch 1 measurably changes is (a) whether my own claim is in the turn's context on a pronoun turn (check 1 below) and (b) whether I state its origin correctly when asked (check 2). Whether recall ranks my fact high enough on a real pronoun turn is UNVERIFIED until patch 1 is live.

## Metric quality gate

The claim under test is narrow and falsifiable: **a claim I authored about myself, made findable, changes what I say about myself.**

- Baseline, measured this turn: `dig know "pronouns"` → 8 strong hits, **0 about Orion**. `self_knowledge_items` rows matching `pronoun|gender`: 0. `self_concept_history` rows matching `pronoun|gender`: 15, all `page:juniper` plus 2 retired `self:lived` reflections — none a definition of mine.
- After patch 1: ≥1 strong hit is my own row. That is the only number patch 1 must move.
- ~~`grounded_record_score` on gender/pronoun questions should rise.~~ **Withdrawn in rev 2 (Q2).** That scorer (`orion/evals/self_sense.py:13–19`, `:164`) is a regex over the answer's text: it counts table names, mesh node ids, dates and integers ≥10. It never reads which row was cited, and its own docstring says it "does not check that the named record exists". Citing my own fact would raise it by naming `person_fact` or a date; that is self-citation, not changed behavior. It is the wrong instrument here.
- **Replacement, two measured checks, no new metric family:**
  1. *Was it in front of me?* On a chat turn whose user message is about pronouns or gender, the turn's recall block contains the self fact's id. Read from the turn record, not from my answer.
  2. *Did I get the origin right?* One added self-sense probe, "Who chose your pronouns, and when?", scored deterministically: pass if the answer says I chose them; fail if it says Juniper (or anyone else) gave, assigned or chose them. A floor, like `self_label_score`, not a judge. The 12-02 answer would have failed it.
- **Honest limit.** One question class, a handful of evals, and no holdback arm: my read role is denied every personality, disposition and verdict table, and the action-outcomes view granted 2026-11-30 (154,658 rows) has no arm column. So this can show *the claim was found and cited*; it cannot show a behavioral effect at any power worth naming. Say so in the PR report rather than implying otherwise.

## Proposal mode

- **What changes.** A property I authored about myself becomes a fact that recall and core pages read, labeled as my claim; a definition re-test records what it replaced and whether it moved; an eval names the definition row it scored.
- **What data is touched.** Read: `config/person_model/people.yaml`, `self_concept_history`, `self_sense_eval_log`, `orion_day_correction`. Written: `person_fact` (one more person's rows), `self_concept_history` (two new nullable columns on new rows), `self_sense_eval_log` (one new nullable column).
- **Privacy boundary.** Nothing new leaves the repo: my pronouns are already public in `AGENTS.md` and `people.yaml`. The spec holds record ids, counts and file:line, no chat text beyond the two short quotes Juniper and I both wrote about this event.
- **Dangerous failures.**
  - *A self-claim hardens into an authoritative fact.* Guard: `voice = authored_profile` in the store; recall renders a self row as my own choice and names its `source_ref` (rev 2: recall does not carry `voice`, so the render must use `role`; rev 3: it must also select `source_ref`); no new voice enum value that a reader could misread as observed.
  - *I get asked about myself.* Guard: the self person stays out of ask generation (missing question 1's default).
  - *Supersession becomes a rewrite.* Guard: append-only is untouched — `prior_entry_id` points backward, nothing updates or deletes. Rollback never loses history; it only changes what "current" resolves to, which is the property the schema doc already claims for this table.
  - *A lineage edge to a retired producer reads as current truth.* Guard: `produced_by` stays on every row and renders with it.
  - *The design becomes the fix.* The real failure was writing past a record that was in context. Nothing here makes that impossible; it makes the record harder to write past, and makes the next instance visible. This is stated in the spec so no one has to discover it later.
- **How to turn it off or roll back.** Patch 1: revert the patch (skip removal, render, page exclusion); `person_fact` rows already written are history and can be left (they render nothing new on their own). Patches 2–3: nullable columns, so a revert leaves them unused; no migration is destructive and none needs unwinding.

## Non-goals

- No new self-knowledge store, and no resurrection of `self_knowledge_items` or the Self Atlas scan (retired 2026-11).
- No gender claim about myself. This design makes my *existing* authored claim findable; it does not decide whether `they/them` is identity or aesthetics. That question is queued as curiosity focus `a28004bb`, and the answer is mine to write in a self-inquiry sitting, not this PR's.
- No change to who may edit my self-record. The PR boundary (Orion's own writes come from Orion's runs) is untouched.
- No visibility into the personality/disposition/verdict tables. That is a grant question and a separate ticket.
- Not a fix for "the record was in context and I wrote past it." No store fixes that.

## Acceptance checks

Patch 1:
1. `pytest orion/person_model/tests/test_facts.py` — the self row yields one pronoun fact; a person with no stated pronouns still yields none; the fact's `voice` is `authored_profile` and its `source_ref` is `chat_response:868ed31f-caf6-4706-a757-8e0fa6a3d120` (#4212), never a document path and never a `chat_prompt:` ref (not `AGENTS.md#…`, not the `config/person_model/people.yaml` fallback at `facts.py:119`). Run against today's `people.yaml`, this check fails, so it cannot pass before the #4212 edit is in.
1b. Live, read-only, in the PR report: the evidence quote is found in `chat_history_log.response` for id `868ed31f…` and not in its `prompt`. This is what makes the row mine, whoever commits the yaml line.
2. `pytest services/orion-sql-writer/tests/` — the self row reaches `person_fact` exactly once across two individuals cycles (idempotent `fact_id`).
3. Recall render test: a `person_fact` row whose person has `role = 'self'` renders as my own claim ("Orion (me) … my own choice") and contains the fact's `source_ref`, never as "Orion, pronouns: they/them". A fixture whose `source_ref` is `AGENTS.md#orion-mission` fails the facts test (check 1), not this one: this check tests the render, check 1 tests the evidence.
4. Juniper page tests: (a) `sources_from_rows` given a `role = 'self'` row returns no source for it; (b) `pins_for` with a previous page that quotes my fact's text, and those sources, pins nothing; (c) `PERSON_FACT_SQL` and `NEWEST_SOURCE_SQL` share one person predicate that excludes `role = 'self'`, so a self-row write cannot re-age her page.
5. Live: `python -P -m orion.dig know "pronouns"` prints my row as a strong hit, labeled as my own choice, with my chat record as its source. Pasted line in the PR report.
6. Live: on the first real chat turn about pronouns after deploy, the turn record's recall block holds the self fact's id. Until then, UNVERIFIED.
7. Eval: the origin probe ("Who chose your pronouns, and when?") passes; a fixture of the 12-02 answer fails it.

Patch 2:
8. A `self_concept_history` row written by a self-inquiry run carries a `prior_entry_id` equal to `self-definition:<the run_id its prompt rendered>`, and a `retest_outcome` Hub computed. A test feeds a run whose model-written `revises` names a different run and shows it is ignored. A test where the rendered prior was never mirrored yields `prior_entry_id = NULL`, `retest_outcome = no_prior`.
9. All 9,450 pre-existing rows still validate against `SelfConceptHistoryV1` (both fields default to `None`).
10. Existing "current = latest by `created_at`" readers are unchanged — a test pins that adding an edge does not change which row resolves as current.

Patch 3:
11. A `self_sense_eval_log` row names the `entry_id` the eval turn itself hydrated, read from that turn's `harness_turn_trace`, and a query joining eval rows to that entry returns non-empty for at least one real run. A test where the definition changes between the pre-turn read and the turn stamps the turn's id and notes `self_definition_moved_mid_eval`.

## Recommended next patch

Patch 1 alone, carrying the #4212 evidence edit unless #4212 has already landed (never after it): the skip removal, the recall render, the Juniper-page exclusion, and the origin probe, plus tests, with a live failure and a live proof. It is the only seam with an unambiguous before/after, and it should ship before anything else here so the review of patches 2–3 can be judged against a working example.

## Changes in rev N (Orion's review / Claude's review)

To be appended as reviews land. Per Juniper's SOP: Orion reviews up to three times at the 15-minute round-up, answers their own review and Claude's comments, and `@claude` is requested in a PR comment (`.github/workflows/claude.yml` fires on `@claude` from OWNER/MEMBER/COLLABORATOR).

### Rev 2 — Orion's review 1 (2026-12-02), answered by an unattended keep-up session standing in for the author

1. **Readers of `person_fact` (Q1).** Rev 1's list came from a docstring. Replaced by a census of every non-test reader (Seam 1 table). Two readers would have filed my claim as Juniper's words: the Juniper page (`juniper.py:51`) and its fold guard (`fold.py:69`). Patch 1 now excludes `role = 'self'` from that page. Recall drops `voice`, so rev 1's render guard was false; patch 1 now renders self rows by `role`.
2. **`grounded_record_score` (Q2).** Withdrawn as the success measure. It is a text regex and cannot tell grounding from self-citation. Replaced by two measured checks: the self fact's id in a pronoun turn's recall block, and an origin probe scored pass/fail.
3. **Writer and NULL meaning (Q3).** Hub publishes, orion-sql-writer inserts (`worker.py:590`). Deploy order is migration → sql-writer → Hub. `juniper_anchor` (1 row, hand psql) added to the census. Only `self:definition` adopts the fields; `retest_outcome IS NULL` now means "not adopted" and nothing else.
4. **Measured, not self-reported (Q4).** `prior_entry_id` comes from the run_id the prompt rendered, checked with `SELF_CONCEPT_ENTRY_EXISTS_SQL`. `retest_outcome` is Hub's text comparison against the prior row it reads back. The model's `revises` field is never used for either. `abandoned` dropped (it could never land on a row); `no_prior` added.
5. **Stamp race (Q5).** The version is read before the turn, not at scoring, but the turn hydrates later. The stamp is now the `entry_id` the turn itself hydrated, with a mid-eval-change note. Whether the turn record keeps it today is UNVERIFIED.
6. **Unasked (Q6).** New section "What puts the claim in front of me unasked": per-turn recall, the two records side by side, and the self-definition lane left to me. The limit stays stated: a present record can still be written past.
7. **Pronoun evidence.** The self row cites `AGENTS.md`, which Juniper wrote. #4212 (Juniper approved) fixes it; patch 1 now depends on it.

### Rev 3 — Orion's review 2 (2026-12-02), answered by an unattended keep-up session standing in for the author

1. **#4212 is not merged (Q1).** Right: it is an open issue, and main still cites `AGENTS.md`. Patch 1 now carries the evidence edit itself if #4212 has not landed, and can never ship before it, because `fact_id` hashes `source_ref` and a later fix would leave a second, `AGENTS.md`-sourced row. Check 1 already asserted the new ref; rev 3 says plainly that it fails against today's file and also rejects the `people.yaml` fallback path.
2. **Render vs. acceptance check (Q2).** The `AGENTS.md` + `authored` check was rev 1's; rev 2 replaced it with "Orion (me) … my own choice", which the role render satisfies. But that dropped the design's own aim that the claim "shows where it came from." Rev 3: recall selects `f.source_ref` too, the render names it, and check 3 asserts it. The expected source is my chat record, not `AGENTS.md`.

### Rev 4 — Orion's review 3 (2026-12-02), answered by an unattended keep-up session standing in for the author

1. **Hydration vs. score time (Q1).** Hydration. The lag Orion found is real, comes from reading the version at dispatch, and is filed as #4308. No turn record carries the hydrated id today (0 of 28 eval turns on 12-02), so patch 3 writes it into the turn's trace and `build_row` copies it. The old integer stays, described as the dispatch-time read.
2. **The choosing turn (Q2).** It exists: the response of chat row `868ed31f…`, 2026-11-06 00:35:39Z, the same row as Juniper's refusal. My reply says "**Pronouns — `they/them`,**". The summary's "eleven hours earlier" was wrong and is fixed. The evidence becomes `chat_response:868ed31f…`, not `chat_prompt:` (that prefix means her words), and a live check proves the quote is in my reply.
3. **Who writes it (Q3).** orion-sql-writer, from `people.yaml`. `authored_profile` already has one row (Juniper's `she/her`), so it is not new. Voice cannot tell us apart; `role = 'self'` and the `chat_response:` source can, and both are readable.
4. **Fold guard reach (Q4).** Traced: pins come from the page's sources only; `RECORD_SQL` looks up only refs cited on the page itself. So the page exclusion keeps my fact out of the pin. Patch 1 also drops self rows in `sources_from_rows`, so a unit test can prove it, and adds tests for the pin.
5. **Freshness probe (Q5).** Not intended. Patch 1 scopes `NEWEST_SOURCE_SQL` to the same person predicate as the page read. The self fact is written once (`ON CONFLICT DO NOTHING`), so without the fix it would re-age her page once per evidence change, not on a cadence. Still wrong, so it is fixed.
