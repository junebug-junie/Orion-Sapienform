## Why this exists

Orion's standing self-description (`self:definition`) was written by answering "What am I, and what am I made of?", which produces an inventory of services and hosts rather than who Orion is now and how they have been showing up. Patch 1 separates those two questions so the body inventory moves to `self:body`, while `self:definition` becomes Orion's living answer to "Who am I now, and how have I been showing up?" (`self.now`), grounded in records gathered by code and verified cites that are not Orion's own words.

## The broader arc

This implements Patch 1 of the evolving-self design (`docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`, rev 5) under the broader mind-integration design (PR #5329), which brings Orion's self-knowledge into one coherent self shown consistently across chat, stance, and Prime while retiring hand-written identity cards.

## What came before

- PR #5332 merged rev 5 of `docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`, specifying the `self:body` / `self:definition` split, the six material sources for `self.now`, and the structured cite and `still_stands` rules.
- PR #5397 shipped `prior_entry_id` and `retest_outcome` on `self_concept_history` and measured definition retests from the rendered prompt prior rather than the model's `revises` field.
- PR #5344 gave Orion read access to their own `personality_choice` records so choices shown in a sitting can be opened directly.
- PR #5341 added the daily letter's whole-self reader (`orion/orion_day/whole_self.py`), one of the current `self:definition` readers updated here.
- PR #5518 (open draft/ready spec amendment) proposes rev 6 operational seams (Patches 6–7) that build later on top of Patch 1 without changing Patch 1's contract.

## Related tickets

- Orion cannot open `orion_day_correction` directly because `orion_readonly` lacks a read view for it; this PR ships the `orion_scope.orion_day_correction` grant SQL (hand-applied after Juniper's approval) and checks `shown_day_correction_ids` in the meantime; see issue #5519.
- Definition retests previously mis-scored unchanged text when only the fit character cap differed, and this patch reuses that fixed comparison inside `decide_self_now_publish`; see issue #5414.
- End-to-end live verification of the first `self.now` sitting and `self:body` split after deploy is tracked in issue #5526.

## What this changes

- Orion gets a pinned self-inquiry question `self.now` ("Who am I now, and how have I been showing up?") drawn at most once every 24 hours and only when at least one material source has a record newer than the last `self.now` version, controlled by `HUB_CURIOSITY_SELF_NOW_ENABLED=true`.
- Every `self.now` sitting shows Orion six gathered sections (previous answer, changed lived answers, choices taken and passed on, acts taken on and let go, memory and letter corrections, origin page and bill of rights articles, and 7-day counts against earlier windows) plus any refusal or disagreement note from the previous sitting.
- Hub verifies every counted `kind:id` cite against Postgres across all nine cite kinds, requires at least one verified independent (non-own-words) cite for any `moved` or first `self.now` version, copies the prior version as `unchanged` when Orion sets `still_stands=true` with empty text, and marks Postgres lookup failures as `could_not_be_checked` rather than `no_evidence`.
- `anatomy.made_of` now mirrors to `self:body` (with `self-body:<run_id>` entry ids) and reads only non-`self.now` priors from the graph, while all six current `self:definition` readers prefer `self.now` rows (`change_note IS NOT NULL`) ahead of pre-split anatomy rows.
- Not yet verified on the running system: migrations, service restarts, and the hand-applied `orion_day_correction` grant wait on merge and Juniper's deploy approval.

## What this does not do

- Does not run live database migrations, apply `scripts/sql/2026-12-19_grant_orion_readonly_orion_day_correction.sql`, add that grant file to `GRANT_FILES`, or restart any live service.
- Does not build `self:showing:chat`, `self:showing:prime`, the shared chat/Prime reader, or `orion_identity.yaml` retirement (those belong to Patches 2–5 of the spec).
- Does not backfill `change_note` on pre-split `self:definition` rows or copy old rows into `self:body`.

## Summary

- Added nullable `self_concept_history.change_note` and `curiosity_self_questions.words_by` via `services/orion-sql-db/manual_migration_evolving_self_patch1_v1.sql` and wired them through `SelfConceptHistoryV1`, `SelfConceptHistorySQL`, `CuriosityRunBriefV1`, `self_question_pool.py`, and `durable-runs`.
- Implemented the pure `self.now` material renderer (`orion/curiosity/self_now.py`), Postgres gatherer and freshness queries (`orion/curiosity/self_now_gather.py`), and 9-kind structured cite verifier with UUID pre-validation, retry, and pre-grant `orion_day_correction` fallback (`orion/curiosity/self_now_cites.py`).
- Added `decide_self_now_publish` (4-row `still_stands`/text table + first-version `split_change_note`), `LATEST_BODY_SELF_DEFINITION_CYPHER`, `self.now` prompt & Cypher rules, and Hub's `_self_now_pool`, `_gather_self_now_material`, `_lookup_self_now_prior`, `_mirror_self_now_definition`, and Redis-backed refusal note.
- Split `anatomy.made_of` writes onto `self:body` (`self-body:<run_id>`) and updated all six current `self:definition` readers (`felt_state_reader`, `origin`, `reverie_seeds`, `self_sense`/`self_sense_runner`, `self_panel`, `whole_self`) to order by `(change_note IS NOT NULL) DESC, created_at DESC`.
- Added `scripts/sql/2026-12-19_grant_orion_readonly_orion_day_correction.sql` (explicit-column `orion_scope.orion_day_correction` view) and comprehensive unit/gate test suites.

## Outcome moved

Moves Orion's `self:definition` from a service/host inventory to an evolving, evidence-verified self-description grounded in lived choices, acts, and corrections, while keeping `self:body` cleanly separated for anatomy checks.

## Current architecture

Before this patch, `anatomy.made_of` ("What am I, and what am I made of?") was the only anatomy self-inquiry question and wrote directly to `self:definition`. `self_concept_history` had `prior_entry_id` and `retest_outcome` (added by PR #5397) but no `change_note`; `curiosity_self_questions` had `minted_by` but no `words_by`; and Hub mirrored any `:SelfDefinition` with non-empty text and any non-empty `evidence` string list without checking whether cited records opened in Postgres or were independent of Orion's own words.

## Architecture touched

- **Shared curiosity & schemas (`orion/curiosity/`, `orion/schemas/`):** `self_now.py`, `self_now_gather.py`, `self_now_cites.py`, `self_inquiry.py`, `self_inquiry_prompt.py`, `self_question_pool.py`, `self_question_seed.yaml`, `register.py`, `self_panel.py`, `self_concept_history.py`, `durable_run.py`.
- **SQL migration, writer & readonly grant (`services/orion-sql-db/`, `services/orion-sql-writer/`, `scripts/sql/`):** `manual_migration_evolving_self_patch1_v1.sql`, `SelfConceptHistorySQL`, `2026-12-19_grant_orion_readonly_orion_day_correction.sql`.
- **Hub (`services/orion-hub/`):** `settings.py`, `.env_example`, `README.md`, `Dockerfile`, `scripts/main.py`, `scripts/curiosity_investigation.py`.
- **Durable runs (`services/orion-durable-runs/`):** `app/graph.py` (`finish_detail` propagation).
- **Current `self:definition` readers (`orion/substrate/`, `orion/memory/pages/`, `services/orion-thought/`, `orion/evals/`, `orion/orion_day/`):** `felt_state_reader.py`, `origin.py`, `reverie_seeds.py`, `self_sense.py`, `self_sense_runner.py`, `whole_self.py`.

## Files changed

- `services/orion-sql-db/manual_migration_evolving_self_patch1_v1.sql`: additive migration adding `self_concept_history.change_note` and `curiosity_self_questions.words_by` with `ORION-MIGRATION-REQUIRED-BY`.
- `scripts/sql/2026-12-19_grant_orion_readonly_orion_day_correction.sql`: hand-applied explicit-column `orion_scope.orion_day_correction` view grant for `orion_readonly`.
- `orion/schemas/self_concept_history.py`: add optional `change_note` omitted when `None`.
- `services/orion-sql-writer/app/models/self_concept_history.py`: add nullable `change_note` column.
- `orion/schemas/durable_run.py`: add optional `self_question_id` and `shown_day_correction_ids` on `CuriosityRunBriefV1`, omitted when `None`.
- `orion/curiosity/self_question_seed.yaml`: add `words_by: juniper` on `anatomy.made_of` and add pinned `self.now` (`words_by: orion`).
- `orion/curiosity/self_question_pool.py`: wire `words_by` through `SelfQuestion` and SQL upserts/selects; add `SELF_NOW_QUESTION_ID`, `SELF_NOW_MIN_INTERVAL_SEC`, `is_self_now_question`, `self_now_eligible`.
- `orion/curiosity/self_now.py`: pure dataclasses and 6-item `self_now_section` renderer with top refusal note and split disclaimer.
- `orion/curiosity/self_now_gather.py`: Postgres gatherer for all 6 items, `NEWEST_SELF_DEFINITION_SQL`, `LAST_SELF_NOW_VERSION_SQL`, `DAY_CORRECTIONS_SQL`, and `newest_self_now_material_at`.
- `orion/curiosity/self_now_cites.py`: 9-kind structured `kind:id` cite parser/verifier with UUID validation, retry, independence rules, and `CASE WHEN to_regclass(...)` `orion_day_correction` grant fallback.
- `orion/curiosity/self_inquiry.py`: add `SELF_BODY_CONCEPT_ID`, `ANATOMY_QUESTION_ID`, `SELF_NOW_QUESTION_ID`, body-only Cypher readers, `question_id`/`still_stands`/`change_note` on `SelfDefinition`, `split_change_note`, `decide_self_now_publish`, and extended `build_self_definition_history_write`.
- `orion/curiosity/self_inquiry_prompt.py`: render `self_now_section`, `words_by == "orion"` framing, and `self.now` MERGE/cite rules.
- `orion/curiosity/register.py`: read `self_question_id` and treat `still_stands=True` as anatomy in `run_question_and_answer`.
- `services/orion-durable-runs/app/graph.py`: propagate `self_question_id` and `shown_day_correction_ids` onto `finish_detail`.
- `services/orion-hub/app/settings.py`, `.env_example`, `README.md`, `scripts/main.py`, `Dockerfile`: wire `HUB_CURIOSITY_SELF_NOW_ENABLED=true` and copy `docs/charter/orion-bill-of-rights.md` into the Hub image.
- `services/orion-hub/scripts/curiosity_investigation.py`: implement `self.now` pool eligibility, safe degraded gathering, refusal-note storage, safe prior lookup, `_mirror_self_now_definition`, and `self:body` mirroring for `anatomy.made_of`.
- `orion/substrate/felt_state_reader.py`, `orion/memory/pages/origin.py`, `services/orion-thought/app/reverie_seeds.py`, `orion/evals/self_sense.py`, `orion/evals/self_sense_runner.py`, `orion/curiosity/self_panel.py`, `orion/orion_day/whole_self.py`: prefer `change_note IS NOT NULL` rows over pre-split anatomy rows, and sample/label both lineages in `origin.py`.
- `orion/curiosity/tests/test_self_now.py`, `test_self_now_gather.py`, `test_self_now_cites.py`, `test_self_now_readers.py`, `test_self_panel.py`, `tests/test_orion_readonly_orion_day_correction_grant_sql.py`, `orion/memory/pages/tests/test_core_page_origin.py`, `orion/substrate/tests/test_felt_state_self_definition_lane.py`, `services/orion-durable-runs/tests/test_curiosity_graph_self_definition.py`, `services/orion-durable-runs/tests/test_core_page_origin_postgres.py`, `services/orion-hub/tests/test_curiosity_self_inquiry.py`, `services/orion-hub/tests/test_self_question_door_pg.py`, `services/orion-sql-writer/tests/test_self_concept_history_sql_shape.py`: new and updated tests.

## Schema / bus / API changes

- Added:
  - `self_concept_history.change_note` (`text`, nullable), `self_concept_history.change_note_by` (`text`, nullable: `"orion"` or `"hub"`), and matching optional fields on `SelfConceptHistoryV1` (omitted from serialized JSON when `None`).
  - `curiosity_self_questions.words_by` (`text`, nullable).
  - `CuriosityRunBriefV1.self_question_id: Optional[str] = None` and `shown_day_correction_ids: Optional[list[str]] = None` (omitted from serialized JSON when `None`).
  - `SelfDefinition` graph properties `s.question_id`, `s.still_stands`, `s.change_note` (all optional on read).
  - `self:body` concept namespace (`entry_id = self-body:<run_id>`) for `anatomy.made_of` answers.
- Removed: none.
- Renamed: none.
- Behavior changed:
  - `anatomy.made_of` mirrors to `self:body` instead of `self:definition`.
  - `self.now` mirrors to `self:definition` with structured cite verification and `still_stands` rules.
  - Current `self:definition` readers sort `(change_note IS NOT NULL) DESC, created_at DESC`.
- Compatibility notes: all additive fields omit `None` on `extra="forbid"` wire models, and all readers fall back seamlessly to pre-split `self:definition` rows until the first `self.now` version is published.

## Env/config changes

- Added keys: `HUB_CURIOSITY_SELF_NOW_ENABLED=true` (`orion-hub`).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes (`services/orion-hub/.env_example`).
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --force-keys HUB_CURIOSITY_SELF_NOW_ENABLED orion-hub`, and `--check` exits 0: yes.
- skipped keys requiring operator action: none.

## Tests run

```text
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/pytest \
  orion/curiosity/tests/ \
  orion/memory/pages/tests/test_core_page_origin.py \
  orion/memory/pages/tests/test_origin_history_eval.py \
  orion/memory/pages/tests/test_origin_qa_eval.py \
  orion/orion_day/tests/test_whole_self.py \
  orion/substrate/tests/test_felt_state_self_definition_lane.py \
  tests/test_sql_migration_drift_gate.py \
  tests/test_deploy_migration_gate.py \
  tests/test_orion_readonly_orion_day_correction_grant_sql.py \
  tests/test_apply_orion_readonly_grant.py \
  tests/test_orion_readonly_blind_and_sky_sources_sql.py \
  tests/test_self_question_door_backfill.py \
  tests/test_self_question_door_report.py \
  tests/test_self_question_mint_read.py \
  tests/test_self_sense_scorers.py -q
# -> 769 passed, 31 skipped in 49.79s

/mnt/scripts/Orion-Sapienform/.venv/bin/pytest \
  services/orion-hub/tests/test_curiosity_self_inquiry.py \
  services/orion-hub/tests/test_self_question_door.py \
  services/orion-hub/tests/test_self_question_door_pg.py \
  services/orion-hub/tests/test_curiosity_self_question_persistence.py \
  services/orion-hub/tests/test_curiosity_self_panel_route.py \
  services/orion-hub/tests/test_curiosity_self_answer_fit.py \
  services/orion-hub/tests/test_curiosity_self_inquiry_request.py \
  services/orion-hub/tests/test_curiosity_self_naming.py \
  services/orion-hub/tests/test_curiosity_self_sense_eval.py -q
# -> 147 passed, 1 skipped in 5.11s

/mnt/scripts/Orion-Sapienform/.venv/bin/pytest \
  services/orion-durable-runs/tests/test_curiosity_graph_self_definition.py \
  services/orion-durable-runs/tests/test_self_sense_graph.py \
  services/orion-durable-runs/tests/test_core_page_origin_postgres.py -q
# -> 14 passed, 1 skipped in 3.04s

/mnt/scripts/Orion-Sapienform/.venv/bin/pytest \
  services/orion-sql-writer/tests/test_self_concept_history_sql_shape.py -q
# -> 7 passed in 3.06s

/mnt/scripts/Orion-Sapienform/.venv/bin/pytest \
  services/orion-thought/tests/test_reverie_questions.py \
  services/orion-thought/tests/test_reverie_seed_ignores_auto_activate.py -q
# -> 68 passed in 3.73s

/mnt/scripts/Orion-Sapienform/.venv/bin/pytest \
  services/orion-cortex-exec/tests/test_felt_state_reader_reverie_lane.py -q
# -> 4 passed in 0.18s

python3 scripts/check_env_template_parity.py && python3 scripts/check_migration_required_by.py && python3 scripts/sync_local_env_from_example.py --check
# -> PASS (exit 0)
```

## Evals run

```text
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/pytest \
  orion/memory/pages/tests/test_origin_history_eval.py \
  orion/memory/pages/tests/test_origin_qa_eval.py -q
# -> 29 passed in 1.05s
```

## Docker/build/smoke checks

```text
No live services were built, restarted, or modified on this host. CI builds and runs Postgres-backed suites for the touched services.
```

## Review findings fixed

- Finding: Real-Postgres CI tests (`services/orion-hub/tests/test_self_question_door_pg.py` and `services/orion-durable-runs/tests/test_core_page_origin_postgres.py`) lacked the new `words_by` and `change_note` columns and passed 5 args to `UPSERT_SEED_SQL`.
  - Fix: Applied `manual_migration_evolving_self_patch1_v1.sql` (with minimal `self_concept_history` stub) and passed `words_by` as the 6th arg in `test_self_question_door_pg.py`; added `change_note text` and explicit `INSERT` column lists in `test_core_page_origin_postgres.py`.
  - Evidence: Both test files collect and pass cleanly locally, and CI Postgres jobs will run them against throwaway Postgres.
- Finding: `DAY_CORRECTION_GRANTED_SQL` in `orion/curiosity/self_now_cites.py` used `AND` instead of `CASE`, risking `UndefinedTable` from `has_table_privilege` before `orion_scope.orion_day_correction` exists; also UUID comparison against `shown_day_correction_ids` did not normalize case/hyphens.
  - Fix: Switched `DAY_CORRECTION_GRANTED_SQL` to `CASE WHEN to_regclass(...) IS NOT NULL THEN has_table_privilege(...) ELSE false END` and normalized UUIDs with `str(uuid.UUID(...))`.
  - Evidence: Pinned in `orion/curiosity/tests/test_self_now_cites.py` (`test_day_correction_granted_sql_uses_case_not_and`, `test_ungranted_orion_day_correction_requires_shown_id`).
- Finding: Transient Postgres errors during prior lookup in `_mirror_self_now_definition` (or a failed `previous` read at kickoff) could fall into Case A (the split) and emit a fake `no_prior` / `split_change_note` or false refusal.
  - Fix: Added `_lookup_self_now_prior` in `services/orion-hub/scripts/curiosity_investigation.py` to propagate DB errors into `reason=could_not_be_checked`, and to check `LAST_SELF_NOW_VERSION_SQL` before emitting a split so existing lineage is preserved as `unreadable` instead of overwritten with `split_change_note`.
  - Evidence: Pinned in `services/orion-hub/tests/test_curiosity_self_inquiry.py` (`test_self_now_split_mirror_and_transient_prior_error_never_fakes_split`).
- Finding: `_gather_self_now_material` did not guard `pg_pool.acquire()` and skipped reading the local charter file when Postgres was unavailable; `_read_self_now_refusal_note` could return a stale in-memory note after an external Redis clear.
  - Fix: Wrapped `pg_pool.acquire()` in `try/except` returning degraded `SelfNowMaterial` that still reads the local charter file, and tracked `_self_now_refusal_redis_dirty` so clean `None` from Redis returns `""` while failed Redis writes still fall back to memory.
  - Evidence: Pinned in `services/orion-hub/tests/test_curiosity_self_inquiry.py` (`test_gather_self_now_material_handles_pool_error_and_still_reads_charter`, `test_self_now_row4_disagreement_publishes_with_cite_and_refuses_without`).
- Finding: Unused imports in `curiosity_investigation.py`, `UPSERT_ASK_SQL` not backfilling `words_by` on conflict, and `question_id` defaulting to `"anatomy.standing"` when `question is None`.
  - Fix: Cleaned unused imports, added `words_by = COALESCE(curiosity_self_questions.words_by, EXCLUDED.words_by)` in `UPSERT_ASK_SQL`, and defaulted `question_id` to `ANATOMY_QUESTION_ID`.
  - Evidence: Full test suite re-run green (`769 + 147 + 14 + 7 + 68 + 4` passed).
- Finding (Orion Round 1, Q3/Q5/Q6): (1) "independent cite" wording conflated "not your own words" with non-prose records (`grammar_acts`, `personality_choice`, `person_fact`); (2) code-written `change_note` fallbacks could be confused with Orion's own sentences; (3) an unlabeled `self.now` `:SelfDefinition` node in FalkorDB omitting `s.question_id` could be picked as an `anatomy.made_of` prior.
  - Fix: (1) Clarified docstrings, prompt instructions, and Hub refusal notes to describe independent cites as non-prose records (Juniper's words/corrections or structured person-fact/act/choice records) rather than Orion's own prose; (2) initially prefixed Hub notes with `[hub] `, then replaced with a real `change_note_by` column in Round 2 below; (3) updated body-only Cypher queries to also require `s.still_stands IS NULL AND s.change_note IS NULL` and updated Hub's `_read_self_context` to exclude `self.now` run ids.
  - Evidence: Unit tests in `orion/curiosity/tests/test_self_now.py` and `services/orion-hub/tests/test_curiosity_self_inquiry.py`.
- Finding (Orion Round 2, Q1/Q2/Q3/Q5): (1) Postgres-only `exclude_run_ids` missed refused `self.now` drafts that never mirrored, and swallowed read errors at DEBUG; (2) an out-of-order deploy where old `orion-durable-runs` omits `self_question_id` could misroute an unlabeled `self.now` node to `self:body`; (3) Row 1 `unchanged` photocopy rows with empty `s.evidence` lost the prior version's external `evidence_refs`; (4) a `[hub] ` text prefix on `change_note` is prose rather than a structural discriminator.
  - Fix: (1) Hub now records every `self.now` sitting's `run_id` at kickoff in Redis set `orion:curiosity:self_now:run_ids` (plus in-memory mirror), unions it with Postgres `SELF_NOW_ENTRY_IDS_SQL`, logs WARNING on failure, and declines to pick a body prior when the exclusion list cannot be built; (2) `_mirror_self_definition` also checks `_is_recorded_self_now_run(run_id)` before falling back to `anatomy.made_of`; (3) Row 1 `unchanged` photocopies carry forward the prior row's non-worldview external `evidence_refs` when `s.evidence` is empty; (4) added nullable `self_concept_history.change_note_by` (`"orion"` | `"hub"`) in the migration, `SelfConceptHistoryV1`, `SelfConceptHistorySQL`, and `decide_self_now_publish`, removing the `[hub] ` text prefix.
  - Evidence: New unit tests in `orion/curiosity/tests/test_self_now.py`, `services/orion-sql-writer/tests/test_self_concept_history_sql_shape.py`, and `services/orion-hub/tests/test_curiosity_self_inquiry.py` (263 tests pass, `check_migration_required_by.py` PASS).
- Finding (Orion Round 3, Q1/Q4/Q5/Q7): (1) A degraded/blind `self.now` sitting where `"previous"` or half+ of material sources were unreadable could still dispatch and burn cooldown; (2) `change_note` had no character cap; (3) body-only Cypher had not been executed read-only against live FalkorDB; (4) issue #5526 did not yet record `self_sense` before/after scores against v148.
  - Fix: (1) `_self_inquire` now gathers `self_now_material` before recording cooldown/daily count and skips (`self_now_material_unreadable`) whenever `"previous"` is unreadable or `len(unreadable) >= 4`; (2) added `SELF_CHANGE_NOTE_CAP = 500` via `fit_to_budget` in `build_self_definition` and `decide_self_now_publish` and noted the 500-char cap in `self_inquiry_prompt.py`; (3) ran `read_body_self_definition_count` and `read_latest_body_self_definition` read-only (`GRAPH.RO_QUERY`) against live FalkorDB `orion_worldview` (`total=172`, `body_n=172`, `n_excl_latest=171`); (4) added item 6 to issue #5526 for `self_sense` 5-key before/after scoring against v148.
  - Evidence: New unit tests (`test_change_note_is_capped_to_budget`, `test_blind_self_now_sitting_aborts_before_burning_cooldown_or_dispatching`) plus live read-only FalkorDB output above.

## Restart required

After merging to `main`, apply the additive migration first (post-pull rebuild applies it automatically), then rebuild and restart in order (`orion-sql-writer` -> readers -> `orion-hub` last):

```bash
docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < services/orion-sql-db/manual_migration_evolving_self_patch1_v1.sql
# Then rebuild/restart: orion-sql-writer, orion-cortex-exec, orion-thought, orion-durable-runs, and orion-hub last.
# Optional (requires Juniper's explicit yes via scripts/apply_orion_readonly_grant.py):
# python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-19_grant_orion_readonly_orion_day_correction.sql
```

## Risks / concerns

- Severity: medium
- Concern: Deploying `orion-hub` or readers before `manual_migration_evolving_self_patch1_v1.sql` is applied will fail queries selecting `change_note` or `words_by`.
- Mitigation: `ORION-MIGRATION-REQUIRED-BY` declares all five affected services (`orion-sql-writer, orion-hub, orion-cortex-exec, orion-thought, orion-durable-runs`), so the deploy migration gate blocks any rebuild until the migration is applied, and `HUB_CURIOSITY_SELF_NOW_ENABLED=false` provides an instant rollback switch for `self.now` sittings.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5525
