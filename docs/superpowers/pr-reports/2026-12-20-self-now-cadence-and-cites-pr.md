## Why this exists

Orion's daily `self.now` sitting ("Who am I now, and how have I been showing up?") was qualifying almost every day because routine chat and choice rows tripped the freshness gate, and every `unchanged` sitting was minting a brand-new copy of the standing `self:definition` row in `self_concept_history`. At the same time, the design spec's cite rule said a `moved` version needed a cite that was "not Orion's own words" even though structured records of Orion's deeds, choices, extracted person facts, and day corrections intentionally count alone.

## The broader arc

This follows the Evolving Self design (`docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`), which replaces the old parts-inventory self-definition with one standing self-answer (`self:definition`) backed by lived answers, behavioral showings, a shared reader across chat/stance/Prime, operational self-state, and contradiction checks.

## What came before

- PR #5525 (Patch 1, merged 2026-12-20) split `self:body` from `self:definition`, added the `self.now` sitting and `kind:id` cite verification, and left two open design questions from Orion's review (issue #5527 and issue #5528) for Juniper to settle.
- PR #5537 (merged 2026-12-20) added the `orion_scope.orion_day_correction` view and readonly gate for issue #5519, allowing `orion_day_correction` cites to open directly once the grant is applied.

## Related tickets

- Narrow the `self.now` freshness gate so always-on chat and choice traffic do not trigger daily sittings, and stamp `unchanged` sittings in place on the standing `self:definition` row instead of minting photocopy versions: Fixes #5527 (issue #5527).
- Settle the `moved` cite rule as "a record, not prose" and state plainly in the spec and code comments that structured records made by Orion count and do not stop every self-referential loop: Fixes #5528 (issue #5528).
- Tracks the `orion_scope.orion_day_correction` readonly view referenced when aligning stale spec notes: issue #5519.
- Sibling Patch 1 review follow-ups left intentionally outside this pull request: issue #5529 (addressed on `main` by commit `49d0aa8937`) and issue #5531 (rollback/withdraw path for a bad `self.now` row, queued after Patch 3 PR #5577 consolidates the current-self readers).

## What this changes

- Hub only makes `self.now` eligible when a change-meaningful source has a newer record than the standing row's write or last reaffirmation: lived answers whose whitespace-normalized text actually changed, took-on / let-go (`grammar_acts`), Juniper's corrections (`episode_memory_event`, `orion_day_correction`), or `page:origin` — never always-on chat or routine `personality_choice` rows.
- When Orion answers `self.now` with `still_stands = true` and empty text (Row 1) or identical text ignoring whitespace (Row 3), Hub stamps `reaffirmed_at`, `reaffirmed_count`, and `reaffirmed_run_id` in place on the standing `self:definition` row instead of publishing a duplicate version. Both the freshness gate and the `gather_self_now` `since` window advance to `GREATEST(created_at, COALESCE(reaffirmed_at, created_at))`, and the next sitting sees `(last reaffirmed YYYY-MM-DD)` / `(reaffirmed N times, last YYYY-MM-DD)` beside the standing version.
- `docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`, `orion/curiosity/self_now_cites.py`, and `services/orion-hub/README.md` state plainly that the cite rule is "a record, not prose" and list the loop caveats honestly.

## What this does not do

- Does not change live services or apply the migration to the live database — not verified on the running system yet (requires applying `services/orion-sql-db/manual_migration_evolving_self_reaffirm_v1.sql` and restarting `orion-sql-writer` and `orion-hub` after merge).
- Does not change `let_go` freshness SQL in `orion/curiosity/self_now_gather.py` (left untouched to avoid conflicting with Patch 3 PR #5577).
- Does not add a rollback/withdraw path for bad `self.now` rows (issue #5531) or backfill reaffirmation stamps onto historical `unchanged` rows.
- Does not change which cite kinds `verify_self_now_cites` accepts at runtime.

## Summary

- Narrowed `MATERIAL_FRESHNESS_QUERIES` in `orion/curiosity/self_now_gather.py` by dropping always-on `chat` (`chat_history_log`) and `choices` (`personality_choice`) and gating `lived` via `lag(content)` with outer `btrim(regexp_replace(..., '\s+', ' ', 'g'))` comparison so whitespace-only rewrites never trip the gate.
- Added additive nullable columns `reaffirmed_at`, `reaffirmed_count`, and `reaffirmed_run_id` to `self_concept_history` (`services/orion-sql-db/manual_migration_evolving_self_reaffirm_v1.sql` and `SelfConceptHistorySQL`).
- Updated `decide_self_now_publish`, Hub's `_mirror_self_now_definition`, and `REAFFIRM_SELF_DEFINITION_SQL` so Row 1 and Row 3 `unchanged` sittings stamp the current standing `self:definition` row in place (idempotent per `run_id`, monotonic on `reaffirmed_at`, guarded against stale superseded priors) without minting copy rows.
- Advanced `LAST_SELF_NOW_VERSION_SQL` and `self_now_row_last_checked_at()` to `GREATEST(created_at, COALESCE(reaffirmed_at, created_at))`, extended `SELF_NOW_ENTRY_IDS_SQL` and Hub's `_self_now_excluded_run_ids` to include `reaffirmed_run_id`, and rendered reaffirmation counts/dates in `self_now_section`.
- Aligned `docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`, `orion/curiosity/self_now_cites.py`, `orion/curiosity/self_inquiry_prompt.py`, `services/orion-hub/README.md`, and `config/integration/postgres_table_writers.yaml` to "a record, not prose" (issue #5528) and in-place reaffirmation (issue #5527).

## Outcome moved

- Prevents `self.now` from firing daily on background chat/choice activity and stops `unchanged` sittings from accumulating photocopy `self:definition` versions that pollute readers and `page:origin` sampling.
- Removes the spec/code mismatch on what counts as an independent cite for `moved` `self.now` versions.

## Current architecture

Before this patch:
- `orion/curiosity/self_now_gather.py` queried 8 sources in `MATERIAL_FRESHNESS_QUERIES`, including `chat_history_log` (`source = 'hub_orion'`), `personality_choice`, and raw `max(created_at)` on `self:lived:*` rows.
- `decide_self_now_publish` (`orion/curiosity/self_inquiry.py`) and `_mirror_self_now_definition` (`services/orion-hub/scripts/curiosity_investigation.py`) published a new `self_concept_history` row on `orion:self_concept:history:write` for Row 1 (`still_stands = true`, empty text) and Row 3 (same text), carrying forward prior external cites via `_read_prior_external_evidence`.
- `LAST_SELF_NOW_VERSION_SQL` anchored freshness and `since` solely on `created_at`.
- `docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md` described the cite rule as "not Orion's own words" while `orion/curiosity/self_now_cites.py` implemented "a record, not prose".

## Architecture touched

- **Postgres schema & writer model:** `services/orion-sql-db/manual_migration_evolving_self_reaffirm_v1.sql` (`ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-hub`), `services/orion-sql-writer/app/models/self_concept_history.py`, `config/integration/postgres_table_writers.yaml`.
- **Shared curiosity contracts & gather/prompt code:** `orion/curiosity/self_now_gather.py`, `orion/curiosity/self_now.py`, `orion/curiosity/self_now_cites.py`, `orion/curiosity/self_inquiry.py`, `orion/curiosity/self_inquiry_prompt.py`, `orion/schemas/self_concept_history.py`.
- **Hub runtime:** `services/orion-hub/scripts/curiosity_investigation.py` (`_self_now_pool`, `_read_last_self_now_version_at`, `_self_now_excluded_run_ids`, `_mirror_self_now_definition`, `_reaffirm_self_now_definition`) and `services/orion-hub/README.md`.
- **Design spec & tests:** `docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`, `orion/curiosity/tests/test_self_now.py`, `orion/curiosity/tests/test_self_now_gather.py`, `services/orion-hub/tests/test_curiosity_self_inquiry.py`, `services/orion-hub/tests/test_self_question_door_pg.py`, `services/orion-sql-writer/tests/test_self_concept_history_sql_shape.py`.

## Files changed

- `services/orion-sql-db/manual_migration_evolving_self_reaffirm_v1.sql`: additive nullable `reaffirmed_at`, `reaffirmed_count`, and `reaffirmed_run_id` columns on `self_concept_history`.
- `services/orion-sql-writer/app/models/self_concept_history.py`: adds the three nullable reaffirmation columns to `SelfConceptHistorySQL`.
- `orion/schemas/self_concept_history.py`: documents in-place reaffirmation for `self.now` while keeping `"unchanged"` valid for historical and `self:body` rows.
- `orion/curiosity/self_now_gather.py`: narrows `MATERIAL_FRESHNESS_QUERIES`, adds `REAFFIRM_SELF_DEFINITION_SQL` and `self_now_row_last_checked_at()`, updates `NEWEST_SELF_DEFINITION_SQL`, `LAST_SELF_NOW_VERSION_SQL`, `SELF_NOW_ENTRY_IDS_SQL`, and `gather_self_now`.
- `orion/curiosity/self_now.py`: adds `previous_reaffirmed_day` and `previous_reaffirmed_count` to `SelfNowMaterial` and renders them in `_previous_lines`.
- `orion/curiosity/self_now_cites.py`: clarifies module docstring and per-kind comments to "a record, not prose" with explicit loop caveats (issue #5528).
- `orion/curiosity/self_inquiry.py`: adds `reaffirm_in_place` to `SelfNowDecision` for Row 1 and Row 3 unchanged outcomes and updates prior-unreadable refusal wording.
- `orion/curiosity/self_inquiry_prompt.py`: updates prompt write rules to describe in-place reaffirmation instead of copying.
- `services/orion-hub/scripts/curiosity_investigation.py`: stamps unchanged `self.now` sittings in place via `_reaffirm_self_now_definition`, handles superseded priors without clobbering refusal notes, uses `self_now_row_last_checked_at()`, includes `reaffirmed_run_id` in `_self_now_excluded_run_ids`, and removes dead `_read_prior_external_evidence`.
- `services/orion-hub/README.md`: updates Evolving Self documentation for narrowed freshness, in-place reaffirmation, and "a record, not prose".
- `config/integration/postgres_table_writers.yaml`: points `orion-hub`'s `[UPDATE, SELECT]` writer entry on `public.self_concept_history` at the live `curiosity_investigation.py` path (while noting the one-shot backfill script).
- `docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`: updates Part 1 pick rule, Part 3 4-row table, cite rule prose/table, schema section, stale `orion_day_correction` notes, and acceptance checks 2 and 3.
- `orion/curiosity/tests/test_self_now.py`, `orion/curiosity/tests/test_self_now_gather.py`, `services/orion-hub/tests/test_curiosity_self_inquiry.py`, `services/orion-hub/tests/test_self_question_door_pg.py`, `services/orion-sql-writer/tests/test_self_concept_history_sql_shape.py`: unit, contract, migration-pin, and real-Postgres tests for all new paths.

## Schema / bus / API changes

- Added: three nullable columns on `public.self_concept_history`: `reaffirmed_at timestamptz`, `reaffirmed_count integer`, `reaffirmed_run_id text` (`manual_migration_evolving_self_reaffirm_v1.sql`).
- Removed: none (dead Hub helper `_read_prior_external_evidence` and `SELF_CONCEPT_EVIDENCE_SQL` removed).
- Renamed: none.
- Behavior changed: Row 1 and Row 3 `unchanged` `self.now` sittings now `UPDATE` the current standing `self:definition` row directly from Hub (using Hub's existing `GRANT SELECT, UPDATE ON public.self_concept_history TO orion_hub`) instead of publishing a copy row to `orion:self_concept:history:write`. `MATERIAL_FRESHNESS_QUERIES` no longer includes `chat` or `choices`, and `lived` requires a normalized text change.
- Compatibility notes: `SelfConceptHistoryV1` intentionally omits the three reaffirmation columns so bus inserts cannot forge reaffirmations. Apply the additive migration before restarting `orion-sql-writer` and `orion-hub`.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: not applicable (no env keys changed)
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: not applicable (no `.env_example` changed)
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/pytest \
  orion/curiosity/tests/test_self_now.py \
  orion/curiosity/tests/test_self_now_gather.py \
  orion/curiosity/tests/test_self_now_cites.py \
  orion/curiosity/tests/test_self_now_readers.py \
  orion/curiosity/tests/test_self_showing_gather.py \
  services/orion-sql-writer/tests/test_self_concept_history_sql_shape.py
-> 41 passed, 1 warning in 3.20s

/mnt/scripts/Orion-Sapienform/.venv/bin/pytest tests/test_sql_grant_scan.py
-> 99 passed (part of 140 passed in 93.13s)

PYTHONPATH=services/orion-hub:. /mnt/scripts/Orion-Sapienform/.venv/bin/pytest \
  services/orion-hub/tests/test_curiosity_self_inquiry.py \
  services/orion-hub/tests/test_curiosity_investigation.py
-> 227 passed in 5.55s

PYTHONPATH=services/orion-hub:. /mnt/scripts/Orion-Sapienform/.venv/bin/pytest \
  services/orion-hub/tests/test_self_question_door_pg.py --collect-only
-> 2 tests collected (runs against real PostgreSQL in CI workflow self-question-door-tests.yml)

/mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_postgres_table_writers.py
-> check_postgres_table_writers: ok (405 tables with a writer, 52 shared, 48 unattributed, 31 services; merge base 803cbaa327)

/mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_migration_required_by.py
-> migration REQUIRED-BY declarations OK (1 new migration file(s) vs origin/main)

/mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/orion_sql_read.py \
  "SELECT btrim(regexp_replace(E'\n\t  Hello   \n\tworld.\r\n ', '\s+', ' ', 'g')) = btrim(regexp_replace('Hello world.', '\s+', ' ', 'g')) AS equal_ok, btrim(regexp_replace(E'\n\t  Hello   \n\tworld.\r\n ', '\s+', ' ', 'g')) AS norm"
-> t|Hello world.
```

## Evals run

```text
No behavioral LLM eval changed; cite-check and self.now decision logic is deterministic and covered by the unit and real-Postgres SQL suites above.
```

## Docker/build/smoke checks

```text
Not rebuilt or deployed locally (per repo safety rules; live deploy waits on Juniper's merge and explicit approval).
Migration parser check:
/mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_sql_migrations_applied.py --file manual_migration_evolving_self_reaffirm_v1.sql
-> parsed cleanly, reporting the 3 new columns as [missing] on live DB until applied.
```

## Review findings fixed

- Finding: `regexp_replace(btrim(content), '\s+', ' ', 'g')` in `MATERIAL_FRESHNESS_QUERIES["lived"]` did not strip leading/trailing `\n`, `\r`, or `\t` in PostgreSQL because single-argument `btrim` only strips ASCII space.
  - Fix: Inverted nesting to `btrim(regexp_replace(content, '\s+', ' ', 'g'))` and `btrim(regexp_replace(prev_content, '\s+', ' ', 'g'))`.
  - Evidence: Verified read-only against PostgreSQL (`t|Hello world.`) and added real-Postgres whitespace test in `services/orion-hub/tests/test_self_question_door_pg.py`.
- Finding: `REAFFIRM_SELF_DEFINITION_SQL` did not verify `$3` was still the newest standing `self.now` row, so a stale sitting finishing after a newer `moved` version could stamp `reaffirmed_at` on the superseded row and clear the refusal note.
  - Fix: Added `AND entry_id = (SELECT entry_id FROM self_concept_history WHERE concept_id = 'self:definition' AND change_note IS NOT NULL ORDER BY created_at DESC LIMIT 1)` and monotonic `GREATEST(COALESCE(reaffirmed_at, $1), $1)` to `REAFFIRM_SELF_DEFINITION_SQL`; updated `_reaffirm_self_now_definition` to distinguish `superseded` from `failed` and leave refusal notes untouched when superseded.
  - Evidence: `test_self_now_reaffirm_missing_and_superseded_handling` (Hub unit) and `test_self_now_reaffirm_and_lived_freshness_in_real_sql` (real Postgres).
- Finding: `SELF_NOW_ENTRY_IDS_SQL` omitted `reaffirmed_run_id`, weakening Postgres fallback exclusion for `anatomy.made_of` after a Redis flush.
  - Fix: Selected `entry_id, reaffirmed_run_id` in `SELF_NOW_ENTRY_IDS_SQL` and added non-empty `reaffirmed_run_id` values in `_self_now_excluded_run_ids`.
  - Evidence: `test_self_now_excluded_run_ids_includes_reaffirmed_run_id_from_postgres` and real-Postgres check in `test_self_question_door_pg.py`.
- Finding: Test gaps (no real-Postgres SQL test, `missing_reaffirm` unused, `_gather_self_now_material` watermark forwarding untested, migration header/columns unpinned).
  - Fix: Added `test_self_now_reaffirm_and_lived_freshness_in_real_sql`, `test_self_now_reaffirm_missing_and_superseded_handling`, `test_gather_self_now_material_forwards_reaffirmed_at_as_since`, and `test_reaffirm_migration_declares_required_by_and_additive_columns`.
  - Evidence: All unit/shape tests pass locally; real-Postgres test executes in `.github/workflows/self-question-door-tests.yml`.
- Finding: Stale `orion_day_correction` notes in `2026-12-17-orion-evolving-self-design.md`, stale photocopy wording in `self_inquiry.py` / `services/orion-hub/README.md` / `_mirror_self_definition`, misleading `change_note_chars` log field, and `postgres_table_writers.yaml` pointing `orion-hub` `UPDATE` only at the one-shot backfill script.
  - Fix: Updated all five locations cleanly; `check_postgres_table_writers.py` passes.
  - Evidence: `git diff` and `check_postgres_table_writers.py` exit 0.

## Restart required

After merge, apply the additive migration first, then rebuild and restart `orion-sql-writer` and `orion-hub` (in that order):

```bash
docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
  < services/orion-sql-db/manual_migration_evolving_self_reaffirm_v1.sql
docker compose -f services/orion-sql-writer/docker-compose.yml up -d --build
docker compose -f services/orion-hub/docker-compose.yml up -d --build
```

## Risks / concerns

- Severity: Low
- Concern: Restarting `orion-hub` before applying `manual_migration_evolving_self_reaffirm_v1.sql` would cause `LAST_SELF_NOW_VERSION_SQL` / `NEWEST_SELF_DEFINITION_SQL` / `SELF_NOW_ENTRY_IDS_SQL` to fail on the missing `reaffirmed_*` columns (failing closed for `self.now` and `anatomy.made_of` prior selection).
- Mitigation: Migration declares `-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-hub` so `scripts/apply_post_pull_migrations.py` applies the additive DDL automatically before rebuilding either service; the manual apply order is also listed above.

## PR link

Pending creation.
