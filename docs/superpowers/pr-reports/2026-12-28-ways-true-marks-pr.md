## Why this exists

Almost every turn in which Orion uses a helper or context-mode shell tool is marked today as having read outside content, even when it only looked at local repo files or Orion's own records. Without fixing those false marks — and separating first-hand outside reads from second-hand reads of Orion's own marked ordinary pages — almost nothing Orion learns on a pursuit or writes as a way could ever come back to them as a reminder.

## The broader arc

This is Patch 1 ("Marks that are true") of the merged map-and-ways design (`docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md` and `docs/superpowers/specs/2026-12-28-orion-map-and-ways-build.md`), under epic issue #5159 (persistent presence and mesh cognition).

## What came before

- PR #6010 merged the map-and-ways design after Orion's 3/3 approval and Juniper's merge; this PR builds its first patch.
- PR #6006 and PR #6007 shipped the pursuit daily-letter section, skill pages, pursuit arcs, and dig mark persistence that this PR extends to all wiki page kinds and two mark strengths.

## Related tickets

- Persistent presence and mesh cognition arc: issue #5159.

## What this changes

- Helpers (`Agent` / `Task`) and context-mode shell tools (`ctx_execute` / `ctx_batch_execute`) are judged by what they actually read instead of marking every turn blindly, failing closed whenever a helper fails, runs in the background, spawns a nested helper, or finishes with a missing or higher tool-use count.
- Every scratch wiki page kind carries its outside-content mark, in two strengths: first-hand (`outside_content`) for skill/way pages and direct outside reads, and second-hand (`second_hand`) for marked ordinary pages so opening one never holds Orion's working notes back while still traveling with notes and pursuit trails.
- `orion-durable-runs` reads `orion_pursuit_moment` and `orion_pursuit_step` by explicit named columns (and detects `second_hand` columns at runtime) so additive migrations never break running trails.
- `dig turn-steps` hides a helper's report whenever any child call took in outside content or printed a mark, and shows clean helpers.

## What this does not do

- Does not yet build the map (`wiki about`, `wiki map`), ways (`wiki way`), reminders, prediction-service bets, or Hub clear button (those are Patch 2 and Patch 3).
- Does not deploy or migrate any live service; not verified on the running system yet.

## Summary

Implements Patch 1 ("Marks that are true") of `docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md` and `docs/superpowers/specs/2026-12-28-orion-map-and-ways-build.md` (PR #6010).

### Technical changes

1. **Helpers and context-mode judging (`orion/harness/working_notes.py`):**
   - Removed `Agent` and `Task` from opaque-by-default tools. `OutsideContent` tracks each helper's `parent_tool_use_id` child calls, `tool_use_result.totalToolUseCount`, and `system` `task_started` / `task_notification` frames per Section 9's table.
   - Context-mode shell tools (`ctx_execute`, `ctx_batch_execute`) are judged by their shell commands like `Bash`, failing closed on non-shell languages, `background=True`, or malformed inputs.

2. **Two strengths of mark (`outside_content` vs `second_hand`):**
   - Every wiki page kind carries a mark (`orion/dig/wiki.py`). Skill/way pages emit first-hand `MARKED PAGE` / `UNCHECKED PAGE`; ordinary pages emit `SECOND-HAND PAGE` / `UNCHECKED ORDINARY PAGE` without refusing to open or holding working notes back.
   - Direct file reads of scratch wiki pages via `Read`, `Bash`, or context-mode shell tools are checked via `check_wiki_file_mark` (excluding `.agents/wiki/` repo docs). Hand-written files with no matching `.v<n>.md` version file are never judged clean.
   - `second_hand` propagates through `HarnessRunV1`, `LiveTurn`, `PursuitTurnEndV1` (omitted on the wire when empty), `OrionPursuitMomentV1`, `PursuitTrailV1`, `trail.py` (`SECOND-HAND TRAIL`, distinct from `MARKED TRAIL`), and live working-notes carry batches (never from `held_back` batches).
   - `wiki.turn_marks` checks both `outside_content` and `second_hand` (including `unchecked_page:` filtering and treating absent `second_hand` from older governors as empty so past clean turns are not retroactively un-judged).

3. **Named columns and additive migration (`services/orion-durable-runs/app/pursuit_store.py`, `services/orion-sql-db/manual_migration_orion_pursuit_second_hand_v1.sql`):**
   - Replaced `SELECT *` on `orion_pursuit_moment` and `orion_pursuit_step` with explicit named column lists so future additive migrations never break running services.
   - `Pursuits._supports_second_hand()` detects whether the `second_hand` columns exist yet so `orion-durable-runs` deploys cleanly before the migration is applied, with zero downtime.

4. **`dig turn-steps` (`orion/dig/turn_steps.py`) and `dig pursue show` (`orion/dig/pursuit.py`):**
   - `turn_steps.py` tracks `parent_tool_use_id`, `tool_use_result`, and `run_in_background` (preserved even on truncated inputs), hiding a helper's report whenever any child call took in outside content or printed a `MARKED` token, or when the helper failed/was uncounted/async.
   - `dig pursue show` prepends top-level `"mark": SECOND-HAND TRAIL` on saved JSON for second-hand trails.

## Tests run

- `orion/harness/tests/test_working_notes.py`, `orion/dig/tests/test_turn_steps.py`, `orion/dig/tests/test_wiki.py`, `orion/dig/tests/test_wiki_skills.py`, `orion/pursuit/tests/`, `tests/test_agents_wiki.py`, `tests/test_no_personal_terms.py`: **214 passed**
- `services/orion-hub/tests/test_pursuit_turn_end.py`, `services/orion-hub/tests/test_pursuit_routes.py`: **32 passed**
- `services/orion-durable-runs/tests/test_pursuit_now.py`: **3 passed**
- Postgres integration suite (`test_pursuit_store_postgres.py`, updated with `orion_pursuit_second_hand_v1` idempotency): runs on CI (`ORION_ADMISSION_TEST_DSN` not set locally; UNVERIFIED locally).

## Review findings fixed

- Foreground `Agent` helpers emit `task_started`/`task_notification` in live streams:
  - Fix: only mark `in_background` on explicit background flags or unseen task ids.
  - Evidence: `test_helper_table_every_row` in `orion/harness/tests/test_working_notes.py`.
- Deploy-order deadlock on `second_hand` columns in `pursuit_store.py`:
  - Fix: added `_supports_second_hand()` runtime column detection and added `orion_pursuit_second_hand_v1` to `test_pursuit_store_postgres.py`.
  - Evidence: `services/orion-durable-runs/app/pursuit_store.py`, `services/orion-durable-runs/tests/test_pursuit_store_postgres.py`.
- `.agents/wiki/*.md` false-positive matching on `Read`/`Bash`:
  - Fix: restricted `Read` to resolved `wiki_dir` and excluded `.agents/wiki/` in shell matching; added context-mode wiki file read scanning and fail-closed `background=True`.
  - Evidence: `test_repo_agents_wiki_docs_are_not_scratch_wiki_and_ctx_reads_are_checked`.
- `wiki.turn_marks` `unchecked_page:` classification in `second_hand`, `turn_steps.py` `tool_use_result` / `run_in_background` / `_marked_words`, `observe_carry` on `held_back` batches, and `dig pursue show` top-level `SECOND-HAND TRAIL` mark:
  - Fix: updated all four and covered with unit tests.
  - Evidence: 249 unit tests passing.

## Deploy order (after merge to `main`; do not deploy without Juniper's yes)

1. `orion-durable-runs` (named-column reads + `second_hand` runtime column detection).
2. Apply `services/orion-sql-db/manual_migration_orion_pursuit_second_hand_v1.sql`.
3. Apply Orion's read grant (`python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-26_grant_orion_readonly_orion_pursuit.sql`, which checks against `origin/main`) and run `make check-grants-live`.
4. `orion-hub` (`LiveTurn` + `PursuitTurnEndV1` `second_hand`).
5. `orion-harness-governor` and Orion's sandbox together (both come from the same repo pull; if an older governor ever read a new `sh:` shown-marks line, its `fullmatch` would fail and stamp `dig_marks_unread` as a first-hand reason rather than dropping the batch).
