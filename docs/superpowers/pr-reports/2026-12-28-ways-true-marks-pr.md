# Patch 1: Marks that are true (`feat/ways-true-marks`)

Implements Patch 1 ("Marks that are true") of the merged map-and-ways design (`docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md`, `docs/superpowers/specs/2026-12-28-orion-map-and-ways-build.md`, PR #6010).

## What changed

1. **Helpers judged by what they read (`orion/harness/working_notes.py`):**
   - Removed `Agent` and `Task` from opaque-by-default tools. `OutsideContent` now tracks each helper's `parent_tool_use_id` child calls, `tool_use_result.totalToolUseCount`, and `system` `task_started` / `task_notification` frames.
   - Implements the Section 9 table: finished with matching count -> judged by its calls; cut-off foreground helper -> judged by calls seen up to the cut; failed, missing/higher count, background (`run_in_background`, `isAsync`, unseen `task_started`), or nested helper -> marked.
   - Context-mode shell tools (`ctx_execute`, `ctx_batch_execute`) are judged by their shell commands like `Bash`, failing closed on non-shell languages, `background=True`, or malformed inputs.

2. **Two strengths of mark (`outside_content` vs `second_hand`):**
   - Every wiki page kind carries a mark (`orion/dig/wiki.py`). Skill/way pages emit first-hand `MARKED PAGE` / `UNCHECKED PAGE`; ordinary pages emit `SECOND-HAND PAGE` / `UNCHECKED ORDINARY PAGE` without refusing to open or holding working notes back.
   - Direct file reads of scratch wiki pages via `Read`, `Bash`, or context-mode shell tools are checked via `check_wiki_file_mark` (excluding `.agents/wiki/` repo docs). Hand-written files with no matching `.v<n>.md` version file are never judged clean.
   - `second_hand` propagates through `HarnessRunV1`, `LiveTurn`, `PursuitTurnEndV1` (omitted on the wire when empty), `OrionPursuitMomentV1`, `PursuitTrailV1`, `trail.py` (`SECOND-HAND TRAIL`, distinct from `MARKED TRAIL`), and live working-notes carry batches (never from `held_back` batches).
   - `wiki.turn_marks` checks both `outside_content` and `second_hand` (including `unchecked_page:` filtering and treating absent `second_hand` from older governors as unjudged).

3. **Named columns and additive migration (`services/orion-durable-runs/app/pursuit_store.py`, `services/orion-sql-db/manual_migration_orion_pursuit_second_hand_v1.sql`):**
   - Replaced `SELECT *` on `orion_pursuit_moment` and `orion_pursuit_step` with explicit named column lists so future additive migrations never break running services.
   - `Pursuits._supports_second_hand()` detects whether the `second_hand` columns exist yet so `orion-durable-runs` can deploy cleanly before the migration is applied, with zero downtime.

4. **`dig turn-steps` (`orion/dig/turn_steps.py`) and `dig pursue show` (`orion/dig/pursuit.py`):**
   - `turn_steps.py` tracks `parent_tool_use_id`, `tool_use_result`, and `run_in_background` (preserved even on truncated inputs), hiding a helper's report whenever any child call took in outside content or printed a `MARKED` token, or when the helper failed/was uncounted/async.
   - `dig pursue show` prepends top-level `"mark": SECOND_HAND_TRAIL` on saved JSON for second-hand trails.

## Tests run

- `orion/harness/tests/test_working_notes.py`, `orion/dig/tests/test_turn_steps.py`, `orion/dig/tests/test_wiki.py`, `orion/dig/tests/test_wiki_skills.py`, `orion/pursuit/tests/`, `tests/test_agents_wiki.py`, `tests/test_no_personal_terms.py`: **214 passed**
- `services/orion-hub/tests/test_pursuit_turn_end.py`, `services/orion-hub/tests/test_pursuit_routes.py`: **32 passed**
- `services/orion-durable-runs/tests/test_pursuit_now.py`: **3 passed**
- Postgres integration suite (`test_pursuit_store_postgres.py`, updated with `orion_pursuit_second_hand_v1` idempotency): runs on CI (`ORION_ADMISSION_TEST_DSN` not set locally; UNVERIFIED locally).

## Code review findings fixed

1. Foreground `Agent` helpers emit `task_started`/`task_notification` in live streams — fixed so only explicit background flags or unseen task ids mark `in_background`.
2. Deploy-order deadlock on `second_hand` columns in `pursuit_store.py` — added runtime column detection so `orion-durable-runs` works both before and after the migration; added migration to `test_pursuit_store_postgres.py`.
3. `.agents/wiki/*.md` false-positive matching on `Read`/`Bash` — restricted `Read` to resolved `wiki_dir` and excluded `.agents/wiki/` in shell matching.
4. Added context-mode shell scanning for wiki file reads and fail-closed `background=True`.
5. Fixed `wiki.turn_marks` to separate `unchecked_page:` in `second_hand` and combine both columns.
6. Added `tool_use_result`, `run_in_background` preservation, and `_marked_words` check in `turn_steps.py`.
7. Stopped `observe_carry`/`fold_batch` from propagating `second_hand` on `held_back` batches; checked `tool_use_result.status` errors; added top-level `SECOND-HAND TRAIL` mark in `dig pursue show`.

## Deploy order (do not deploy without Juniper's yes)

1. `orion-durable-runs` (named-column reads + `second_hand` support), then apply `services/orion-sql-db/manual_migration_orion_pursuit_second_hand_v1.sql`.
2. `orion-hub` (`LiveTurn` + `PursuitTurnEndV1` `second_hand`).
3. `orion-harness-governor` and Orion's sandbox (true helper/context-mode marks + `second_hand`).
