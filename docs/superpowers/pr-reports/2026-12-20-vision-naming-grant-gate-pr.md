## Why this exists

Orion's camera-naming read view (`orion_scope.vision_naming_answer`) is live on the database, but the blind gate does not yet check that it stays present. If a later migration or table rebuild dropped that view, the blind gate would stay green instead of reporting `grant_missing`. This change adds `scripts/sql/2026-12-18_grant_orion_readonly_vision_naming.sql` to `GRANT_FILES` in `scripts/check_orion_readonly_blind_live.py` so the forward check catches a dropped view.

## The broader arc

This finishes the camera-naming grant follow-up under the `orion_readonly` blind-arm and grant-parity work (no single epic file; checked `docs/superpowers/specs/` and open issues `#4040`, `#5374`, `#5488`, `#5493`). The wider effort keeps Orion's read-only database role explicit: every granted view is recorded in `scripts/sql/`, applied through `scripts/apply_orion_readonly_grant.py`, and checked forward by `scripts/check_orion_readonly_blind_live.py`.

## What came before

- PR #5479 added `scripts/sql/2026-12-18_grant_orion_readonly_vision_naming.sql` and intentionally left it out of `GRANT_FILES` until the SQL file was applied on the live database.
- On 2026-12-19, `scripts/sql/2026-12-18_grant_orion_readonly_vision_naming.sql` was applied live through `scripts/apply_orion_readonly_grant.py`, opening `orion_scope.vision_naming_answer` while keeping `public.orion_ask` closed.
- PR #5537 wired `2026-12-19_grant_orion_readonly_orion_day_correction.sql` into `GRANT_FILES` using the same forward-check test pattern.

## Related tickets

- Adds the already-applied camera-naming grant file to the blind gate's forward `GRANT_FILES` list so a dropped view fails the check: Fixes #5488 (issue #5488).
- Opened the camera-naming view without picture references and was closed with live proof after the 2026-12-19 apply: issue #5374.
- Tracks the separate design question of whether to expose `answer_detail->>'action'` for story verdicts without pictures: issue #5493.
- Tracks the broader gap that no automated check verifies every grant file in `scripts/sql/` is applied live: issue #4040.

## What this changes

After this merges, the live blind gate (`scripts/check_orion_readonly_blind_live.py`, run on deploys and every two hours by cron) requires `orion_scope.vision_naming_answer` to remain readable by `orion_readonly` and reports `grant_missing` if it is dropped or revoked. It only reports: a deploy goes on either way. It also adds the grant file to the copy-paste `APPLY` helper line and verifies the drop-detection path against real Postgres in CI (`orion_readonly blind-arm guard`).

## What this does not do

This does not change the columns or filter of `orion_scope.vision_naming_answer` (story verdicts remain on issue #5493), does not run any live database migration or grant apply (the view is already live), and does not solve the general unapplied-grant-file check in issue #4040.

## Summary

- Added `scripts/sql/2026-12-18_grant_orion_readonly_vision_naming.sql` to `GRANT_FILES` in `scripts/check_orion_readonly_blind_live.py`.
- Updated the stale "not in GRANT_FILES / not applied" comments in `scripts/sql/2026-12-18_grant_orion_readonly_vision_naming.sql` and `.github/workflows/orion-readonly-blind-guard.yml`.
- Added unit and throwaway-Postgres forward-check tests in `tests/test_orion_readonly_vision_identity_and_gpu_leases_grant_sql.py` proving that dropping `orion_scope.vision_naming_answer` fails `gate.problems(...)` with `grant_missing`.
- Verified against the live database (read-only) that `orion_scope.vision_naming_answer` is readable by `orion_readonly` and `GRANT_FILES` has zero missing relations.

## Outcome moved

Closes the silent-drop window on `orion_scope.vision_naming_answer`: any later revoke or view drop now makes the blind gate report `grant_missing`, on deploys and between them. Nothing is blocked: the deploy proceeds (`check_blind_gate` in `scripts/rebuild_services_from_git_diff.sh` never fails the run, and `ORION_POST_PULL_BLIND_GATE=0` turns that step off). The effect is a recorded `BLIND_GATE failed` line, plus an alert at session start from `scripts/check_rebuild_log.py` once the last two `BLIND_GATE` lines failed with the same `reason=`. A deploy's line goes to `~/.orion/post_pull_rebuild.log`. The two-hour cron's line goes there and to `logs/orion-readonly-blind-gate.log`.

## Current architecture

`scripts/check_orion_readonly_blind_live.py` checks `orion_readonly` grants in two directions: reverse (`named_anywhere()` over `scripts/sql/*.sql`) and forward (`GRANT_FILES`). Because `2026-12-18_grant_orion_readonly_vision_naming.sql` was omitted from `GRANT_FILES` before live apply, dropping `orion_scope.vision_naming_answer` passed both checks silently.

## Architecture touched

- `scripts/check_orion_readonly_blind_live.py`: `GRANT_FILES` (and derived `_COPY_PASTE_FILES` / `APPLY`).
- `.github/workflows/orion-readonly-blind-guard.yml`: comment only.
- `scripts/sql/2026-12-18_grant_orion_readonly_vision_naming.sql`: header comment only (SQL statements unchanged).
- `tests/test_orion_readonly_vision_identity_and_gpu_leases_grant_sql.py`: forward-check unit and throwaway-Postgres drop test.

## Files changed

- `scripts/check_orion_readonly_blind_live.py`: added `scripts/sql/2026-12-18_grant_orion_readonly_vision_naming.sql` to `GRANT_FILES`.
- `scripts/sql/2026-12-18_grant_orion_readonly_vision_naming.sql`: updated header comment to reflect live apply and `GRANT_FILES` inclusion.
- `.github/workflows/orion-readonly-blind-guard.yml`: updated workflow comment for the camera-naming view.
- `tests/test_orion_readonly_vision_identity_and_gpu_leases_grant_sql.py`: added `test_the_live_gate_checks_the_naming_file_forward`, throwaway-Postgres `DROP VIEW` forward-check assertion, strict query matching in `_fake_read_with_readable`, live-DB URI guard, and transaction-safe `finally:` cleanup.
- `docs/superpowers/pr-reports/2026-12-20-vision-naming-grant-gate-pr.md`: this report.

## Schema / bus / API changes

- Added: none.
- Removed: none.
- Renamed: none.
- Behavior changed: `scripts/check_orion_readonly_blind_live.py` now checks `orion_scope.vision_naming_answer` in its forward `GRANT_FILES` pass.
- Compatibility notes: `orion_scope.vision_naming_answer` is already live on `athena` (verified read-only before opening this PR).

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: N/A.
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: N/A.
- skipped keys requiring operator action: none.

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest -q -rs -p no:cacheprovider \
  tests/test_orion_readonly_vision_identity_and_gpu_leases_grant_sql.py \
  tests/test_orion_readonly_blind_and_sky_sources_sql.py \
  tests/test_orion_readonly_turn_record_arm_blind_sql.py \
  tests/test_orion_readonly_orion_day_correction_grant_sql.py \
  tests/test_apply_orion_readonly_grant.py \
  tests/test_orion_readonly_blind_between_deploys.py \
  tests/test_session_start_readonly_grants.py
# 62 passed, 7 skipped in 1.60s (throwaway-Postgres tests run in CI's orion_readonly blind-arm guard)
```

## Evals run

```text
No model/LLM eval harness applies; this is a deterministic SQL grant-gate check.
```

## Docker/build/smoke checks

```text
# Live read-only check from this worktree against athena Postgres:
vision_naming_answer_readable: True
missing_from_grant_files: []
```

## Review findings fixed

- Finding: `finally:` in `test_the_naming_file_opens_vision_cards_and_leaves_the_table_closed` called `conn.rollback()` while `conn.autocommit` could still be `True`, which could raise `InFailedSqlTransaction` and mask an earlier failure if a SQL statement aborted inside `BEGIN...COMMIT`.
  - Fix: Guarded `if not conn.autocommit: conn.rollback()`, set `conn.autocommit = True`, and executed `cur.execute("ROLLBACK")` before the `DROP` statements.
  - Evidence: `tests/test_orion_readonly_vision_identity_and_gpu_leases_grant_sql.py` (62 passed, 7 skipped).
- Finding: `assert any(...)` on `gate.problems(...)` could hide unexpected extra problems or misattributed grant files.
  - Fix: Switched both assertions to exact list equality pinning `("grant_missing", f"orion_readonly cannot read orion_scope.vision_naming_answer ({NAMING.name})")`.
  - Evidence: `tests/test_orion_readonly_vision_identity_and_gpu_leases_grant_sql.py` (62 passed, 7 skipped).
- Finding: `_fake_read_with_readable` had a catch-all fallback returning `readable` for any unrecognized query, and the throwaway-Postgres tests lacked a guard against running on a live `conjourney` URI.
  - Fix: Matched `query == gate.READABLE_SQL` explicitly, raised `AssertionError` on unrecognized queries, and added the `55432` / `/conjourney` URI guard.
  - Evidence: `tests/test_orion_readonly_vision_identity_and_gpu_leases_grant_sql.py` (62 passed, 7 skipped).

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: Low
- Concern: Throwaway-Postgres tests skip locally when `BLIND_ARM_GUARD_TEST_POSTGRES_URI` is unset.
- Mitigation: `.github/workflows/orion-readonly-blind-guard.yml` runs `tests/test_orion_readonly_vision_identity_and_gpu_leases_grant_sql.py` against real Postgres 15 on this PR.
- Issues closed this session: issue #4356, issue #4921, issue #5374.
- Issues opened this session: issue #5584 (`CHOICE_VIEW_SQL` `db_unreadable` failures on Dec 19 and `_failure_text` truncation).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5586

## Orion review round 1 (keep-up run, 2026-12-20)

- The gate now pins the live shape of `orion_scope.vision_naming_answer` (`NAMING_VIEW_SQL`, kind `naming_view`): its column list must equal the grant file's, it must keep the `'vision_%'` filter, and its definition must name neither `answer_detail` nor `image_ref`. Live, as orion_readonly, it reads `ok`.
- New end-to-end test runs the gate's real `problems()` and real SQL on the throwaway Postgres (only the per-column content sweep is stubbed): clean, then `REVOKE SELECT` (grant_missing), re-grant (clean), a re-create that adds `answer_detail` (naming_view columns), a re-create without the vision filter (naming_view not vision cards only), then `DROP VIEW` (grant_missing).
- The pin also requires `FROM orion_ask` and counts rows: a view whose filter text is there but does not filter (`LIKE 'vision_%' OR true`) fails as `non-vision rows` (code-review subagent finding).
- The throwaway tests now refuse on `current_database() = 'conjourney'` of the connection they opened, not on the URI text.
- Mutation check: with the naming check turned off, both new tests fail.
- CI's `orion-static-gates` is red on main too (issue #5592), not from this PR.

## Orion's review round 2 (keep-up run, 2026-12-20)

- Each pinned view (personality_choice, vision_naming_answer) now reads on its own guard. A statement that fails there is that view's finding (`could not be checked (timed out after 120s)`), not `db_unreadable`. All five `db_unreadable` runs on 2026-12-20 in `~/.orion/post_pull_rebuild.log` failed on the personality_choice query (`WITH option A...`, issue #5584), the step right before the naming check.
- `_failure_text` names a timeout's length (`timed out after 120s`) and a bare psql exit, instead of the first 150 characters of the docker command (issue #5584, part 1).
- A failed `--line` carries `kinds=a,b`, so a `naming_view` finding shows even when another kind is first.
- `scripts/run_orion_readonly_blind_between_deploys.py` also prints its BLIND_GATE line to stdout. The cron appends stdout to `logs/orion-readonly-blind-gate.log` in the primary checkout, the file Orion's container can read (issue #4720). Until now that file stayed empty.
- Tests: `test_a_failing_choice_read_does_not_skip_the_naming_check`, `test_a_timeout_reports_its_length_not_the_docker_command`, `test_the_runner_also_prints_its_line_for_the_cron_log`.

## Orion's review round 3 (keep-up run, 2026-12-21)

- "Outcome moved" and "What this changes" said or implied that a lost grant fails the deploy. It does not. Both now say the gate reports `grant_missing`, the deploy proceeds, and what the effect is. The PR description has the same correction.
