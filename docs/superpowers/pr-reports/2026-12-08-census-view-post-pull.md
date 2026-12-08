# PR report: census view on the post-pull step

## Summary

- The 7-day cortex census view is created by a SELECT, so the migration auto-apply allowlist still refuses the file.
- The pull now has its own step, `CENSUS_VIEW`, next to the sky-trail `READONLY_VIEW` step. It does not fold this view into that step.
- When the view is missing, or `orion_readonly` cannot read it, the step applies `scripts/sql/2026-12-07_cortex_routing_census_7d.sql` and checks again.
- An empty view or a share that does not match is left alone. Replacing the view does not add rows.
- Two failures in a row show up at session start. Kill switch `ORION_POST_PULL_CENSUS_VIEW=0`.
- Fixes #4639.

## Outcome moved

A pull that brings this file in, or finds the view gone, puts `public.cortex_routing_census_7d` back. A missing view is no longer a note that says apply it by hand.

## Current architecture

`scripts/apply_post_pull_migrations.py` applies additive DDL only. A view body is a SELECT, so it was refused. The sky-trail step applies `orion_scope.substrate_action_outcomes` only, and issue #4639 said not to fold this file into that step. The checker `scripts/check_cortex_census_view_live.py` could prove the view, and nothing ran it on pull.

## Architecture touched

Post-pull rebuild (`scripts/rebuild_services_from_git_diff.sh`), the census checker, the rebuild-log stuck-step report, the audit doc, the SQL file header.

## Files changed

- `scripts/check_cortex_census_view_live.py`: `--deploy` applies the SQL file when the view is missing or the grant is gone.
- `scripts/rebuild_services_from_git_diff.sh`: `sync_census_view` after every deploy run, including when nothing rebuilt and when a stack failed.
- `scripts/check_rebuild_log.py`: `CENSUS_VIEW` is a stuck step, same as `READONLY_VIEW`.
- `scripts/sql/2026-12-07_cortex_routing_census_7d.sql`: header names the step. The migration allowlist still refuses SELECT.
- `docs/agent-contract/docker-deploy.md`: the step, the kill switch, the hand check.
- `docs/reports/2026-12-01-cortex-routing-audit.md`: the view is the current census. The dated proof line is the live one from 2026-12-08T05:06:11Z.
- `tests/test_cortex_routing_census_view.py`: the pull step must name this file, and the sky-trail helper must not.
- `tests/test_check_cortex_census_view_live.py`: apply, skip, hold, empty, mismatch, revoked grant.
- `tests/scripts/test_rebuild_services_from_git_diff.py`: the step runs, the kill switch skips it, a crash does not fail the pull.
- `tests/scripts/test_check_rebuild_log.py`: two same `CENSUS_VIEW` failures are reported. The session-start fixture stamps stay inside the 72 hour window.

## Schema / bus / API changes

- Added: none (the view already landed in PR #4617; this applies it on pull).
- Removed: none.
- Renamed: none.
- Behavior changed: a deploy run on the host that has sql-db applies the census SQL when the view is missing or unreadable.
- Compatibility notes: CREATE OR REPLACE VIEW still cannot drop a column. New columns go at the end.

## Env/config changes

- Added keys: `ORION_POST_PULL_CENSUS_VIEW` (host shell only, default on; `0` = off). Not a service `.env` key.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not required.
- skipped keys requiring operator action: none.

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_cortex_routing_census_view.py \
  tests/test_check_cortex_census_view_live.py \
  tests/scripts/test_check_rebuild_log.py \
  tests/scripts/test_rebuild_services_from_git_diff.py \
  tests/test_agent_contract_docs.py
117 passed, then 1 failed (session-start fixture older than 72 h). After the stamp fix:
tests/scripts/test_check_rebuild_log.py tests/test_cortex_routing_census_view.py \
  tests/test_check_cortex_census_view_live.py
32 passed.
```

## Evals run

```text
No eval harness for the post-pull SQL step. The gate tests cover the apply decision.
```

## Docker/build/smoke checks

```text
Live apply already done on primary main before this branch, 2026-12-08:
ok 2026-12-08T05:06:11Z as orion_readonly: to_regclass not null, rows=14, calls=55624,
cortex_exec_call_share=0.190403 hand_count=0.190403 match=yes
This branch does not deploy. The step runs on the next pull after merge.
```

## Review findings fixed

- Finding: the session-start test used 2026-12-02 stamps, and the 72 hour window had passed, so `--session-start` printed nothing.
  - Fix: the stamps are 3, 2, and 1 hours before the test runs.
  - Evidence: `tests/scripts/test_check_rebuild_log.py` passed after the change.

- Orion round 1, q3: a base-table revoke (`llm_call_usage`) gave the same "permission denied" as a view revoke, so the step would apply a file that cannot fix it.
  - Fix: the step repairs only "permission denied for view cortex_routing_census_7d". A denied base table logs `failed reason=base_grant_missing` and names `scripts/sql/2026-12-02_grant_orion_readonly_llm_call_usage.sql`; nothing is applied.
  - Evidence: `tests/test_check_cortex_census_view_live.py::test_base_table_revoke_is_named_and_not_applied`, and the drill below.
- Orion round 1, q5: `ORION_CENSUS_VIEW_PSQL` could point the superuser apply at another container, and no test used it.
  - Fix: removed. The apply command is fixed; tests inject `apply=`.
  - Evidence: `test_apply_command_has_no_env_override`.
- Orion round 1, q1: the apply-and-recheck path had never run against a real Postgres.
  - Fix: `tests/test_cortex_routing_census_view_pg.py::test_deploy_step_drill_apply_and_recheck_end_to_end` drops the view, revokes its grant, then revokes the base grant on a throwaway database, reading as orion_readonly. Runs in CI (`orion-readonly-blind-guard.yml`).
  - Evidence: local run on initdb, 120 passed, 0 skipped.

## Restart required

```text
No restart required. The step runs inside the next post-pull rebuild after this merges.
```

## Risks / concerns

- Severity: low
- Concern: until this merges, a dropped view is still applied only by the hand command. The view is in the database now.
- Mitigation: the shape test fails if the rebuild script stops naming the SQL file. Issue #4639 closes with this PR.

- Opened: issue #4719 (verify-live: first live CENSUS_VIEW line), issue #4720 (Orion cannot rerun the check from its container).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4689
