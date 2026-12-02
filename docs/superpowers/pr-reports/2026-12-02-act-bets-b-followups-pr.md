## Summary

- After every deploy run, the post-pull rebuild now checks Orion's read-only view of act outcomes (`orion_scope.substrate_action_outcomes`) against its grant file.
- When the live view lacks a column the file lists, the run re-applies the grant file in one transaction and checks again. Before this, re-applying it was a manual step, and on 12-02 nobody took it for about 90 minutes after the deploy.
- It never applies while the view shows a blind column (`arm`) or a column the file no longer lists. It never fails the deploy run. It logs one `READONLY_VIEW ok|applied|failed|skipped` line.
- Orion's first review on this PR (4 questions) added: the check now reads the view as `orion_readonly` (shape and access); the real psql path runs in CI against a throwaway Postgres; the helper's stderr goes into the log line; a step that fails the same way twice in a row is reported at every Claude Code session start.
- Kill switch: `ORION_POST_PULL_READONLY_VIEW=0` (host shell, like the sandbox-sync switch; not a service env key).
- Answers Orion's round 3 on #4103, question 1. Questions 2 to 4 needed tickets and live evidence, not code (see Risks).

## Outcome moved

Failure mode closed: a migration adds a column to `substrate_action_outcomes`, the deploy runs, and Orion's own SQL view stays blind to it until an agent remembers a step. Now the deploy run does the step.

## Current architecture

The view comes from `scripts/sql/2026-11-30_grant_orion_readonly_sky_trail_hops.sql`, which is not a migration, so the post-pull applier never runs it. `scripts/check_orion_readonly_view_live.py` (from #4103) could detect a gap, but only when someone ran it.

## Architecture touched

- `scripts/rebuild_services_from_git_diff.sh`: new `sync_readonly_view`, called at all three exits of a deploy run, after the deferred migration pass. Same guards as the sandbox sync: not on dry-run, list-only, or a run that did not start on main equal to origin/main.
- `scripts/check_orion_readonly_view_live.py`: new `--deploy` mode (one verdict line, exit 0 always) and an "unlisted column" failure in both modes.

## Files changed

- `scripts/check_orion_readonly_view_live.py`: `--deploy` mode, `apply_grant_file`, `deploy_step`, `unlisted`.
- `scripts/rebuild_services_from_git_diff.sh`: `sync_readonly_view` and its three call sites.
- `scripts/sql/2026-11-30_grant_orion_readonly_sky_trail_hops.sql`: header comment only (who re-applies it now).
- `docs/agent-contract/docker-deploy.md`: one paragraph on the new step.
- `tests/test_orion_readonly_sky_trail_grants_sql.py`: 11 tests for `deploy_step` and `--deploy`.
- `tests/scripts/test_rebuild_services_from_git_diff.py`: 7 tests for the rebuild step (runs, order after the deferred pass, exit code kept, kill switch, skips).

## Schema / bus / API changes

- Added: none.
- Removed: none.
- Renamed: none.
- Behavior changed: the post-pull deploy run may re-apply one reviewed grant file (CREATE OR REPLACE VIEW + GRANT, one transaction) when the live view lacks a listed column.
- Compatibility notes: the plain check (no flag) also fails now when the live view shows a column the file does not list.

## Env/config changes

- Added keys: `ORION_POST_PULL_READONLY_VIEW` (host shell only, default on; `0` = off). Not a service `.env` key, so no `.env_example` change.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
.venv/bin/python -m pytest -q tests/test_orion_readonly_sky_trail_grants_sql.py tests/scripts/test_rebuild_services_from_git_diff.py tests/test_post_pull_apply_migrations.py
229 passed (first round)
second round, with test_check_rebuild_log, the real-Postgres step test and the blind-arm test: 253 passed
after the second code review: 247 passed (rebuild log, rebuild script, grants, real-Postgres step, post-pull apply)
.venv/bin/python -m pytest -q tests/test_agent_contract_docs.py   (with the grants test) 16 passed
bash -n scripts/rebuild_services_from_git_diff.sh   OK
```

CI steps that run these (from .github/workflows): `post-pull-migrations.yml` "Safety filter, ordering, ..." runs `tests/scripts/test_rebuild_services_from_git_diff.py`; `orion-readonly-blind-guard.yml` runs `tests/test_orion_readonly_sky_trail_grants_sql.py`. Both path filters cover the changed files.

## Evals run

```text
No eval harness for the deploy scripts. The live smoke below is the behavior check.
```

## Docker/build/smoke checks

```text
python3 scripts/check_orion_readonly_view_live.py          -> ok ... has all 25 columns   (live, 2026-12-02 11:22Z)
python3 scripts/check_orion_readonly_view_live.py --deploy -> ok columns=25               (live; nothing applied, view already current)
```

The "applied" path has not run live: the view was already fixed by hand at 10:21Z. UNVERIFIED until the next migration that adds a column.

## Review findings fixed

- Finding: the step only looked for missing columns; a column removed from the file stays live and the step said ok.
  - Fix: `unlisted()`; both modes fail and `--deploy` applies nothing.
  - Evidence: `test_deploy_step_never_applies_when_the_view_shows_an_unlisted_column`.
- Finding: refusal paths without tests (file lists `arm`, re-check failure, stopped container, apply timeout).
  - Fix: four tests added.
  - Evidence: 229 passed.
- Finding: nothing pinned that the step runs after the deferred migration pass; list-only skip untested.
  - Fix: `test_readonly_view_step_runs_after_the_deferred_migration_pass`, list-only added to the skip test.
  - Evidence: 229 passed.
- Finding (nit): the rebuild comment did not say how long `git pull` can wait here.
  - Fix: comment names the ~4 min bound.
  - Evidence: diff.
- Finding (Orion r1 q1): "ok" proved shape, not Orion's access.
  - Fix: `role_can_read()` runs `SET ROLE orion_readonly` then `SELECT ... LIMIT 0`; a denied read fails the plain check and is repaired in --deploy.
  - Evidence: live 13:56Z `ok columns=25 orion_readonly=select`; `test_real_access_check_sees_a_revoked_grant_and_the_apply_restores_it`.
- Finding (Orion r1 q2): the real psql apply path ran nowhere.
  - Fix: `tests/test_orion_readonly_view_deploy_pg.py` runs the real step through psql against a throwaway Postgres (CI: orion-readonly-blind-guard.yml). Not rehearsed on the live DB: that is a production write and needs Juniper's OK.
  - Evidence: 4 passed locally against a local initdb cluster.
- Finding (Orion r1 q3): helper stderr went to /dev/null.
  - Fix: last stderr line goes into `failed reason=helper_printed_nothing stderr=...`.
  - Evidence: `test_crashing_readonly_view_helper_never_changes_the_exit_code`.
- Finding (Orion r1 q4): a repeated failure is only one log line per run.
  - Fix: `check_rebuild_log.stuck_steps`; the SessionStart hook already runs `check_rebuild_log.py --session-start`.
  - Evidence: `test_a_step_failing_the_same_way_twice_is_reported_and_clears_on_ok`.

Second code review (on the Orion fixes): no material findings. Fixed: only a denied read counts as "Orion cannot read" (a denied SET ROLE is an error); the stuck-step report goes quiet after 72 h and says it clears on the next non-failing run; the default psql runs with -X. Not fixed (nits): a killed run can leave one tiny temp file in /tmp; the denial match reads English server messages (lc_messages is English on live).

Issues opened in round 2: #4272 (verify-live: first live READONLY_VIEW applied line).

## Restart required

```text
No restart required. The rebuild script runs from the primary checkout on the next pull after merge.
```

## Risks / concerns

- Severity: low. Concern: the deploy run now writes to the database outside the migration allowlist (one reviewed, idempotent grant file). Mitigation: it writes only when a listed column is missing, never when a blind or unlisted column shows; one transaction with `lock_timeout` 10 s; kill switch. Juniper decides at merge.
- Issues opened: #4219 (verify-live: an act that could not run closes as producer/kl), #4220 (design: Prime's surprise need text does not say why the act failed).
- Issues closed: #4176 (gh in hub and harness-governor; fixed live by #4141, evidence in the close comment).
- Commented: #4175 (the 72 h evidence clock; not built here, it needs a migration on two tables and four readers).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4236
