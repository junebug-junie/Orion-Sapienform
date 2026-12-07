## Summary

- Orion can recompute the cortex-routing traffic census by reading a view, instead of a number pasted into the audit on 2026-12-01.
- The view is `public.cortex_routing_census_7d`. One row per holder and path, over the rolling 7 days: calls, calls with a verb name, tokens, that row's share of calls, and the share whose holder is `cortex-exec`.
- It reads `llm_call_usage` with the caller's rights, so it reuses the table grant from issue #4164. This file grants the view only.
- CREATE VIEW and GRANT are not on the post-pull auto-apply allowlist. The file is hand-applied SQL, same as the other read-only grants. Fixes #4261.

## Outcome moved

The audit's "19% through cortex-exec" goes stale every day because nothing recomputed it. After the hand apply, `SELECT * FROM cortex_routing_census_7d` returns the current window. `cortex_exec_call_share` matches a hand count of `llm_call_usage` over the same 7 days.

## Current architecture

The gateway writes one row per model call to `llm_call_usage`. Issue #4164 granted `orion_readonly` SELECT on that table. The audit doc stored one manual grouping of the last 7 days (2026-12-01, rerun 2026-12-02). `scripts/check_cortex_routing.py` scans code. It never reads traffic.

## Architecture touched

No service, bus, or env change. A hand-applied Postgres view and a grant on that view. The audit doc now points at the view. The static-gates job runs the shape pins. The read-only Postgres workflow runs the share check on a throwaway database.

## Files changed

- `scripts/sql/2026-12-07_cortex_routing_census_7d.sql`: the view and the view grant, with apply, undo, and verify lines.
- `docs/reports/2026-12-01-cortex-routing-audit.md`: current numbers come from the view. The old tables stay labeled as snapshots.
- `tests/test_cortex_routing_census_view.py`: shape pins, including that the file is off the auto-apply allowlist.
- `tests/test_cortex_routing_census_view_pg.py`: throwaway Postgres. The share matches a hand count. An empty verb and a null verb are not "with a verb". An 8-day-old row is outside the window. Revoking the table grant makes the view unreadable, because the view uses the caller's rights.
- `.github/workflows/orion-static-gates.yml`: runs the shape pins next to the cortex-routing gate.
- `.github/workflows/orion-readonly-blind-guard.yml`: runs the Postgres check. That workflow already starts on any new file under `scripts/sql/`.
- `docs/superpowers/pr-reports/2026-12-07-cortex-routing-census-view-pr.md`: this report.

## Schema / bus / API changes

- Added: view `public.cortex_routing_census_7d` (not created until the hand apply). Columns: `holder`, `path`, `calls`, `calls_with_verb`, `tokens`, `call_share`, `cortex_exec_call_share`, `window_start`.
- Removed: none
- Renamed: none
- Behavior changed: after apply, `orion_readonly` can SELECT the view. The view does not grant the base table again.
- Compatibility notes: `CREATE OR REPLACE VIEW` cannot drop or reorder columns. Narrowing the view later means DROP it first. The view does not filter `recorder`, matching the audit query. `harness_relay` is retired, so that matches `recorder = 'gateway'` while only gateway rows are written.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_cortex_routing_census_view.py \
  tests/test_cortex_routing_census_view_pg.py \
  tests/test_orion_readonly_attention_self_model_grant_sql.py
14 passed
```

The Postgres test used a throwaway cluster (Postgres 15, the live major version). It applied the SQL file twice, then as `orion_readonly` checked the rows. `cortex_exec_call_share` equaled `count(*) filter (where holder = 'cortex-exec') / count(*)` on the same window. There is no separate eval harness for a grant file. This test is the check the issue asked for.

## Evals run

```text
No eval harness for a SQL view. The Postgres test above is the behavioral check.
```

## Docker/build/smoke checks

```text
No image or compose change. No restart.

Read-only live check, 2026-12-07, as postgres on orion-athena-sql-db / conjourney:
  has_table_privilege('orion_readonly', 'public.llm_call_usage', 'SELECT')  -> t
  to_regclass('public.cortex_routing_census_7d') IS NOT NULL                 -> f

The table grant from issue #4164 is live. The view is not created yet. This branch did not apply it.
```

## Review findings fixed

- Finding: a `bigint / bigint` share would be integer division and stay 0.
  - Fix: `calls::numeric / nullif(...)`.
  - Evidence: the Postgres test asserts the bus row's `call_share` is 3/6, and the cortex-exec share equals the hand count.
- Finding: a view owned by postgres with owner rights would keep working after the table grant was revoked, which is a second door past issue #4164.
  - Fix: `security_invoker = true`. The view reads `llm_call_usage` as the caller.
  - Evidence: the Postgres test revokes the table grant and the next SELECT as `orion_readonly` is permission denied.
- Finding: `window_start` inside the grouped query is not a grouped column, so Postgres would refuse the view.
  - Fix: `window_start` is computed in the outer select. `now()` is one timestamp for the whole statement.
  - Evidence: the view creates on Postgres 15, and every row's `window_start` equals `now() - interval '7 days'`.
- Finding: putting the Postgres test in the static-gates job would make that job need a database.
  - Fix: shape pins stay in `tests/test_cortex_routing_census_view.py`. The database test is a separate file on the existing Postgres workflow.
  - Evidence: the shape file imports no database driver.

Review was this pass over the diff. No nested review subagent (this turn is already a subagent).

## Restart required

```text
No restart required.
```

Apply by hand, from the primary checkout, after this merges (or from this branch if you want it before merge). Do not apply from a worktree deploy. The view is not on the auto-apply allowlist.

```bash
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
  < scripts/sql/2026-12-07_cortex_routing_census_7d.sql
```

Then, as `orion_readonly`:

```sql
SELECT holder, path, calls, calls_with_verb, tokens, call_share, cortex_exec_call_share
FROM cortex_routing_census_7d
ORDER BY calls DESC;
```

`cortex_exec_call_share` on any row should match:

```sql
SELECT (count(*) FILTER (WHERE holder = 'cortex-exec'))::numeric / nullif(count(*), 0)
FROM llm_call_usage
WHERE recorded_at > now() - interval '7 days';
```

## Risks / concerns

- Severity: medium
- Concern: until the hand apply runs, Orion still cannot read `cortex_routing_census_7d`. Checked live 2026-12-07: the view is absent. The table grant is present.
- Mitigation: the apply command is in the SQL file header and in the audit doc. Undo is `DROP VIEW IF EXISTS public.cortex_routing_census_7d`. That does not touch the issue #4164 table grant.

- Severity: low
- Concern: the view does not filter `recorder = 'gateway'`. It matches the audit query. A future second recorder would be counted.
- Mitigation: `harness_relay` is retired. The audit doc says this out loud.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4617
