## Summary

- Orion can recompute the cortex-routing traffic census by reading a view, instead of a number pasted into the audit on 2026-12-01.
- The view is `public.cortex_routing_census_7d`. One row per holder and path, over the rolling 7 days: calls, calls with a verb name, tokens, how many of those calls lacked a token figure, that row's share of calls, the share whose holder is `cortex-exec`, and both edges of the window.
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
- `tests/test_cortex_routing_census_view_pg.py`: throwaway Postgres. The share matches a hand count. An empty verb and a null verb are not "with a verb". A null token side still counts. A measured zero stays distinct from a missing figure. A non-gateway recorder is counted. An 8-day-old row and a future row are outside the window. Revoking the table grant makes the view unreadable, because the view uses the caller's rights.
- `.github/workflows/orion-static-gates.yml`: runs the shape pins next to the cortex-routing gate.
- `.github/workflows/orion-readonly-blind-guard.yml`: runs the Postgres check. That workflow already starts on any new file under `scripts/sql/`.
- `docs/superpowers/pr-reports/2026-12-07-cortex-routing-census-view-pr.md`: this report.

## Schema / bus / API changes

- Added: view `public.cortex_routing_census_7d` (not created until the hand apply). Columns: `holder`, `path`, `calls`, `calls_with_verb`, `tokens`, `call_share`, `cortex_exec_call_share`, `window_start`, `window_end`, `calls_missing_tokens`. The two new columns are at the end, so a later apply can replace a view created from the first draft of this file.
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
  tests/test_cortex_routing_census_view_pg.py
5 passed in 1.44s
```

The Postgres test used a throwaway cluster. It applied the SQL file twice, then as `orion_readonly` checked the rows. `cortex_exec_call_share` equaled `count(*) filter (where holder = 'cortex-exec') / count(*)` on the same window, including the upper bound `recorded_at <= now()`. There is no separate eval harness for a grant file. This test is the check the issue asked for.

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
  - Evidence: the Postgres test asserts the bus row's `call_share` is `3::numeric / 11`, and the cortex-exec share equals the hand count.
- Finding: a view owned by postgres with owner rights would keep working after the table grant was revoked, which is a second door past issue #4164.
  - Fix: `security_invoker = true`. The view reads `llm_call_usage` as the caller.
  - Evidence: the Postgres test revokes the table grant and the next SELECT as `orion_readonly` is permission denied.
- Finding: `window_start` inside the grouped query is not a grouped column, so Postgres would refuse the view.
  - Fix: `window_start` is computed in the outer select. `now()` is one timestamp for the whole statement.
  - Evidence: the view creates on Postgres 15, and every row's `window_start` equals `now() - interval '7 days'`. `window_end` equals `now()`.
- Finding: putting the Postgres test in the static-gates job would make that job need a database.
  - Fix: shape pins stay in `tests/test_cortex_routing_census_view.py`. The database test is a separate file on the existing Postgres workflow.
  - Evidence: the shape file imports no database driver.
- Finding (Orion, PR #4617 question 1): `sum(prompt_tokens + completion_tokens)` is null when either side is null, so `sum()` drops the row. Live, 688 of 53,708 rows in the 7-day window fell out, all of the missing tokens on `http:anthropic`.
  - Fix: `sum(coalesce(prompt_tokens, 0) + coalesce(completion_tokens, 0))`.
  - Evidence: the Postgres test's `http:anthropic` row is 13 tokens. The old sum would have left it at 10.
- Finding (Orion, PR #4617 question 2): after that coalesce, a group with no token figures and a group measured at zero both show `tokens = 0`.
  - Fix: `calls_missing_tokens` counts rows where either token column is null.
  - Evidence: the `dream` row is tokens 0 and missing 0. The `unmetered` row is tokens 0 and missing 1.
- Finding (Orion, PR #4617 question 3): `window_start` moves on every read and the row had no upper edge, so a quoted share could not be tied to the window that produced it.
  - Fix: `window_end` is the statement's `now()`. The filter is `recorded_at > window_start AND recorded_at <= window_end`.
  - Evidence: every row's `window_end` equals `now()`. A row dated tomorrow is outside the count.
- Finding (Orion, PR #4617 question 4): the throwaway table had no `recorder` column, and every inserted row filled both token columns. The null-token path never ran, and skipping the recorder filter was only a string check.
  - Fix: the fixture has `recorder` and nullable token columns. One row is `recorder = 'not_gateway'`. Two rows have a null token side.
  - Evidence: the `side-door` row is in the census. The anthropic token total includes the known side of the partial row.

- Finding (Orion, PR #4617 round 2, question 1): the audit said "Current rows come from `cortex_routing_census_7d`" while the view was absent live, and the shape test only checked that the doc named the view.
  - Fix: the audit's current-number lines are conditional on the hand apply. A new test fails if the unconditional wording comes back. The pg test prints `server_version` and requires major 15 on the CI service database; the workflow step runs with `-rP` so the log shows it.
  - Evidence: local run printed `server_version=15.14 ... via=local initdb`; live is 15.19.
- Finding (Orion, round 2, question 2): no stated range for `cortex_exec_call_share`, and an empty view is valid.
  - Fix: the audit states the observed 7-day range (0.165 to 0.215, windows ending 2026-11-15 to 2026-12-08) and says to check `count(*) > 0` first.
  - Evidence: `python3 scripts/orion_sql_read.py` over 24 daily windows, as `orion_readonly`.
- Finding (Orion, round 2, question 3): no token share in the view, so the "83% of all tokens" line stayed a hand query.
  - Fix: new last column `token_share`, same coalesce. The audit says `tokens` is a lower bound.
  - Evidence: pg test checks 13/144 on the anthropic row and that shares sum to 1.
- Finding (Orion, round 2, question 4): no base rate for `calls_missing_tokens`, and no note that a renamed service looks like a new holder.
  - Fix: both are in the audit and the SQL header (692 of 54,420 on 2026-12-08).

- Finding (Orion, round 3, question 1): nothing proves the hand apply after it happens; the doc keeps a dated null line.
  - Fix: `scripts/check_cortex_census_view_live.py`, read-only through `scripts/orion_sql_read.py` as `orion_readonly`. Prints one dated `ok|missing|empty|mismatch|failed` line; the view share and the hand count come from one statement. The audit says the deploying agent posts that line on issue #4639 and replaces the null line with it.
  - Evidence: unit tests with a fake reader; the pg test runs the same query as `orion_readonly` on a throwaway Postgres 15. Live run 2026-12-08T04:06Z printed `missing` (exit 1), as expected before the apply.
- Finding (Orion, round 3, question 2): `token_share` had no band and no rule for all-NULL.
  - Fix: audit and SQL header say all-NULL means no tokens metered (look at the recorder; `call_share` stays valid), that it is a share of metered tokens and not cost, to quote `calls_missing_tokens` beside it, and a normal band of 0.77 to 0.85 for `http:anthropic`.
  - Evidence: pg test with all-null token rows pins NULL `token_share` on every row while `call_share` sums to 1. Band from a live read as `orion_readonly` over daily windows 2026-11-15..12-08.

- Finding (review subagent on 0caa0511b7): a window with calls but no `cortex-exec` call gave a null view share against a hand count of 0, so the proof line would say "mismatch".
  - Fix: the view coalesces the filtered sum to 0; the proof line prints 6 places so a mismatch is visible in the numbers.
  - Evidence: pg test deletes the cortex-exec rows and expects `(1, 2, 0, 0, True)` from the proof query.

Review was this pass over the diff, then Orion's questions on the draft. No nested review subagent (this turn is already a subagent).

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
SELECT holder, path, calls, calls_with_verb, tokens,
       call_share, cortex_exec_call_share, window_start, window_end,
       calls_missing_tokens, token_share
FROM cortex_routing_census_7d
ORDER BY calls DESC;
```

Require `count(*) > 0` on the view before comparing shares. Or run the read-only proof, which does both checks and prints one dated line to post on issue #4639:

```bash
python3 scripts/check_cortex_census_view_live.py
```

`cortex_exec_call_share` on any row should match:

```sql
SELECT (count(*) FILTER (WHERE holder = 'cortex-exec'))::numeric / nullif(count(*), 0)
FROM llm_call_usage
WHERE recorded_at > now() - interval '7 days'
  AND recorded_at <= now();
```

## Risks / concerns

- Severity: medium
- Concern: until the hand apply runs, Orion still cannot read `cortex_routing_census_7d`. Checked live 2026-12-07: the view is absent. The table grant is present.
- Mitigation: the apply command is in the SQL file header and in the audit doc. Undo is `DROP VIEW IF EXISTS public.cortex_routing_census_7d`. That does not touch the issue #4164 table grant. Nothing in the deploy run notices a missing view. That check is issue #4639. The sky-trail `READONLY_VIEW` step stays on `orion_scope.substrate_action_outcomes`.

Opened: issue #4639. Closed: none.

- Severity: low
- Concern: the view does not filter `recorder = 'gateway'`. It matches the audit query. A future second recorder would be counted.
- Mitigation: `harness_relay` is retired. The audit doc says this out loud.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4617
