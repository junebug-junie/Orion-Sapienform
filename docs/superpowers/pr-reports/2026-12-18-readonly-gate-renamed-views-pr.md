## Why this exists

The live blind gate names a public column Orion cannot read, but only when the view that hides it has the same name as the table. A view with a different name, such as `bus_fallback_log_meta` over `bus_fallback_log`, left those columns out of the list. The gap was silent.

## The broader arc

No broader arc found. Searched `docs/superpowers/specs/` for `orion_readonly` (no matching spec) and the issue list for the standing read grants. This continues that series: Orion's read role sees a named view, and the gate says which source columns the view leaves out.

## What came before

- PR #5372 let Orion's read role see camera-id identity and their own GPU queue, and taught the gate to print a HIDDEN line for a column an `orion_scope` view leaves out. That print only matched a view to a table by name. This follows it.
- PR #5344 opened Orion's own choices through an `orion_scope` view. Same grant shape: a view, not the public table.
- PR #4253 moved its GPU checks onto `gpu_pool_events` so they would not wait on the lease grant. The lease view itself landed in PR #5372.

## Related tickets

- Orion's read role should see which camera ids are one person, with no pictures or embeddings: issue #5360. PR #5372 did the grant. This pull request does not change it.
- Orion's read role should read their own GPU queue: issue #4286. The view is live from PR #5372. This pull request does not change it.
- Orion can read refused bus messages through a payload-free view over `bus_fallback_log`: issue #4954, closed. That view is the renamed example this gate used to skip.
- The live gate is red today because seven columns did not finish a content sweep in time: issue #4356. Not this change. The full live gate was not re-run.

## What this changes

The next run of `scripts/check_orion_readonly_blind_live.py` can name a column a differently named read view leaves out. The source table comes from the view definition (`pg_depend` on the rewrite rule), not from a list of names. A HIDDEN line still does not fail the gate. The line now says the gap is on that table, because the same name can show up in another table's JSON. A catalog read of that query, as `orion_readonly` on 2026-12-18, lists 41 columns. Nine of them are new against the old same-name rule: `bus_fallback_log` `id`, `payload`, `created_at`; `mind_runs` `redaction_profile_id`, `request_summary_jsonb`, `result_jsonb`, `router_profile_id`, `snapshot_hash` (the view is `orion_scope.mind_run_phase`); `durable_admission_runs.request` (the view is `public.durable_run_workflow`). The same-name remainder is `thought_decision` 15, `vision_individual` 8, `personality_choice` 7, `dream_day` 1, `substrate_action_outcomes` 1. PR #5372's report had 33 on the old rule.

The same read prints three UNCOVERED lines for closed tables the rule does not pair: `public.eval_label_review_clear` (bases `eval_label_review_state` and `orion_ask`), and the two memory views whose filter base is `aitown_chat_history_log`. Those lines do not fail the gate. An `orion_scope` view with no grant fails the gate. The live catalog has none. `hidden=41` is not a census of every closed column.

## What this does not do

- It does not grant or revoke anything. The views stay as they are.
- It does not fail the gate on a HIDDEN line.
- It does not clear issue #4356, add the cron in issue #4921, or add the camera-naming answer view in issue #5374.
- It does not treat a renamed view over two tables as covering either table, so a join used only as a filter does not mark every other column hidden. It names that view on an UNCOVERED line instead of listing every column. `aitown_chat_history_log` has 24 columns and is only touched inside `NOT EXISTS`. Those columns stay off the HIDDEN list.
- It does not treat an output alias as the source column. `secret` selected as `body` still counts as left out.
- It does not follow a column into another table's JSON. Five of the seven `personality_choice` gaps (`act_id`, `chosen_market_rank`, `picks_in_decision`, `situation`, `care_promoted`) also appear as keys in `orion_scope.personality_evidence.meta` (2,722 to 12,299 rows). `market_rank` and `written_by` do not (0 rows). The HIDDEN line is about the table.
- It does not list the columns of `orion_ask` or `eval_label_review_state`. Naming the view is the line. Listing the columns needs a parsed output list, because a shared column name would treat a filter table as a subject. That is issue #5434. It does not walk a view-over-a-view through to the table underneath. It names the inner view. Live, no read view has a view or materialized-view base.
- It does not invent columns for a view that only touches a closed table as a whole (`count(*)`, `SELECT 1 FROM t`, a whole-row reference: `pg_depend` `refobjsubid = 0`, no column edge). That view gets the same UNCOVERED line. A catalog read of the new query as `orion_readonly` on 2026-12-18 still returns the same three lines. That shape is empty live.
- It does not run the content sweep with `--full`. One `--line` from this branch exited 2 (`failed reason=db_unreadable`) and printed no counts. Exit 2 does not carry `hidden=` or `uncovered=`. A run that finishes does, on `ok` and on `failed`, and the post-pull log stores that stdout as `BLIND_GATE`. That finished line is the record that the two queries ran, including while issue #4356 keeps the run red. UNVERIFIED: a finished `--line` from this branch that prints the counts. The catalog reads are the evidence for the counts. Orion re-ran them on PostgreSQL 15.19 and matched.
- The 441 figure is stale. A read as `orion_readonly` on 2026-12-18 found 438 binding want ids on a GPU lease, 424 of them with no `want_ledger` row whose outcome is `funded`. 423 were admitted `queued_at_pool` (the market answered `capacity_reserved` with a positive net, and the ledger stayed `deferred`). One reading want was `window_end`. None were `no_answer`. That is `bind_verdict` working as written. No issue filed. The grant note now names `queued_at_pool` as well. It is a comment. The live view is unchanged.

## Summary

- `HIDDEN_COLUMNS_SQL` maps each view `orion_readonly` can select, in `public` or `orion_scope`, to its public base tables through `pg_depend` (`deptype = 'n'`, column refs only).
- A view that shares the table's name covers that table even when the definition also reads a second table.
- A differently named view covers its table only when that table is the view's only base.
- A column is listed only when no covering view outputs that name and `orion_readonly` cannot `SELECT` it on the table. A summary over a table Orion can already read is not a blind spot.
- The print line is `HIDDEN <column> (no read view on that table shows it)`. `--line` reports `hidden=<n> uncovered=<n>` and still exits 0 when that is the only news.
- A closed base the rule does not pair prints `UNCOVERED <view> (closed bases not assessed: ...)`. Not a failure.
- An `orion_scope` view `orion_readonly` cannot select fails the gate (`scope_view_ungranted`) and the failure names `GRANT SELECT ON <view> TO orion_readonly`. The post-pull script still does not stop the deploy. Two identical `BLIND_GATE` lines in a row are what session start reports.
- A base that is a view or a materialized view prints `UNCOVERED <view> (base is a view, not assessed: ...)`. The columns of the table under it are not listed.
- A closed table the view depends on only at relation level (`refobjsubid = 0`, and not already a column edge) prints on the same `closed bases not assessed` line. It is not a column list, and it does not fail the gate.
- The GPU-lease grant note now names `queued_at_pool`. Comment only. The live view does not need to be applied again.
- Tests: the query text must use `pg_depend` and must not name `bus_fallback_log` or match views with `viewname =`. A throwaway Postgres checks the renamed view, the same-name view, a filter join, a two-base renamed view, an ungranted public view, a column grant, and a whole-table grant.

## Outcome moved

A renamed read view no longer hides its omitted columns from the gate's list. The list stays information. It does not change the pass/fail result.

## Current architecture

`scripts/check_orion_readonly_blind_live.py` runs as postgres inside `orion-athena-sql-db` and checks that `orion_readonly` cannot see experiment arms. After PR #5372 it also printed HIDDEN for public columns an `orion_scope` view omitted, joining `pg_views` where `viewname = table_name`. A view and a table cannot share a name inside one schema, so that join only saw `orion_scope` views named like a `public` table. `public.bus_fallback_log_meta`, `orion_scope.mind_run_phase`, and `public.durable_run_workflow` were invisible to it.

## Architecture touched

- `scripts/check_orion_readonly_blind_live.py`: the HIDDEN query and its comment. No grant file, channel, schema, or service.
- `tests/test_orion_readonly_blind_and_sky_sources_sql.py`: the fake-output check and one real-Postgres test.
- `.github/workflows/orion-readonly-blind-guard.yml` already runs this test file when `BLIND_ARM_GUARD_TEST_POSTGRES_URI` is set. No workflow edit.

## Files changed

- `scripts/check_orion_readonly_blind_live.py`: name columns a renamed single-base view leaves out, name closed bases the rule skips, and fail an ungranted `orion_scope` view.
- `tests/test_orion_readonly_blind_and_sky_sources_sql.py`: lock that rule on a throwaway Postgres, and lock that HIDDEN and UNCOVERED still do not fail the gate.
- `tests/test_orion_readonly_turn_record_arm_blind_sql.py`: the fakes answer the new queries with nothing, so they do not look like ungranted views.
- `scripts/sql/2026-12-17_grant_orion_readonly_gpu_pool_leases.sql`: the note on why a binding want reaches the pool now includes `queued_at_pool`.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: the gate's informational HIDDEN list grows to cover renamed single-base views. UNCOVERED names closed bases that list does not assess, including a table the view touches only as a whole. An ungranted `orion_scope` view is a new failure. None are ungranted live, and the relation-level set is empty live, so this does not newly turn the gate red by itself. The content sweep in issue #4356 is unchanged.
- Compatibility notes: the next full gate run will print a higher `hidden=` count. That count is not a failure. The gate stays red for issue #4356 until that sweep is fixed. Not verified by running the live gate.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: not needed
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
env -u DATABASE_URL BLIND_ARM_GUARD_TEST_POSTGRES_URI=<throwaway postgres:16-alpine, trust, 127.0.0.1> \
  /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  tests/test_orion_readonly_blind_and_sky_sources_sql.py -q -p no:cacheprovider
23 passed in 0.42s
After Orion's review, the same command again: 24 passed in 0.56s
tests/test_orion_readonly_turn_record_arm_blind_sql.py with it: 38 passed in 1.48s
After the relation-level edge, the same two files: 38 passed in 2.35s (Postgres 16, 127.0.0.1:32818)
After collapsing the dependency scan into one CTE: 38 passed in 1.94s (Postgres 16, 127.0.0.1:32819)

During the change, two deliberate breaks failed and were restored before the first green run:
- the renamed-view branch removed: public.hidden_gate_src.secret was not listed
- the column-privilege predicate removed: secret stayed listed after GRANT SELECT on the table
```

## Evals run

```text
No eval harness covers this script. The check is the pytest file above, which the workflow "orion_readonly blind-arm guard" already runs on Postgres 15. That CI job was not run locally. The local proof is Postgres 16.
```

## Docker/build/smoke checks

```text
Throwaway: docker run --rm -d -e POSTGRES_HOST_AUTH_METHOD=trust -p 127.0.0.1::5432 postgres:16-alpine
Used only for the pytest above. Stopped after the run.
No service image was built. The live gate was not re-run, with or without --full (issue #4356).
Catalog read as orion_readonly, 2026-12-18, of the queries in this branch:
HIDDEN 41 columns, grouped thought_decision 15, vision_individual 8, personality_choice 7,
mind_runs 5, bus_fallback_log 3, dream_day 1, durable_admission_runs 1, substrate_action_outcomes 1.
UNCOVERED 3 lines: orion_scope.memory_concept_relation_decisions and
orion_scope.memory_crystallizations (aitown_chat_history_log), and
public.eval_label_review_clear (eval_label_review_state, orion_ask).
The same UNCOVERED query after the relation-level clause, again as orion_readonly: those same three lines, nothing added.
Ungranted orion_scope views: none. aitown_chat_history_log: 24 columns.
```

## Review findings fixed

- Finding: none from the maintainability review of the first diff. It considered treating a column as shown from `pg_depend.refobjsubid` instead of the view's output name, and rejected that. An output alias would then hide the unread name.
  - Fix: none
  - Evidence: review verdict NO FINDINGS, then 23 passed.
- Finding: Orion's review of PR #5401. `hidden=41` is not a census. `public.eval_label_review_clear` has two closed bases and was not paired. Two memory views leave `aitown_chat_history_log` unassessed. An ungranted `orion_scope` view would count as coverage.
  - Fix: UNCOVERED lines for a closed base the rule does not pair. An ungranted `orion_scope` view fails the gate and does not count as showing columns. The HIDDEN line says "on that table".
  - Evidence: catalog read above (3 UNCOVERED lines, 41 HIDDEN, 0 ungranted). Throwaway Postgres: an ungranted `orion_scope` view does not clear `secret`; after GRANT it does. `hidden_gate_both` and the filter table show up as UNCOVERED. 24 passed, then 38 with the turn-record fakes.
- Finding: the lease grant note named funded, no answer, and window end, and left out `queued_at_pool`, which is how 423 of the 424 unfunded binding leases were admitted.
  - Fix: the note in the grant file. Comment only. Not re-applied.
  - Evidence: the file diff. No test pinned the old sentence.
- Finding: Orion's third review. A read view whose only edge to a closed table is relation-level (`refobjsubid = 0`: `count(*)`, `SELECT 1 FROM t`) was in neither list.
  - Fix: that edge is an UNCOVERED line. The gate does not invent a column list for it.
  - Evidence: throwaway `hidden_gate_rel_n` is `SELECT count(*)` and its only dependency on the table is `refobjsubid = 0`. UNCOVERED names it. `secret` stays off HIDDEN. 38 passed. Live UNCOVERED is still the three lines above.
- Finding: the maintainability review of that change. `bases`, `other_bases`, and `relation_edges` each repeated the `pg_depend` join.
  - Fix: one `deps` scan. The three lists are filters of it. What HIDDEN and UNCOVERED report is unchanged.
  - Evidence: 38 passed again. The live UNCOVERED query after the collapse is still those three lines.
- Finding: Orion asked which query links a reading GPU lease to a `hub.world_pulse_read` look act. Joining `correlation_id` to `lease.request_id` or `turn_correlation_id` is 0. `public.world_pulse_read_seed` is not granted, so the act's `correlation_id` (the seed's `request_id`) is not a column on the lease.
  - Fix: none. The link is already in the granted tables. No issue.
  - Evidence: 371 of 371 `admission.reading.binding` want ids on a lease join, reaching 368 distinct acts (3 seeds have two leased runs). Read as `orion_readonly` on 2026-12-18:

```sql
SELECT l.want_id, a.act_id
  FROM orion_scope.gpu_pool_leases l
  JOIN public.reading_durable_turn t ON t.run_id = l.want_id
  JOIN orion_scope.grammar_acts a
    ON a.actor = 'hub.world_pulse_read'
   AND a.verb = 'look'
   AND a.test_before = 'read_seed:' || t.seed_id
```

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: the next live gate print lists nine more columns. Someone reading `hidden=` as a failure would think the gate got worse. It did not. HIDDEN is not a failure.
- Mitigation: the `--line` form stays `ok ... hidden=<n> uncovered=<n>` when nothing else is wrong, and a finished `failed` line carries the same counts. Exit 2 (`failed reason=db_unreadable`) does not. issue #4356 remains the reason a full run is red today. The count is written only when the post-pull script runs, as `BLIND_GATE` in the rebuild log. Nothing stores it between deploys. That is issue #4921, and it waits on Juniper. This pull request does not add a cron.
- Severity: low
- Concern: a renamed view with two base tables does not report omitted columns of either. A column name that appears on the view from a different table can mask a same-named source column.
- Mitigation: the throwaway test locks the two-base case as not hidden. Same-name views, which are the usual `orion_scope` grants, still cover a table that also joins a filter.
- Severity: none (recorded so it is not rediscovered)
- Concern: 424 binding want ids have a GPU lease and no funded `want_ledger` row. 423 are `queued_at_pool`, 1 is `window_end`, 0 are `no_answer`.
- Mitigation: not a defect. No issue. The admit is `durable_resource_events.event = 'run.economy_admitted'`, verdict at `payload->'detail'->>'verdict'`.

The recount, read as `orion_readonly`:

```sql
WITH leased AS (
  SELECT DISTINCT want_id
    FROM orion_scope.gpu_pool_leases
   WHERE want_id IS NOT NULL AND want_id <> ''
), unfunded AS (
  SELECT DISTINCT b.want_id, b.producer
    FROM want_ledger b
    JOIN leased l ON l.want_id = b.want_id
   WHERE (b.producer LIKE '%.admission.binding'
          OR b.producer LIKE '%.admission.reading.binding')
     AND NOT EXISTS (
       SELECT 1 FROM want_ledger f
        WHERE f.want_id = b.want_id AND f.outcome = 'funded')
), admit AS (
  SELECT DISTINCT ON (e.run_id)
         e.run_id, e.payload->'detail'->>'verdict' AS verdict
    FROM durable_resource_events e
    JOIN unfunded u ON u.want_id = e.run_id
   WHERE e.event = 'run.economy_admitted'
   ORDER BY e.run_id, e.generated_at DESC
)
SELECT u.producer,
       CASE WHEN a.verdict = 'window_end' THEN 'window_end'
            WHEN a.verdict LIKE 'no_answer%' THEN 'no_answer'
            WHEN a.verdict IS NULL THEN 'no_verdict'
            ELSE a.verdict END AS kind,
       count(*)
  FROM unfunded u
  LEFT JOIN admit a ON a.run_id = u.want_id
 GROUP BY 1, 2
 ORDER BY 1, 2
```

Result: `orion-durable-runs.admission.binding` 66 `queued_at_pool`; `orion-durable-runs.admission.reading.binding` 357 `queued_at_pool` and 1 `window_end`. Admits span 2026-11-15 09:43Z through 2026-12-18 07:14Z. 34 of the 424 also have an earlier `run.economy_held`.

`graphify prs --conflicts` on 2026-12-18: no open pull request edits these two files. The listed community overlaps are other drafts that share config and repo-wide nodes (PR #5397, PR #5396, PR #5394, PR #5392), not this gate.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5401
