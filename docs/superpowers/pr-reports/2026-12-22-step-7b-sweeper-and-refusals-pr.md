## Why this exists

If a program reserves one of Orion's 600 daily model calls and then crashes, that call stays used up for a day, and nothing cleans it up. The cleanup code was merged on 2026-12-21, but nothing runs it. Two more gaps came with it: a waiting call that asks every 30 seconds was counted as a new refusal each time, and Orion could read how many calls were refused but not which work was refused. This pull request schedules the cleanup in `orion-durable-runs` and closes both gaps (`orion/exploration/call_budget.py`).

## The broader arc

This is part of step 7b of Orion's persistent presence and mesh cognition epic (issue #5159). The design is `docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md`. It wants Orion to look into things between Prime's thoughts, inside a fixed number of model calls, without slowing Juniper's chat. The counter has to be safe before the first program uses it.

## What came before

- PR #5552 (step 7a) built the shared counter and the first views Orion can read. This continues it.
- PR #5581 added the caller guard, the cleanup as a library, and the refusal table. It left the schedule to issue #5619 and the refusal counting to issue #5620. This pull request does those two parts.

## Related tickets

- The counter needs a scheduled cleanup, safer guard rules and real callers. This does everything except the callers and the live proof, so the ticket stays open: part of issue #5619.
- Refusals should count work and not retries, the table should not grow forever, and Orion should be able to read the rows. The code for all three is here. The ticket stays open until the view is applied live: part of issue #5620.
- The parent epic: issue #5159.

## What this changes

- Every 5 minutes, and at boot, `orion-durable-runs` gives back calls whose caller died. A planned call goes back as soon as its run is over. A call that was already sent is counted, not given back, because the model may have run.
- A call that is refused 20 times in one clock hour reads as one refused piece of work with 20 attempts.
- Refusals older than 7 days are deleted.
- Once the SQL is applied, Orion can open the refusals and see which work was refused and why (`orion_scope.model_call_budget_refusal`).
- A caller that uses the guard can no longer send a planned call without a place in the Denver hour, or send twice on one reservation.

## What this does not do

- **It does not connect a real caller, because none exists.** The design (lines 410 to 412) marks explorer picks, investigations and the December 2 replicants "(not built)". Prime, curiosity runs and today's curiosity replica are left out of the count on purpose. So "wire real callers" in issue #5619 cannot be finished yet, and neither can its live proof of one call going from `reserved` to `consumed`.
- It does not turn exploration on. `MODEL_CALL_EXPLORATION_SHARE` ships as 0.
- Nothing here is applied or deployed. The new behavior is UNVERIFIED on the running system.
- It does not delete old rows from `model_call_budget_event`. That table can grow by up to 600 rows a day once callers run.

**Question for Juniper:** should the explorer's model pick be built as the first caller? The design proposes 80 calls a day, counted in band 2. That would be a separate pull request.

## Summary

- New `services/orion-durable-runs/app/call_budget_sweeper.py`: one pass at boot, then every 5 minutes. It asks the run registry whether a planned batch's run is over. `/health` shows the last pass and the last error.
- New migration `manual_migration_model_call_budget_v3.sql`: `dispatched_at` on calls; `work_key`, `attempts` and `last_refused_at` on refusals.
- The guard claims the hour itself, records the send in the database, and counts an unclear outcome.
- Refusals are one row per piece of work, operation, reason, share and UTC clock hour. `prune_refusals` deletes rows older than 7 days and always keeps the newest.
- New view `orion_scope.model_call_budget_refusal`, plus `refused_work_24h` on the status view and `dispatched_at` on the event view.
- `orion_durable_runs` gains UPDATE and DELETE on the refusal table. `orion_hub` gains SELECT on the new view.

## Outcome moved

- A crashed caller costs its slot for at most about 36 minutes (31 minutes plus one pass) instead of 24 hours, if it had claimed its hour and not sent. A planned call whose run is over goes back at the next pass.
- The refusal headline counts work, not polling.

## Current architecture

`call_budget.py` was a library with no importer outside tests. The cleanup had no schedule. "Sent" was known only in the caller's memory. Each refused try wrote its own row, and nothing deleted them.

## Architecture touched

`orion-durable-runs` (new background loop, two settings, `/health`), the counter library, the database schema, two service roles, Orion's read views, and Hub's list of readable views (`orion/sky_trail/relations.py`).

## Files changed

- `orion/exploration/call_budget.py`: guard rules, stored send time, refusals per piece of work, prune, unknown liveness
- `orion/exploration/tests/test_call_budget.py`: tests for the above, with real Postgres when a test database is given
- `services/orion-durable-runs/app/call_budget_sweeper.py`: the scheduled cleanup
- `services/orion-durable-runs/app/main.py`, `app/settings.py`, `.env_example`, `docker-compose.yml`, `README.md`: start it, configure it, describe it
- `services/orion-durable-runs/tests/test_call_budget_sweeper.py`: sweeper and start-up tests
- `services/orion-durable-runs/tests/test_personality_loop.py`: adjusted for the new start-up loop
- `services/orion-sql-db/manual_migration_model_call_budget_v3.sql`: the new columns
- `services/orion-sql-db/manual_migration_model_call_budget_v1.sql`, `_v2.sql`: now name `orion-durable-runs` as the service that needs them; comment fix
- `scripts/sql/2026-12-22_grant_orion_readonly_model_call_budget_refusal.sql`: the new view for Orion
- `scripts/sql/2026-12-22_grant_model_call_budget_refusal_services.sql`: the two service grants
- `scripts/sql/2026-12-20_grant_orion_readonly_model_call_budget.sql`: `refused_work_24h` and `dispatched_at`
- `scripts/sql/2026-12-20_grant_orion_durable_runs_model_call_budget.sql`: comments only
- `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`, `2026-12-11_create_role_orion_hub.sql`, `config/integration/postgres_table_writers.yaml`, `orion/sky_trail/relations.py`: the same grants and view in the registries
- `tests/test_d1_swing4_role_sql.py`: covers the new grants
- `.github/workflows/orion-durable-runs-tests.yml`: runs when the counter or its migrations change

## Schema / bus / API changes

- Added: `model_call_budget_event.dispatched_at`; `model_call_budget_refusal.work_key`, `attempts`, `last_refused_at`; view `orion_scope.model_call_budget_refusal`; view columns `refused_work_24h` and `dispatched_at`
- Removed: none
- Renamed: none
- Behavior changed: `refused_24h` is now the largest single ask of each piece of work, summed. An unclear outcome after a send counts as used.
- Compatibility notes: v3 only adds columns. The views fill in values for older refusal rows. No bus channel changes.

## Env/config changes

- Added keys: `MODEL_CALL_SWEEPER_ENABLED=true`, `MODEL_CALL_EXPLORATION_SHARE=0` (`orion-durable-runs`)
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced: yes, both keys are in the live `.env`, and `python3 scripts/sync_local_env_from_example.py --check` is recorded as ok for commit 288159181b. Nothing was restarted.
- skipped keys requiring operator action: none

## Tests run

On 2026-12-22, against a throwaway Postgres 15:

```text
orion/exploration/tests/test_call_budget.py, tests/test_d1_swing4_role_sql.py,
test_orion_readonly_blind_and_sky_sources_sql.py, orion/sky_trail/tests,
test_sql_grant_scan.py, test_apply_orion_readonly_grant.py
  323 passed

services/orion-durable-runs/tests (whole folder)
  1765 passed, 1 skipped
```

After the second run, one line of `orion/exploration/tests/test_call_budget.py` changed. No service code changed.

```text
check_postgres_table_writers   ok
check_env_template_parity      PASS
```

## Evals run

```text
None. This is counting and cleanup with fixed rules; no model output changes. The tests above cover it.
```

## Docker/build/smoke checks

```text
Not run. No image was built for this branch.
Live read, 2026-12-22 07:22 UTC: orion_scope.model_call_budget_status answers, with 0 calls used and 0 refused.
```

## Review findings fixed

The code review skill ran in a subagent at high effort. It found nothing blocking in the sweeper, the migration or the grants. All seven findings are fixed in commit 288159181b. The evidence for each is the test run above, on that commit.

- Finding: "sent" lived only in memory, so a resumed run could send again on the same reservation, and the cleanup could give back a call that had been sent.
  - Fix: `dispatched_at` is stored just before the send. A second send is refused. A sent call nobody settles is counted after 31 minutes.
  - Evidence: `orion/exploration/tests/test_call_budget.py`
- Finding: a run could plan only once under its run id, because the call ids clashed.
  - Fix: call ids are unique.
  - Evidence: `orion/exploration/tests/test_call_budget.py`
- Finding: a refused plan with no `caller_ref` counted every try as new work.
  - Fix: the work key falls back to the plan's run id, then to the call id.
  - Evidence: `orion/exploration/tests/test_call_budget.py`
- Finding: `refused_24h` was described as "calls refused", which it no longer is.
  - Fix: described as the largest single ask per piece of work. The name did not change.
  - Evidence: text change in `call_budget.py` and the view file
- Finding: the gateway error `no_pool_grant` never reaches a model but was counted.
  - Fix: it now gives the call back.
  - Evidence: `orion/exploration/tests/test_call_budget.py`
- Finding: the start-up test only read source text.
  - Fix: it runs the service's start and stop, and checks that the loop starts and is cancelled. The database connection has its own Postgres test.
  - Evidence: `services/orion-durable-runs/tests/test_call_budget_sweeper.py`
- Finding: two comments were out of date.
  - Fix: corrected in the v2 migration and the 2026-12-20 grant file.
  - Evidence: the diff

From Orion's review, round 1:

- Finding: a call counted on suspicion looked the same as a call with a receipt.
  - Fix: the sweeper stamps `refund_reason = 'swept_sent'`. A late receipt clears it, and a late "no model was reached" gives the call back.
  - Evidence: `_check_a_late_answer_settles_a_call_counted_without_a_receipt`, in memory and on real Postgres
- Finding: the newest refusal row is kept for its share stamp and could read as a current refusal months later.
  - Fix: Orion's view shows only the last 7 days.
  - Evidence: the real Postgres test in `orion/exploration/tests/test_call_budget.py`
- Finding: the deploy order left two services undeployable for a while.
  - Fix: a new order, below.
  - Evidence: read from the scripts, not run

A second code review, of commit c6a37003dd only, found two problems. Both are fixed.

- Finding: a call that was sent could be given back by code that did not send it. A resumed run that cleaned up its whole old plan would have dropped a real model call from the count.
  - Fix: only the guard that sent a call can give it back. `refund_call` and `refund_calls` now leave sent calls counted.
  - Evidence: `_check_only_the_sender_gives_a_sent_call_back`, in memory and on real Postgres
- Finding: the README said a sent call is never given back.
  - Fix: it now names the one exception, the sender reporting that no model ran.
  - Evidence: `services/orion-durable-runs/README.md`

After all these fixes: 223 passed (counter, role SQL, read-view and sky tests) and 9 passed (sweeper), on a throwaway Postgres 15.

From Orion's review, round 3:

- Finding: the scheduled pass itself had never run on a call that was sent.
  - Fix: a new real-Postgres test runs one pass as `orion_durable_runs`, with the grants this pull request ships. It counts a sent call of a live run and prunes an old refusal in the same pass.
  - Evidence: `services/orion-durable-runs/tests/test_call_budget_sweeper.py`, 10 passed. Without the DELETE grant the new test fails.

## Restart required

Each step needs Juniper's yes. The order matters. The SQL goes in after the merge and before the pull, so `orion-durable-runs` and `orion-hub` are never left undeployable (Orion's question 6).

1. Merge. Do not pull yet.
2. From a worktree that matches `origin/main`, apply v3, then the views, then the service grants:

```bash
docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < services/orion-sql-db/manual_migration_model_call_budget_v3.sql
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-20_grant_orion_readonly_model_call_budget.sql
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-22_grant_orion_readonly_model_call_budget_refusal.sql
docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-22_grant_model_call_budget_refusal_services.sql
```

3. Pull on the primary checkout soon after. Until then the live read check may report the new view as a grant it does not know. The pull is the deploy. For this branch the planner lists `orion-durable-runs`, `orion-hub`, `orion-explorer` and `orion-prediction`. Restarting Hub cuts off any chat reply in progress.
4. If the pull happens first anyway, `orion-durable-runs` and `orion-hub` should be refused and keep running on their old code. Then apply step 2 and run:

```bash
ORION_DEPLOY_ASK="<services, what stops, how long>" scripts/rebuild_services_from_git_diff.sh --services 'orion-durable-runs orion-hub'
```

This order comes from reading the scripts. It has not been run.

5. Check `call_budget_sweeper` on `orion-durable-runs` `/health`: `passes` goes up and `last_error` is empty.
6. Add the new view file to `GRANT_FILES` in `scripts/check_orion_readonly_blind_live.py`. Doing it earlier makes the next deploy fail.

## Risks / concerns

- Severity: medium
  - Concern: no caller uses the counter, so its main path has only been proven in tests.
  - Mitigation: issue #5619 stays open for the first caller and the live proof.
- Severity: medium
  - Concern: if the pull comes before the grants, `orion-durable-runs` and `orion-hub` cannot be deployed, including for other people's changes.
  - Mitigation: apply the SQL between the merge and the pull, as in step 2.
- Severity: low
  - Concern: if the new code ran without v3, every cleanup pass would fail.
  - Mitigation: v3 is marked as required by `orion-durable-runs`, so the deploy is refused without it. A failed pass shows on `/health` and does not stop the service.
- Severity: low
  - Concern: when a live run plans again, calls left over from its earlier plan stay held until the run ends.
  - Mitigation: the README tells callers to give them back first. No caller exists yet.
- Severity: low
  - Concern: PR #5657 also edits `services/orion-durable-runs/README.md`, so the second one to merge may need a small conflict fix.
  - Mitigation: merge main into the later branch.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5667

🤖 Generated with [Claude Code](https://claude.com/claude-code)
