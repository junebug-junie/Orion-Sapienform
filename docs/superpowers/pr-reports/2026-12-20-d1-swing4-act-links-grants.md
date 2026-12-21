## Why this exists

The static CI check that keeps Hub and sql-writer database logins honest is red on main. Two later pull requests added three new read views (`orion_scope.act_links`, `orion_scope.model_call_budget_event`, and `orion_scope.model_call_budget_status`) and listed `public.act_links` as a sql-writer table, but they did not regenerate the Hub and sql-writer role files. Every pull request branched from that main now fails the same two tests, so unrelated work cannot go green.

## The broader arc

This belongs to D1, the per-service Postgres roles work (`docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md`). That arc gives each running service its own limited database login. After swing 4, Hub reads through `orion_scope` views, and the registry plus the rendered role files must stay equal. This patch restores that equality after the Layer A4 and Step 7a views landed.

## What came before

- PR #5549 added the `act_links` table and the `orion_scope.act_links` view, and listed `act_links` in `SCOPED_VIEWS`.
- PR #5552 added the model-call budget table and the two `orion_scope.model_call_budget_*` views, and listed those views in `SCOPED_VIEWS`.
- PR #5557 finished D1 swing 4: Hub, sql-writer, and topic-foundry got their own roles, and `tests/test_d1_swing4_role_sql.py` now requires Hub `SELECT` on every `SCOPED_VIEWS` entry and requires each role file to match the renderer.

## Related tickets

- Static repo gates fail on main because Hub's role file and registry omit the new scoped views, and sql-writer's role file omits `public.act_links`. Fixes #5598.
- The same red Static repo gates failure is also tracked as issue #5592.
- The `act_links` table and view still wait on Juniper for live apply and blind-gate registration. A live read on 2026-12-20 found both relations already present, so that ticket body is stale, but the ticket stays open: issue #5566.
- The model-call budget table, durable-runs grant, and views still wait on Juniper. A live read found the views already present: issue #5575.
- Re-running a full role SQL file resets that role's password, so this patch adds small GRANT files instead: issue #5055.

## What this changes

After this merges, a fresh checkout of main can pass the swing-4 role SQL tests again. Hub's committed role file and registry list `SELECT` on all 24 scoped views. Sql-writer's committed role file lists the four `public.act_links` privileges the registry already named. Two small GRANT files sit ready for Juniper; they do not run on merge. Live Hub still cannot read the three views until she says yes to those GRANT files. Live sql-writer already has the four `act_links` privileges, so re-applying that GRANT is a no-op if they stay true.

## What this does not do

- Does not apply any GRANT to the live database.
- Does not re-run the full Hub or sql-writer role files.
- Does not restart Hub, sql-writer, or any other service.
- Does not add the readonly grant files to `GRANT_FILES`.
- Does not close issue #5566 or issue #5575.
- Does not rebase the other open pull requests. After this lands on main, those branches still need to pick up the fix before their Static repo gates can pass.

## Summary

- Added Hub registry reads for `orion_scope.act_links`, `orion_scope.model_call_budget_event`, and `orion_scope.model_call_budget_status`, and updated the scoped-view count comment from 21 to 24.
- Regenerated `scripts/sql/2026-12-11_create_role_orion_hub.sql` and `scripts/sql/2026-12-11_create_role_orion_sql_writer.sql` from the registry renderer.
- Added incremental GRANT files that wait for Juniper: Hub `SELECT` on the three views, and sql-writer `SELECT, INSERT, UPDATE, DELETE` on `public.act_links`.
- Pinned those incremental files in `tests/test_d1_swing4_role_sql.py`.

## Outcome moved

- `tests/test_d1_swing4_role_sql.py` on this branch: 9 passed.
- The D1 pytest list from Static repo gates: 234 passed.
- Main at `803cbaa327` still fails those two swing-4 tests until this merges.

## Current architecture

- Service: Hub (`orion_hub`) and sql-writer (`orion_sql_writer`)
- Entry points: `orion/sky_trail/relations.py` `SCOPED_VIEWS`; Hub self-inquiry grant check; sql-writer persist of `public.act_links`
- Config path: `config/integration/postgres_table_writers.yaml`
- Role SQL: `scripts/sql/2026-12-11_create_role_orion_hub.sql`, `scripts/sql/2026-12-11_create_role_orion_sql_writer.sql`
- Tests: `tests/test_d1_swing4_role_sql.py`
- Current gap: registry and `SCOPED_VIEWS` moved; committed role SQL did not

## Architecture touched

- `config/integration/postgres_table_writers.yaml`
- Hub and sql-writer role SQL
- Two incremental GRANT files
- Swing-4 role SQL test pin

## Files changed

- `config/integration/postgres_table_writers.yaml`: Hub reads the three new scoped views
- `scripts/sql/2026-12-11_create_role_orion_hub.sql`: regenerated Hub grants
- `scripts/sql/2026-12-11_create_role_orion_sql_writer.sql`: regenerated sql-writer grants, including `public.act_links`
- `scripts/sql/2026-12-20_grant_orion_hub_scoped_views_act_links_and_budget.sql`: incremental Hub GRANT, waits for Juniper
- `scripts/sql/2026-12-20_grant_orion_sql_writer_act_links.sql`: incremental sql-writer GRANT, waits for Juniper
- `tests/test_d1_swing4_role_sql.py`: pins the incremental GRANT lines
- `docs/superpowers/pr-reports/2026-12-20-d1-swing4-act-links-grants.md`: this report

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: committed role SQL now matches the registry and `SCOPED_VIEWS`
- Compatibility notes: live Hub still lacks the three view grants until Juniper applies the incremental file

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=/mnt/scripts/Orion-Sapienform-d1-swing4-act-links-grants DATABASE_URL= /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest tests/test_d1_swing4_role_sql.py tests/test_check_postgres_table_writers.py orion/sky_trail/tests/test_coverage_and_relations.py -q -p no:cacheprovider
-> 51 passed in 8.13s

PYTHONPATH=/mnt/scripts/Orion-Sapienform-d1-swing4-act-links-grants DATABASE_URL= /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest tests/test_check_postgres_table_writers.py tests/test_check_postgres_live_drift.py tests/test_d1_exo_role_sql.py tests/test_d1_swing1_role_sql.py tests/test_d1_swing2_role_sql.py tests/test_d1_swing3_role_sql.py tests/test_d1_swing3_boot_ddl.py tests/test_d1_swing4_role_sql.py tests/test_d1_swing4_boot_ddl.py tests/test_d1_role_ready.py tests/test_sql_grant_scan.py tests/test_pg_scram_verifier.py -q -p no:cacheprovider
-> 234 passed in 102.26s

PYTHONPATH=/mnt/scripts/Orion-Sapienform-d1-swing4-act-links-grants DATABASE_URL= /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest tests/test_d1_swing4_role_sql.py -q -p no:cacheprovider
-> 9 passed in 1.78s

python3 scripts/check_postgres_table_writers.py
-> check_postgres_table_writers: ok (405 tables with a writer, 52 shared, 48 unattributed, 31 services; merge base 803cbaa327)

python3 scripts/sync_local_env_from_example.py --check
-> recorded ok for this HEAD

python3 scripts/check_env_template_parity.py
-> env template parity: PASS (91 service(s) compared)

git diff --check
-> exit 0
```

## Evals run

```text
No eval harness covers D1 role SQL. The gate tests above are the check.
```

## Docker/build/smoke checks

```text
Not run. This patch does not change a service image. Live GRANT apply waits for Juniper.
Live read on 2026-12-20 as orion_readonly:
- orion_scope.act_links, orion_scope.model_call_budget_event, orion_scope.model_call_budget_status, public.act_links: present
- orion_hub SELECT on the three views: false
- orion_sql_writer SELECT/INSERT/UPDATE/DELETE on public.act_links: true

Live drift against main's registry: ok, 0 missing grants.
Live drift against this branch's registry: FAIL, orion_hub missing SELECT on the three new views.
```

## Review findings fixed

- Finding: none. The review approved the grant sync.
  - Fix: none needed.
  - Evidence: Hub and sql-writer role files equal `render_role_sql`; Hub reads cover all 24 `SCOPED_VIEWS`; incremental GRANT files are not auto-applied.

## Restart required

```text
No restart required. Live Hub GRANT apply is a separate Juniper yes, and does not need a Hub rebuild by itself.
```

## Risks / concerns

- Severity: Medium
- Concern: After merge, live Hub still cannot `SELECT` the three new views. Self-inquiry grant checks that iterate `SCOPED_VIEWS` can fail until the incremental Hub GRANT is applied. Live drift against this branch already reports those three missing grants. A later Hub `up` can be refused by `scripts/check_service_role_ready.py` until that grant is live.
- Mitigation: Incremental file waits for Juniper. Do not re-run the full Hub role file. Do not rebuild Hub until she says yes to the GRANT.
- Severity: Low
- Concern: Live sql-writer already has `public.act_links` privileges, so live drift can look clean while a fresh CI apply of the old role file fails.
- Mitigation: This patch regenerates the role file. The incremental sql-writer GRANT is a no-op if live privileges stay true.
- Severity: Low
- Concern: PR #5579 already carries the same three registry and role-SQL lines, mixed with unrelated day-letter work. Merging both without a rebase will conflict on those files.
- Mitigation: Merge this grant-only pull request first, then rebase PR #5579 and the other red branches.
- Issues opened: none in this patch. Issue #5598 and issue #5592 already track the red main gates.
- Issues closed: none until this merges and main's static gates pass.

## PR link

pending
