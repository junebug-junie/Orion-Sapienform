## Why this exists

Durable-runs was recreated at 05:15 UTC and its daily rhythm measure was refused. An insert that also updates the existing row needs UPDATE, and the measure also reads clock tables the role could not read. The privileges are already in the database. This pull request writes them into the grant list.

## The broader arc

D1 of the safe-sandbox least-privilege arc. The goal is that Orion keeps root and runs projects, and no allowed path reaches the Postgres superuser. That is not true yet. issue #4201 and issue #3680 are still open. Swings 2, 3, and 4 are still ahead. The design is `docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md`.

## What came before

PR #5020 gave durable-runs its own role and shipped. PR #5053 recorded the upsert grants that role needed after the first cutover. This follows them with the rhythm measure and the page-fold upserts.

## Related tickets

issue #4201 is still open: an allowed exec can still reach the Postgres superuser through env DSNs and local trust. This pull request does not close it.

issue #3680 is still open: Orion's turns can still reach Postgres as superuser through the docker socket, and orion_readonly is not the boundary. This pull request does not close it.

issue #5055: re-running a role SQL file resets that role's password. This pull request does not re-run the file.

issue #5056: the grant scan does not see SQL outside the service app directory. The rhythm SQL lives in `orion/rhythm/store.py`, so the scan did not catch this. The scan is not widened here.

issue #5074: a failed rhythm measure leaves no row that says it failed, and a later pass replaces the day. Opened from this review. Not fixed here.

issue #5075: a read grant has no code ref, and drift does not flag an unused read. Opened from this review. Not fixed here.

issue #5076: a failed page-fold heartbeat is only a warning. Opened from this review. Not fixed here.

issue #4865: the live drift check still runs only by hand. Not fixed here.

issue #3545: the curiosity writer can stop and leave only a log line. The candidate table has been quiet since 2026-12-10 14:20 UTC. Not fixed here.

issue #5077: check the next automatic rhythm pass, about 2026-12-13 05:15 UTC, and confirm the six clocks actually wrote. Not checked yet.

issue #5078: a clock row has no newest-tick time, so a silent writer can still look healthy. Not fixed here.

issue #5079: durable-runs was denied SELECT on substrate_graph_journal. A grant waits on Juniper. Not granted here.

## What this changes

The grant list matches the live role. Durable-runs can update the rhythm measure and the two page-fold rows it upserts, and it can read the six clock tables the measure was refused on.

## What this does not do

It does not re-apply the role SQL. It does not restart durable-runs. A restart would run the measure again and could write today's row. We did not restart. The next automatic pass is about 24 hours after the 05:15 boot. It does not change local login rules. The superuser ceiling stays 23 files, counted by `scripts/check_host_reach.py` on this checkout. It does not give Orion's read role any new tables. Swings 2, 3, and 4 are not in this pull request.

## Summary

- UPDATE on `rhythm_clock_measure` and `memory_page_fold_tick`. Juniper named these.
- UPDATE on `memory_page_fold_guard`. She did not name this one. The SQL is the same upsert. The 05:15 log had no denial for it.
- SELECT on `office_env_sample`, `substrate_attention_frames`, `vision_scene_inventory`, and `substrate_endogenous_curiosity_candidates`. Juniper named these.
- SELECT on `memory_crystallizations` and `world_pulse_run`. She did not name these. The same pass had already denied them.

## Outcome moved

The live role holds these privileges. Drift against this registry exits 0: missing grants none, extra grants none. The measure pass that already failed is not replayed. It runs again in 24 hours.

## Current architecture

The registry is `config/integration/postgres_table_writers.yaml`. `orion/postgres/role_sql.py` renders `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`. The live role already holds these privileges.

## Architecture touched

The grant list and the generated role file. No service code, no compose, no env key.

## Files changed

- `config/integration/postgres_table_writers.yaml`
- `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`

## Schema / bus / API changes

None. No new role, channel, or table.

## Env/config changes

The grant list only. No `.env_example` key. The ceiling stays 23.

## Tests run

`tests/test_d1_swing1_role_sql.py` and `tests/test_check_postgres_table_writers.py`: 45 passed. Re-ran both after the comment-only registry edit: 45 passed. `scripts/check_postgres_table_writers.py` ok. `scripts/check_host_reach.py` ok, 23 superuser DSN files. `scripts/check_postgres_live_drift.py` exit 0. missing grants none. extra grants none.

## Evals run

No eval harness covers this grant list. The behavior under test is the rendered SQL, which the unit tests pin to the registry.

## Docker/build/smoke checks

No image change. Privileges were checked live after the grants: UPDATE is true on the three upsert tables, and SELECT is true on the six reads.

## Review findings fixed

- Finding: The broader-arc sentence stated the superuser goal as if it were already true. issue #4201 and issue #3680 are still open.
- Fix: The sentence now says that goal is not true yet.
- Evidence: The broader arc section of this report.
- Finding: "Restart required: No" hid that a restart would run the measure again and could write today's row.
- Fix: The report says we did not restart. The next automatic pass is about 24 hours after the 05:15 boot.
- Evidence: Restart required, and What this does not do.
- Finding: `memory_page_fold_guard` got UPDATE with no denial in the 05:15 log.
- Fix: The grant-list comment says the UPDATE was read from `GUARD_UPSERT_SQL`, not from a denial.
- Evidence: the comment on `public.memory_page_fold_guard` in `config/integration/postgres_table_writers.yaml`.

## Restart required

No new image. The privileges are already in the database. A restart would rerun the measure pass. We did not restart. The next automatic pass is about 24 hours after boot.

## Risks / concerns

Do not re-run the role file. Re-running resets the password. issue #5055. The scan still misses SQL outside the service app directory. issue #5056. issue #4201 and issue #3680 stay open. Opened from this review: issue #5074, issue #5075, issue #5076, issue #5077, issue #5078, and issue #5079. The quiet curiosity writer is already issue #3545. Drift is still not scheduled: issue #4865. issue #5079 waits on Juniper before any grant.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5070
