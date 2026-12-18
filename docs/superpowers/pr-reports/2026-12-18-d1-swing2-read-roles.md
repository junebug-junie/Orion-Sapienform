# D1 swing 2: five readers get their own Postgres roles

## Why this exists

Five services still ship a Postgres superuser URL in their own env example, and two of them fall back to that login when the setting is empty. They only read. A project step that can see another service's env can still use that login.

## The broader arc

Safe sandbox and mesh least privilege, Swing D, item D1. The parent design is `docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`. The locked role design is `docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md`. The arc ends when no mesh container has a working superuser login and local `postgres` is `peer`. That is when issue #4201 and issue #3680 can close. This swing does not close them. Swings 3 and 4 are still unstarted. The root env example stays the operator superuser until last.

## What came before

- PR #4360 set the superuser ceiling so the count of env examples holding `postgresql://postgres:` cannot grow.
- PR #4783 built the table-to-writer list and the CI gate.
- PR #4838 moved orion-exo-exploration onto `orion_exo_exploration` and dropped the ceiling from 24 to 23. This swing copies that pattern and does not repeat that service.
- PR #5020 gave six writers their own roles. Those six env examples never held `postgresql://postgres:`, so the ceiling stayed 23. This swing is the five readers that do.

## Related tickets

- An allowed Docker exec can still reach the Postgres superuser through env URLs: issue #4201. This swing prepares five reader URLs. It does not close the issue.
- Orion's turns can reach Postgres as superuser through the docker socket: issue #3680. Same arc, not closed here.
- Read-only services get their own role, not `orion_readonly`: issue #4794. This swing is those five. The governor stays on `orion_readonly`. Four roles exist and the services still log in as `postgres`, and `orion_pageindex` does not exist, so the issue stays open.
- D1 is the tracking ticket for retiring mesh superuser DSNs: issue #4515. This is swing 2. Not closed.
- A role swap can rebuild a service before the role exists: issue #5039. The role gate from swing 1 refuses `up` when the role file exists and the role or the password is missing. This swing relies on that gate. It does not close the issue.
- Local `postgres` should need the OS user `postgres`: issue #4833. Not this swing. `pg_hba` was not read and was not changed.

## What this changes

After a deploy, actions, equilibrium, state, and world-pulse log in as their own role and can only SELECT the tables in the role file. Their roles are already created. Compose no longer falls back to the superuser URL. An empty new key stops the next deploy of that service before compose runs. The container that is already running stays up.

Pageindex is the exception. Its journal code reads `PAGEINDEX_SQL_DATABASE_URL`, `ENDOGENOUS_RUNTIME_SQL_DATABASE_URL`, or `SQL_DATABASE_URL`. Those three stay empty, so the service opens no database connection. Compose puts the new role URL in `JOURNAL_PG_DSN`, and the service does not read that key. The `orion_pageindex` grant is the SELECT for `journal_entry_index` when a connection is opened later. This pull request does not open it.

On 2026-12-18 the four logging-in roles were created in the live database and granted SELECT only. Each logged in and read one table; INSERT was refused (`42501`). `orion_pageindex` was not created. Nothing was redeployed. The running containers still log in as `postgres`.

## What this does not do

- It does not create `orion_pageindex`. It does not change `pg_hba`. It does not deploy or restart. The other four roles were applied on 2026-12-18, after Juniper said apply.
- It does not close issue #4201 or issue #3680. The root `.env` still has the operator superuser URL. The next writer swing is still unstarted.
- It does not change `orion_readonly`, the blind-arm views, or `orion_scope`. None of these five roles is a member of `orion_readonly`.
- It does not give these roles INSERT, UPDATE, DELETE, or CREATE.
- It does not point pageindex's three empty SQL URLs at the new login. Those are the URLs the journal code actually reads, and the journal read stays off.
- It does not re-apply any existing role file. Re-applying would reset that role's password.

## Summary

- Five SELECT-only roles, generated from the registry: `orion_actions`, `orion_equilibrium_service`, `orion_pageindex`, `orion_state_service`, `orion_world_pulse`.
- Each compose file injects the app's existing database setting from a new `*_PG_DSN`. The example URL has an empty password. The old superuser line is gone from the env example. The live superuser line was not overwritten.
- The ceiling goes from 23 files to 18. The root env example is still one of the 18.
- Tables the grant scan cannot see, because the SQL uses a placeholder, are granted by hand and pinned by a test: the two history tables, `journal_entry_index`, and `spark_telemetry`.
- `scripts/safe_docker_build.sh` already refuses `up` for a service with a role file until the role exists and the dedicated DSN has a password. These five files now trip that gate.

## Outcome moved

Five service env examples can no longer hand out the superuser login, and two compose files can no longer fall back to it. The four logging-in roles exist. A future deploy of actions, equilibrium, state, and world-pulse will use them. Pageindex's journal read stays closed. The running containers still have the old login until that deploy.

## Current architecture

Each of the five env examples held `postgresql://postgres:postgres@orion-athena-sql-db:5432/conjourney`. Equilibrium and pageindex also used that URL as the compose default when the setting was empty. State copied `${POSTGRES_URI}`. Actions and world-pulse passed the env file through with no override. The grant scan sees the literal SQL. It misses `FROM {table}` and `FROM {HISTORY_WITH_MOVED_SOURCE_SQL}`.

## Architecture touched

- Registry: `config/integration/postgres_table_writers.yaml` (`current_role`, `reads`, one new DSN key, `superuser_dsn: false`). No writer `role:` key.
- Ceiling: `config/integration/host_reach.yaml` count 23 to 18.
- Role SQL renderer: `orion/postgres/role_sql.py`. A reader uses `target_role` and a swing-2 header. Writer output stays byte-identical.
- Five hand-applied files under `scripts/sql/`. Four are applied. `orion_pageindex` is not.
- No bus channel and no schema registry change.

## Files changed

- `services/orion-actions/`, `services/orion-equilibrium-service/`, `services/orion-pageindex/`, `services/orion-state-service/`, `services/orion-world-pulse/`: env example, compose, and the three settings defaults that were the superuser URL.
- `scripts/sql/2026-12-11_create_role_orion_actions.sql` and the equilibrium, state, and world-pulse files. Applied 2026-12-18. The pageindex file is not applied.
- `tests/test_d1_swing2_role_sql.py`: the role file equals the registry, SELECT only, ceiling 18.
- `tests/test_d1_swing1_role_sql.py`: no longer claims the ceiling stays 23 forever.
- `services/orion-world-pulse/evals/run_arxiv_source_eval.py`: the usage line no longer shows a superuser password.
- `.github/workflows/orion-static-gates.yml`: CI runs the new test.

## Schema / bus / API changes

- Added: nothing on the bus. Four roles are in the live database. `orion_pageindex` exists only as a SQL file.
- Removed: nothing.
- Renamed: nothing.
- Behavior changed: a later deploy of these five is refused before compose until the role exists and the new key has a password. The running container stays up. Settings defaults that were the superuser URL are now empty, so a process started without the new key does not log in as `postgres`.
- Compatibility notes: tables stay owned by `postgres`. Grants are SELECT only. `grammar_acts` is the table in `public`, not the `orion_scope` view.

## Env/config changes

- Added keys: `ACTIONS_PG_DSN`, `EQUILIBRIUM_SERVICE_PG_DSN`, `PAGEINDEX_PG_DSN`, `STATE_SERVICE_PG_DSN`, `WORLD_PULSE_PG_DSN`. Example value is `postgresql://orion_<role>:@orion-athena-sql-db:5432/conjourney`.
- Removed keys: the superuser assignment left each env example (`POSTGRES_URI` for actions and state, `EQUILIBRIUM_METACOG_GENERATIVE_POSTGRES_URI`, `JOURNAL_PG_DSN`, `WORLD_PULSE_SOURCE_HEALTH_DB_URL`, `WORLD_PULSE_READ_HISTORY_DB_URL`). Compose still sets those container variables from the new key. The live values were not deleted and were not blanked.
- Renamed keys: none.
- `.env_example` updated: yes, five services.
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys` for those five, then `--check` (exit 0). Do not `--force-keys` the old superuser keys. Pageindex also gained `ORION_BUS_ENABLED=true` and `HEARTBEAT_INTERVAL_SEC=10` because they were missing from the live file. Both already match the example and the compose default.
- The four live keys now have a password, written when the roles were created. It was not printed and it is not in git. `PAGEINDEX_PG_DSN` is still an empty password. Pageindex's `PAGEINDEX_SQL_DATABASE_URL`, `ENDOGENOUS_RUNTIME_SQL_DATABASE_URL`, and `SQL_DATABASE_URL` stay empty.

## Tests run

```text
.venv/bin/python -c pytest.main tests/test_d1_swing2_role_sql.py tests/test_d1_swing1_role_sql.py tests/test_d1_exo_role_sql.py tests/test_check_postgres_table_writers.py tests/test_sql_grant_scan.py services/orion-equilibrium-service/tests/test_docker_compose_env_parity.py services/orion-equilibrium-service/tests/test_settings_empty_env.py
139 passed
tests/test_d1_swing2_role_sql.py and tests/test_d1_swing1_role_sql.py after the pageindex header correction: 15 passed
tests/test_d1_swing2_role_sql.py after test_these_readers_do_not_carry_write_sql: 9 passed. That test is the pin that the five app trees, orion/self_monitor/gate.py, and the arXiv eval carry no write SQL. The actions module docstring that names ON CONFLICT describes durable-runs' store, and the test does not count docstrings.
services/orion-state-service/tests/test_hydrate_blank_dsn.py: 1 passed. A blank POSTGRES_URI logs state_pg_no_dsn reads off and does not connect.
services/orion-equilibrium-service/tests/test_attention_self_model_reader.py: 9 passed. A blank DSN logs equilibrium_pg_no_dsn reads off. The connect-failed line does not also fire. The equilibrium line is when the reader is built, on the first poll, not at process start.
services/orion-pageindex/tests/test_service.py::test_journal_pg_dsn_does_not_open_the_journal_read plus the two missing-URL tests: 3 passed
Wiring JOURNAL_PG_DSN into the resolver made that test fail (it returned the role URL). The resolver was restored.
scripts/check_postgres_table_writers.py --require-base: ok (400 tables with a writer; merge base 30fb0b2c2e)
scripts/check_host_reach.py --require-base: ok (18 superuser DSN files)
Broke host_reach count to 19: test_the_ceiling_is_18_and_these_five_files_are_off_it failed (assert 19 == 18). Restored the count to 18.
```

## Evals run

```text
No eval was run. services/orion-world-pulse/evals/run_arxiv_source_eval.py hits the arXiv API and, with a DSN, the live reading queue. It was not run. The login change is covered by tests/test_d1_swing2_role_sql.py.
scripts/check_postgres_live_drift.py, no --require-sessions, from this branch on 2026-12-18: exit 1. The only missing role was orion_pageindex. Unknown roles: none. Wrong login: none. The four applied roles are under "no session now", which does not fail unless --require-sessions. CI runs the unit test, not this live script.
```

## Docker/build/smoke checks

```text
Not deployed. No image build. No container was started. pg_hba was not read.
Live, after the apply: orion_actions, orion_equilibrium_service, orion_state_service, and orion_world_pulse exist, are not superuser, have no schema CREATE, and are not members of orion_readonly. Each logged in and read one table. INSERT returned 42501. orion_pageindex does not exist. The running containers still show user postgres.
Live privileges re-read 2026-12-18 as orion_readonly: each of those four roles has SELECT on exactly its own reads, and INSERT, UPDATE, and DELETE false, across the 15 reader tables. CI does not connect to the database. The file-versus-registry grant match is tests/test_d1_swing2_role_sql.py.
```

## Review findings fixed

- Finding: pageindex compose injects the role into `JOURNAL_PG_DSN`, and `JournalPageIndexService._resolve_db_dsn` never reads that key. The grant would sit on a connection the service does not open.
  - Fix: the three URLs the code does read stay empty, so the journal read stays off. The comments, the pageindex role-file header, and this report say that. A test pins that a set `JOURNAL_PG_DSN` does not open the read.
  - Evidence: `services/orion-pageindex/tests/test_service.py` `test_journal_pg_dsn_does_not_open_the_journal_read`. The pageindex role file says `orion-pageindex does not open this login`.

## Restart required

```text
No restart was done. The four logging-in roles are applied. orion_pageindex is not. Do not deploy until Juniper says yes to that deploy.
After that deploy, prove the container user without printing the password. docker inspect prints the whole URL (issue #3981). This prints the user only, and it was run on 2026-12-18 against the containers still on the old image: each user was postgres.
docker exec <container> python3 -c 'import os,sys; from urllib.parse import urlsplit,unquote; k=sys.argv[1]; u=urlsplit(os.environ.get(k) or ""); print(k, "user="+unquote(u.username or ""), "pw_set="+str(bool(u.password)))' <KEY>
Keys: orion-athena-actions POSTGRES_URI, orion-athena-equilibrium EQUILIBRIUM_METACOG_GENERATIVE_POSTGRES_URI, orion-athena-state-service POSTGRES_URI, orion-world-pulse WORLD_PULSE_SOURCE_HEALTH_DB_URL and WORLD_PULSE_READ_HISTORY_DB_URL.
A usename census, before and after, is deploy evidence that the role has a session. It does not by itself close issue #4794, and it cannot prove a postgres session is not one of these services. That direction stays issue #4890. The census is one SELECT: SELECT usename, count(*) FROM pg_stat_activity GROUP BY usename.
```

## Risks / concerns

- Severity: high until the four are redeployed. The running containers still log in as `postgres`. The roles exist.
- Concern: `make check-postgres-live-drift` fails on this branch. The 2026-12-18 run's only missing role was `orion_pageindex`. After this merges, a pageindex `up` through `scripts/safe_docker_build.sh` is refused until that role exists and `PAGEINDEX_PG_DSN` has a password.
- Mitigation: keep `current_role`. Create `orion_pageindex` and write a password only into `PAGEINDEX_PG_DSN`. Leave the three journal URLs empty. That write is issue #5405 and waits on Juniper. Do not re-run the four applied role files. Command 2 would reset the password.
- Concern: the grant scan does not see placeholder table names. A later edit of those readers can start reading a table the role cannot see, and the scan will not say so until the SQL names the table in a literal.
- Mitigation: `test_tables_the_scanner_cannot_see_are_still_granted` pins the four names the scan misses today.
- Concern: pageindex will not log in as `orion_pageindex` after this deploy. Filling one of the three SQL URLs with the superuser would open the journal as that login, and the role gate watches `PAGEINDEX_PG_DSN` only.
- Mitigation: those three stay empty. Turning the journal read on is a later change, and that change has to point one of them at `orion_pageindex`.
- Opened from Orion's first review, not fixed in this branch: issue #5405 (create `orion_pageindex` without opening the journal), issue #5406 (delete the leftover superuser assignment only after the four containers run as their roles), issue #5407 (a 42501 and an empty result still share a path; the blank-DSN line for state and equilibrium is in this branch), issue #5408 (drift does not notice row-level security), issue #5409 (`scripts/smoke_notify.sh` skips the role gate; it does not start these five). Naming the session stays on issue #4890.
- Issue #5406 is gated on that verification. After the old lines are deleted, rollback is fix-forward: stay on this compose and these roles. Putting a superuser URL back would reopen the hole in issue #4201. Before that deletion, a restart of current main still has the old lines.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5396
