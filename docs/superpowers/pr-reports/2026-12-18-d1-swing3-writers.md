# D1 swing 3: fourteen writers get their own Postgres roles

## Why this exists

Fourteen services still ship a Postgres superuser URL in their own env example. A project step that can read that env can still use the superuser login. The file that counts them is `config/integration/host_reach.yaml`.

## The broader arc

Safe sandbox and mesh least privilege, Swing D, item D1. The parent design is `docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`. The locked role design is `docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md`. The arc ends when no mesh container has a working superuser login and local `postgres` is `peer`. That is when issue #4201 and issue #3680 can close. This swing does not close them. Swing 4 (topic-foundry, sql-writer, hub, then the root env example) and the `pg_hba` change are still unstarted.

## What came before

- PR #4360 set the superuser ceiling so the count of env examples holding `postgresql://postgres:` cannot grow.
- PR #4783 built the table-to-writer list and the CI gate.
- PR #4838 moved orion-exo-exploration onto `orion_exo_exploration` and dropped the ceiling from 24 to 23.
- PR #5020 gave six root-env writers their own roles. Those examples never held `postgresql://postgres:`, so the ceiling stayed 23.
- PR #5396 moved five readers off the superuser URL and dropped the ceiling from 23 to 18. Four of those roles were applied and those containers were redeployed. `orion_pageindex` was created later the same day. The pageindex container was not replaced, and its journal URLs stayed empty.

## Related tickets

- An allowed Docker exec can still reach the Postgres superuser through env URLs: issue #4201. This swing prepares fourteen writer URLs. It does not close the issue.
- Orion's turns can reach Postgres as superuser through the docker socket: issue #3680. Same arc, not closed here.
- Read-only services need their own read roles, not the shared `orion_readonly`: issue #4794. Swing 2 already did those five readers. This pull request is writers. It does not widen `orion_readonly`, and the issue stays open.
- D1 is the tracking ticket for retiring mesh superuser DSNs: issue #4515. This is swing 3 of the locked design. Not closed.
- A role swap can rebuild a service before the role exists: issue #5039. These fourteen new role files trip the swing-1 role gate, which refuses `up` until the role exists and the dedicated DSN has a password. Not closed. The SQL is not applied here.
- Local `postgres` should need the OS user `postgres`: issue #4833. Not this swing. `pg_hba` was not read and was not changed.

## What this changes

After a later deploy, these fourteen services log in as their own roles, with the grants in the role files and no CREATE on any schema. This pull request does not deploy and does not apply the SQL. The containers that are running still log in as `postgres`.

The new keys are in the live service env files, and each one now has a password. The fourteen roles exist. The old superuser lines are still there, so the current images still start, and those containers still log in as `postgres`. The ceiling in this change is 4 files: topic-foundry, sql-writer, hub, and the root env example.

## What this does not do

- This pull request does not create the fourteen roles. They were created later, after Juniper asked. It does not restart or deploy. It does not change `pg_hba`.
- It does not close issue #4201 or issue #3680. Topic-foundry, sql-writer, hub, and the root env example still hold a superuser URL.
- It does not change `orion_readonly`, the blind-arm views, or `orion_scope`.
- It does not grant CREATE. It does not re-apply any role file that already exists. Re-applying would reset that role's password.
- It does not delete the live superuser lines. Those stay until a later image is deployed. Putting a superuser URL back into an example would reopen the hole in issue #4201.
- It does not touch topic-foundry, sql-writer, hub, or the root env example. It does not point pageindex's journal URLs at anything, and it does not recreate `orion_pageindex`.

## Summary

- Fourteen writer roles, generated from the registry. The SQL files are hand-applied. They were run after Juniper asked, and each role logged in. This pull request still does not deploy.
- Each compose file sets the keys that process already reads from one new `*_PG_DSN`. The example URL has an empty password. The old `postgresql://postgres:` assignment is gone from that env example, including comments.
- Recall's new key is `RECALL_SERVICE_PG_DSN`, not `RECALL_PG_DSN`. The old name is still the live superuser URL. `--force-keys` would overwrite it.
- The ceiling goes from 18 files to 4. `decided_on` stays 2026-12-03.
- Boot DDL that used to CREATE an object the role does not own now skips when `to_regclass` finds that object. A missing object still tries the CREATE, and that CREATE fails closed for the limited role.
- `scripts/safe_docker_build.sh` already refuses `up` for a service with a role file until the role exists and the dedicated DSN has a password. These fourteen files now trip that gate.

| Service | Role | Writes | SELECT-only |
| --- | --- | --- | --- |
| orion-attention-runtime | orion_attention_runtime | 5 | 9 |
| orion-cortex-exec | orion_cortex_exec | 2 | 27 |
| orion-cortex-orch | orion_cortex_orch | 6 | 0 |
| orion-dream | orion_dream | 5 | 9 |
| orion-field-digester | orion_field_digester | 3 | 28 |
| orion-graph-compression | orion_graph_compression | 3 | 0 |
| orion-graphiti-adapter | orion_graphiti_adapter | 3 | 0 |
| orion-memory-crystallizer | orion_memory_crystallizer | 8 | 0 |
| orion-mind | orion_mind | 2 | 15 |
| orion-recall | orion_recall | 1 | 16 |
| orion-social-memory | orion_social_memory | 5 | 1 |
| orion-substrate-runtime | orion_substrate_runtime | 28 | 16 |
| orion-substrate-telemetry | orion_substrate_telemetry | 1 | 0 |
| orion-thought | orion_thought | 7 | 21 |

Memory-crystallizer's fingerprint grant is INSERT and SELECT on `public.orion_schema_fingerprints`, so it sits in the write count. SELECT-only is 0.

## Outcome moved

Fourteen service env examples can no longer hand out the superuser login, and their compose files no longer fall back to `${POSTGRES_URI}` or a `postgresql://postgres:` default. A future deploy will use the new roles. The running containers still have the old login. The fourteen roles exist. They are not the login those containers use.

## Current architecture

Each of the fourteen env examples held a `postgresql://postgres:` assignment. Compose either copied `${POSTGRES_URI}`, interpolated an older key that still held the superuser URL (`${PRIME_ATTENTION_SCHEMA_PG_DSN:-}` and the same shape on mind), or passed the env file through so the live superuser line won. Boot paths issued CREATE TABLE or CREATE INDEX for objects `postgres` already owns. A limited role fails those statements even when the object exists: CREATE TABLE IF NOT EXISTS needs CREATE on the schema, and CREATE INDEX IF NOT EXISTS needs ownership.

## Architecture touched

- Registry: `config/integration/postgres_table_writers.yaml` (`current_role` equals `role`, one new DSN key, `superuser_dsn: false`, SELECT reads, own-table UPDATE where the scan showed a write). `calibration_profiles` gained `orion-cortex-exec` as a shared writer. No sql-writer role file. That service is swing 4.
- Ceiling: `config/integration/host_reach.yaml` count 18 to 4.
- Role SQL renderer: `orion/postgres/role_sql.py`. Swing 3 has its own header. Swing 1 output stays byte-identical. Recall's env key is the one special case.
- Fourteen hand-applied files under `scripts/sql/`. The roles were created after Juniper asked. The three new recall SELECT grants in this follow-up are not applied.
- Boot skips: graph-compression, recall telemetry, substrate-telemetry, the substrate mutation control surface (cortex-orch; hub calls the same helper and the skip is safe for the superuser), social-memory `create_all`, and graphiti.
- No bus channel and no schema registry change.

## Files changed

- Fourteen service trees: env example, compose, and the settings or store defaults that were a superuser URL. Cortex-exec's README cell for `ORION_ACTION_OUTCOME_DB_URL` now says compose sets it from `CORTEX_EXEC_PG_DSN`. Thought compose gained `POSTGRES_URI=${THOUGHT_PG_DSN}` so the live env file cannot keep the superuser URL.
- `scripts/sql/2026-12-11_create_role_orion_attention_runtime.sql` and the thirteen sibling files. The roles exist. The recall file now also grants SELECT on three tables, and those three grants are not applied.
- `tests/test_d1_swing3_role_sql.py` and `tests/test_d1_swing3_boot_ddl.py`.
- `tests/test_d1_swing2_role_sql.py`: the ceiling assertion follows the yaml count. The five swing-2 files stay off the list.
- `.github/workflows/orion-static-gates.yml`: CI runs the two new tests.
- `docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md`: status text for swing 2 and this swing.

## Schema / bus / API changes

- Added: nothing on the bus. The fourteen roles exist in the live database. The three new recall SELECT grants do not.
- Removed: nothing.
- Renamed: nothing.
- Behavior changed: a later `up` of these fourteen through `scripts/safe_docker_build.sh` is refused until the role exists and the new key has a password. The running container stays up. Settings defaults that were the superuser URL are now the empty-password role URL. Social-memory's default stays a parseable URL because the engine is built at import.
- Compatibility notes: tables stay owned by `postgres`. Grants are the registry set. No CREATE. Sqlite tests still create their tables. A postgres boot skips CREATE only when every object it would create already exists.

## Env/config changes

- Added keys: `ATTENTION_RUNTIME_PG_DSN`, `CORTEX_EXEC_PG_DSN`, `CORTEX_ORCH_PG_DSN`, `DREAM_PG_DSN`, `FIELD_DIGESTER_PG_DSN`, `GRAPH_COMPRESSION_PG_DSN`, `GRAPHITI_ADAPTER_PG_DSN`, `MEMORY_CRYSTALLIZER_PG_DSN`, `MIND_PG_DSN`, `RECALL_SERVICE_PG_DSN`, `SOCIAL_MEMORY_PG_DSN`, `SUBSTRATE_RUNTIME_PG_DSN`, `SUBSTRATE_TELEMETRY_PG_DSN`, `THOUGHT_PG_DSN`. Example value is `postgresql://orion_<role>:@orion-athena-sql-db:5432/conjourney`.
- Removed keys: the superuser assignment left each of the fourteen env examples. Compose still sets the container variables the process reads, from the new key, with no `postgresql://postgres:` default and no `${POSTGRES_URI}` fallback. The live superuser lines were not deleted.
- Renamed keys: none. Recall's new key is a different name on purpose.
- `.env_example` updated: yes, fourteen services.
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys` for those fourteen, then `--check` (exit 0, ok for `d5b65bb394`). The keys were added with an empty password. Passwords were written later, without printing them: user is the role, password length 48, host `orion-athena-sql-db`, database `conjourney`, one line each. Do not `--force-keys`. Do not run `--all-keys` again unless a new key appears.
- skipped keys requiring operator action: none of the fourteen new keys. The passwords are set. The leftover live superuser lines stay until the new image is deployed.

## Tests run

```text
Worktree, on d5b65bb394, before this report. Venv: /mnt/scripts/Orion-Sapienform/.venv/bin/python.
Swing 1, swing 2, swing 3 role, swing 3 boot, sql grant scan, table-writer unit, host-reach unit: 193 passed in 88.84s.
services/orion-recall/tests/test_recall_telemetry_persist.py: 12 passed.
Social boot skip plus field-digester compose parity: 6 passed.
scripts/check_postgres_table_writers.py: exit 0. ok (403 tables with a writer, 50 shared, 48 unattributed, 31 services; merge base f66a57d31a).
scripts/check_host_reach.py: exit 0. ok (139 compose services, 34 reach the host, all registered; 4 superuser DSN files; merge base f66a57d31a).
Later, on the graphiti and recall follow-up: tests/test_d1_swing3_boot_ddl.py, tests/test_d1_swing3_role_sql.py, and tests/test_sql_grant_scan.py: 113 passed. The boot tests also passed with sqlalchemy, asyncpg, and psycopg2 blocked: 9 passed. scripts/check_postgres_table_writers.py: exit 0.
```

## Evals run

```text
No eval was run. There is no eval harness for role SQL. The login change is covered by tests/test_d1_swing3_role_sql.py and tests/test_d1_swing3_boot_ddl.py. Evals that embed a postgres URL were left as they are. They are not the running service.
```

## Docker/build/smoke checks

```text
Not deployed by this pull request. pg_hba was not read.
The fourteen roles exist and each one logged in. The running containers still log in as postgres.
The live env files hold the new keys with a password, and they still hold the old superuser lines.
Recall cannot SELECT aitown_chat_history_log, collapse_mirror, or collapse_enrichment yet.
```

## Review findings fixed

- Finding: `render_role_sql` grew a swing-3 story branch, and recall is a one-key special case. A second agent was not started for this pass. The review used the code-review bar on this branch: no structural rewrite before open, no file newly crossing 1000 lines, no extra special case without a reason.
  - Fix: left the branch. It matches the swing-2 reader branch. Swing 1 SQL stays byte-identical. Recall cannot use `RECALL_PG_DSN`, because that name is the live superuser URL and `--force-keys` would overwrite it.
  - Evidence: `tests/test_d1_swing1_role_sql.py` and `tests/test_d1_swing3_role_sql.py` in the 193 passed. `orion/postgres/role_sql.py` is 261 lines. `config/integration/postgres_table_writers.yaml` was already past 1000 lines (about 2341 before, 2511 after). The growth is registry rows.
- Finding: each swing-3 SQL file says "Hand-applied" twice, once in the swing header and once in the shared template.
  - Fix: left both sentences. They are true, and the file is pinned equal to `render_role_sql`.
  - Evidence: `tests/test_d1_swing3_role_sql.py`.
- Finding: `orion_graph_compression` INSERT into `public.stale_queue` omits `id`, and that column is `SERIAL`. The role file granted the table and not `stale_queue_id_seq`. The equality test compared the file to `sequences_for`, which only walks `SERIAL_BY_TABLE`, so it passed with the sequence missing. Live `pg_attrdef` on 2026-12-18: among tables a role file's service INSERTs, this was the only serial the map lacked.
  - Fix: `SERIAL_BY_TABLE` now names `public.stale_queue_id_seq`. The graph-compression role file grants `USAGE, SELECT` on it. A test reads CREATE TABLE text, not the map, and fails if a role-file service INSERTs a serial the map lacks.
  - Evidence: `tests/test_d1_swing3_role_sql.py` `test_a_serial_insert_target_is_granted_its_sequence`. `scripts/check_service_role_ready.py` still asks `pg_depend` at `up`, so a sequence that exists only in the live database and not in a CREATE TABLE in this repo is refused there.
- Finding: boot skips use the existing `to_regclass` pattern. A CREATE still runs when an object is missing, and it fails for the limited role. Each skip now logs one line, `boot_ddl_skipped store=<name>` (graph_compression, recall_telemetry, substrate_telemetry, runtime_control_surface, social_memory, graphiti), so a skip can be told from a silent failure. Tests assert the line. A failed `ensure_tables` in graph-compression logs `ensure_tables_failed` and the process still starts. Static repo gates failed on the first push: that job has no sqlalchemy or asyncpg, and `tests/test_d1_swing3_boot_ddl.py` imported both. The tests now install a stub only when the import is missing, and they still call the skip functions. Graphiti was missing from that skip list. Its boot ran `CREATE TABLE IF NOT EXISTS` on every start, and the live flag `GRAPHITI_AUTO_APPLY_SCHEMA` is true. The skip now covers the three tables and the three indexes.
- Finding: recall reads `aitown_chat_history_log` on the live path, and it reads `collapse_mirror` and `collapse_enrichment` when mirrors are enabled. Those names come from settings, so the grant scan missed them. `fetch_chat_history_pairs` returned an empty list and logged nothing.
  - Fix: the recall role reads those three tables. The two silent chat queries now log `sql_chat_pairs_query_failed` or `sql_chat_messages_query_failed`. The new SELECT grants are not applied yet. The role gate will refuse recall `up` until the grants-only command is run.
  - Evidence: `tests/test_d1_swing3_role_sql.py` `test_recall_reads_the_tables_its_settings_name`. Live `RECALL_ENABLE_SQL_MIRRORS` is false. Live aitown reads are on.
- Finding: `scripts/check_control_surface_store_parity.py` (Static repo gates, after the step that failed, so CI had not reached it) refused cortex-orch and field-digester. Compose now sets `SUBSTRATE_CONTROL_PLANE_POSTGRES_URL` to `${CORTEX_ORCH_PG_DSN}` or `${FIELD_DIGESTER_PG_DSN}`, and the gate read any bare `${VAR}` as possibly empty.
  - Fix: a bare reference to a different key counts when the service's `.env_example` sets that key. One level only. A reference to the key itself still counts as empty.
  - Evidence: `tests/scripts/test_check_control_surface_store_parity.py`, 14 passed, including `test_the_repo_currently_passes_its_own_gate`.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: high until a later deploy. The running containers still log in as `postgres`. The fourteen roles exist and the new keys have passwords. Recall still needs three SELECT grants applied before its `up` can pass the role gate.
- Concern: deleting the live superuser lines before the new image is deployed would stop the current containers from starting.
- Mitigation: leave those lines. Do not re-run a role file that already exists. That resets the password. The three new recall SELECT grants wait on Juniper's yes, and they use the grants-only command, which does not touch the password.
- Concern: PR #5459 also edits `services/orion-mind/docker-compose.yml`. If it merges first, this branch conflicts on that file. The swing-3 edit there is the three DSN lines set to `${MIND_PG_DSN}`.
- Mitigation: merge main into this branch if that file conflicts, and keep those three lines.
- Concern: memory-crystallizer boots through the shared schema-fingerprint helper. A fingerprint mismatch would CREATE, and this role has no CREATE. Recall still ALTERs a missing column, and that ALTER needs ownership. The failure is swallowed.
- Mitigation: live objects exist, so the skip path is the one a deploy hits. A missing object fails closed. Do not grant CREATE.
- Concern: social-memory builds its engine at import, so the default URL has to stay parseable. An empty string raises `ArgumentError`.
- Mitigation: the default is the empty-password role URL. Tests cover the postgres skip and the sqlite create.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5480
