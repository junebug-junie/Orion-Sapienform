# D1 patch 2: orion-exo-exploration gets its own Postgres role (pilot)

## Why this exists

Every Orion service that uses Postgres logs in as the superuser, so any one of them can read or change anything in Orion's database. D1 gives each service its own limited login. This patch does that for the first service, orion-exo-exploration (the KSL classifieds crawler), and builds the checks the next services need.

## The broader arc

Safe sandbox and mesh least privilege, Swing D, item D1: `docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md` and `docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md`. The arc ends when no service holds a working superuser login (issue #4201, issue #3680).

## What came before

- D1 patch 1 built the table-to-writer list (`config/integration/postgres_table_writers.yaml`) and its CI gate (`scripts/check_postgres_table_writers.py`). Findings: `docs/superpowers/handoffs/2026-12-09-d1-inventory-findings.md`.
- PR #4360 (D2) set the superuser ceiling: at most 24 tracked `.env_example` files may hold `postgresql://postgres:`.

## Related tickets

- The registry should say which roles and tables really exist, checked against the live database: issue #4793 (this patch adds the check).
- Read-only services should get their own read role, not Orion's shared `orion_readonly`: issue #4794 (Juniper decided 2026-12-09; this patch records it and the gate enforces it).
- Boot code that runs `CREATE TABLE IF NOT EXISTS` breaks under a limited role: issue #4795 (fixed for exo-exploration only).
- New: tighten pg_hba so the superuser needs the `postgres` OS user: issue #4833 (follow-up, out of this patch).
- Fixes nothing fully yet: issue #4201 and issue #3680 close at the end of the arc.

## What this changes

- orion-exo-exploration can log in as `orion_exo_exploration`, which can read and write only its four `exo_exploration_*` tables, with exactly the privileges in the registry.
- The service no longer falls back to the superuser. An unset DSN stops boot with a clear message.
- The service boots under a role that has no CREATE right: it asks Postgres which tables and indexes exist and only creates missing ones.
- `make check-postgres-live-drift` compares the registry with the live database (tables and roles), read-only, and names every difference.
- The superuser ceiling drops from 24 to 23.

## What this does not do

- It does not create the role live. Juniper's OK comes first (deploy order below).
- It does not change pg_hba (issue #4833).
- It does not touch any other service. The boot-DDL fix (issue #4795) is done for exo-exploration only.
- Read-only services still use the superuser. The registry now names their future role; their swap is a later patch.

## Summary

- Role SQL `scripts/sql/2026-12-09_create_role_orion_exo_exploration.sql`: idempotent, password from a psql variable sent on stdin, no CREATE, no sequences needed, refuses a short or missing password, never prints the password.
- Exo DSN swap: `.env_example` uses `postgresql://orion_exo_exploration:@orion-athena-sql-db:5432/conjourney`; `settings.py` has no default and no `POSTGRES_URI` alias; `pg.py` fails loudly on an empty DSN.
- Boot DDL (`app/storage/ddl.py`, `repository.py`): `to_regclass` first, for every table and index.
- Registry: read-only services get `target_role: orion_<short>`; governor keeps `orion_readonly`; `meta.live_census` lists the 16 never-applied tables and the 4 known roles; exo gets `current_role`, `superuser_dsn: false`. Gate rule 5 enforces the reader rule.
- `scripts/check_postgres_live_drift.py` + `make check-postgres-live-drift`.
- `scripts/sync_local_env_from_example.py`: a live DSN that fills the template's empty password is the intended state (`--check` passes; `--force-keys` refuses to blank it). Without this, every D1 swap would fail `--check` forever.

## Outcome moved

Failure mode: one compromised or buggy service can write any table in Orion's database. After deploy, exo-exploration can write only its own four tables. Second failure mode: the registry drifting from the live database without anyone noticing; now one command shows it.

## Current architecture

- Service: orion-exo-exploration (FastAPI, port 8622). Entry `app/main.py` runs `ensure_tables()` at boot, then a daily crawl loop and an hourly retention sweep.
- Config: `EXO_EXPLORATION_PG_DSN` in `services/orion-exo-exploration/.env`, superuser before this patch.
- Database: `conjourney` on `orion-athena-sql-db`, Postgres 15.19. Four tables and 9 indexes, all owned by `postgres`. PUBLIC has no CREATE on schema `public` (checked live, read-only).
- Bus channels, schema registry: none touched.
- Tests: `services/orion-exo-exploration/tests`; eval `evals/run_interest_scoring_eval.py`.

## Architecture touched

- orion-exo-exploration storage and settings.
- D1 registry and gate, D2 ceiling (`config/integration/host_reach.yaml`).
- Operator SQL under `scripts/sql/`.
- Env sync gate (`scripts/sync_local_env_from_example.py`).
- Makefile operator target; static-gates CI runs the new tests.

## Files changed

- `scripts/sql/2026-12-09_create_role_orion_exo_exploration.sql`: the pilot role and its grants.
- `services/orion-exo-exploration/app/storage/ddl.py`: one statement per table and index, `missing_ddl()`.
- `services/orion-exo-exploration/app/storage/repository.py`: `ensure_tables()` checks `to_regclass` first.
- `services/orion-exo-exploration/app/storage/pg.py`: empty DSN fails loudly.
- `services/orion-exo-exploration/app/settings.py`: no superuser default, no `POSTGRES_URI` alias.
- `services/orion-exo-exploration/.env_example`, `README.md`: role DSN and how the role works.
- `services/orion-exo-exploration/tests/test_boot_ddl_skips_satisfied.py`: unit regression for issue #4795.
- `services/orion-exo-exploration/tests/test_dedup_upsert_pg.py`: integration test that boots and runs every write path as a limited role.
- `config/integration/postgres_table_writers.yaml`: reader roles, exo swap, `not_live_tables`, `known_roles`.
- `scripts/check_postgres_table_writers.py` + `tests/test_check_postgres_table_writers.py`: rule 5 for readers, census list checks.
- `scripts/check_postgres_live_drift.py` + `tests/test_check_postgres_live_drift.py`: live drift check.
- `tests/test_d1_exo_role_sql.py`: the role SQL grants equal the registry.
- `config/integration/host_reach.yaml`: ceiling 24 -> 23.
- `scripts/sync_local_env_from_example.py` + `tests/scripts/test_sync_local_env_from_example.py`: empty-password DSN template rule.
- `Makefile`, `.github/workflows/orion-static-gates.yml`: new target, new tests in CI.
- Spec and findings doc: decisions, pilot choice, the CREATE TABLE IF NOT EXISTS answer, live drift output.

## Schema / bus / API changes

- Added: none (no bus, schema or HTTP change).
- Removed: none.
- Renamed: none.
- Behavior changed: exo-exploration boot sends DDL only for missing objects; it refuses to start with an empty DSN.
- Compatibility notes: the service needs the role to exist before it restarts with the new DSN.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: `EXO_EXPLORATION_PG_DSN` value changes to the limited-role form with an empty password.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: NOT YET, on purpose. Writing the new DSN now would break the running container the next time it is recreated, because the role does not exist live. `--check` today says `FAIL branch key differs in the live .env: orion-exo-exploration: EXO_EXPLORATION_PG_DSN`. With the generated password written into a copy of the live `.env` (`--env-root` simulation), `--check` passes. Do not use `--force-keys` for this key: it would write the empty password.
- skipped keys requiring operator action: `EXO_EXPLORATION_PG_DSN` password. A strong random password (48 hex characters) is generated and stored at `/tmp/claude-1000/s/038142508036/scratchpad/exo_pw` (mode 600). Deploy steps 1 and 2 read it from there; nobody types it.

## Tests run

```text
pytest tests/test_check_postgres_table_writers.py tests/test_check_postgres_live_drift.py tests/test_d1_exo_role_sql.py tests/test_check_host_reach.py tests/scripts/test_sync_local_env_from_example.py
  163 passed
cd services/orion-exo-exploration && PYTHONPATH=. pytest -m "not integration" tests
  38 passed, 6 deselected
RUN_INTEGRATION=1 against a throwaway postgres:15 container (never the live sql-db):
  new code: 44 passed (includes boot + every write path as a limited role without CREATE)
  origin/main code + the new integration test: 1 failed -> psycopg2.errors.InsufficientPrivilege: permission denied for schema public
python3 scripts/check_postgres_table_writers.py --require-base
  ok (373 tables with a writer, 46 shared, 49 unattributed, 30 services)
python3 scripts/check_host_reach.py
  ok (138 compose services, 34 reach the host, all registered; 23 superuser DSN files)
git diff --check
  clean
Role SQL on a throwaway postgres:15: no pw -> refused (exit 3); short pw -> refused (exit 3); create -> ok;
  re-run -> ALTER ROLE ok; login as orion_exo_exploration ok; has_table_privilege on orion_docker_call f;
  CREATE on public f; the password never appears in psql output.
```

## Evals run

```text
python services/orion-exo-exploration/evals/run_interest_scoring_eval.py
  tp=4 fp=0 fn=2 tn=27  precision=1.000 (floor 0.9)  recall=0.667 (floor 0.5)  PASS
```
Scoring is unchanged by this patch; the eval confirms nothing regressed. D1 itself has no eval harness; its proof is the live smoke in deploy step 5.

## Docker/build/smoke checks

```text
make check-postgres-live-drift   (read-only, as orion_readonly, 2026-12-09)
tables: 408 live, 424 in the registry; roles: 4 live, 5 required, 28 planned
new tables (live, not in the registry): none
missing tables (in the registry, not live, not in not_live_tables): none
explained not-live tables (meta.live_census.not_live_tables): 16
stale not_live_tables entries (live now; remove from the list): none
unknown roles (live, not named by the registry): none
missing roles (a service logs in as it, or known_roles lists it; not live) (1):
  - orion_exo_exploration  (orion-exo-exploration)
planned roles not created yet (their service still uses the superuser): 28
planned roles already live (create done; swap the service's DSN next): none
check_postgres_live_drift: FAIL (unexplained drift)
```
The one failure is intended: the pilot's role does not exist yet. It turns green at deploy step 1. Before this patch's lists, the same diff showed 16 never-applied tables and 3 unregistered roles (`postgres`, `orion_analytics_reader`, `orion_analytics_transformer`); those now read as explained.

No Docker build ran. The image's dependencies did not change. The live deploy is step 4 below, after Juniper's OK.

**Can a role without CREATE on `public` run `CREATE TABLE IF NOT EXISTS` on an existing table?** No. Tested on a throwaway `postgres:15` (15.19, the live build). It fails with `permission denied for schema public`. `CREATE INDEX IF NOT EXISTS` on an existing index fails with `must be owner of table`. Recorded in the findings doc.

## Review findings fixed

Code review ran in a subagent against `origin/main...HEAD`. No material findings. All minor findings and nits fixed:

- Finding: the apply command put the password on the `docker exec` command line, visible in `ps`.
  - Fix: the password goes to psql on stdin (`\set pw`).
  - Evidence: throwaway run of the header one-liner: role created, login works, password count in output 0.
- Finding: a failed CREATE/ALTER ROLE would echo its statement, password included.
  - Fix: the DO block re-raises with the SQLSTATE only.
  - Evidence: role SQL re-run on a throwaway container.
- Finding: a password with URL-special characters would mismatch between DSN and role.
  - Fix: header and report say hex only; the generated password is 48 hex characters.
  - Evidence: `/tmp/claude-1000/s/038142508036/scratchpad/exo_pw`.
- Finding: deploy order with `.env` and the role.
  - Fix: deploy order below says when each happens and which command reads the password from where.
  - Evidence: this report.
- Finding: spec and findings doc pointed to this report before it existed.
  - Fix: this file is committed.
- Finding: a query error after connecting made the drift check exit 1 (drift) instead of 2 (could not check).
  - Fix: `psycopg2.Error` after connect becomes "could not check".
  - Evidence: `test_a_query_error_after_connecting_is_cannot_check_not_drift`.
- Finding: the integration fixture's DSN could be ignored once settings had loaded with no DSN.
  - Fix: the fixture sets `settings.exo_exploration_pg_dsn` directly.
  - Evidence: integration run, 44 passed.
- Finding: the limited-role test ran only boot and crawl-run writes.
  - Fix: it now runs the upsert (twice, for ON CONFLICT), observed insert, mark-not-seen and expiry delete as the limited role.
  - Evidence: integration run, 44 passed.
- Nits fixed: README/docstring say a new index also needs a migration; `fills_template_url_password` rejects a CHANGE_ME password; the drift query skips partition children; the gate's `not_live_tables` check ignores case.

## Restart required

Deploy order. Each step waits for the one before it. Juniper's OK comes before step 1.

1. Apply the role SQL live (from the primary checkout root; password from the generated file, sent on stdin):
```bash
{ printf '\\set pw %s\n' "$(cat /tmp/claude-1000/s/038142508036/scratchpad/exo_pw)"; cat scripts/sql/2026-12-09_create_role_orion_exo_exploration.sql; } | docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1
```
   Then `make check-postgres-live-drift` on this branch should print `ok`.

2. Write the password into the local `.env` (backup first):
```bash
cp services/orion-exo-exploration/.env ~/.orion/env-backups/orion-exo-exploration.env.$(date +%s) && sed -i "s|^EXO_EXPLORATION_PG_DSN=.*|EXO_EXPLORATION_PG_DSN=postgresql://orion_exo_exploration:$(cat /tmp/claude-1000/s/038142508036/scratchpad/exo_pw)@orion-athena-sql-db:5432/conjourney|" services/orion-exo-exploration/.env
```
   Then `python3 scripts/sync_local_env_from_example.py --check` on this branch should pass. The running container keeps its old env until it is recreated.

3. Merge the PR.

4. Deploy from the clean primary `main` checkout:
```bash
scripts/safe_docker_build.sh orion-exo-exploration up -d --build
```

5. Smoke:
```bash
docker exec orion-athena-sql-db psql -U postgres -d conjourney -Atc "select has_table_privilege('orion_exo_exploration','exo_exploration_crawl_runs','INSERT'), has_table_privilege('orion_exo_exploration','exo_exploration_listings_current','DELETE'), has_table_privilege('orion_exo_exploration','orion_docker_call','SELECT'), has_schema_privilege('orion_exo_exploration','public','CREATE')"   # expect t|t|f|f
docker exec orion-athena-sql-db psql -U postgres -d conjourney -Atc "select usename, count(*) from pg_stat_activity where usename = 'orion_exo_exploration' group by 1"   # expect a row while the crawler or sweep holds a connection
docker exec orion-athena-sql-db psql -U postgres -d conjourney -Atc "select max(started_at), count(*) from exo_exploration_crawl_runs where started_at > now() - interval '10 minutes'"   # expect a new run (EXO_EXPLORATION_CRAWL_RUN_AT_STARTUP=true)
curl -fsS localhost:8622/healthz
```
   The `pg_stat_activity` row only shows while a connection is open; the service opens one per call. If it is empty, re-run it during the startup crawl, or check the crawl-run row (it can only be written by the new role after the swap).

Rollback: put the old DSN back in `services/orion-exo-exploration/.env` from the step 2 backup and redeploy. The role can stay.

## Risks / concerns

- Severity: low. Concern: the live drift check stays red on `main` after merge if step 1 is skipped. Mitigation: that is its purpose; the deploy order applies the role first.
- Severity: low. Concern: KSL returns 403 on some pages today (seen in the live log), so a smoke crawl run may finish `partial`. Mitigation: the smoke checks that a run row is written, not that the crawl succeeded.
- Severity: low. Concern: if the server logs all statements, the `set_config` line holds the password in the server log. Mitigation: live `log_statement` is UNVERIFIED; check it before step 1, or rotate after.
- Severity: low. Concern: PR #4787 (open) also edits `config/integration/postgres_table_writers.yaml`. Mitigation: different sections; a rebase may be needed.
- Severity: low. Concern: `orion-harness-governor` keeps `orion_readonly` per the brief for this patch; Juniper's decision on issue #4794 covers per-service readers in general. Mitigation: the registry comment and gate rule make the carve-out explicit; Juniper can confirm.
- UNVERIFIED: everything live after step 1 (role exists, grants, service boots as the role, crawl row written).
- Issues opened: issue #4833 (pg_hba follow-up). Issues closed: none yet. After deploy and smoke: issue #4793 and issue #4794 can close; issue #4795 stays open for the other ten services with boot DDL.

## PR link

Not opened by this agent (the orchestrator opens the PR).

🤖 Generated with [Claude Code](https://claude.com/claude-code)
