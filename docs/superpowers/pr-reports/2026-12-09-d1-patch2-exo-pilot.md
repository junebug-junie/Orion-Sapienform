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
- `make check-postgres-live-drift` compares the registry with the live database (tables, roles, and each live writer role's exact table grants), read-only, names every difference, and lists sessions per login role.
- Orion can read the exo tables once `scripts/sql/2026-12-09_grant_orion_readonly_exo_exploration.sql` is applied, and `/readyz` names any table privilege the service's role lacks.
- The superuser ceiling drops from 24 to 23.

## What this does not do

- It does not deploy the service. The role exists live (applied 2026-12-09 09:44Z with Juniper's OK); the service switches to it at the merge deploy.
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
- local `.env` synced: yes, 2026-12-09 by the orchestrator after the role was applied (backup taken). The primary-checkout `services/orion-exo-exploration/.env` holds the role DSN with its password. It is the password's only durable home; the scratchpad copy was deleted. The running container keeps its old env until it is recreated at deploy.
- skipped keys requiring operator action: none left. Do not use `--force-keys` for `EXO_EXPLORATION_PG_DSN`: it would write the empty template password (the sync script now refuses that).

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
make check-postgres-live-drift   (read-only, as orion_readonly, 2026-12-09 12:09Z, after deploy steps 1-2, branch merged with origin/main)
tables: 409 live, 425 in the registry; roles: 5 live, 5 required, 28 planned
new tables (live, not in the registry): none
missing tables (in the registry, not live, not dropped on purpose): none
dropped on purpose and absent (meta.live_census.dropped_tables): 16
resurrected tables (dropped on purpose, live again): none
unknown roles (live, not named by the registry): none
missing roles (a service logs in as it, or known_roles lists it; not live): none
planned roles not created yet: 28
planned roles already live (swap the service's DSN next): none
grants compared for live writer roles: orion_exo_exploration
missing grants (registry lists it, role lacks it): none
extra grants (role holds it, registry does not list it): none
sessions by login role: orion_readonly=1, postgres=119
service roles with no session now (note; --require-sessions makes it fail) (1):
  - orion_exo_exploration  (orion-exo-exploration)
check_postgres_live_drift: ok
```
The grants line is the live proof that the role holds exactly the registry's 12 privileges and nothing more. The sessions line shows the service has not switched yet: the container still runs the old DSN until the merge deploy. After deploy, `--require-sessions` during a crawl should pass.

No Docker build ran. The image's dependencies did not change. The live deploy is step 5 below.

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
  - Evidence: the password is 48 hex characters, stored only in the gitignored `.env`.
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

### Orion's review (round 1), answered on this branch

- Role live but report said not applied: report updated (steps 1 and 2 done, who/when/evidence).
- Two apply paths: one path only, the SQL header's (`.env`); re-run resets to the `.env` password.
- Privileges never compared live: the drift check now compares live grants (`relacl`) with the registry, missing and extra.
- No live evidence of the swap: sessions per role printed every run; `--require-sessions` opt-in.
- Red on arrival (`orion_want_event`): merged origin/main (the row came with PR #4787), census 409; schedule ticketed (issue #4865).
- `not_live_tables` wording was wrong: replaced by `dropped_tables` naming each DROP migration; gate checks the drop; drift fails on resurrection.
- Boot DDL third schema source: recommendation on issue #4795 (shared helper + gate on `boot_ddl` + migrations).
- Orion cannot see exo output: `orion_readonly` SELECT grant file (deploy step 3); `/readyz` names missing privileges.

### Orion's review (round 2), answered on this branch

- Step 3 unapplied and nothing notices: waits on Juniper; orion_readonly grant files vs live grants is issue #4040 (comment with the relacl approach).
- Crawl row does not prove the swap: every exo connection sets `application_name`; the drift check lists sessions per application and fails a "wrong login".
- Rollback reads green: that same wrong-login rule catches it for exo; a census of every running container's login user is issue #4890.
- Test copied the grants: the integration test now applies the real role SQL file. It passes on postgres 15.19 and 16.15; both refuse `CREATE TABLE IF NOT EXISTS` on an existing table without CREATE ("permission denied for schema public").
- /readyz mixed two failures: now `missing_objects` (tables and all 9 indexes; needs a migration) and `missing_privileges` (needs the role SQL).
- orion_want_event: created by `manual_migration_orion_want_v1.sql` (gate rule 1) and a sql-writer model (rule 2). Hub only SELECTs it, so it is a reader, not a shared writer. Census comment corrected.
- Password in the log, backup, recovery, pg_hba: see Risks.

### Orion's review (round 3), answered on this branch

- Wrong login only fires when a session is open: /readyz now answers 503 with `superuser: true` when the service logs in as a superuser, and reports `role` always. A rollback to a superuser DSN reads red at readyz, durably. The gate rule "every DSN service sets application_name" is in issue #4890 (comment).
- `superuser_dsn` reads templates, not logins: registry header now says so and names orion-hardware-watch and orion-prediction as live counterexamples (also commented on issue #4890).
- `--require-sessions` stays off the issue #4865 schedule (connection-per-call). The smoke reads /readyz `role`.
- Step 3 before the merge deploy is now enforced: `known_roles[orion_readonly].must_read` lists the 4 exo tables, and the drift check fails "missing reads" until the grant file is applied. Live today: FAIL with exactly those 4 lines.
- Query text: checked live 16:33Z. orion_readonly sees `<insufficient privilege>` in pg_stat_activity.query for all 105 postgres sessions; the column is not NULL, but the text is masked. It is not a member of pg_read_all_stats or pg_monitor. pg_stat_statements is masked the same way (4504 masked rows; the 298 visible rows are its own). No security bug, so no ticket. The comment now says this precisely. The role SQL now takes a SCRAM-SHA-256 verifier computed client-side (`scripts/pg_scram_verifier.py`, like psql's \password) and refuses a plain password, so no statement text holds the password.
- CI with zero assertions: with RUN_INTEGRATION=1 the fixture now fails, not skips, when Postgres is unreachable. Tested on postgres 15.19 and 16.15: 48 passed on each, same behavior.

## Restart required

Deploy order. Each step waits for the one before it.

1. DONE 2026-12-09 09:44Z (orchestrator, with Juniper's OK): role SQL applied live through the header's stdin path. Evidence: `has_table_privilege` crawl_runs INSERT t, listings_current DELETE t, orion_docker_call SELECT f, schema CREATE f, rolsuper f; the drift check's grant comparison above shows no missing or extra grant. The single supported apply path is the one in the SQL header: it reads the password from `services/orion-exo-exploration/.env`. Re-running it resets the role to the `.env` password, which is the intended idempotent behavior.

2. DONE 2026-12-09 (orchestrator): the password written into the gitignored primary-checkout `services/orion-exo-exploration/.env` (backup `exo_env.bak.1796809484380`, mode 600, in the session scratchpad on host athena; that scratchpad is cleared on reboot). A TCP login as the role returned `current_user = orion_exo_exploration`. The scratchpad copy was deleted; the `.env` is the password's only home.

3. WAITING on Juniper's OK (the orchestrator asked her). Apply Orion's read grant BEFORE steps 4-5 (Orion asked to see this service's output). The drift check enforces the order: it fails "missing reads" until this is applied:
```bash
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-09_grant_orion_readonly_exo_exploration.sql
```

4. Merge the PR.

5. Deploy from the clean primary `main` checkout:
```bash
scripts/safe_docker_build.sh orion-exo-exploration up -d --build
```

6. Smoke:
```bash
curl -fsS localhost:8622/readyz   # expect {"ok": true, "postgres": "reachable", "role": "orion_exo_exploration"}; a superuser login answers 503 with superuser: true; a lost grant answers 503 with missing_privileges
docker exec orion-athena-sql-db psql -U postgres -d conjourney -Atc "select max(started_at), count(*) from exo_exploration_crawl_runs where started_at > now() - interval '10 minutes'"   # expect a new run (EXO_EXPLORATION_CRAWL_RUN_AT_STARTUP=true)
make check-postgres-live-drift   # ok: no missing reads, no wrong login (add ARGS=--require-sessions only during the startup crawl)
```
   The session row only shows while a connection is open (the service opens one per call). A new crawl-run row shows the service writes, but it does NOT prove which role wrote it: the four exo tables stay writable by every superuser session, and the row records no user. The proof of the swap is /readyz `role` (current_user of a real service connection). The drift check adds a second view: every connection sets `application_name=orion-exo-exploration`, and the check fails if an open session logs in as anyone but `orion_exo_exploration`.

Rollback: put the old DSN back in `services/orion-exo-exploration/.env` from the step 2 backup and redeploy. The role can stay.

## Risks / concerns

- Severity: low. Concern: the drift check is run by hand only. Mitigation: issue #4865 wires it into a scheduled watch.
- Severity: low. Concern: KSL returns 403 on some pages today (seen in the live log), so a smoke crawl run may finish `partial`. Mitigation: the smoke checks that a run row is written, not that the crawl succeeded.
- Closed: the role SQL now takes a client-side SCRAM-SHA-256 verifier and refuses a plain password, so a server log with `log_statement = all` would hold only a salted hash. The first apply (09:44Z) used the plain form while live `log_statement = none`, so nothing logged it.
- Lost password: no data is lost. The superuser re-runs the role SQL with a freshly generated password (ALTER ROLE path) after writing the new DSN into the `.env`, then redeploys. Written in the SQL header and the README.
- pg_hba break-glass (issue #4833): the pilot does not need it. Recommend landing it before the swaps of the remaining writers, since each swap adds one more password that the trust rule makes moot.
- Severity: low. Concern: PR #4787 (open) also edits `config/integration/postgres_table_writers.yaml`. Mitigation: different sections; a rebase may be needed.
- Severity: low. Concern: `orion-harness-governor` keeps `orion_readonly` per the brief for this patch; Juniper's decision on issue #4794 covers per-service readers in general. Mitigation: the registry comment and gate rule make the carve-out explicit; Juniper can confirm.
- UNVERIFIED: the service running as the role (boot, crawl row, readyz) until the merge deploy. Verified live: the role, its exact grants, a TCP login.
- Boot DDL: patch 3 should be one shared helper, not eleven per-service fixes; recommendation posted on issue #4795.
- Issues opened: issue #4833 (pg_hba follow-up), issue #4865 (schedule the drift check), issue #4890 (census which user each running container logs in as). Commented: issue #4040 (orion_readonly grant files vs live grants), issue #4795 (patch 3 recommendation). Issues closed: none yet. After deploy and smoke: issue #4793 and issue #4794 can close; issue #4795 stays open for the other ten services with boot DDL.

## PR link

Not opened by this agent (the orchestrator opens the PR).

🤖 Generated with [Claude Code](https://claude.com/claude-code)
