# Deployments

> **`git pull` on the primary checkout IS a deploy.** So is `git merge`. A git hook runs after the pull and rebuilds and restarts every live service the new commits touch, including other people's merged work. It can also apply database migrations. Athena and circe both do this.
>
> Do not pull there to "get the latest code". To see new code, run `git fetch`. To work on it, run `scripts/new_worktree.sh`, which starts from fresh `origin/main`. A pull inside a linked worktree is safe.

## The short version

1. Juniper merges.
2. You tell her which services will deploy, what stops, and for how long.
3. She says yes to that one deploy.
4. You run it from the clean primary `main` checkout, not from a worktree.
5. You check the live path and say what you saw.

Juniper does not run deploys for you. But nothing live moves without her yes.

- **What counts as a deploy:** any restart, stop, recreate or `up`, any rollback, and `git pull` or `git merge` on the primary checkout, because it rebuilds services.
- **A yes covers one deploy of the named services.** It does not cover the next one. A yes to a setting is not a yes to its restart.
- **Say it first.** Telling her while you do it is not asking.

## The rules

If a change affects runtime behavior, boot-time config, dependencies, ports, health checks, workers, Redis, or compose wiring, run the affected Docker build or smoke.
- Build and deploy only through `scripts/safe_docker_build.sh <service> <args...>`, not raw `docker compose`.
- Builds may run in worktrees. `up` (live deploy) runs only from the clean primary `main` checkout synced with `origin/main`. The wrapper refuses anything else.
- No deploy, restart or stop of a live service without Juniper's yes to that one, in a Claude session. `git pull` on the primary checkout counts: it rebuilds services. Say which services, what stops, and for how long. Then run the command with `ORION_DEPLOY_ASK="<that>"` in front; Juniper gets a yes/no prompt. Without it, the hook `scripts/hooks/deploy_permission_gate.py` and the deploy scripts refuse.
- The wrapper also refuses `up` while a migration the service needs is unapplied. It prints the apply command.
- Do not run `sudo` restart commands. Print them for Juniper.
- If Docker cannot run here, say so and run non-Docker checks.


## Before you deploy

- Read what the pull will rebuild. It can include other people's merged work.
- **Migrations** must fit the auto-apply allowlist, or the pull refuses them and drops the service from the rebuild. No `DO $$`, `GRANT`, `SELECT` or `SET`.
- **Service grants** need no migration and no command. List the table in `config/integration/postgres_table_writers.yaml` and render the role file; the pull grants what the live login lacks. Juniper's merge is the yes for it (2026-12-23), so name each new right near the top of the pull request. Grants to `orion_readonly` are not included: see [access.md](access.md).
- **Table changes at boot** take locks even when there is nothing to do. Use `orion/db/guarded_ddl.py`.
- **Moving a service to another host:** edit `mesh-utilities/common/include_services_circe.txt` and `exclude_services.txt` in the same pull request. Otherwise the new host skips it and the old one brings it back.
- **A stuck deploy may be waiting for a backup.** Check `pg_blocking_pids` before you blame the code.

## After you deploy

Search inside the running container for the code you shipped. Then watch the real path move: a row, an event, a log line. If you did not see it, write `UNVERIFIED`.

## How the permission gate works

A Claude session cannot deploy, restart or stop a live service unless Juniper says yes to that command. This includes `git pull` on the primary checkout, because the post-merge hook rebuilds services. It also includes commands sent over ssh to another host.

1. `scripts/hooks/deploy_permission_gate.py` reads each shell command before it runs: Bash, Monitor, and the context-mode MCP tools that run commands (`ctx_batch_execute`, named `ctx_batch` in newer versions, `ctx_execute`, `ctx_execute_file`). Another MCP server that runs commands must be added to `MATCHER` in the installer and to `command_text()` in the hook. A deploying command without `ORION_DEPLOY_ASK="<which services, what stops, how long>"` in front is refused, and Claude is told why.
2. With it, Juniper gets a yes/no prompt. This was seen live in auto mode. In `bypassPermissions` mode the command is refused, because Claude Code does not document that a hook's question is shown there. Its hooks guide does say that a hook's refusal blocks the tool in every mode, `bypassPermissions` and `dontAsk` included; that has not been seen live here. The prompt shows that sentence, what the hook worked out itself (for a pull: the services the planner would rebuild), and the command. The variable approves nothing. A `claude -p` run has nobody to ask, so it is refused.
3. `safe_docker_build.sh` and `rebuild_services_from_git_diff.sh` refuse when `CLAUDECODE` is set and `ORION_DEPLOY_ASK` is not. This catches a deploy started from a program the hook cannot read. A refused rebuild logs `REFUSED reason=claude_session_without_permission`; the next permitted run still includes those commits. They also refuse when the variable is set but the hook is not registered for the account (`reason=permission_hook_not_installed`), because then nobody was asked.

The prompt for one service names the running containers that service's compose file made, read from docker. Claude's sentence must have at least four words. Nothing checks that the sentence is true, so trust the computed lines.

Every decision is one line in `~/.orion/deploy_permission.jsonl` on that host: `refused`, `asked`, or `ran`. A `ran` line after an `asked` line is Juniper's yes. The two are paired by Claude Code's call id; `matched_by` says `claude_says` when an id was missing and the sentence was used. The log never holds a no. An `asked` line alone is a no or a prompt nobody answered; Claude Code tells hooks neither. The session's transcript can tell them apart: a no leaves the tool result "The user doesn't want to proceed" under the same call id, and an unanswered prompt leaves none. A prompt waits until someone answers, and the command does not run meanwhile. The command text is not logged, because it can hold a secret.

A hook that is installed but was not loaded by a session logs nothing. So `scripts/check_rebuild_log.py` compares two files at every session start: the agent board, where `safe_docker_build.sh` writes each `up` with the session id just before it runs compose, and the decision log. A Claude session that started a deploy in the last 72 h with no question to Juniper, or with a question and no recorded yes after 6 h, is reported. A yes covers that session's deploys until 6 h after it was written, because one pull deploys many services. So a second, unasked deploy inside those 6 h is not reported. It does not see raw `docker` calls, deploys on other hosts, or deploys before the log's first line.

An unattended session (`claude -p`, the review keep-up, Orion's own turns) does not deploy. It leaves the deploy undone and says so on the pull request, or on an issue labelled `needs-juniper` when there is no pull request. Orion's turns run in a container without the hook; there only the refusal in the deploy scripts applies, and its log line stays in that container.

`python3 scripts/replay_deploy_permission_gate.py` replays past sessions and reports deploys the hook would have missed.

Over ssh only the hook applies: ssh does not pass `CLAUDECODE` on, so the remote deploy scripts cannot refuse. A script that exists only on the other host is judged by its name and arguments.

Builds, dry runs, logs, and pulls or merges in a linked worktree are not affected. Juniper's own terminal, Hub and cortex are not affected, because they do not set `CLAUDECODE`. A command Juniper types with `!` inside a Claude session may carry `CLAUDECODE`, so a `! git pull` there can update the files and then refuse the rebuild; a normal terminal does not.

The hook lives in the user settings (`~/.claude/settings.json`), not in this repo's, because a session in an old worktree reads that worktree's old settings. Each deploy run on main installs or refreshes it at its end, after the pull, and logs one `PERMISSION_HOOK ok|installed|failed|skipped` line to `~/.orion/post_pull_rebuild.log` (kill switch `ORION_POST_PULL_PERMISSION_HOOK=0`). So the first pull Juniper makes in a normal terminal covers a host that never had it. By hand: `python3 scripts/install_deploy_permission_gate.py` (`--check` tells whether it is current, `--remove` takes it out). It reads command text, so it stops a session that deploys without thinking, not one that sets out to get around it.

## How a deploy runs

Run docker compose builds/deploys through `scripts/safe_docker_build.sh <service_name> <args...>` instead of calling `docker compose` directly. Builds and read-only compose operations may run in worktrees. Live deployments (`up`) must run from the clean primary `main` checkout synchronized with `origin/main`; the wrapper refuses deployment from linked worktrees, feature branches, dirty main, or stale main. This makes the deployed source unambiguous while preserving worktree isolation for development. A post-pull rebuild run (`scripts/rebuild_services_from_git_diff.sh`) pins every `up` to the commit it started on (`ORION_DEPLOY_PINNED_HEAD`), so a PR merging mid-run no longer refuses the remaining services: main must still equal that commit and may be behind `origin/main`, never ahead of or diverged from it. Each completed run in the primary checkout records its head and its failed services in `~/.orion/post_pull_deployed_head`; the next run diffs from that head when it is older than `ORIG_HEAD` (a pull whose rebuild never ran) and retries the failed services. When a service listed as a key under `start_before` in `scripts/service_rebuild_paths.yaml` fails, the run skips the services it lists (`SKIP <svc> start_before predecessor <x> failed`). They keep their old containers, and every later run tries the failed one again, first. The way out is to fix it. If the reason written beside that entry no longer applies, deploy the held service by itself: `scripts/rebuild_services_from_git_diff.sh --services "<held service>"` in the primary checkout. That skips the hold, because the failed service is not in that run. It is a deploy, so it needs Juniper's yes. Runs take a lock (`~/.orion/post_pull_rebuild.lock`): a second run waits for the first, at most `ORION_REBUILD_LOCK_WAIT_S` (default 2 h). The wrapper applies the `--env-file`/`-f` pattern below automatically. Just before `docker compose`, it unsets every assignment key named in the root `.env` or the service `.env` from the calling shell (including named-but-empty `KEY=` lines; bare words without `=` are ignored), because Compose prefers the shell over `--env-file` when interpolating `${VAR}` in the YAML — a Hub session that sourced Hub’s host DSN (`POSTGRES_URI=127.0.0.1:55432`) otherwise poisons app-net services whose `.env` says `orion-athena-sql-db:5432` (live 2026-12-06). It never drops process/compose keys (`PATH`, `HOME`, `COMPOSE_PROJECT_NAME`, `DOCKER_HOST`, …) or the wrapper’s own names (`SERVICE`, `COMPOSE_FILE_NAME`, …), and it refuses outright if an env file assigns `SERVICE=` or `COMPOSE_FILE_NAME=`. It prints how many keys it dropped (and which). The migration gate still uses `ORION_PG_*` defaults to the host DB, so unsetting `POSTGRES_URI` after that gate is intentional. Rare override: `ORION_ALLOW_SHELL_COMPOSE_ENV=1` (also announced on stderr). Compose `${VAR}` keys that appear only in YAML and in neither env file stay out of scope for this guard (shell can still win there until the file names them, or until a follow-up enumerates YAML-only keys).

Use the superuser login only for deploy checks, applying SQL Juniper approved, backups and outages. For anything else use the service's own login, or `orion_readonly` to read. Superuser `psql` from the host is `docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney`. Without `-u postgres` the login is refused ("Peer authentication failed"): since 2026-12-12 the container accepts a local `postgres` login only from the `postgres` OS user. Older headers and reports still show the form without it. `tests/test_postgres_superuser_exec_login.py` keeps the deploy path on the working form.

The wrapper also refuses `up` while a SQL migration the service needs is unapplied (read-only check against the live DB; an unreachable DB reads as UNKNOWN and also refuses). A migration declares its consumers with a header line `-- ORION-MIGRATION-REQUIRED-BY: <svc>, <svc>` (or `none <reason>`; CI requires one on every new `manual_migration_*.sql`, and `-- DESTRUCTIVE` files are never dependencies). The refusal names the exact `docker exec ... psql` apply command; it never applies anything itself. Conscious per-command override: `ORION_ALLOW_UNAPPLIED_MIGRATION=1`. The post-pull rebuild (`scripts/rebuild_services_from_git_diff.sh`) applies a changed migration *before* its rebuilds when it is NOT APPLIED, has a valid REQUIRED-BY header, is not rollback/`-- DESTRUCTIVE`, and every statement is on an additive-DDL allowlist (create table/index/sequence, add column/constraint, ...) -- only from the clean primary main checkout synced with origin/main, with `lock_timeout=10s`, in the order the files landed on main, then filename. A file that fails or needs a human holds only the later files that use the same table, index or sequence, or that name it; a file whose reach cannot be read from its text (`-- DESTRUCTIVE`, `EXECUTE`, a psql meta-command) holds every later one. A file also waits for an unapplied file that landed on main earlier and is not in this run's list, when both use the same table, index or sequence, or when the log says an earlier run held it there. So the finishing command never applies a held file out of order. If the schema cannot show whether that earlier file ran, apply the held file by hand after it. The first run that sees a finished `-- DESTRUCTIVE` file logs it as `DONE`; that ends the holds behind it, and a table made again later does not bring it back. When a hold message says "do NOT run it again", find out whether the drop already ran before you touch it. The run also tries every older file the gate still refuses its services for, and so does `--services` (`scripts/apply_post_pull_migrations.py`; log `~/.orion/applied_migrations.log`; kill switch `ORION_POST_PULL_APPLY_MIGRATIONS=0`). A running backup (a `pg_dump`/`pg_dumpall` session inside a transaction in `pg_stat_activity`) is waited for, never out-waited by raising `lock_timeout`: the first pass defers files behind it, every other rebuild proceeds, then the applier waits for the backup (max `ORION_MIGRATION_BACKUP_MAX_WAIT_S`, default 90 min), applies, and rebuilds the consumers the gate refused (`git pull` blocks until then); a `lock_timeout` is retried (3x, backoff 30/60/120 s) when `pg_blocking_pids` shows the blocker was a backup and the file ran in one transaction, or behind any blocker when the file is only `CREATE INDEX CONCURRENTLY IF NOT EXISTS` (its half-built INVALID index is dropped first). Any other blocker fails at once, and the log line names it. Anything else is still applied by hand.

The wrapper also refuses `up` for a service whose hand-applied role file is `scripts/sql/*_create_role_<role>.sql` until that role is in `pg_roles` and may log in, the service `.env` DSN logs in as that role with a password, and the live role holds every privilege that `config/integration/postgres_table_writers.yaml` lists for it (`scripts/check_service_role_ready.py`). When a privilege is missing, the refusal names each one and prints the command that applies the grants. That command is the role file piped to `psql` with no password: it adds grants and leaves the password and login alone. Run by hand it is a production write, so it needs Juniper's yes. A pull normally makes it unnecessary: after its migrations and before its rebuilds, `scripts/apply_service_grants.py` grants each planned service's login exactly the rights this check finds missing (SELECT, INSERT, UPDATE, DELETE, schema USAGE, the sequence behind a serial column). Juniper decided on 2026-12-23 that her merge is the yes for these. It never grants to `orion_readonly`, and it leaves TRUNCATE, role membership, a missing table, and any login that is switched off, has special powers, has members, or owns a view or SECURITY DEFINER function, to a person. It logs one `SERVICE_GRANTS ok|applied|failed|skipped` line to `~/.orion/post_pull_rebuild.log` and each grant to `~/.orion/applied_grants.log`; it never fails the run. Kill switch `ORION_POST_PULL_SERVICE_GRANTS=0`. A run that leaves a service undeployed ends with each reason and one command that finishes it. A run also lists merged grant files for `orion_readonly` that are not live, and does not apply them. A REQUIRED-BY header on that file would not hold the deploy: the migration gate only reads `services/orion-sql-db/*.sql`, and CREATE ROLE is not a table, column, index, or sequence it can see. The same check compares `public.checkpoint_migrations` and `gpu_pool.checkpoint_migrations` to `PINNED_CHECKPOINT_LATEST` in `orion/postgres/checkpoint_setup.py` for durable-runs and the GPU pool, so a library bump refuses before compose. The check runs before compose, so a refusal leaves the running container up. It uses the same host login as the migration gate (`ORION_PG_*`, default user `postgres`). Conscious per-command override: `ORION_ALLOW_ROLE_NOT_READY=1`. The role SQL is still applied by hand, and post-pull auto-apply does not run it. Run with a password verifier, the same file makes the role or resets its password (its header has both commands).

After a successful post-pull rebuild run (also when nothing needed a rebuild), the same clean primary main run resets Orion's FCC sandbox (`/mnt/orion-fcc/repo`) to `origin/main` through the Hub container's existing rescue-then-reset sync (`scripts/sync_fcc_sandbox_after_deploy.sh`, which runs `python3 -m orion.fcc.sandbox_sync`). Orion's turns import the sandbox's `orion/` before the image's, so a deploy is not live for Orion's own CLIs (dig, body atlas) until the sandbox moves. It never touches the tree during a turn: it tries once (`ORION_SANDBOX_SYNC_WAIT_S`, default 0 s), and when a turn holds the lock, a detached retry waits up to 90 min (`ORION_SANDBOX_SYNC_RETRY_WAIT_S`) and logs its own `SANDBOX_SYNC retry` line (one pending retry at a time). `git pull` waits only for that one try. It never fails the run, and logs one `SANDBOX_SYNC ok|skipped|failed` line to `~/.orion/post_pull_rebuild.log`. Kill switch `ORION_POST_PULL_SANDBOX_SYNC=0`. Check it: `git -C /mnt/orion-fcc/repo log -1 --oneline`.

The same deploy run (after the deferred migration pass, also when a stack failed) checks Orion's read-only view `orion_scope.substrate_action_outcomes` against `scripts/sql/2026-11-30_grant_orion_readonly_sky_trail_hops.sql` (`scripts/check_orion_readonly_view_live.py --deploy`). It also SELECTs the view as `orion_readonly`. When the live view lacks a column the file lists (a migration added it), or that role cannot read it, it re-applies that grant file in one transaction and checks again. It never applies while the view shows a blind column (`arm`) or a column the file no longer lists. It never fails the run, and logs one `READONLY_VIEW ok|applied|failed|skipped` line to `~/.orion/post_pull_rebuild.log` (the helper's last stderr line is kept when it prints nothing). When the step fails the same way on two deploy runs in a row, `scripts/check_rebuild_log.py` reports it at every Claude Code session start until it logs something else. Kill switch `ORION_POST_PULL_READONLY_VIEW=0`. Check it by hand: `python3 scripts/check_orion_readonly_view_live.py`.

The same deploy run, just after that view step, keeps the cortex-routing census view `public.cortex_routing_census_7d` (`scripts/check_cortex_census_view_live.py --deploy`, issue #4639). The SQL file is a CREATE VIEW, so the migration allowlist refuses it (a view body is a SELECT), and the sky-trail step above does not apply it. When the view is missing, or `orion_readonly` cannot SELECT it, this step re-applies `scripts/sql/2026-12-07_cortex_routing_census_7d.sql` and checks again. An empty view or a share that does not match the hand count is left alone: replacing the view does not add rows. It never fails the run, and logs one `CENSUS_VIEW ok|applied|failed|skipped` line. Two same failures in a row are reported at session start. Kill switch `ORION_POST_PULL_CENSUS_VIEW=0`. Check it by hand: `python3 scripts/check_cortex_census_view_live.py`.

The same deploy run (after BLIND_GATE, also when a stack failed) keeps the host's gh shim current. Hub and harness-governor run `~/.local/bin/gh` through a read-only single-file bind mount, so the host file is what Orion's turns run. The step runs `scripts/install_gh_shim.sh --check`; on drift it runs a plain install (refused unless the primary checkout on main; it writes in place, so the containers see the new bytes). Every install, by this step or by hand, appends one line to `~/.orion/gh_shim_installs.log` (time, mode, checkout, commit, marker). It compares with the commit the run deployed, so an emergency `--force-from-here` copy is replaced at the next deploy run. A host with no `gh.real` logs `skipped reason=no_shim_on_this_host`, or `failed` when Hub or harness-governor runs there. It never fails the run, and logs one `GH_SHIM ok|installed|failed|skipped` line to `~/.orion/post_pull_rebuild.log`; two same failures in a row are reported at session start by `scripts/check_rebuild_log.py`. Kill switch `ORION_POST_PULL_GH_SHIM=0`.

A deploy does not wait for turns (Juniper, 2026-12-17). Restarting `orion-hub` or `orion-harness-governor` cuts off any chat reply or agent turn in flight. A cut turn's caller is told at once. A chat reply shows an error: send the message again. A message sent while the governor is down waits: Hub sends it again every 3 s until a governor hears it, for up to 120 s, then gives up at once (`services/orion-hub/scripts/harness_governor_client.py`, issue #5363). A durable-run turn retries after about 30 s and picks its session back up, but the cut spends one of its attempts (`DURABLE_RUNS_RETRY_MAX_ATTEMPTS`, 3 by default; an urgent run is capped at `URGENT_MAX_ATTEMPTS` = 2 in `services/orion-durable-runs/app/admitted_graph.py`), and a run too close to its deadline to fit another attempt fails instead. A cut kills the `claude` process and every tool child it started (its own process group). The rebuild restarts the governor with `--timeout 30`, so it is down for at most about 30 s plus start-up.

The examples below show the equivalent raw `docker compose` invocation for reference (e.g. for one-off `logs`/`ps` commands the wrapper doesn't need to cover) — prefer the wrapper for anything that builds or brings services up.

Example pattern:

```bash
docker compose \
  --env-file .env \
  --env-file services/orion-bus/.env \
  -f services/orion-bus/docker-compose.yml \
  build
```

Then run the smallest meaningful runtime check.

Examples:

```bash
docker compose \
  --env-file .env \
  --env-file services/<service_name>/.env \
  -f services/<service_name>/docker-compose.yml \
  up -d --build

curl -fsS http://localhost:<port>/health
docker compose -f services/<service_name>/docker-compose.yml logs --tail=100
```

If Docker cannot be run in the current environment, say that plainly and run deterministic non-Docker checks instead.

If containers must be restarted for env/config changes to take effect, report exact restart commands.

Do not run `sudo` restart commands yourself. Print them for Juniper.
