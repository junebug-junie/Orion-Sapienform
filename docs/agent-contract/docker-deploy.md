# Docker readiness and deploy mechanics (CLAUDE.md section 8)

Moved verbatim out of `CLAUDE.md` (which loads every turn). Read on demand.

If the change affects runtime behavior, config read at boot, dependencies, ports, health checks, workers, Redis, or compose wiring, run the affected Docker build or service smoke.

Run docker compose builds/deploys through `scripts/safe_docker_build.sh <service_name> <args...>` instead of calling `docker compose` directly. Builds and read-only compose operations may run in worktrees. Live deployments (`up`) must run from the clean primary `main` checkout synchronized with `origin/main`; the wrapper refuses deployment from linked worktrees, feature branches, dirty main, or stale main. This makes the deployed source unambiguous while preserving worktree isolation for development. A post-pull rebuild run (`scripts/rebuild_services_from_git_diff.sh`) pins every `up` to the commit it started on (`ORION_DEPLOY_PINNED_HEAD`), so a PR merging mid-run no longer refuses the remaining services: main must still equal that commit and may be behind `origin/main`, never ahead of or diverged from it. Each completed run in the primary checkout records its head and its failed services in `~/.orion/post_pull_deployed_head`; the next run diffs from that head when it is older than `ORIG_HEAD` (a pull whose rebuild never ran) and retries the failed services. Runs take a lock (`~/.orion/post_pull_rebuild.lock`): a second run waits for the first, at most `ORION_REBUILD_LOCK_WAIT_S` (default 2 h). The wrapper applies the `--env-file`/`-f` pattern below automatically. Just before `docker compose`, it unsets every assignment key named in the root `.env` or the service `.env` from the calling shell (including named-but-empty `KEY=` lines; bare words without `=` are ignored), because Compose prefers the shell over `--env-file` when interpolating `${VAR}` in the YAML — a Hub session that sourced Hub’s host DSN (`POSTGRES_URI=127.0.0.1:55432`) otherwise poisons app-net services whose `.env` says `orion-athena-sql-db:5432` (live 2026-12-06). It never drops process/compose keys (`PATH`, `HOME`, `COMPOSE_PROJECT_NAME`, `DOCKER_HOST`, …) or the wrapper’s own names (`SERVICE`, `COMPOSE_FILE_NAME`, …), and it refuses outright if an env file assigns `SERVICE=` or `COMPOSE_FILE_NAME=`. It prints how many keys it dropped (and which). The migration gate still uses `ORION_PG_*` defaults to the host DB, so unsetting `POSTGRES_URI` after that gate is intentional. Rare override: `ORION_ALLOW_SHELL_COMPOSE_ENV=1` (also announced on stderr). Compose `${VAR}` keys that appear only in YAML and in neither env file stay out of scope for this guard (shell can still win there until the file names them, or until a follow-up enumerates YAML-only keys).

The wrapper also refuses `up` while a SQL migration the service needs is unapplied (read-only check against the live DB; an unreachable DB reads as UNKNOWN and also refuses). A migration declares its consumers with a header line `-- ORION-MIGRATION-REQUIRED-BY: <svc>, <svc>` (or `none <reason>`; CI requires one on every new `manual_migration_*.sql`, and `-- DESTRUCTIVE` files are never dependencies). The refusal names the exact `docker exec ... psql` apply command; it never applies anything itself. Conscious per-command override: `ORION_ALLOW_UNAPPLIED_MIGRATION=1`. The post-pull rebuild (`scripts/rebuild_services_from_git_diff.sh`) applies a changed migration *before* its rebuilds when it is NOT APPLIED, has a valid REQUIRED-BY header, is not rollback/`-- DESTRUCTIVE`, and every statement is on an additive-DDL allowlist (create table/index/sequence, add column/constraint, ...) -- only from the clean primary main checkout synced with origin/main, with `lock_timeout=10s`, in filename order, stopping at the first file that fails or needs a human (`scripts/apply_post_pull_migrations.py`; log `~/.orion/applied_migrations.log`; kill switch `ORION_POST_PULL_APPLY_MIGRATIONS=0`). A running backup (a `pg_dump`/`pg_dumpall` session inside a transaction in `pg_stat_activity`) is waited for, never out-waited by raising `lock_timeout`: the first pass defers files behind it, every other rebuild proceeds, then the applier waits for the backup (max `ORION_MIGRATION_BACKUP_MAX_WAIT_S`, default 90 min), applies, and rebuilds the consumers the gate refused (`git pull` blocks until then); a `lock_timeout` is retried (3x, backoff) only when `pg_blocking_pids` shows the blocker was a backup and the file ran in one transaction -- any other blocker fails and holds as before. Anything else is still applied by hand.

After a successful post-pull rebuild run (also when nothing needed a rebuild), the same clean primary main run resets Orion's FCC sandbox (`/mnt/orion-fcc/repo`) to `origin/main` through the Hub container's existing rescue-then-reset sync (`scripts/sync_fcc_sandbox_after_deploy.sh`, which runs `python3 -m orion.fcc.sandbox_sync`). Orion's turns import the sandbox's `orion/` before the image's, so a deploy is not live for Orion's own CLIs (dig, body atlas) until the sandbox moves. It never touches the tree during a turn: it waits up to 2 min for the turn lock (`ORION_SANDBOX_SYNC_WAIT_S`), and when a long turn outlasts that, a detached retry waits up to 90 min more (`ORION_SANDBOX_SYNC_RETRY_WAIT_S`) and logs its own `SANDBOX_SYNC retry` line (one pending retry at a time). `git pull` waits at most the first ~2 min. It never fails the run, and logs one `SANDBOX_SYNC ok|skipped|failed` line to `~/.orion/post_pull_rebuild.log`. Kill switch `ORION_POST_PULL_SANDBOX_SYNC=0`. Check it: `git -C /mnt/orion-fcc/repo log -1 --oneline`.

The same deploy run (after the deferred migration pass, also when a stack failed) checks Orion's read-only view `orion_scope.substrate_action_outcomes` against `scripts/sql/2026-11-30_grant_orion_readonly_sky_trail_hops.sql` (`scripts/check_orion_readonly_view_live.py --deploy`). It also SELECTs the view as `orion_readonly`. When the live view lacks a column the file lists (a migration added it), or that role cannot read it, it re-applies that grant file in one transaction and checks again. It never applies while the view shows a blind column (`arm`) or a column the file no longer lists. It never fails the run, and logs one `READONLY_VIEW ok|applied|failed|skipped` line to `~/.orion/post_pull_rebuild.log` (the helper's last stderr line is kept when it prints nothing). When the step fails the same way on two deploy runs in a row, `scripts/check_rebuild_log.py` reports it at every Claude Code session start until it logs something else. Kill switch `ORION_POST_PULL_READONLY_VIEW=0`. Check it by hand: `python3 scripts/check_orion_readonly_view_live.py`.

The same deploy run (after BLIND_GATE, also when a stack failed) keeps the host's gh shim current. Hub and harness-governor run `~/.local/bin/gh` through a read-only single-file bind mount, so the host file is what Orion's turns run. The step runs `scripts/install_gh_shim.sh --check`; on drift it runs a plain install (refused unless the primary checkout on main; it writes in place, so the containers see the new bytes). Every install, by this step or by hand, appends one line to `~/.orion/gh_shim_installs.log` (time, mode, checkout, commit, marker). It compares with the commit the run deployed, so an emergency `--force-from-here` copy is replaced at the next deploy run. A host with no `gh.real` logs `skipped reason=no_shim_on_this_host`, or `failed` when Hub or harness-governor runs there. It never fails the run, and logs one `GH_SHIM ok|installed|failed|skipped` line to `~/.orion/post_pull_rebuild.log`; two same failures in a row are reported at session start by `scripts/check_rebuild_log.py`. Kill switch `ORION_POST_PULL_GH_SHIM=0`.

The same rebuild does not recreate `orion-hub` or `orion-harness-governor` while Juniper's chat turn is in flight: it builds the image first, then waits until Hub's `/api/runtime-activity` shows no `source == "chat"` turn running or queued (`scripts/wait_for_chat_turns_idle.py`, max `ORION_REBUILD_CHAT_DRAIN_WAIT_S`, default 600 s), then runs `up -d --no-build`. It never fails the run: a timeout or an unreachable Hub logs a `CHAT_DRAIN` line and the restart goes ahead. Durable-run turns are not waited for; they retry. The wait is skipped when the `up` would be refused anyway (`ORION_SAFE_BUILD_PREFLIGHT_ONLY=1 scripts/safe_docker_build.sh <svc> up ...` runs every refusal check and stops before compose). Kill switch `ORION_REBUILD_CHAT_DRAIN=0`. Design for the full fix (chat as a durable run): `docs/superpowers/specs/2026-11-25-durable-chat-turns-design.md`.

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
