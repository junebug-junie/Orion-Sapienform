## Why this exists

When Orion ran Docker commands through the `context-mode` MCP server (`ctx_batch_execute`) on a warm harness slot, all 38 calls arrived at `orion-docker-door` with no `X-Orion-Turn` header and fired `no_header_while_turn` alarms (observed on `2026-12-13`, turn `b44db0ad-ae00-4706-8c81-3f6196225429`). Warm slots only wrote `DOCKER_CONFIG` into `CLAUDE_ENV_FILE`, which Claude Code's `Bash` tool re-sources per command, while long-lived MCP servers spawned at slot boot never re-read `CLAUDE_ENV_FILE`.

## The broader arc

This belongs to the Safe Sandbox and Mesh Least Privilege design (`docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`), which puts `orion-docker-door` in front of the Docker socket and stamps every honest turn's Docker calls with `X-Orion-Turn` via per-turn `DOCKER_CONFIG` so calls join cleanly to turn steps (A2) and genuine headerless calls fire `no_header_while_turn` (A4).

## What came before

- PR #4423 added per-turn `DOCKER_CONFIG` (`orion/harness/turn_docker_config.py`) and wired warm slots to export it via `CLAUDE_ENV_FILE`.
- PR #5551 excluded internal `CENSUS` audit rows from `no_header_while_turn` and traced the remaining 2026-12-13 headerless burst to `context-mode` MCP (`ctx_batch_execute`), opening issue #5574.

## Related tickets

- Propagate per-turn `DOCKER_CONFIG` / `X-Orion-Turn` into `context-mode` MCP subprocesses (`ctx_batch_execute`, `ctx_execute`, `ctx_execute_file`): Fixes #5574 (issue #5574).

## What this changes

On warm harness slots, every child process spawned by Claude Code — including long-lived MCP servers like `context-mode` (`ctx_batch_execute`, `ctx_execute`, `ctx_execute_file`) as well as `Bash` — inherits a fixed per-slot `DOCKER_CONFIG` directory whose `config.json` is atomically rewritten with the current turn's `X-Orion-Turn` on `acquire()` and cleared on `_release()`, `acquire()` failure/cancellation, and `busy_reclaimed`. Docker calls made inside `context-mode` MCP tools now carry the active turn's `X-Orion-Turn` header and stop firing false `no_header_while_turn` cards.

## What this does not do

- Does not change the cold-spawn path in `orion/harness/fcc_motor.py`, which already passes `DOCKER_CONFIG` in the subprocess `env`.
- Does not modify `context-mode` itself (verified inside `orion-athena-harness-governor` that `/usr/lib/node_modules/context-mode/cli.bundle.mjs` `#u()` passes `DOCKER_CONFIG` through `process.env` to spawned subshells).
- Not yet deployed or verified on the live `orion-harness-governor` container (`UNVERIFIED` until merge and deploy).

## Summary

- Added a fixed per-slot `docker_config_dir` (`state_dir / f"{slot_id}.docker_config"`) on `_Slot` in `orion/harness/fcc_warm_pool.py` and set `env["DOCKER_CONFIG"]` when spawning the warm Claude process so long-lived MCP servers inherit it.
- Updated `WarmPool.acquire()` to atomically rewrite `slot.docker_config_dir / "config.json"` with the sanitized `correlation_id` (and point `CLAUDE_ENV_FILE`'s `DOCKER_CONFIG` at the same directory).
- Added `clear_slot_docker_config(slot)` and wired it into `_release()`, `acquire()` error/cancellation handlers, and `health_tick()` `busy_reclaimed` so no prior turn's `X-Orion-Turn` can linger between turns.
- Updated the stale warm-path comment in `orion/harness/fcc_motor.py` and added end-to-end warm-pool regression coverage in `orion/harness/tests/test_fcc_warm_pool.py` + `orion/harness/tests/fake_claude_stream.py`.

## Outcome moved

Eliminates missing `X-Orion-Turn` headers on warm-slot `context-mode` MCP Docker calls (e.g. the 38 headerless calls on `2026-12-13` that caused 33–38 residual `no_header_while_turn` hits).

## Current architecture

`orion/harness/fcc_warm_pool.py` previously created a fresh `docker-config-<corr>` directory per turn and exported `DOCKER_CONFIG` only in `slot.env_file` (`CLAUDE_ENV_FILE`). `Bash` re-sourced `CLAUDE_ENV_FILE`, but long-lived MCP servers spawned when the warm slot booted inherited the pre-turn process `env` (with no `DOCKER_CONFIG`).

## Architecture touched

- `orion/harness/fcc_warm_pool.py` (`_Slot`, `clear_slot_docker_config`, `acquire`, `_release`, `_spawn`, `health_tick`)
- `orion/harness/fcc_motor.py` (comment update)
- `orion/harness/tests/fake_claude_stream.py` and `orion/harness/tests/test_fcc_warm_pool.py`

## Files changed

- `orion/harness/fcc_warm_pool.py`: give each warm slot a fixed `docker_config_dir` in the warm process `env`, atomically rewrite `config.json` per turn on `acquire()`, and clear `X-Orion-Turn` on release, failed/cancelled acquire, and `busy_reclaimed`.
- `orion/harness/fcc_motor.py`: update comment describing warm-path `DOCKER_CONFIG` wiring.
- `orion/harness/tests/fake_claude_stream.py`: add `DOCKERCFG` prompt verb that reads `os.environ["DOCKER_CONFIG"]/config.json` directly (simulating a long-lived MCP server without `CLAUDE_ENV_FILE`).
- `orion/harness/tests/test_fcc_warm_pool.py`: add `test_warm_slot_docker_config_reaches_mcp_subprocesses_and_clears_between_turns`.
- `docs/superpowers/pr-reports/2026-12-20-warm-slot-docker-config-pr.md`: PR report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: warm slots now keep a fixed per-slot `DOCKER_CONFIG` path in process `env` and atomically rewrite its `config.json` per turn, so MCP servers and `Bash` both send `X-Orion-Turn`.
- Compatibility notes: backward-compatible with `orion-docker-door` and existing `turn_docker_config.py` helpers.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: `--check` exited 0 (0 keys changed)
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  orion/harness/tests/test_turn_docker_config.py \
  orion/harness/tests/test_fcc_warm_pool.py \
  orion/harness/tests/test_fcc_warm_pool_chat_binding.py -q
35 passed, 1 warning

git diff --check -> exit 0
python3 scripts/sync_local_env_from_example.py --check -> exit 0
```

## Evals run

```text
No eval harness for warm-slot DOCKER_CONFIG propagation; verified via real subprocess warm-pool tests in orion/harness/tests/test_fcc_warm_pool.py and live inspection of context-mode@1.0.169 (#u() env passthrough) inside orion-athena-harness-governor.
```

## Docker/build/smoke checks

```text
Verified inside live orion-athena-harness-governor that /usr/lib/node_modules/context-mode/cli.bundle.mjs passes DOCKER_CONFIG through process.env to spawned subshells. Not yet deployed to live orion-harness-governor (requires Juniper's merge and deploy approval).
```

## Review findings fixed

- Finding (Should): `acquire()` failure/cancellation and `health_tick()` `busy_reclaimed` did not clear `slot.docker_config_dir/config.json`, leaving the failed turn's `X-Orion-Turn` on disk until respawn.
  - Fix: Called `clear_slot_docker_config(slot)` in `acquire()`'s `CancelledError` / `Exception` handlers and in `health_tick()`'s `busy_reclaimed` branch.
  - Evidence: `test_warm_slot_docker_config_reaches_mcp_subprocesses_and_clears_between_turns` forces `_clear()` to raise and asserts `X-Orion-Turn` is absent from `config.json`.
- Finding (Should): Test did not assert `fcc_spawn_mode == "warm"` or cover an empty `correlation_id` turn after a populated turn.
  - Fix: Added `fcc_spawn_mode == "warm"` assertions and a third empty-`correlation_id` turn check in `test_warm_slot_docker_config_reaches_mcp_subprocesses_and_clears_between_turns`.
  - Evidence: `35 passed` in warm-pool + `turn_docker_config` suite.
- Finding (Nit): `correlation_id` was not stripped/checked for `\r`/`\n`, and two comments were stale.
  - Fix: Sanitized `clean_corr` in `acquire()` and updated comments in `fcc_motor.py` and `fcc_warm_pool.py`.
  - Evidence: `git diff` and `35 passed`.

## Orion review round 1 (keep-up stand-in, 2026-12-20)

- Q4 fix: `_retire_proc` now clears the slot's `config.json` header on every retire path (pool stop, respawn with no wanted model, kill), not only on release. Test `test_pool_stop_clears_a_lingering_slot_docker_header` fails without the fix and passes with it; warm-pool + `turn_docker_config` suites: 28 passed.
- Q1/Q3: live end-to-end proof is owed after deploy: issue #5604 (verify-live), with the 2026-12-13 baseline query.
- Q2: `unknown_turn` cannot fire on a fresh claimed row today (the row vouches for itself): already issue #5165.
- CI: `Static repo gates` fails on `tests/test_d1_swing4_role_sql.py` on main too (main runs at 803cbaa327 and c7cd485c1f); fix is PR #5602, not this branch.

## Restart required

```bash
scripts/safe_docker_build.sh orion-harness-governor up -d --build
```

## Risks / concerns

- Severity: Low
- Concern: If a background shell outlives a warm turn (which already triggers `recycle_background_shell` respawn), its `DOCKER_CONFIG` points at the slot's cleared `config.json` (no `X-Orion-Turn`), which is safer than sending a stale or next-turn ID.
- Mitigation: `clear_slot_docker_config(slot)` runs immediately on `_release()` before respawn or returning the slot to `idle`.

## PR link

PR #5576: https://github.com/junebug-junie/Orion-Sapienform/pull/5576
