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

On warm harness slots, every child process spawned by Claude Code — including long-lived MCP servers like `context-mode` (`ctx_batch_execute`, `ctx_execute`, `ctx_execute_file`) as well as `Bash` — inherits a per-generation `DOCKER_CONFIG` directory (`{slot_id}.g{generation}.docker_config`) whose `config.json` is atomically rewritten with the current turn's `X-Orion-Turn` on `acquire()`, cleared on `_release()`, `acquire()` failure/cancellation, and `busy_reclaimed`, and removed on process retirement (`_retire_proc`). One exception: when the turn started a background child, the retired directory keeps that turn's id, so the child's late docker calls name the turn that started them. A sweep removes it after 6 hours. Docker calls made inside `context-mode` MCP tools now carry the active turn's `X-Orion-Turn` header and stop firing false `no_header_while_turn` cards.

## What this does not do

- Does not change the cold-spawn path in `orion/harness/fcc_motor.py`, which already passes `DOCKER_CONFIG` in the subprocess `env`.
- Does not modify `context-mode` itself (verified inside `orion-athena-harness-governor` that `/usr/lib/node_modules/context-mode/cli.bundle.mjs` `#u()` passes `DOCKER_CONFIG` through `process.env` to spawned subshells).
- Not yet deployed or verified on the live `orion-harness-governor` container (`UNVERIFIED` until merge and deploy).

## Summary

- Added a per-generation `docker_config_dir` (`state_dir / f"{slot_id}.g{generation}.docker_config"`) on `_Slot` in `orion/harness/fcc_warm_pool.py` and set `env["DOCKER_CONFIG"]` when spawning each warm Claude process generation so long-lived MCP servers inherit it while retired generations never share a path with the next generation.
- Updated `WarmPool.acquire()` to atomically rewrite `slot.docker_config_dir / "config.json"` with the sanitized `correlation_id` (and point `CLAUDE_ENV_FILE`'s `DOCKER_CONFIG` at the same directory), and guarded `acquire()` / `_release()` against slot replacement or pool stop races.
- Added `clear_slot_docker_config(slot, remove=...)` and wired it into `_release()`, `acquire()` error/cancellation handlers, `health_tick()` `busy_reclaimed`, and `_retire_proc()` (with `remove=True` on retire and stale-file unlink fallback on ENOSPC).
- Extended warm-slot background-process detection (`_tool_use_starts_background`) to recycle on `context-mode` `ctx_execute(background=True)` as well as `Bash(run_in_background=True)`.
- Updated the stale warm-path comment in `orion/harness/fcc_motor.py`, hardened `HttpHeaders` mapping handling in `orion/harness/turn_docker_config.py`, and added regression coverage in `orion/harness/tests/test_fcc_warm_pool.py`, `orion/harness/tests/fake_claude_stream.py`, and `orion/harness/tests/test_turn_docker_config.py`.

## Outcome moved

Eliminates missing `X-Orion-Turn` headers on warm-slot `context-mode` MCP Docker calls (e.g. the 38 headerless calls on `2026-12-13` that caused 33–38 residual `no_header_while_turn` hits).

## Current architecture

`orion/harness/fcc_warm_pool.py` previously created a fresh `docker-config-<corr>` directory per turn and exported `DOCKER_CONFIG` only in `slot.env_file` (`CLAUDE_ENV_FILE`). `Bash` re-sourced `CLAUDE_ENV_FILE`, but long-lived MCP servers spawned when the warm slot booted inherited the pre-turn process `env` (with no `DOCKER_CONFIG`).

## Architecture touched

- `orion/harness/fcc_warm_pool.py` (`_Slot`, `clear_slot_docker_config`, `acquire`, `_release`, `_spawn`, `health_tick`)
- `orion/harness/fcc_motor.py` (comment update)
- `orion/harness/tests/fake_claude_stream.py` and `orion/harness/tests/test_fcc_warm_pool.py`

## Files changed

- `orion/harness/fcc_warm_pool.py`: give each warm process generation its own `docker_config_dir` in process `env`, atomically rewrite `config.json` per turn on `acquire()`, recycle on `context-mode` `background=True` as well as `Bash` `run_in_background=True`, clear `X-Orion-Turn` on release/failure/reclaim (with ENOSPC unlink fallback), remove the generation dir on `_retire_proc()` (unless the turn started a background child; then keep its id and sweep the dir after 6 hours), and guard `acquire()` / `_release()` against concurrent stop/replacement races.
- `orion/harness/turn_docker_config.py`: guard non-mapping `HttpHeaders` values in base config; `cleanup_stale_docker_configs` takes a pattern and a list of live dirs to keep.
- `orion/harness/fcc_motor.py`: update comment describing warm-path per-generation `DOCKER_CONFIG` wiring.
- `orion/harness/tests/fake_claude_stream.py`: add `DOCKERCFG`, `CTXBG`, and `CTXBG_FALSE` prompt verbs.
- `orion/harness/tests/test_fcc_warm_pool.py`: add regression tests for warm MCP `DOCKER_CONFIG` propagation, synchronous acquire error/cancel clearing, pool stop cleanup, `context-mode` background recycle + generation dir rotation, `_spawn()` OSError fallback + recovery, stop-during-acquire race, ENOSPC unlink fallback, and `_tool_use_starts_background` edge cases.
- `orion/harness/tests/test_turn_docker_config.py`: verify `$HOME/.docker/config.json` settings (`credsStore`, `currentContext`, non-turn `HttpHeaders`) survive per-turn writes and clears.
- `docs/superpowers/pr-reports/2026-12-20-warm-slot-docker-config-pr.md`: PR report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: each warm process now has its own `DOCKER_CONFIG` path in process `env` and atomically rewrite its `config.json` per turn, so MCP servers and `Bash` both send `X-Orion-Turn`.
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
PYTHONPATH=/mnt/scripts/Orion-Sapienform-warm-slot-docker-config \
  /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  orion/harness/tests/test_turn_docker_config.py \
  orion/harness/tests/test_fcc_warm_pool.py \
  orion/harness/tests/test_fcc_warm_pool_chat_binding.py \
  tests/test_d1_swing4_role_sql.py -q
51 passed, 1 warning

HARNESS_FCC_ENV_PATH=/dev/null \
  PYTHONPATH=/mnt/scripts/Orion-Sapienform-warm-slot-docker-config:/mnt/scripts/Orion-Sapienform-warm-slot-docker-config/services/orion-harness-governor \
  /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  services/orion-harness-governor/tests/test_fcc_warm_pool_wiring.py \
  services/orion-harness-governor/tests/test_governor_docker_wall.py -q
16 passed

git diff --check -> exit 0
python3 scripts/sync_local_env_from_example.py --check -> exit 0
python3 scripts/check_env_template_parity.py -> PASS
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

## Orion review round 2 & code review fixes (2026-12-21)

- Q1 & Q4: Updated issue #5604 with literal 2026-12-13 baseline numbers (`906` non-CENSUS calls, `38` headerless, `33–38` residual `no_header_while_turn` hits), binding pass condition `header_matches_step = calls` for the post-deploy window, and explicit rule that issue #5604 stays open stamped `UNVERIFIED` (never closed on unit tests) if no natural sample occurs.
- Q2: Switched from a single fixed `{slot_id}.docker_config` path to per-generation `{slot_id}.g{generation}.docker_config` dirs removed on `_retire_proc()`, and extended `_tool_use_starts_background` to recycle on `context-mode` `ctx_execute(background=True)` (which spawns `detached: true` children) as well as `Bash(run_in_background=True)`. Door-side check over 14 days: `0` of `1,137` claimed docker calls across `24` `chat` turns arrived after `harness_turn_trace.created_at`.
- Q3: Verified `_spawn()` OSError is caught by `_respawn()`, transitions the slot to `dead`, cleans up any partial generation dir, falls back cleanly to the cold spawn path, and recovers once writable (`test_failed_docker_config_write_at_spawn_falls_back_to_cold_path`).
- Q5: Verified inside live `orion-athena-harness-governor` that `/root/.docker` does not exist and `docker context ls` has only `default * -> tcp://orion-athena-docker-door:2375`; added unit test confirming `base_docker_config()` preserves `$HOME/.docker/config.json` keys if ever added. Merged `origin/main` (containing PR #5602 at `bfa798a520`) so `tests/test_d1_swing4_role_sql.py` and Static repo gates pass.
- Code review subagent findings fixed:
  - Finding (Must): `acquire()` error/cancel paths could resurrect a removed `docker_config_dir` after `pool.stop()` or clobber a newer generation's dir if `busy_reclaimed` fired during `_clear()`.
    - Fix: Guarded `clear_slot_docker_config` with `is_dir()`, tracked `proc = slot.proc` and `slot.busy_since` at the start of `acquire()`, checked `self._stopping or slot.proc is not proc or slot.state != "busy"` after `_clear()`, and guarded both `except` blocks with `slot.proc is proc`.
    - Evidence: `test_stop_during_acquire_does_not_resurrect_docker_config_dir`.
  - Finding (Must): `acquire()` `_clear()`-failure test passed vacuously because `_respawn` deleted the directory before the assertion ran.
    - Fix: Stubbed `_schedule_respawn` and called `await pool.acquire(...)` directly for both `RuntimeError` and `CancelledError`, asserting `config.json` still exists with `X-Orion-Turn` removed synchronously.
    - Evidence: `test_warm_slot_docker_config_reaches_mcp_subprocesses_and_clears_between_turns`.
  - Finding (Should): `_release()` called `registry.unbind()` before checking `slot.proc is not turn._proc` and could flip a `"retiring"` slot back to `"idle"`.
    - Fix: Checked `slot.proc is not turn._proc` first, reset `slot.busy_since = 0.0`, and returned early if `slot.state != "busy"`.
  - Finding (Should): `clear_slot_docker_config(..., remove=False)` left stale `config.json` on disk if `write_turn_docker_config` failed with ENOSPC.
    - Fix: Added `(slot.docker_config_dir / "config.json").unlink(missing_ok=True)` fallback on `OSError`.
    - Evidence: `test_clear_slot_docker_config_unlinks_stale_file_on_enospc`.
  - Finding (Nit): Guarded non-mapping `HttpHeaders` in `turn_docker_config.py`, exercised partial-dir cleanup on `_spawn()` OSError, and added direct unit tests for `_tool_use_starts_background`.

## Orion review round 3 (keep-up stand-in, 2026-12-21)

- Q1: the warm path works. It served 34 of the 67 chat turns after the 2026-12-13 burst, the last at 2026-12-19 23:36Z. Since the 2026-12-20 20:34Z restart, only two chat turns ran: one missed because the slot is built without the lane's window (issue #5614), and one was a self-report turn, which always starts cold.
- Q2: issue #5604 now passes only on one turn id that ran warm and whose own context-mode calls carry it.
- Q3: the earlier `created_at` measurement could not see the case Orion asked about. Replaced with the open-tool-call check above; follow-up issue #5615.
- Q4 fix: a retired slot keeps the id of the turn that started a background child, so its late docker calls no longer arrive without a header. Evidence: `test_context_mode_background_recycles_slot_and_rotates_docker_config_dir`.
- Q5: one recycle per turn that starts a background child is intended. The counter is on the governor's `/health`.
- Q6 fix: `_spawn` sweeps retired `*.docker_config` dirs older than 6 hours and never a live one. Evidence: `test_cleanup_stale_docker_configs_keeps_live_warm_dirs`.
- Code review of the Q4 fix, all three fixed: a second retire (failed spawn) could remove the kept dir; no test caught the keep flag carrying into the next process; a reclaimed busy slot lost the id. Evidence: `test_kept_docker_config_survives_a_failed_respawn_and_a_reclaim`, and two mutations of the fix each fail a test.
- Not fixed: with a configured, persistent `state_dir`, a new pool would reuse the dir name `s0.g1`. Nothing in production sets `state_dir`.
- Tests: warm-pool, turn docker config, chat binding and swing-4 role suites: 53 passed. Governor wiring and docker-wall suites: 16 passed.

## Restart required

```bash
scripts/safe_docker_build.sh orion-harness-governor up -d --build
```

## Risks / concerns

- Severity: Low
- Concern: A normal healthy warm turn that spawns an unflagged detached shell (`nohup cmd &` without `run_in_background: true` or `context-mode` `background: true`) does not trigger slot recycle; if that detached child calls `docker` after the slot is re-acquired, it would read the active turn's header from the shared generation dir.
- Mitigation: `Bash(run_in_background=True)` and `context-mode` `ctx_execute(background=True)` both trigger slot recycle, which kills the slot process group; the retired directory keeps that turn's own id and the next generation gets a fresh path; `clear_slot_docker_config` clears `X-Orion-Turn` immediately on release (unlinking `config.json` on ENOSPC). Measured on chat turns from 2026-12-07 to 2026-12-21: `0` of `1,155` claimed docker calls across `25` turns fell outside an open tool call of the turn they name (2.5 s slack). A stray call that lands while the next turn has a tool running is still invisible: issue #5615.

## PR link

PR #5576: https://github.com/junebug-junie/Orion-Sapienform/pull/5576
