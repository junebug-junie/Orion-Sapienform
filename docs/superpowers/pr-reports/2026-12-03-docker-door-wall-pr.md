## Summary

- The harness governor (where Orion's turns run) loses the real Docker socket. Every docker call now goes through Orion's Docker door (`DOCKER_HOST=tcp://orion-athena-docker-door:2375`). The door and the governor share a private network, `orion-door-net`, for Docker API traffic; the door stays dual-homed on `app-net` for the bus. `host_reach` ignores `LINUX_IMMUTABLE` so the door is registered for its socket, not for sealing the record.
- The door refuses every exec and copy into `orion-athena-sql-db`, and into any container that shares its network or PID namespace (`DOCKER_DOOR_NO_EXEC`). Database reads move to TCP as `orion_readonly` (`ORION_MESH_EDGE_PG_DSN`).
- The door sets the kernel append-only flag on each day's record file. The governor mounts the record read-only, and Orion reads it with `dig record [--day] [--turn] [--refused] [--steps]`; line 1 says `wall=on` or `wall=off`.
- The sandbox git sync moves from the Hub into the governor (issue #4358). The Hub mounts the sandbox read-only and runs no git there.
- Hub agent-claude chat mode is removed, not disabled (Juniper, 2026-12-03: "remove it"; issue #4407). The Hub spawns no `claude` at all now. "@claude" is untouched: the chat box posts it to `/api/room/claude/invite`, `room_claude_relay.py` puts it on the bus, and `orion-room-companion` answers.
- The canary module and the GitHub MCP server (`docker run` per turn) are deleted. `~/.fcc` is read-only in the governor.
- The Hub refuses container-changing HTTP paths (container bring-up, Skill Runner or single-verb chat) from callers inside a Docker network.

## Outcome moved

Before: a turn could run any docker command on the host through the socket, and the Hub ran git on a `.git/config` Orion can write. After: docker calls pass the door's rules and land in a record Orion cannot rewrite, and the Hub never runs Orion-controlled git config or spawns `claude`. Spec: `docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`, patch A1 + A3.

## Current architecture

The governor mounted `/var/run/docker.sock`. `DOCKER_HOST` pointed at the door only inside the canary's sampled windows. The GitHub MCP server ran as `docker run` per turn. The Hub ran `sync_fcc_sandbox` (git fetch/reset) in the sandbox on every browser connect, with a writable mount, next to its own socket. Dig read Postgres with `docker exec orion-athena-sql-db psql`.

## Architecture touched

- `services/orion-docker-door`: no-exec list, append-only seal, dual-home network, `CAP_LINUX_IMMUTABLE` (carve-out in `host_reach`).
- `services/orion-harness-governor`: no socket, door network, read-only `.fcc`, record mount, sandbox sync loop, `GET /sandbox-sync`.
- `services/orion-hub`: read-only sandbox, no sync, Docker-network caller guard, agent-claude mode deleted (bridge, input builder, FCC env catalog, model mapping, WS/HTTP branches, `/api/fcc-model-labels`, settings keys, claude binary mount, `IS_SANDBOX`, the `~/.fcc` secrets mount).
- `orion/fcc`, `orion/harness`: canary and GitHub MCP removed; push auth reads `ORION_GITHUB_TOKEN` from env; sync verdict written to `/mnt/orion-fcc/.fcc-sandbox-sync.json`.
- `orion/dig`: `record` command. `orion/evals/model_replay/sandbox.py`: `ReadOnlyPsql` over TCP.
- `scripts/rebuild_affected_services.py` + `service_rebuild_paths.yaml`: `start_before` puts the door before the governor.
- `scripts/sync_fcc_sandbox_after_deploy.sh`: runs the sync in the governor.

## Files changed

- `services/orion-docker-door/app/door.py`, `docker-compose.yml`, `.env_example`, `README.md`, `app/report.py`, `tests/test_door_wall.py`: the wall.
- `services/orion-harness-governor/docker-compose.yml`, `.env_example`, `entrypoint.sh`, `Dockerfile`, `README.md`, `app/main.py`, `app/sandbox_sync_loop.py`, `tests/test_governor_docker_wall.py`, `tests/test_sandbox_sync_loop.py`: socket out, sync in.
- `orion/harness/docker_door_canary.py` + test: deleted.
- `orion/harness/fcc_motor.py`, `fcc_warm_pool.py`, `prefix.py`; `orion/fcc/fcc_claude_mcp.template.json`, `mcp_config.py`, `mcp_names.py`, `github_repo_context.py`, `sandbox_sync.py`, `claude_spawn.py`, `self_index_brief.py`: canary and GitHub MCP removed, push auth, sync state file.
- `orion/evals/model_replay/sandbox.py` + `tests/test_read_only_psql_tcp.py`: TCP reads, role check.
- `orion/dig/record.py`, `__main__.py`, `README.md`, tests: `dig record`.
- `services/orion-hub/scripts/api_routes.py`, `websocket_handler.py`, `turn_cancel.py`, `main.py`, `docker_caller_guard.py`, `app/settings.py`, `static/js/app.js`, `.env_example`, `docker-compose.yml`, `Dockerfile`, `README.md`, tests: Hub side.
- Deleted: `services/orion-hub/scripts/fcc_claude_bridge.py`, `agent_claude_input.py`, `fcc_env_catalog.py`, `fcc_model_mapping.py`, `verify_agent_claude_stream_live.py`, and their tests. New: `services/orion-hub/tests/test_hub_has_no_claude_spawn.py`.
- `config/integration/cortex_routing.yaml`: the bridge's bypass entry deleted. `orion/hub/chat_route.py`: `agent_claude` route gone. `orion/fcc/context_budget.py`, `sandbox_sync.py`, `github_repo_context.py`, `scripts/check_fcc_context_parity.py`, `scripts/check_settings_defaults.py`, `scripts/sync_local_env_from_example.py`: `HUB_AGENT_CLAUDE_*` / `HUB_FCC_*` fallbacks dropped.
- `services/orion-hub/static/catalog/orion-abilities.json`: `dig record` entry; `pr-read` uses `gh` (the GitHub MCP is gone).
- `scripts/rebuild_affected_services.py`, `scripts/service_rebuild_paths.yaml`, `scripts/sync_fcc_sandbox_after_deploy.sh`, tests.

## Schema / bus / API changes

- Added: governor `GET /sandbox-sync`; door env `DOCKER_DOOR_NO_EXEC`; Docker network `orion-door-net`.
- Removed: GitHub MCP server from the turn's MCP config; canary; Hub `GET /api/fcc-model-labels`; the WebSocket and HTTP `/api/chat` mode `agent-claude` (nothing special-cases it any more; it never reaches Claude); `chat_route` value `agent_claude`; `HUB_CFG.agentClaudeEnabled`.
- Behavior changed: Hub `/api/fcc-sandbox-sync` no longer syncs, it reads the governor's state file. `/api/debug/container-bringup` and skill-dispatch `/api/chat` return 403 to Docker-network callers. No bus or schema change.
- Compatibility notes: deploy the door before the governor (it creates the network).

## Env/config changes

- Added keys: `DOCKER_DOOR_NO_EXEC` (door), `HARNESS_FCC_SANDBOX_SYNC_INTERVAL_SEC`, `HARNESS_ORION_RECORD_HOST_DIR` (governor).
- Removed keys: `ORION_DOCKER_DOOR_CANARY_WINDOWS`, `ORION_DOCKER_DOOR_URL` (governor).
- Removed keys (orion-hub): every `HUB_AGENT_CLAUDE_*` key (ENABLED, BIN, BIN_HOST, WORKSPACE, CONFIG_DIR, SETTING_SOURCES, TIMEOUT_SEC, MAX_CONCURRENT, MCP_ENABLED, STREAM_READ_LIMIT, MAX_CONTEXT_TOKENS, FILE_READ_MAX_TOKENS, MAX_OUTPUT_TOKENS, AUTOCOMPACT_PCT_OVERRIDE, CONTEXT_PRESSURE_PCT), `HUB_FCC_ENV_PATH`, `HUB_FCC_SERVER_URL`, `HUB_FCC_AUTH_TOKEN`, and `ORION_FCC_MCP_TOOL_RESULT_MAX_CHARS` from the Hub's compose and `.env_example` (the governor keeps its own).
- `.env_example` updated: yes.
- local `.env` synced: new keys added with `--all-keys`; `sync_local_env_from_example.py --check` exits 0. The removed Hub keys stay in the live `orion-hub/.env` (the sync script never deletes keys); compose no longer passes them and settings no longer reads them, so they do nothing. The old canary keys stay in the live governor `.env` the same way.
- skipped keys requiring operator action: none.

## Tests run

```text
door tests: 155 passed (+ new wall tests incl. namespace no-exec, seal once)
dig: 416 passed; model_replay + sky_trail + dig: 578 passed
fcc + harness: 1210 passed; failures only those also failing on main
  (test_claude_spawn fcc_agents_json, test_claude_spawn_sites_inventory, test_no_undiscovered_root_callers)
governor tests: 122 passed, 1 failed (test_fcc_warm_pool_wiring, also fails on main)
sandbox_sync + read_only_psql_tcp + door: 185 passed
hub related subset: 137 passed, 2 failed (attention_loops_ui_smoke, fcc_model_labels_api; both fail on main)
after agent-claude removal (commit 5b807d9a4):
  hub full suite: 5467 passed, 269 skipped; failures: attention_loops_ui_smoke x2 and
    check_async_routes_not_blocking (cwd-relative paths: pass from repo root),
    consult_belief_store_sql x4 errors (live Postgres CREATE INDEX CONCURRENTLY; untouched code).
    The abilities-catalog failures this branch had (dig record, GitHub MCP) are fixed.
  hub touched subset run from repo root: 94 passed
  orion/fcc + now privacy boundary: 264 passed, 1 failed (test_fcc_agents_json reads the operator's
    ~/.claude file; fails on main too). Spawn inventory now passes.
  orion-room-companion: 101 passed
  hub JS (node --test, 502 tests): 472 passed, 30 skipped, 0 failed
  static gates: check_cortex_routing --require-base, check_integration_seam --require-base,
    check_settings_defaults orion-hub --example-drift, check_env_key_single_source,
    check_async_routes_not_blocking, check_chat_route_poachers, compose gates, check_fcc_context_parity: all exit 0;
    gate pytest set (cortex routing, settings defaults, env sync, env parity, personal terms, stop label,
    integration seam, CI image sources): 190 passed
CI static gates (orion-static-gates.yml): 45/45 ok (before review fixes)
```

## Evals run

```text
No eval harness for the door wall. The offline acceptance checks are tests:
socket mount absent, .fcc read-only, canary import gone, planted core.fsmonitor never run by Hub code
or by the governor's sandbox sync (`git -c core.fsmonitor=`).
```

## Docker/build/smoke checks

```text
Not run. No live deploy from a worktree. Live wall=on check is UNVERIFIED until deploy.
```

## Review findings fixed

- Finding: Hub agent-claude turns still ran claude (and so git) in the sandbox inside the Hub.
  - Fix: first turned off; then, on Juniper's call ("remove it"), deleted outright (issue #4407). No flag, no fallback.
  - Evidence: `tests/test_hub_has_no_claude_spawn.py` (no spawn pattern or spawn helper in any Hub module; no keys; no claude binary mount; @claude still reaches `room_claude_relay.invite`), the spawn-site inventory no longer lists the Hub.
- Finding (review of the removal): the Hub still mounted `~/.fcc` (operator secrets) though nothing in it reads that folder any more.
  - Fix: mount removed from `services/orion-hub/docker-compose.yml`.
  - Evidence: `test_agent_claude_modules_and_keys_are_gone` asserts no `:/root/.fcc` mount.
- Finding (review of the removal): the no-spawn test missed the call form (`create_subprocess_exec("claude", ...)`, `which("claude")`) and skipped `orion/hub/`; an orphan `scripts/fcc_mcp_config.py` shim remained; a design doc and governor `.env_example` comments still described the bridge as live.
  - Fix: test scans `orion/hub/` too and matches the call form (checked against six spawn shapes); shim deleted; docs and comments say removed.
  - Evidence: `tests/test_hub_has_no_claude_spawn.py` passes.
- Finding: the governor could change containers through Hub `/api/chat` skill dispatch.
  - Fix: Docker-network caller guard on skill-dispatch chat; comments name the bus path (issue #4359).
  - Evidence: `test_api_chat_refuses_direct_skill_dispatch_from_a_docker_network`.
- Finding: Postgres is published on every interface, so a superuser TCP login never passes the door.
  - Fix: the publish is `127.0.0.1` only. It takes effect when sql-db is recreated. Logins from other containers, as the postgres role, stay open (106 live sessions). Cutting those is issue #4201 and would stop the mesh.
  - Evidence: `tests/test_sql_publish_is_loopback.py`.
- Finding: sandbox push auth still fell back to `GITHUB_PAT` in `~/.fcc/.env`.
  - Fix: push auth reads only `ORION_GITHUB_TOKEN`. The live file is root-owned mode 0600, so the line is still there until Juniper removes it.
  - Evidence: `test_sync_configures_push_auth_from_orion_github_token`, `test_sync_with_no_token_still_scrubs_the_old_one`.
- Finding: Postgres superuser password may still be the default (UNVERIFIED).
  - Fix: not in this PR; recorded on issue #4201.
- Finding: governor sync loop could run in a test process.
  - Fix: skip when pytest is loaded and no sync is injected; state file skips /mnt paths under pytest.
  - Evidence: `test_real_sync_never_runs_in_a_test_process`.
- Finding: Orion's review of PR #4411. The governor sync ran plain git in a sandbox whose config Orion can write, and `dig record --turn` said "0 calls" when no row carried a turn id.
  - Fix: sync git overrides `core.fsmonitor` and `core.hooksPath`. A rescue writes its stash or branch label on `GET /sandbox-sync`. `wall=on` says other containers may still hold a socket. `--turn` says turn ids are not recorded yet when none are stamped.
  - Evidence: `test_sync_git_does_not_run_a_planted_fsmonitor`, `test_turn_filter_says_when_no_row_is_stamped`.
- Finding: a failed seal logged an error on every request.
  - Fix: tried once per file. Evidence: `test_a_failed_seal_is_tried_once_per_file_and_never_blocks_the_write`.
- Finding: `ReadOnlyPsql` over TCP ignored `role`.
  - Fix: a role different from the DSN user exits 2. Evidence: `test_a_different_role_than_the_dsn_user_is_refused`.
- Finding: `GET /sandbox-sync` missed the deploy's sync.
  - Fix: every sync writes `.fcc-sandbox-sync.json`; governor and Hub read it.
- Finding: no-exec only matched the name.
  - Fix: followed through `container:` namespaces. Evidence: `test_exec_into_a_container_sharing_sql_db_namespace_is_refused`.
- Finding: stale docs (governor compose, dig README, Hub README, sandbox_sync docstrings).
  - Fix: updated.

## Restart required

```bash
scripts/safe_docker_build.sh orion-docker-door up -d --build
scripts/safe_docker_build.sh orion-harness-governor up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
```

Order matters: the door creates `orion-door-net`. After deploy: `docker exec orion-athena-harness-governor python -P -m orion.dig record` must print `wall=on`.

## Risks / concerns

- Severity: high. Concern: the Postgres superuser may be reachable over TCP with a default password (UNVERIFIED). Mitigation: issue #4201 comment; check before or right after deploy.
- Severity: medium. Concern: the governor can still publish cortex-exec skill requests on the bus. Mitigation: accepted by the spec as watched; issue #4359.
- Severity: low. Concern: Hub agent-claude mode is deleted, so an old browser tab that still sends mode `agent-claude` is no longer special-cased and never reaches Claude. Mitigation: the UI has not offered that mode since 2026-07-29; unused 14 days before this change (0 log lines).
- Severity: low. Concern: sync runs every 30 minutes, not before each turn as the spec said. Mitigation: deploy sync still runs; interval is a key.
- Severity: low. Concern: Firecrawl key falls back to the container env if absent from `~/.fcc`.
- Issues opened: issue #4407. Commented: issue #4201. Closed on merge: issue #4358, issue #4407.

Fixes #4358
Fixes #4407

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4411

🤖 Generated with [Claude Code](https://claude.com/claude-code)
