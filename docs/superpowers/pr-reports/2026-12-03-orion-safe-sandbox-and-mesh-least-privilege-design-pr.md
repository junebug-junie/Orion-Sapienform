# docs(spec): Orion's safe sandbox and least privilege across the mesh (swings A-D)

## Summary

- Design spec only, no code: `docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`.
- It replaces the "Recommended next patch" section of the safe-autonomy spec (PR #3790) with four swings, folding in about a dozen small tickets.
- **A. The door becomes a wall.** The governor loses the real Docker socket. The canary switch is deleted. No GitHub MCP port (Juniper is removing the harness MCP servers). The Hub stops running git in Orion's writable sandbox folder. `~/.fcc` becomes read-only. Exec into sql-db is refused and dig reads Postgres over TCP as `orion_readonly`. The record gains turn steps and a turn id per row. Orion reads it with `dig record`. Shadow tripwires notify Juniper.
- **B. Projects are the sandbox.** One folder and git repository per project, an `orion_project` row, steps as governor turns. `dig project open` refuses while the wall is not up.
- **C. Hub agent turns move to the governor** through the unified turn. No Orion shell stays next to a real socket.
- **Juniper's answers (2026-12-03):** defaults for 1-6; question 7 is "cut", now patch D4 (privileged off cortex-exec and biometrics, power-guard key out of /root).
- **D. Mesh least privilege.** D1 per-service Postgres roles (own spec). D2 a CI gate that runs the door's own rule over every compose file, with a decided-or-fail registry. D3 an hourly live census on the Hub.

## Outcome moved

Design for: from "the door is a canary and Orion's shells still have three ways to the host" to "no Orion shell has a way to the host, and CI stops a new one".

## Current architecture

See the spec's "Current architecture". Key facts: the governor mounts the socket (compose line 80); the canary window passed 988 of 992 calls; 20 of 96 running containers reach the host; 35 hold a superuser DSN.

## Architecture touched

None in this PR. The design touches the door, the governor, the Hub, dig, sql-writer, CI static gates and the integration registry.

## Files changed

- `docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`: the design.
- `docs/superpowers/pr-reports/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design-pr.md`: this report.

## Schema / bus / API changes

- Added: none in this PR. Designed: `DockerDoorCallV1`, `HostReachCensusV1`, `DoorFaultV1`; channels `orion:record:docker_call`, `orion:record:host_reach_census`, `orion:record:door_fault`; tables `orion_docker_call`, `orion_turn_step`, `orion_host_reach_census`, `orion_project`; `dig record`, `dig project`; registry `config/integration/host_reach.yaml`.
- Removed: none in this PR. Designed: the canary switch, the Hub's local `claude` spawn.
- Renamed: none.
- Behavior changed: none.
- Compatibility notes: not applicable.

## Env/config changes

- Added keys: none in this PR.
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
None. Docs-only PR.
```

## Evals run

```text
None. Docs-only PR. Live census numbers come from the 2026-12-02 22:37Z handoff check, not re-run here.
```

## Docker/build/smoke checks

```text
Not applicable. Docs only.
```

## Review findings fixed

An independent review (subagent, against the repo) found 10 issues. All fixed in the spec:

- Finding: the Hub runs git in the sandbox folder Orion can write, so a turn's git config could run commands in the Hub (socket, host network).
  - Fix: A1 moves the sync into the governor; the Hub mount becomes read-only; acceptance check 3b plants a config. Filed issue #4358 (live hole today).
  - Evidence: orion/fcc/sandbox_sync.py:145, :459; governor compose :71; Hub compose :85, :122.
- Finding: Swing C named the wrong callers. Curiosity and outreach already run in the governor; only agent-claude mode spawns locally.
  - Fix: C now routes agent mode through `execute_unified_turn` and maps the bare prompt onto `HarnessRunRequestV1`.
  - Evidence: websocket_handler.py:898, api_routes.py:3119, bus_listener.py:431.
- Finding: `~/.fcc` is writable in the governor and read by the model proxy.
  - Fix: A1 makes it read-only; static test.
  - Evidence: governor compose :32.
- Finding: refusing exec into sql-db does not close issue #4201 before D1.
  - Fix: acceptance check 3 now says it removes one route only; issue #4201 stays open until D1.
- Finding: other code runs `docker exec` into sql-db.
  - Fix: listed; governor-run callers move to TCP; host-run evals unchanged.
- Finding: the governor reaches host services through `host.docker.internal`, including Hub routes that run `docker compose`.
  - Fix: A1 audits it, drops `extra_hosts` if unused, and the Hub's container-changing routes refuse Docker-network callers. Marked UNVERIFIED.
- Finding: bus publish lets turns ask privileged organs to act.
  - Fix: named as "kept but watched"; filed issue #4359.
- Finding: wrong line numbers and an unsourced pg_hba claim.
  - Fix: corrected; pg_hba marked as a live check from the handoff, not in the repo.
- Finding: project steps need explicit integration-gate names.
  - Fix: organ `projects`, intention source `project_step`, workflow value if durable.
- Finding: cortex routing gate: stale bridge entry must be deleted.
  - Fix: already in C.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: high. Concern: until D1 lands, superuser DSNs stay readable through `docker inspect` and exec into 35 containers, so the wall does not cover the database. Mitigation: D1 spec starts in parallel with A1; tripwires notify on env reads and `-U postgres`.
- Severity: medium. Concern: the `X-Orion-Turn` header is set inside a container where Orion is root, so it is a claim, not proof. Mitigation: the spec records it as `claimed_turn` and a missing or unknown id is a tripwire.
- Severity: medium. Concern: the governor-to-Hub reach through `host.docker.internal` is UNVERIFIED. Mitigation: A1 audits it before the deploy.
- Issues opened: issue #4358 (Hub git in the writable sandbox), issue #4359 (bus publish allowlist). Issues closed: none. This design folds in issue #4223, issue #4188, issue #4330, issue #4328, issue #4329, issue #3980, issue #4230, issue #4200; they close with the build PRs.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4360

🤖 Generated with [Claude Code](https://claude.com/claude-code)
