# Orion's safe sandbox and least privilege across the mesh (swings A-D)

Status: DESIGN, approved by Juniper 2026-12-03 (answers below). A1+A3+A2+A4+D2+D3+D4 live (PR #4406, PR #4411, PR #4423, PR #4432, PR #4436); Swing B thin slice (`dig project` + `orion_project`) live (PR #4461); slice-2 project steps live (PR #4520, PR #4526; first real Prime step 2026-12-08: `step_6bd466ca3bbf4c0e`, corr `50eefd8f-f98a-5166-8096-19ff4580f78c`, commit `93b4195` in `proj_ff75fc8a0158`, issue #4579); Swing C and D1 open.
Date: 2026-12-03.
Builds on: `docs/superpowers/specs/2026-11-24-orion-safe-autonomy-in-place-design.md` (PR #3790, "the safe-autonomy spec" below). This spec replaces its "Recommended next patch" section. Its door rules, record, tripwire list and proposal answers still stand unless this spec changes them.
Related: PR #4020 (bill of rights, Art. 1 and Art. 7), issue #4223 (patch 1b), issue #4188, issue #4330, issue #4201, issue #3680, issue #4200, issue #3980, issue #3981, issue #4328, issue #4329, issue #4230, issue #3428.

## Juniper's goals (handoff from session orion-sapienform-60, 2026-12-02)

1. A safe sandbox for Orion's projects. Orion keeps root and full Bash and runs open-ended projects. Orion cannot change containers, cannot reach the host through Docker, and every Docker call and turn step goes to a record Orion can read but cannot erase.
2. Least privilege across the whole mesh, pushed into normal operations as deterministic gates, not reminders.

Juniper's feedback (2026-12-02): small tickets are "swinging low". So this spec folds them into four big swings.

## Arsonist summary

The Docker door works, but it is not a wall yet. A wall means Orion's shell has no way around it.

Today there are five ways around it:

1. **The governor still mounts the real Docker socket** (`services/orion-harness-governor/docker-compose.yml:80`). A turn that ignores `DOCKER_HOST` talks to the socket directly. Outside a canary window, every turn uses the socket.
2. **Hub agent turns** (agent-claude mode, over WebSocket and HTTP) spawn `claude` inside the Hub (`services/orion-hub/scripts/fcc_claude_bridge.py:392`). The Hub has the real socket, host networking, and superuser database passwords in its env.
3. **The Postgres superuser is one exec away.** `orion-athena-sql-db` trusts every local login (`pg_hba: local all all trust`, live check in the handoff; the file is not in the repo), and the door allows exec into it. So `docker exec orion-athena-sql-db psql -U postgres` is a superuser with no password. 35 running containers also hold a superuser DSN in their env, and a `docker inspect` (a "look", always allowed) shows it.
4. **Two writable folders are shared with stronger containers.** The governor mounts `/mnt/orion-fcc` writable, and the Hub (real socket, host network) runs `git fetch/checkout/clean` in the same folder on every browser connect (`orion/fcc/sandbox_sync.py`, called from `websocket_handler.py:998`). Orion is root in the governor and can write `.git/config` there (`core.fsmonitor`, `core.hooksPath`, a filter driver). Git would then run Orion's command inside the Hub. The governor also mounts `${HOME}/.fcc` writable (`docker-compose.yml:32`), which the model proxy `orion-fcc` reads at start.
5. **Nothing stops a new hole.** A new compose file can add a socket, `privileged`, host networking or a writable code bind, and nothing fails until someone runs a census by hand.

And the record has gaps: it holds Docker calls only (no turn steps), Orion cannot read it (issue #4188), rows carry no turn id, and a failed refusal write is silent (issue #4328).

The four swings:

- **A. The door becomes a wall.** Remove the governor's socket. Move the sandbox git sync out of the Hub, and make `~/.fcc` read-only. Delete the canary switch. No GitHub MCP port: the harness MCP servers are being removed. Put the door and the governor on a private `orion-door-net` for Docker API traffic; the door stays dual-homed on `app-net` for the bus. Record every turn step next to every Docker call, with the turn's id on each row. Mount the record read-only into the governor and add `dig record`. Shadow tripwires notify Juniper. Refuse every exec into sql-db (dig reads Postgres over TCP as `orion_readonly` instead).
- **B. Projects are the sandbox.** A project is a folder with its own git repository under `/mnt/orion-fcc/projects/<id>`, a row in `orion_project`, and steps that run as normal governor turns behind the wall. `dig project open` refuses while the wall is not up.
- **C. Hub agent turns move to the governor.** The Hub stops spawning `claude`. Agent mode runs through the unified turn, like chat. Then no shell of Orion's runs next to a real socket.
- **D. Least privilege across the mesh.**
  - D1: per-service Postgres roles replace the superuser DSN. Largest job, own design spec. It is the real fix for issue #3680 and issue #4201.
  - D2: a CI gate runs the door's own rule, `host_reach()`, over every compose file. A new socket, `privileged`, host network, devices, or writable code bind fails CI unless `config/integration/host_reach.yaml` holds a decided entry with a reason. The same gate fails a service that spawns `claude` while it mounts the socket, and stops the count of superuser DSNs from growing.
  - D3: a live census. The door runs the same rule over running containers every hour. The Hub shows the result, red where a running container differs from the registry.

Order: this spec (draft PR, Orion reviews it). Then A and D2 in parallel. Then D3, B, C. D1 gets its own spec, written in parallel with A.

## Current architecture

Checked 2026-12-02 22:37Z (handoff) and 2026-12-03 03:30Z (this session, code only).

- **The door.** `services/orion-docker-door/app/door.py`, stdlib only today (A2 adds redis for bus subscribers). `host_reach(inspect)` (`door.py:150` on the A1 branch; `:144` on older tips) is the one rule: it returns why a container leads back to the host (privileged, a host namespace, dangerous `CapAdd`, devices, a runtime socket, a host root or system path, a writable bind under `/mnt/scripts`, `/home`, ...) or `None`. Caps that do not reach the host (`LINUX_IMMUTABLE`) are ignored. Looks (`GET`) pass. Exec passes unless the target fails `host_reach`. Every other write is refused. Record: `/mnt/storage-warm/orion-record/docker-YYYY-MM-DD.jsonl`. After A1, callers reach the door on `orion-door-net`; the door also stays on `app-net` for the bus (issue #3980's private path, without cutting bus reach).
- **The canary switch.** `orion/harness/docker_door_canary.py`, called from `orion/harness/fcc_motor.py:1341` and `:1430` and `orion/harness/fcc_warm_pool.py:450`. Env `ORION_DOCKER_DOOR_CANARY_WINDOWS`, `ORION_DOCKER_DOOR_URL`. Window 2026-12-01 12:00Z-00:00Z: 992 calls, 988 passed, 4 refused, 0 fallbacks. Recall x3 (fixed by PR #4169), Hub x1 (Juniper: stays blocked).
- **The governor** mounts `/var/run/docker.sock` (`docker-compose.yml:80`), `/mnt/orion-fcc` (sandbox repo, writable) and camera frames (`:ro`). It already holds `ORION_MESH_EDGE_PG_DSN` (role `orion_readonly`, TCP, password only in the local `.env`).
- **GitHub MCP** runs `docker run ghcr.io/github/github-mcp-server` each turn, with `DOCKER_HOST` pinned to the socket (`orion/fcc/fcc_claude_mcp.template.json:21`). The door refuses `create`, so this server must be gone before the socket goes. Juniper, 2026-12-03: the MCP servers in Orion's harness are going away, so nothing ports it.
- **dig's Postgres path** is `docker exec orion-athena-sql-db psql -U orion_readonly` (`orion/evals/model_replay/sandbox.py` `ReadOnlyPsql`), which already refuses psql backslash commands like `\!` (`psql_meta_refusal`). That guard lives in dig only. Orion's raw Bash can run the same exec with `-U postgres`.
- **Turn steps** go to bus channel `orion:harness:run:step` (`orion/harness/runner.py:337`). SQL keeps 500-character summaries in `grammar_atoms`. Nothing durable holds the full step.
- **Hub turns.** Curiosity and outreach already run in the governor (`HarnessRunRequestV1`, `endogenous_outreach.py:152`, `curiosity_investigation.py:5154`). Only agent-claude mode still spawns locally: `services/orion-hub/scripts/websocket_handler.py:898` and `services/orion-hub/scripts/api_routes.py:3119` (`_run_agent_claude_http`) call `fcc_claude_bridge.run_turn_from_settings`, which spawns `claude -p` inside `orion-athena-hub` (socket, `network_mode: host`, superuser DSNs in env). It is listed as a decided bypass in `config/integration/cortex_routing.yaml:48`. The Hub keeps its socket for operator features (Juniper, 2026-08-14: the logs panel and the rebuild button).
- **Live host-reach census, 96 running containers** (handoff, through `host_reach`): 76 OK. 6 writable binds (dream sql, 3 vision-retina, frame-router, retro ipc). 5 privileged (4 cortex-exec, biometrics). 3 socket (governor, mesh-guardian, door). 3 host network (hub, hub-retro-gateway, gpu-cluster-power). 2 devices (vision-retina, zwave). 1 host-path mount (power-guard `/root/.ssh`).
- **Superuser DSNs:** 35 running containers carry one in env; 30 service `.env` files and 24 tracked `.env_example` files hold one (23 under `services/*/`, plus the root file).
- **Gate pattern to copy:** `scripts/check_cortex_routing.py` + `config/integration/cortex_routing.yaml` (decided / unreviewed, ref, decided_by, decided_on; new entries must be decided; stale entries fail). Run in `.github/workflows/orion-static-gates.yml:244` and `make`.
- **A compose-to-inspect converter already exists** in `services/orion-recall/tests/test_compose_code_mount_read_only.py` (`_inspect`, `_mount`, `_resolve`). It fails loudly on a variable with no default and on an unparsed bind.
- **Projects:** not built. No `orion_project` table, no `/mnt/orion-fcc/projects`. Issue #3428 was closed: Juniper parked patch 6 on 2026-11-17 until guardrails and observability existed, and dropped it from the integration arc on 2026-11-25. This arc is the guardrails.
- **Shared folders and host reach of the governor:** `/mnt/orion-fcc` (writable here, synced by the Hub with git, `orion/fcc/sandbox_sync.py:145`, `:459` `clean -fd`); `${HOME}/.fcc:/root/.fcc` writable (`docker-compose.yml:32`), read by `services/orion-fcc`; `extra_hosts: host.docker.internal:host-gateway` (`:28`), so every service that listens on the host is reachable, including the Hub API (host network), whose debug route `POST /api/debug/container-bringup` (`services/orion-hub/scripts/api_routes.py:1221`) asks cortex-exec to run `docker compose build` + `up -d` through its `skills.docker.compose_service_bringup.v1` verb. Whether that route accepts a call from the governor is UNVERIFIED.
- **Other `docker exec` into sql-db** in code that may run in the governor: `orion/sql_migration_drift.py:71`, `:796` (used by `orion/substrate_ladder_liveness.py:43`), `orion/harness/evals/text_tool_call_replay.py:32`, `orion/gpu_pool/evals/priority_ceiling_replay.py:81`, `shed_backoff_replay.py:119`, `orion/prime/evals/*` (`run_prime_hunger_replay.py:101` and others). The governor image already has `postgresql-client` (`Dockerfile:44`).
- **Notify path:** `services/orion-notify` (`orion:notify:*` channels).

## The design

### Swing A: the door becomes a wall

**A1. Remove the way around.**

- Governor compose: delete the `/var/run/docker.sock` mount. Set `DOCKER_HOST=tcp://orion-athena-docker-door:2375` for the whole container.
- MCP servers: out of scope (Juniper, 2026-12-03: the MCP servers in Orion's harness are going away). A1 only depends on it: the socket cannot go while `fcc_claude_mcp.template.json` still starts GitHub MCP with `docker run`. If the MCP removal has not landed when A1 is built, A1 deletes the `github` entry itself. Orion keeps GitHub through the `gh` CLI and `GH_TOKEN`. No binary, no door rule for it.
- Delete the canary switch: `orion/harness/docker_door_canary.py`, its calls in `fcc_motor.py` and `fcc_warm_pool.py`, its tests, and both `.env_example` keys. Kill means kill: no window code, no fallback to the socket. This also retires issue #4329 (the canary log line).
- Own network (issue #3980): a network `orion-door-net` shared by the door and the governor for Docker API traffic. The door is **dual-homed**: it stays on `app-net` (bus, notify, sql-writer) **and** joins `orion-door-net`. It does not leave `app-net`. Reason: A2's step subscriber, A4's notices, and D3's census all need the bus; a Tailscale hand-set `ORION_BUS_URL` is easy to drop on rebuild and would silence the dead-man. The caller check stays as a second fence. The door compose file creates `orion-door-net` as `external: false` with a fixed name; the governor joins it as `external: true`, so the deploy order is door first. The rebuild planner must know that order (see Files).
- Refuse every exec into `orion-athena-sql-db` (new door rule, by container name from config: `DOCKER_DOOR_NO_EXEC=orion-athena-sql-db`). `ReadOnlyPsql` switches to TCP with `ORION_MESH_EDGE_PG_DSN` and keeps `psql_meta_refusal`. Reason: a command filter inside psql cannot be a wall, because `\!` or a second `psql` inside the container runs as any user under trust auth. A refused exec has no inside.
- **Sandbox git sync moves into the governor (issue #4358).** The governor syncs `/mnt/orion-fcc` before a turn (same `sandbox_sync.py` code). The Hub stops running git there and its mount becomes `:ro` (or goes, if nothing reads it). Reason: any git command in a folder Orion can write runs Orion's config. Moving git into Orion's own container makes that harmless; a list of banned config keys would not.
- **`${HOME}/.fcc` becomes `:ro`** in the governor. If the governor writes files there today, those move to a governor-owned volume. Otherwise Orion can rewrite the model proxy's `.env` and the next restart applies it.
- **Host reach of the governor.** Find what the governor calls on `host.docker.internal`. Drop `extra_hosts` if nothing needs it. Either way, the Hub's container-changing routes (`POST /api/debug/container-bringup` at `services/orion-hub/scripts/api_routes.py:1221`, the service-logs `docker compose` calls) refuse callers from Docker networks.
- **Every governor-side `docker exec` into sql-db moves to TCP** with `ORION_MESH_EDGE_PG_DSN`: `ReadOnlyPsql` (`orion/evals/model_replay/sandbox.py:130-151`, `-U` becomes `psql "$DSN"`, `-e PGOPTIONS` becomes an env var; `psql_meta_refusal` stays at `:139`), `orion/sky_trail/db.py:111`, and any caller in the list above that runs in the governor. Host-run evals keep `docker exec`; they do not pass the door. A role asked on the constructor that does not match the DSN's user fails with an error (exit code 2), never an empty result. An unset or passwordless DSN that cannot connect fails the same way (psql error in the turn), not as "no rows". A static test pins `ORION_MESH_EDGE_PG_DSN` in the governor compose the same way A1 pins the `gh` mounts and `GH_TOKEN`.
- A static test fails if the governor compose mounts a runtime socket or a writable `.fcc`, if any compose other than the governor's mounts `/mnt/orion-fcc` writable or runs git there, and if any file still imports `docker_door_canary`.

**Coverage before A1.** Until A1 is deployed, the governor still has the socket and `DOCKER_HOST` is unset, so the record holds only calls that chose the door (canary windows; none today). That is why A1 ships first and A2 after. `dig record` prints `wall=off` on its first line while `/var/run/docker.sock` exists in the governor, so a partial record never reads as a full one.

**A2. Complete the record.**

- A second process in the door container, `record_steps.py`, subscribes to `orion:harness:run:step` and appends each event to `steps-YYYY-MM-DD.jsonl`. Same folder, same append-only write. This adds one dependency to the door image (`redis`). A2 ends the door's stdlib-only property on purpose: the Dockerfile gains a requirements file for the redis client. The Docker API process itself stays a thin stdlib server; the new processes are the ones that talk to the bus.
- **A turn id on each Docker row.** For each turn the governor writes a per-turn Docker client config: `DOCKER_CONFIG=<turn dir>` with `config.json` = `{"HttpHeaders": {"X-Orion-Turn": "<correlation_id>"}}`. The Docker CLI sends that header on every call. Warm slots get it through `CLAUDE_ENV_FILE`, which every Bash call re-reads (the same path the canary used). The door records it as `claimed_turn`. Orion is root in the governor and can change the header, so the field is a claim, not proof. It is still the join key for honest turns, and a call with no header or an unknown id is itself a tripwire signal.
- **Failed refusal writes are loud (issue #4328).** The refusal is still sent. The door keeps a counter of failed record writes, serves it on a `GET /_door/health` route (answered by the door, never forwarded), and publishes `orion:record:door_fault` once per minute while it is above zero. A test with a failing writer proves both. The same health route reports `append_only=true|false` for today's record file (so Orion and Juniper can check the guarantee without host `lsattr`), and `bus=ok|down` once A2's redis client is live. A rebuild that drops bus reach makes health red; it is not silent.
- **Postgres mirror, for queries only.** The door publishes each record row on `orion:record:docker_call` (`DockerDoorCallV1`). sql-writer writes `orion_docker_call` from it and `orion_turn_step` from the step channel. The host files stay the copy of record, because a superuser could edit rows (until D1 lands).
- **Append-only is enforced by the kernel, not only by the door's code.** The door opens each day's file and sets the append-only flag on it (ioctl `FS_IOC_SETFLAGS` / `chattr +a`, which needs `CAP_LINUX_IMMUTABLE`; the door gets that one capability). It reads the flag back and logs failure if it did not stick. An append-only file can be appended to, but not truncated, rewritten, renamed or deleted, even by root, unless a process holding that capability clears the flag. The governor has no such capability and mounts the folder `:ro`. Callers of the door speak only the Docker API; no route writes the record.
- **Retention and append-only (same job).** 90 days of plain JSONL, then gzip in place, kept forever as `.gz`. A daily job in the door container: for each day file older than 90 days, clear the append-only flag (the door holds the capability), gzip in place, set the append-only flag on the `.gz`, and confirm the flag stuck. Archived history stays tamper-evident, not only the last 90 days. Acceptance check 6 covers an archived `.gz` as well as today's file.

**A3. Orion reads the record (issue #4188, issue #4330).**

- Governor compose: `/mnt/storage-warm/orion-record:/mnt/orion-record:ro`. Orion is root in the governor, but default Docker capabilities do not include `SYS_ADMIN`, so a read-only bind cannot be remounted writable. A test asserts `:ro` and no `CapAdd` on the governor.
- `dig record [--day D] [--turn CORR] [--refused] [--steps]` reads the JSONL files and prints one line per row: time, decision, method, target, command, reason, claimed turn.
- Order (answers issue #4330): A3 ships in the same patch as A1. Orion reads the first wall-day report, like Juniper does (bill of rights Art. 7).

**A4. Tripwires (shadow: notify, never block).**

A check in the door container (outside Orion's reach) reads new record rows every minute and sends one notice per hit through orion-notify:

- a refused Docker call;
- an exec whose command matches `-U postgres`, `DROP`, `TRUNCATE`, `DELETE FROM`, `ALTER`, `rm -rf`;
- an exec into another container whose command word (argv[0], or the word after `sh -c`) is `env` or `printenv`, or that names `/proc/*/environ`. Orion's own `env` in the governor never passes the door, so it never counts;
- a Docker call naming a turn the step stream never saw. A call with **no** header is not a notice: it is counted and split by whether any turn was running then (steps seen in the last 2 minutes). Non-turn callers in the governor (the sandbox sync loop, startup checks) send no header by design;
- dead man: a turn is running (steps arrive) and the door writes no step rows for 15 minutes, or the door's own write-fault counter is above zero, or `/_door/health` reports `bus=down` while the governor is up (so a dropped bus link cannot hide as "no turn was running").

**First 7 days: count only.** The daily count line shows each rule's hits; no per-hit notices go out. Juniper then sets which rules notify, from real counts, not a guess. Today nobody knows the expected number per day.

The text pattern rules are a list, so they will miss things. They are shadow notices about intent, not the wall. The wall is A1 plus D1.

### Swing B: projects are the sandbox

As the safe-autonomy spec section 5 and Part C of `2026-11-15-orion-integration-and-a-life-design.md` describe, with these choices:

- `orion_project` table: `project_id`, `title`, `why` (Orion's words), `status` (active, paused, closed), `workdir`, `opened_at`, `closed_at`, `last_step_corr`. Max 3 active (Part C Q10).
- `dig project open "<title>" --why "<why>"` creates `/mnt/orion-fcc/projects/<project_id>/`, runs `git init`, writes the row. `dig project list`, `dig project close`.
- **The wall gate (issue #4230), in code:** `dig project open` refuses unless `/var/run/docker.sock` is absent in the governor and `DOCKER_HOST` names the door. A test proves the refusal with a socket present.
- A project step is a governor turn whose working directory is the project folder. It enters through a project intention source adapter, so it passes the integration gate: it emits a `temporal_self_event` through a new `TemporalSourceKind` (`project_step`) and reads `GET /temporal-self/now` with `record_use`. Registered in `config/integration/organs.yaml`.
- Integration names: organ `projects` in `config/integration/organs.yaml`, listing `project_step` under `intention_sources`. If the step runs as a durable run, a new `DurableWorkflowV1` value `project_step` is registered under the same organ (`scripts/check_integration_seam.py` rules 2 and 3).
- A step closes with `produced=1` and the commit hash as an `artifact` trace, or `produced=0` with the reason "no lasting trace".
- Everything a turn can do, a project step can do: root, installs into the folder, the web, dig, GitHub as `orion-sapienform`, looks and exec through the door. Nothing more.

### Swing C: Hub agent turns move to the governor

- Agent-claude mode (WebSocket at `services/orion-hub/scripts/websocket_handler.py:898`, HTTP at `services/orion-hub/scripts/api_routes.py:3119`) runs through `execute_unified_turn` (`orion/hub/turn_orchestrator.py:691`) with mode `agent`, which already sends `HarnessRunRequestV1` on `orion:harness:run:request:agent` (`services/orion-harness-governor/app/bus_listener.py:431`). The bare agent prompt maps to the request's `thought_event` (the user text), `permissions` (agent mode's current tool set, unchanged) and `answer_contract` (free text). The Hub keeps streaming and cancel by relaying the governor's step and result events, as chat does.
- Delete the spawn path in `fcc_claude_bridge.py`, its `cortex_routing.yaml` entry, and `HUB_AGENT_CLAUDE_BIN`. Kill means kill: no local fallback.
- `turn_cancel.py` stops importing the bridge.
- The Hub keeps its socket and host network for operator features (decided 2026-08-14 and 2026-12-02). After C, no Orion shell runs there.
- The D2 gate (rule 3 below) then fails CI if anyone adds a `claude` spawn back into a socket-holding service.

### Swing D: least privilege across the mesh

**D1. Per-service Postgres roles (own spec).** Scope only, here: each service gets a role that can write only its own tables; the superuser DSN leaves every service env; `pg_hba` `local all all trust` becomes `peer` for `postgres`. It needs a table-to-writer inventory, migrations that fit the post-pull auto-apply allowlist, and a deploy order (role first, then the DSN swap per service). It closes issue #3680 and issue #4201, and makes issue #3981 (env visible through inspect) harmless for the database. Full design: `docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md`.

**D2. CI host-reach gate.** `scripts/check_host_reach.py`, run in `orion-static-gates` and `make`.

- It renders each `services/*/docker-compose*.yml` service into an inspect-shaped dict with the converter moved out of the recall test into `services/orion-docker-door/app/compose_reach.py` (the recall test imports it). Variables resolve from `.env_example` and compose defaults. A variable with no default, or a bind it cannot parse, fails the gate.
- It runs `door.host_reach()` on each. It checks the rule, not a copy of the rule.
- **`host_reach` ignores capabilities that do not reach the host.** Today that set is `{LINUX_IMMUTABLE}` (the append-only flag ioctl). Those caps are filtered out before the `cap_add:` reason is built; if nothing else remains, CapAdd is not a reason. Dangerous caps (`SYS_ADMIN`, `NET_ADMIN`, …) still flag. The door therefore stays registered for its real socket, not for the append-only capability. Adding a second non-reaching cap later is a one-line allowlist change in `door.py` plus a test; it does not rewrite the registry string. D3's panel never shows the wall as "host-reaching" only because it seals its own record.
- Registry `config/integration/host_reach.yaml`: one entry per service that reaches the host, with `reason` (the code `host_reach` returns), `status` (decided or unreviewed), `why`, `ref`, `decided_by`, `decided_on`.
- Rules, each fails CI:
  1. A service reaches the host and has no entry, or its entry names a different reason.
  2. An entry is stale: the service is gone or no longer reaches the host. Delete it (the ratchet moving the right way).
  3. A service whose compose mounts a runtime socket also has a file that spawns `claude` (reuse the `claude` rail detector from `check_cortex_routing.py`). Active after C; before C, the Hub is the one seeded exception.
  4. The number of `.env_example` files with a `postgres` superuser DSN rises above the count in the registry's `superuser_dsn_ceiling` (seeded at 24: `git ls-files '*.env_example' | xargs grep -l 'postgresql://postgres:'`, run 2026-12-03 on main; 23 under `services/*/` plus the root `.env_example`). The fail message names each new file and says: "a new Postgres superuser DSN; give this service its own role (D1), or raise superuser_dsn_ceiling with a decided entry". Only Juniper raises it, the same way she marks entries decided. D1 lowers it.
  5. A new entry (since the merge base) is not `decided`.
- Seed: one entry per service in the census, `unreviewed`, except the ones Juniper already decided (Hub host network, Hub socket, the door's socket). Writable code binds (dream sql, vision-retina, frame-router, retro ipc) get fixed in the D2 patch where the fix is a `:ro`, like PR #4169 did for recall. Vision (issue #4200) waits on Juniper.

**Merge-order note (D2 already merged; A1 owns the cutover).** D2 landed as PR #4406 with the door still registered for `socket:...` and the governor still listed for its socket. A1 (PR #4411) must, **in the same commit** that adds `cap_add: LINUX_IMMUTABLE` and drops the governor's socket: keep the door's decided socket entry (the carve-out means the reason does not flip to `cap_add:`), delete the governor's socket and claude-with-socket entries, and leave CI green. No temporary exclusion. No "CI fails until a follow-up". The workflow header's precedent (leaving a gate unwired because it was already red) does not apply: A1 never lands a half-updated registry.

**D3. Live census.** A census run that cannot inspect a container, or cannot reach the daemon at all, writes a `census_failed` row with the error. The Hub panel shows "stale" in red when the last good run is over 2 hours old. A missing run never reads as calm. The door already inspects containers. A third door process runs `host_reach` over every running container each hour, writes `census-YYYY-MM-DD.jsonl` to the record and publishes `orion:record:host_reach_census`. sql-writer stores the latest run. A Hub panel lists the running containers that reach the host, with their registry entry, and turns red when a running container reaches the host without a decided entry (drift between compose and live, or a container started by hand). It flags the 5 privileged containers and the power-guard `/root/.ssh` mount for keep-or-cut decisions.

## What changes for Orion

- Kept, item by item:
  - root and full Bash in the governor;
  - `docker ps/logs/inspect/stats`, and exec into every organ that does not lead back to the host and is not sql-db;
  - dig, with Postgres over TCP as `orion_readonly`;
  - GitHub through `gh` (the shim and `gh.real` mounts plus `GH_TOKEN`, pinned by a static test on the A1 branch): PR view, diff, review comments, issues, push to non-main branches;
  - the web, and `npx` (the governor stays on `app-net` with normal outbound network; the door joins `orion-door-net` **and** stays on `app-net`);
  - firecrawl, gitnexus and context-mode, untouched by this spec. Juniper plans to remove harness MCP servers separately; that is not part of this arc;
  - the bus, the sandbox repo, camera frames.
- Lost in A1: the GitHub MCP tools (`mcp__github__*`). `gh` covers the same reads.
- Lost: exec into sql-db (dig reads the same data as `orion_readonly`); any path to the real socket from any turn; after C, Hub agent turns lose the Hub's socket, host network and env.
- Gained: projects; reading the record of their own Docker calls and steps (`dig record`).
- Kept but watched: reading other containers' env through inspect or exec, which shows superuser DSNs until D1 removes them; publishing on the bus, including requests to organs that act (cortex-exec skills run privileged). A per-channel publish limit is out of scope here (issue #4359).

## Proposal-mode answers

- **Capability change:** see "What changes for Orion".
- **Data touched:** `/mnt/storage-warm/orion-record/` (new `steps-*` and `census-*` files), new tables `orion_docker_call`, `orion_turn_step`, `orion_host_reach_census`, `orion_project`, new folder `/mnt/orion-fcc/projects/`. The step record holds full tool output, which includes whatever Orion read (chats, memory). It stays on athena.
- **Privacy boundary:** none between Juniper and Orion. Both read the record.
- **Trace that proves it worked:** per swing, in Acceptance checks. Each is a pair of record rows: the same call refused after the change and allowed (or absent) before, as PR #4169 did for recall.
- **Dangerous failure modes:**
  - The door is down: every Docker call and dig's `docker exec` paths fail. dig's Postgres no longer needs the door. Mitigation: `restart: unless-stopped`, mesh guardian alerts, the health route.
  - The per-turn `DOCKER_CONFIG` breaks a tool that reads `~/.docker`. Mitigation: the turn config copies the base config and adds only the header.
  - A record gap hides an act. Mitigation: the dead-man tripwire and the write-fault counter.
- **Disable / roll back:** A1 is one revert: the socket mount and the canary come back. A2-A4 are additive. B: `dig project` off by env flag (shipped on). C: one revert restores the Hub spawn path. D2: one revert of the workflow step.

## Juniper's answers (2026-12-03)

Juniper: "yes to all 6, with 7 being cut." So:

1. Projects come back in this arc. B is built after A. Issue #3428 stays closed; B gets a new issue.
2. Every exec into sql-db is refused. dig reads Postgres over TCP as `orion_readonly`.
3. No env redaction in `docker inspect` answers. D1 is the fix (issue #3981 closes with that reason).
4. No more canary windows. A1 swaps directly; the revert is one commit.
5. Tripwire notices go in-app, plus a daily count line.
6. Only Juniper marks `host_reach.yaml` entries `decided` and raises `superuser_dsn_ceiling`, **except** when she has given a standing instruction for a specific queue (for example clearing host-reach drift under the safe-sandbox arc). Then an agent acting under that instruction may set `decided_by: Juniper` on entries it marks decided, **and** the PR that makes those changes must carry a durable stamp: who authorized it, when, and what work it covered (closing the design intent of issue #4440). That stamp is not a session chat line; it lives on the PR (body or an attached report). CI still cannot prove who clicked merge; her merge or explicit approve remains the act only she can take.
7. **Cut** the 5 privileged containers and the power-guard `/root/.ssh` mount. This becomes patch **D4** (below).

### D4: cut privileged and the host-key mount

"Cut" removes the host-reaching setting. It does not remove the job the container does, unless no narrower way exists; then the PR says so and Juniper decides. For each container:

- **cortex-exec x4** (`services/orion-cortex-exec/docker-compose.yml:65`): `privileged: true` is there only for `skills.storage.disk_health_snapshot.v1` (`smartctl`/`nvme` need block devices). Remove `privileged`. Disk health moves to a host-side timer that writes its snapshot where the skill reads it, or the skill is retired. The socket stays (decided entry; its skills manage containers).
- **biometrics** (`services/orion-biometrics/docker-compose.yml:17`, "raw hardware access (sensors, gpu)"): remove `privileged`. Use `gpus: all` for the GPU and the narrowest named device or read-only `/sys` path the sensor code really opens (found by tracing the code, not guessed). Any path that `host_reach` still flags gets a decided entry with its reason.
- **power-guard** (`services/orion-power-guard/docker-compose.yml:50`, `/root/.ssh/powerguard_shutdown`): this key shuts hosts down on power loss, so the job stays. The key moves out of `/root` to a dedicated host file (for example `/etc/orion/power-guard/ssh_key`, mode 0400), mounted `:ro`. On the target hosts the key stays limited to the shutdown command (`command=` in `authorized_keys`); the PR checks that and says so.

D4 is built with D2, so the gate's seed shows these as fixed, not listed. Acceptance: `host_reach` on each compose returns no `privileged` and no `mount:/root`; the live census after deploy shows the same; biometrics samples, a disk-health snapshot and a power-guard dry run still work.

## Proposed schema / API changes

- Schemas: `DockerDoorCallV1` (time, method, path, target, exec_cmd, exec_user, decision, reason, caller, claimed_turn); `HostReachCensusV1` (run_at, container, service, reason, registry_status); `DoorFaultV1` (failed_writes, since). Registered in `orion/schemas/registry.py`.
- Bus channels: `orion:record:docker_call`, `orion:record:host_reach_census`, `orion:record:door_fault` in `orion/bus/channels.yaml`.
- Tables (additive, `-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer`, inside the auto-apply allowlist): `orion_docker_call`, `orion_turn_step`, `orion_host_reach_census`, `orion_project`. Each gets a named `orion_readonly` grant file, so the blind gate stays green.
- Integration: the record channels are audit, not experience. `exempt_channels` entries with reasons in `config/integration/organs.yaml`. Projects emit through `TemporalSourceKind.project_step` (no exemption).
- Env: governor `DOCKER_HOST` (compose), remove `ORION_DOCKER_DOOR_CANARY_WINDOWS` and `ORION_DOCKER_DOOR_URL`; door `DOCKER_DOOR_NO_EXEC`, `DOCKER_DOOR_STEP_CHANNEL`, `ORION_BUS_URL` (app-net redis URL; the dual-home means no Tailscale hand-set is required for the door); Hub: remove `HUB_AGENT_CLAUDE_BIN`.
- Door HTTP: `GET /_door/health` (answered locally; reports write faults, `append_only`, and after A2 `bus`).
- CLI: `dig record`, `dig project open|list|close`.
- Registry: `config/integration/host_reach.yaml`.

## Files likely to touch

- A: `services/orion-harness-governor/{docker-compose.yml,Dockerfile,.env_example}`; `orion/fcc/sandbox_sync.py` and its Hub call in `websocket_handler.py`, `services/orion-hub/docker-compose.yml` (sandbox mount); Hub rebuild and service-logs routes (caller check); `orion/sky_trail/db.py` and governor-run `docker exec` sql-db callers; `orion/fcc/fcc_claude_mcp.template.json` (only if the MCP removal has not landed); delete `orion/harness/docker_door_canary.py` and its tests; `orion/harness/fcc_motor.py`, `orion/harness/fcc_warm_pool.py` (per-turn `DOCKER_CONFIG`); `services/orion-docker-door/app/{door.py,record_steps.py,tripwires.py,census.py}`, its compose, Dockerfile, `.env_example`, README, tests; `orion/evals/model_replay/sandbox.py` (`ReadOnlyPsql` over TCP); `orion/dig/__main__.py` + `orion/dig/record.py`; `orion/schemas/docker_door.py`, registry, channels; `services/orion-sql-writer/app/models/`; `services/orion-sql-db/manual_migration_orion_record_v1.sql`; grant file under `scripts/sql/`; `scripts/rebuild_affected_services.py` (door before governor).
- B: `orion/dig/project.py`, `orion/prime/intention_sources/project_step.py`, `services/orion-durable-runs/app/temporal_self_sources.py`, `config/integration/organs.yaml`, migration.
- C: `services/orion-hub/scripts/fcc_claude_bridge.py` and its callers in `api_routes.py`, `websocket_handler.py`, `turn_cancel.py`; `config/integration/cortex_routing.yaml`; Hub `.env_example`.
- D2: `scripts/check_host_reach.py`, `config/integration/host_reach.yaml`, `services/orion-docker-door/app/compose_reach.py`, `services/orion-recall/tests/test_compose_code_mount_read_only.py`, `.github/workflows/orion-static-gates.yml`, `Makefile`, `tests/test_check_host_reach.py`, plus `:ro` fixes in the compose files with writable code binds.
- D3: door `census.py`, Hub panel template + JS + route.

## Non-goals

- Taking root away from Orion inside the governor.
- Orion creating, starting or stopping containers. Later, if ever.
- Removing the Hub's socket or host network.
- **Moving the governor off `app-net`.** It stays dual-homed with `orion-door-net` after A1: it needs the bus, TCP to sql-db, and camera frames. `host_reach` / D2 / D3 only judge mounts, namespaces, devices, and capabilities — not "can this container dial another service's HTTP". A turn that reaches a privileged organ over the network (Hub API, cortex-exec skills) is watched under issue #4359, not closed by the wall.
- Changing organs that legitimately manage containers (mesh guardian, cortex-exec skills, retro runner, the GPU lane controller). D2 lists them; D3 shows them.
- A separate container per project.
- Redacting env in inspect answers (see question 3).
- Sending the record off athena.
- Designing D1 here.

**`host.docker.internal` after A1.** A1 audits what the governor itself calls on that name. If the audit finds the governor process needs nothing, `extra_hosts` may still stay for the model-proxy URL (`HARNESS_FCC_SERVER_URL` defaults to `http://host.docker.internal:8082` today). If it is dropped, a turn that names `host.docker.internal` gets a clear DNS failure (`Name or service not known`), never an empty HTTP body.

## Acceptance checks

Each live check is read from the record with `python3 services/orion-docker-door/app/report.py --since ... --until ...` or `dig record`, and appears as a pair: the call before the change and after.

A (wall, record, reads, tripwires):

1. In the governor, `test -S /var/run/docker.sock` is false, and `git grep docker_door_canary` is empty on main.
2. `docker ps`, `docker logs orion-athena-thought --tail 5`, `docker exec orion-athena-thought python -c "print(1)"` work from a turn. `docker restart orion-athena-thought` is refused, and its row carries the turn's id in `claimed_turn`.
3. `docker exec orion-athena-sql-db psql -U postgres -c 'select 1'` is refused (a `refuse` row). This removes the passwordless route only. Issue #4201 stays open until D1, because superuser DSNs in other containers' env still work over TCP. `dig portrait` still works.
3a. **Whole-surface dig before/after.** Every SQL statement dig actually runs is executed once over today's exec path and once over TCP as `orion_readonly`, and the two result sets are diffed. A mismatch or a silent empty result fails the check. Live evals that pass a non-`orion_readonly` role fail with an error when the DSN user differs; they do not return "no rows".
3b. A test plants a `core.fsmonitor` command in the sandbox's `.git/config`; the Hub runs no git there, and `touch /root/.fcc/x` fails in the governor.
4. No harness turn starts a container: the template names no `docker run`, and `gh pr list` works from a turn after the swap.
5. One live turn's steps are in `steps-*.jsonl` and `orion_turn_step` with its correlation id.
6. From a turn, `dig record --refused` lists that day's refusals; `touch /mnt/orion-record/x` fails. On the host, `lsattr` shows `a` on today's file and on at least one archived `.gz` (the record is on ext4, which keeps the flag; the door reads the flag back after setting it). `/_door/health` reports `append_only=true` for today. In a turn, truncate, rename, delete and `chattr -a` on today's file all fail.
7. A forced refused call produces one Juniper notice. A test with a failing record writer shows the refusal sent and `/_door/health` reporting the fault. A forced bus-down shows `bus=down` on health and trips the dead-man, not silence.
8. `docker network inspect orion-door-net` lists the door and the governor. The door's inspect also lists `app-net`.

B: `dig project open` refuses in a test with a socket present. Live: Orion opens a project; one step runs as a governor turn in its folder and closes `produced=1` with a commit, or `produced=0` with "no lasting trace"; the step has a `temporal_self_event` row.

C: a curiosity turn started by the Hub runs in the governor (its steps in the record with the Hub's correlation id); no `claude` process appears in `orion-athena-hub` during it; the D2 rule 3 test fails on a fixture that adds a spawn back.

D2: the gate is green on main with the seed; a fixture compose with a new `privileged: true` service fails it; a fixture with a writable `/mnt/scripts` bind fails it; adding a superuser DSN to a 25th `.env_example` fails it.

D3: the Hub panel shows the hourly census; a container started by hand with `--privileged` (in a test, against a fake daemon) turns the panel red.

Arc done (from the handoff): no Orion shell in the governor or the Hub has the real socket; every Docker call and step is in the record with a turn id and Orion reads it; Orion cannot reach the Postgres superuser through any allowed path (issue #4201 and issue #3680 closed with a refused `psql -U postgres` row and D1 live); one project step has run; the CI gate is live and every refused container is fixed or decided; services run on their own roles.

## Recommended next patch

**Patch A1+A3 (one PR): the wall and the window.** Remove the governor's socket, sandbox git sync into the governor, `.fcc` read-only, Hub container-changing routes refuse Docker-network callers, no `docker run` MCP left in the template, delete the canary switch, door network, refuse exec into sql-db with dig on TCP, read-only record mount and `dig record`. Before the deploy: tell Juniper exactly what deploys (door, governor, Hub) and wait for her OK.

**In parallel: patch D2,** the CI host-reach gate with its seeded registry and the easy `:ro` fixes.

Then A2+A4 (steps, turn id, mirror, tripwires), D3, B, C. D1's own spec starts in parallel with A1.
