# orion-docker-door

A filtering proxy in front of the Docker socket for Orion's turns.
Design: `docs/superpowers/specs/2026-11-24-orion-safe-autonomy-in-place-design.md`.

## What it does

- **Passes looking:** every `GET`/`HEAD` (`docker ps`, `logs`, `inspect`, `stats`, `info`, `events`).
  Copying files out (`docker cp` from a container, `docker export`) reads through binds, so it is
  checked like an exec. `docker save` (`/images/get`) is refused.
- **Passes exec** (`docker exec`), unless the target container leads back to the host:
  - privileged; host PID, network, IPC, user, UTS or cgroup namespace; or a `container:<x>`
    namespace where x leads back to the host;
  - added capabilities, devices, device cgroup rules, or an `unconfined` security option;
  - a runtime socket (`docker.sock`, `containerd.sock`, any `*.sock` under `/run` or `/var/run`),
    or any other bind under `/run`/`/var/run` except `/run/orion-audio` and `/run/orion-sensors`;
  - a bind of `/`, or of anything under `/proc`, `/sys`, `/dev`, `/etc`, `/root`, or Docker's data
    root (read from the daemon; `/mnt/docker` here) other than named volumes;
  - a **writable** bind under `/mnt/scripts`, `/home`, `/usr`, `/var`, `/opt`, `/boot`, `/srv`,
    `/lib*`, `/bin`, `/sbin` or the record folder (code the host runs, or the record itself);
  - a local volume made with `o=bind` counts as a bind of its `device`.

  The door inspects the target live on every exec, so there is no list to keep. An exec that asks
  for `privileged` (any letter case, as Docker reads it) is refused too.
- **Refuses changing containers:** every other `POST`/`PUT`/`DELETE` (run, create, start, stop,
  restart, rm, build, pull, compose up, prune, ...) and every attach. The CLI prints
  "Orion's Docker door: changing containers is off".
- **Refuses callers** other than `DOCKER_DOOR_ALLOWED_CALLERS` (default: the harness governor and durable-runs).
- **Look-only callers** (`DOCKER_DOOR_LOOK_ONLY_CALLERS`, default: durable-runs) may `GET`/`HEAD` `/info` and `/containers/json` and nothing else, so the body-lens ticker can see `docker ps` without inspect, logs, or exec. If a look-only name cannot be resolved, other looks are refused with reason `look_only_unresolved`, except for a caller the allow list already resolved to a name that is not look-only, such as the harness governor. The ticker also refuses to read docker unless the running door answers inspect with that look-only refusal, so an old door image is not used even if durable-runs is already on the allow list. That proof inspects `/containers/orion-body-lens-look-only-probe/json`; the door records the refusal as `look_only_probe`, not as a stranger probing inspect.
- **Caller name.** The host JSONL keeps `caller_ip` and, when the door resolved the address, `caller_name`. The Postgres mirror `orion_docker_call.caller` stores that name when known, otherwise the IP.
- **Refuses exec into named containers** (`DOCKER_DOOR_NO_EXEC`, default `orion-athena-sql-db`), whatever else they look like.
- **Records every request** to `/mnt/storage-warm/orion-record/docker-YYYY-MM-DD.jsonl` on the
  host (time, caller, method, path, container, exec command and user, decision, reason). Orion's
  turns cannot exec into this container (it holds the socket), so they cannot change the record.

Strict by design (code review, 2026-11-24): the door reads the whole request before it decides,
and refuses (400) anything it cannot read exactly: a bare LF or stray CR in the head, folded
headers, any version but HTTP/1.0 and 1.1, `Transfer-Encoding`, `Expect`, a missing or bad
`Content-Length` on an exec create, a body over 1 MB, an encoded or dotted path. It forwards
exactly that one request, always with `Connection: close`. Later bytes from the client reach the
daemon only after a non-detached exec start, where Docker has already turned the connection into
that exec's stdin. Slow or broken clients are dropped by read timeouts. If the record cannot be
written, nothing passes (503).

## The wall (patch A1+A3, spec `docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`)

The governor has no Docker socket. Its container env sets `DOCKER_HOST=tcp://orion-athena-docker-door:2375`,
so every docker call from Orion's turns goes through the door. There is no canary window and no
fallback to the socket.

- **Dual-home network.** The door joins `orion-door-net` with the governor for Docker API traffic
  (issue #3980) and stays on `app-net` for the bus (A2 steps, A4 notices, D3 census). This compose
  file creates `orion-door-net`; the governor joins it as external. So the door deploys first.
  `host_reach` ignores `LINUX_IMMUTABLE`, so the door is registered for its socket, not for sealing
  the record.
- **No exec into sql-db.** `DOCKER_DOOR_NO_EXEC=orion-athena-sql-db` refuses every exec (create and
  start) and every copy-out into that container, with reason `no_exec`. sql-db trusts local
  logins, so an exec there was the Postgres superuser with no password. dig reads Postgres over TCP
  as `orion_readonly` instead (`ReadOnlyPsql` with `ORION_MESH_EDGE_PG_DSN`).
- **Append-only record.** The door sets the kernel append-only flag (`chattr +a`) on each day's
  record file the first time it writes it, and on older files at start. It holds one capability for
  that, `LINUX_IMMUTABLE`. A flagged file can be appended to, but not truncated, rewritten, renamed
  or deleted, even by root, until a process with that capability clears the flag. A failed flag
  is logged as `DOCKER_DOOR append_only_failed`; the write still happens.
- **Orion reads it.** The governor mounts the record folder read-only at `/mnt/orion-record`.
  `python -P -m orion.dig record [--day D] [--turn CORR] [--refused] [--steps]` prints it. Its first
  line says `wall=off` if a Docker socket exists in the container (then the record is partial).

What was refused in a window:

```bash
python3 services/orion-docker-door/app/report.py --since 2026-12-04T00:00Z --until 2026-12-05T00:00Z
```

Check the flag on the host: `lsattr /mnt/storage-warm/orion-record/` (an `a` in the flags).

## A2+A4 (record complete + tripwires)

The container runs five processes via `python3 -m app.supervise`:

1. **door** — Docker API proxy (stdlib). Records `claimed_turn` from `X-Orion-Turn`. Serves
   `GET /_door/health` (`failed_writes`, `append_only`, `bus`). Publishes
   `orion:record:docker_call` and `orion:record:door_fault` when `ORION_BUS_URL` is set.
2. **record_steps** — subscribes to `orion:harness:run:step`, appends `steps-YYYY-MM-DD.jsonl`.
3. **tripwires** — minute scan; never blocks. Each alarm is a card in Hub's Pending
   Attention panel. `DOCKER_DOOR_TRIPWIRE_NOTIFY_RULES` picks the rules (`all` = every
   rule). The first hit of a rule sends at once. Repeats share one card after an hour
   (6 h for `refused` and `env_leak_exec`, 24 h for `unknown_turn` and
   `no_header_while_turn`). A card names the container, turn and call id, never the
   command: look the call up in the record. The queue (`.tripwire_cards.json`) and the
   last line read (`.tripwire_cursor.json`) survive a restart. After a longer stop the checker
   finishes every day it missed; with no cursor it reads today from the first line. A card says
   when its first and last hit happened, and the log line `tripwire_card_sent` has the
   `attention_id` of its row in `notify_requests`. A failed send is retried
   every minute; notify answering 200 is taken as sent, even if its own save fails later. D3 adds `census_failed` /
   `census_stale` / `census_missing_rose` (alias `census`) reading `.census_status.json`.
4. **retention** — after 90 days, gzip `docker-` / `steps-` / `census-` day files in place
   and keep append-only on the `.gz`.
5. **census** (D3) — hourly `host_reach` over every running container; appends
   `census-YYYY-MM-DD.jsonl` and publishes `orion:record:host_reach_census`. A daemon
   or inspect failure writes `census_failed` (Hub goes red/stale, never calm).
   Census talks to the daemon socket from inside the door (same process tree as the
   wall) via `docker_http_json`; those inspects are the census record, not
   `orion_docker_call` rows (caller turns still go through the HTTP wall + call record).

Redis + PyYAML are required for side processes (`requirements.txt`). Compose mounts
`config/integration/host_reach.yaml` read-only into the census path so a decided entry
lands on the next hourly cycle without rebuilding; the image still bakes a copy as
fallback when the bind is absent.

## Run

Deploy order for D3: apply the census migration + `orion_readonly` grant first, then
`orion-sql-writer`, then the door, then Hub. `safe_docker_build.sh` refuses sql-writer
`up` while the migration tagged `ORION-MIGRATION-REQUIRED-BY: orion-sql-writer` is
unapplied. Host JSONL still records if the table is late; sql-writer logs the write
failure and keeps a `bus_fallback_log` / retry until age, then dead-letters.

`scripts/safe_docker_build.sh orion-docker-door up -d --build` (from the clean primary main
checkout; door before governor so `orion-door-net` exists).

## Tests

`python3 -m pytest services/orion-docker-door/tests -q`
