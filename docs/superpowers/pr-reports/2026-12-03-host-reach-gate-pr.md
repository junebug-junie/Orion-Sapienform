# Host-reach gate (D2) and cut privileged + /root key mount (D4)

## Summary

- A new CI gate, `scripts/check_host_reach.py`, runs Orion's Docker door rule (`host_reach()` in `services/orion-docker-door/app/door.py`) on every service in every `services/*/docker-compose*.yml`. A container that can reach the host (Docker socket, privileged, host network, devices, a host system path, a writable code bind) fails CI unless `config/integration/host_reach.yaml` lists it with a reason.
- The compose-to-inspect converter moved out of the recall test into `services/orion-docker-door/app/compose_reach.py`. The recall test now imports it.
- No compose file is `privileged` any more. cortex-exec's disk health skill reads a snapshot that a host timer writes. Biometrics uses `gpus: all` and its existing read-only `/proc` and `/sys` binds.
- Power-guard's shutdown key moved out of `/root/.ssh` to its own host file, `/etc/orion/power-guard/ssh_key`, mounted read-only. A missing file now fails `up`.
- Writable code binds made read-only: dream `sql`, frame-router `app` and `orion`, biometrics `orion/sensors`.

## Outcome moved

Before: a new socket, `privileged` or writable code bind failed nothing until someone ran a census by hand. After: it fails CI. The gate's seed shows 30 of 136 compose services reach the host; all are listed with a reason; 0 are privileged; 0 mount `/root`.

## Current architecture

- The door judges a running container with `host_reach(inspect)`. Nothing judged compose files except one recall test (PR #4169).
- cortex-exec x4 ran `privileged: true` only so `smartctl`/`nvme` could open block devices for `skills.storage.disk_health_snapshot.v1`.
- Biometrics ran `privileged: true` "for raw hardware access".
- Power-guard mounted `/root/.ssh/powerguard_shutdown`.
- The gate pattern to copy was `scripts/check_cortex_routing.py` + `config/integration/cortex_routing.yaml`.

## Architecture touched

- New gate: `scripts/check_host_reach.py`, `config/integration/host_reach.yaml`, wired into `.github/workflows/orion-static-gates.yml` and `make check-host-reach`.
- How the gate reads a compose service: variables resolve from the root `.env_example`, then the service's `.env_example`, then the compose default. Values inside an `.env_example` interpolate too. A variable with no value, a bind it cannot parse, `secrets:`/`configs:`, `service:`/`container:` namespaces and `driver_opts` bind volumes fail loudly. Same-file `extends`, `!override` and `!reset` are read as compose reads them.
- Reasons are the door's, with two additions, so that a change is a new reason and not a match for an old entry. A mount reason on a writable bind ends in `:rw`. `devices:` names the host device paths.
- Rules, each fails CI: (1) a reason with no entry; (2) a stale entry; (3) a socket-mounting service whose code (its own `.py` files plus the `orion/` modules they import, followed import by import) starts `claude`, with no `claude_with_socket` entry; (4) more `.env_example` files with a Postgres superuser DSN than `superuser_dsn_ceiling.count` (24, re-counted today; a raise needs a new ref and date); (5) a new entry since the merge base that is not `decided`. A tracked compose file outside the glob also fails.
- Seed: three entries are `decided`, the ones Juniper decided in the spec (PR #4360): Hub host network, Hub socket, the door's socket. Rule 3 has two exceptions. The Hub's is `decided` until swing C. The governor's is `unreviewed`, because patch A1 removes its socket. Everything else is `unreviewed`.
- Disk health: `scripts/ops/orion_disk_health_snapshot.py` (host, root, stdlib) and `deploy/systemd/orion-disk-health-snapshot.{service,timer}` (every 30 min). The timer runs a root-owned copy in `/usr/local/libexec/orion`, with systemd hardening. cortex-exec reads `/hostfs/disk_health/<node>.json` (new `app/disk_health.py`).

D4 choice for cortex-exec (the spec asked which): **host timer, not retire.** Retiring the skill would touch the skill manifest, the capability bridge, the supervisor, the mesh-ops round and the Hub catalogue, and it would lose disk health. The timer is one small script plus one bind. Normalization stays in cortex-exec.

## Files changed

- `scripts/check_host_reach.py`, `config/integration/host_reach.yaml`, `tests/test_check_host_reach.py`: the gate, its seed, and 25 tests.
- `services/orion-docker-door/app/compose_reach.py`: the converter, moved and hardened.
- `services/orion-recall/tests/test_compose_code_mount_read_only.py`: imports the converter.
- `.github/workflows/orion-static-gates.yml`, `Makefile`: wiring.
- `services/orion-cortex-exec/{docker-compose.yml,Dockerfile,.env_example,README.md}`, `app/{settings.py,verb_adapters.py,disk_health.py}`, `tests/test_disk_health_host_snapshot.py`: no `privileged`; the skill reads the snapshot. `smartmontools` and `nvme-cli` are removed from the image.
- `scripts/ops/orion_disk_health_snapshot.py`, `deploy/systemd/orion-disk-health-snapshot.{service,timer}`, `tests/test_orion_disk_health_snapshot.py`: the host half.
- `services/orion-biometrics/docker-compose.yml`: no `privileged`; `gpus: all`; `orion/sensors` is `:ro`.
- `services/orion-power-guard/{docker-compose.yml,.env_example,README.md,app/main.py}`, `tests/test_shutdown_key_mount.py`: key path; boot check.
- `services/orion-dream/docker-compose.yml`, `services/orion-vision-frame-router/docker-compose.yml`: `:ro` code binds.
- `services/orion-retro/.env_example`: real path values, so the gate can judge retro's binds. They are athena's layout.
- `services/orion-actions/README.md`: env knob list.

## Schema / bus / API changes

- Added: none on the bus. A skill result can now have `available=false` with reason `disk_health_snapshot_missing`, `_unreadable` or `_empty`, plus `stale`, `snapshot_age_sec` and `source`.
- Removed: none.
- Renamed: none.
- Behavior changed: the disk health skill reads a file instead of running probes. An NVMe disk now keeps smartctl's verdict. The old `item.update()` overwrote it with `unknown`, so an NVMe disk could never read healthy. Mesh-ops rounds used to label athena's local disks with every node's name. Now they answer "missing" for nodes with no snapshot.
- Compatibility notes: `executor.py` and `capability_bridge.py` already map `available=false` + `reason`.

## Env/config changes

- Added keys: cortex-exec `ORION_HOST_DISK_HEALTH_DIR`, `DISK_HEALTH_SNAPSHOT_MAX_AGE_SEC` (plus compose-only `DISK_HEALTH_SNAPSHOT_DIR`); power-guard `POWER_GUARD_SSH_KEY_HOST_PATH`.
- Removed keys: cortex-exec `ORION_ACTIONS_SMARTCTL_PATH`, `ORION_ACTIONS_NVME_PATH`.
- Renamed keys: none.
- `.env_example` updated: cortex-exec, power-guard, retro (values only).
- local `.env` synced: `sync_local_env_from_example.py --all-keys orion-cortex-exec orion-power-guard orion-retro`; `--check` ok for this HEAD.
- skipped keys requiring operator action: none.

## Tests run

```text
tests/test_check_host_reach.py tests/test_orion_disk_health_snapshot.py   29 passed
services/orion-cortex-exec: test_disk_health_host_snapshot.py + test_skill_verbs.py   54 passed
services/orion-cortex-exec: concurrency workflow tests   4 passed
services/orion-cortex-exec full dir: 14 collection errors, the same 14 as main ("Verb already registered"), none new
services/orion-power-guard/tests   16 passed
services/orion-recall/tests/test_compose_code_mount_read_only.py   14 passed, 1 skipped (live check)
services/orion-docker-door/tests   141 passed
tests/retro + services/orion-retro/tests   283 passed
services/orion-biometrics/tests   193 passed, 2 failed (same 2 fail on main)
Every step of .github/workflows/orion-static-gates.yml (except npm/jsdom): all OK
python3 scripts/check_host_reach.py --require-base   ok (136 services, 30 reach the host, all registered; 24 DSN files)
```

## Evals run

```text
No eval harness: this is a CI gate. Its tests are fixtures that must fail: a new privileged service,
a writable /mnt/scripts bind, a dropped :ro on /sys, an added /dev/mem, a socket plus a claude spawn,
a 25th DSN file, a new unreviewed entry. The seed test asserts D4 (no privileged, no /root mount).
```

## Docker/build/smoke checks

```text
Not run. No deploy (task rule). Live: read-only docker inspect of the running cortex-exec x4,
biometrics, power-guard, retro, dream and frame-router mounts matched the compose files.
UNVERIFIED live: biometrics readings without privileged (issue #4401); disk health snapshot (issue #4400);
power-guard key restriction (issue #4402).
```

## Review findings fixed

An independent review subagent read the diff. Fixed:

- Finding: `mount:/sys` reads the same for `:ro` and writable binds, so dropping `:ro` matched the old entry.
  - Fix: a writable mount reason ends in `:rw`.
  - Evidence: `test_dropping_ro_on_a_host_path_is_a_new_reason`.
- Finding: `devices` hid which devices, so adding `/dev/mem` matched the old entry.
  - Fix: `devices:<host paths>`, resolved from `.env_example`.
  - Evidence: `test_adding_a_device_is_a_new_reason`, `test_device_paths_resolve_from_env_example`.
- Finding: a root timer running a script in the agent-writable checkout is a user-to-root path.
  - Fix: the timer runs a root-owned copy in `/usr/local/libexec/orion` (`python3 -I`), with `ProtectSystem=strict`, `NoNewPrivileges` and one `ReadWritePaths`.
  - Evidence: `deploy/systemd/orion-disk-health-snapshot.service`.
- Finding: the README install section was missing.
  - Fix: added "Disk health snapshot (host timer)" to the cortex-exec README.
- Finding: a missing power-guard key becomes an empty directory.
  - Fix: long-form bind with `create_host_path: false` (`up` fails), plus a boot log.
  - Evidence: `test_compose_mounts_the_key_outside_root_read_only`, `test_missing_key_file_is_reported_when_armed`.
- Finding: the DSN ceiling could be raised with the old decision.
  - Fix: a raise needs a new ref and a later `decided_on`. A lower count is a note, so two removals cannot turn main red.
- Finding: the DSN match was one literal.
  - Fix: a regex covers `postgres://` and `+driver` forms. The count is still 24.
- Finding: compose features were skipped silently, and `"false"` read as privileged.
  - Fix: those features raise; `privileged` parses as a boolean after interpolation; compose files outside the glob fail.
- Finding: empty smartctl output and missing wanted devices.
  - Fix: `smartctl_no_output`, `device_not_in_snapshot`, `disk_health_snapshot_empty`.

Deferred, as issues: the rule-3 detector misses non-Python spawns (issue #4403); `check_service_env_compose_parity.py` crashes on `!override` (issue #4405).

## Restart required

Nothing deploys from this PR (task rule). After merge, in this order:

```bash
# 1. power-guard key (athena and circe), before the power-guard redeploy:
sudo install -D -m 0400 -o root -g root /root/.ssh/powerguard_shutdown /etc/orion/power-guard/ssh_key
# 2. disk health timer (athena), before the cortex-exec redeploy: the one line in
#    services/orion-cortex-exec/README.md "Disk health snapshot (host timer)"
# 3. then rebuild/redeploy from the primary main checkout through scripts/safe_docker_build.sh:
#    orion-power-guard, orion-cortex-exec (4 lanes), orion-biometrics, orion-dream, orion-vision-frame-router
```

## Risks / concerns

- Severity: medium. Concern: biometrics without privileged is UNVERIFIED live. AppArmor now applies. Mitigation: issue #4401 lists the readings to check; the revert is one line.
- Severity: medium. Concern: the power-guard key may not be limited with `command=`. The README's SSH test only works on an unrestricted key. UNVERIFIED. The door refusing exec into power-guard is not enough: cortex-exec, the Hub, mesh-guardian, and the door hold the real socket and can exec in directly. Deleting the old `/root/.ssh/powerguard_shutdown` and rotating the key wait on Juniper. Issue #4402 tracks all three.
- Severity: low. Concern: the disk health skill answers "missing" until the timer is installed. Mitigation: install first (issue #4400).
- Severity: low. Concern: patch A1 (branch feat/docker-door-wall) must delete the governor's socket entry and its `claude_with_socket` entry. The stale rule fails A1's CI until it does, which is intended. Both branches touch this YAML, so A1 may need a rebase.
- Severity: low. Concern: the gate judges the `.env_example` values, not each host's live `.env`. Live drift is the job of D3 (the live census).
- Issues opened: issue #4400, issue #4401, issue #4402, issue #4403, issue #4404, issue #4405, issue #4412 (containers with no tracked compose), issue #4413 (nvidia toolkit, verify live). Closed: none.

## Orion's first review

Answered on the PR thread. Fixes in this branch:

- The shutdown-key check looks at the key file, not at the command text.
- `unreviewed_ceiling.count` is 67 and only goes down.
- Seeding is allowed only while `origin/main` has no registry.
- `config/integration/host_reach_vectors.yaml` pins the door's holes, including the Docker data root and a read-only memory bind.
- Read-only binds of Orion memory folders (`data:`) and of `/mnt/docker` (`docker_root:`) are now registry reasons.
- The mesh round says `disk_health_not_collected_on_this_node` for another node with no file here, and lists that in `partial_failures`. A missing file also lists `other_snapshots`.
- The disk-health unit sets `NODE_NAME=athena`. The reader refuses a snapshot whose schema is not `orion.disk_health_raw.v1`.
- Biometrics sets `cpu_power_scope` to `host_rapl` or `absent`. A blocked `/sys` does not publish `cpu_package_watts: 0`.

`decided_by: Juniper` stays a claim in the file. CI cannot see who decided. The tie is review on the PR plus Juniper merging.

Orion's second review: the power-guard `why` no longer says the door stops an exec from reading the key. It names the real limit, `command=` in root's authorized_keys, which is UNVERIFIED (issue #4402). Juniper said this pull request may merge without waiting on the key rotation.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4406 (PR #4406)

🤖 Generated with [Claude Code](https://claude.com/claude-code)
