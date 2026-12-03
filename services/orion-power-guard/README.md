# orion-power-guard

Watches a UPS and, if utility power stays out too long, shuts the host down
before the battery runs dry.

Two backends (pick per host via `POWER_GUARD_UPS_BACKEND`):

- **`nis`** (athena): USB Smart-UPS → host `apcupsd` → NIS on TCP 3551
- **`snmp`** (circe): network management card (e.g. AP9631) over SNMP

Athena stays on USB/`nis`. Circe uses `snmp` against its own NMC — do not point
Circe at Athena's UPS or rewrite Athena's config.

## What it does

1. Polls the UPS every `POWER_GUARD_POLL_INTERVAL_SEC` (default 5s) for its
   status: online / on-battery, charge %, line voltage, time left.
2. Publishes `power.guard.on_battery` / `power.guard.grace_elapsed` /
   `power.guard.restored` events to the Orion bus (`orion:power:events`), so
   the rest of Orion can see a power event happen, not just infer it from a
   service going dark.
3. If the UPS stays on battery for longer than
   `POWER_GUARD_ONBATTERY_GRACE_SEC` (default 300s / 5 min), and
   `POWER_GUARD_ENABLE_SHUTDOWN=true`, it shuts the host down — and keeps
   retrying every poll cycle if an attempt fails, publishing
   `power.guard.shutdown_issued` or `power.guard.shutdown_failed` so a
   failed attempt is visible on the bus instead of silently indistinguishable
   from a successful one.
4. It also publishes a bus-native `SystemHealthV1` heartbeat
   (`orion:system:health`) so a dead power-guard container is itself
   visible, independent of the power events above.

## How it talks to the UPS

### USB / apcupsd NIS (`POWER_GUARD_UPS_BACKEND=nis`)

```text
UPS (USB) -> apcupsd (host, systemd) -> NIS protocol, TCP 3551 -> power-guard (container)
```

`apcupsd`'s NIS server is what `app/ups_nis_client.py` connects to
(`POWER_GUARD_UPS_HOST=host.docker.internal`, reached over the docker bridge
via the `extra_hosts: host.docker.internal:host-gateway` entry in
`docker-compose.yml`). Confirm it's up with `apcaccess status` on the host,
or `sudo systemctl status apcupsd`.

### Network card SNMP (`POWER_GUARD_UPS_BACKEND=snmp`)

```text
UPS NMC (ethernet) -> SNMPv1 community -> power-guard (container)
```

`app/ups_snmp_client.py` polls APC PowerNet OIDs. Set
`POWER_GUARD_UPS_HOST` to the NMC IP and `POWER_GUARD_SNMP_COMMUNITY` to the
community allowed for this host's source IP(s) in the NMC Access Control
list. On a multi-homed host, the NMC must allow the source address the
kernel actually uses toward that IP (check with `ip route get <nmc-ip>`).

### Circe operator notes (AP9631 / SRT5K)

Circe is multi-homed (`eno1` and `enp179s0`). Toward the NMC at
`192.168.1.41`, the kernel currently sources **`192.168.1.24`** — so the
NMC Access Control row that power-guard uses must allow that address (same
community string the service sets in `.env`). A row for `.22` alone is not
enough; SNMP will time out even though a bind-to-`.22` probe succeeds.

Arming order:

1. Confirm polls: `docker logs --tail 20 orion-circe-power-guard` shows
   `raw=ONLINE` (or ONBATT) via `snmp`.
2. Prove host SSH (does **not** shut down):
   ```bash
   docker exec orion-circe-power-guard sh -c \
     "ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=5 \
      -o BatchMode=yes -i /etc/powerguard/ssh_key root@host.docker.internal 'echo SSH_OK && hostname'"
   ```
3. Only then set `POWER_GUARD_ENABLE_SHUTDOWN=true` and recreate the
   container. Keep `POWER_GUARD_ONBATTERY_GRACE_SEC=300` unless you have a
   reason to diverge from Athena.

`orion-power-guard` is on Circe's mesh allowlist
(`mesh-utilities/common/include_services_circe.txt`).

## Shutdown wiring

This is the part worth reading closely if you're touching it.

**power-guard runs in a container. A local `shutdown` command inside that
container does not shut down the host** — it has no effect on the host at
all. The container mounts a dedicated, purpose-built SSH key
(`docker-compose.yml`: host `POWER_GUARD_SSH_KEY_HOST_PATH`, default
`/etc/orion/power-guard/ssh_key` -> `/etc/powerguard/ssh_key`, read-only) so it can reach out to the real host
and shut *that* down:

```text
power-guard (container) --ssh, root, key--> host.docker.internal --> shutdown -h now
```

`POWER_GUARD_SHUTDOWN_CMD` — the canonical default lives in `.env_example`
(don't hand-copy it elsewhere; nothing currently checks the two stay in sync
if one is edited):

```bash
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=5 \
  -o BatchMode=yes -i /etc/powerguard/ssh_key root@host.docker.internal \
  'shutdown -h now "Orion PowerGuard: UPS on battery beyond grace period"'
```

Requires on the host:
- `sshd` listening and reachable from the docker bridge
- `PermitRootLogin` allowing key auth for root
- The key file at `POWER_GUARD_SSH_KEY_HOST_PATH` (default
  `/etc/orion/power-guard/ssh_key`, root-owned, mode 0400). It moved out of
  `/root/.ssh` on 2026-12-03 (safe-sandbox spec D4). On a host that still has the
  old key, copy it once, before redeploying:
  `sudo install -D -m 0400 -o root -g root /root/.ssh/powerguard_shutdown /etc/orion/power-guard/ssh_key`.
  If the file is missing at deploy, Docker mounts an empty directory and the boot
  log says `power_guard_shutdown_key_missing`.
- The public half of that key in root's `authorized_keys`, ideally limited to
  the shutdown command (`command="shutdown -h now ..." ,no-pty,no-port-forwarding`).
  Note: a `command=` key also runs shutdown for the SSH test below, so with
  `command=` set, test with `ssh -v ... true` and read the auth line only on a
  host you can lose, or skip the test.
- The container running as root (`user: "0:0"` in `docker-compose.yml`) —
  the key is root-owned, mode 600

Tradeoffs baked into that default, on purpose:
- `StrictHostKeyChecking=no` / `UserKnownHostsFile=/dev/null`: this link
  never leaves the docker bridge to the same physical host, and a
  persistent `known_hosts` file has nowhere reliable to live across
  container restarts — disabling host-key pinning here is a deliberate
  tradeoff for that narrow path, not a general recommendation.
- `BatchMode=yes`: fail fast on any auth problem instead of ever risking a
  wait on an interactive prompt.
- `shutdown -h now`, not `-h +1`: immediate and uncancellable (no
  `shutdown -c` abort window). The grace timer above already buys minutes
  of margin before this ever runs; racing UPS depletion once it does is the
  whole point of the hook, so there's no second delay stacked on top.

**`POWER_GUARD_ENABLE_SHUTDOWN` defaults to `false`.** Arming a real,
unattended host shutdown is a per-deployment decision, not something a
checked-in template should turn on for you. To arm it: set
`POWER_GUARD_ENABLE_SHUTDOWN=true` in the service's `.env`, then restart the
container (`scripts/safe_docker_build.sh orion-power-guard up -d`).

### apcupsd's own failsafe (NIS / USB path only)

Independent of all of the above, `apcupsd` itself will shut the USB-attached
host down directly (no container, no bus event, `/etc/apcupsd/apccontrol` ->
`shutdown -h now`) if battery charge drops below `BATTERYLEVEL` (5%) or
remaining runtime drops below `MINUTES` (3 min) — see
`/etc/apcupsd/apcupsd.conf` on that host. It also has a flat "on battery for N
seconds regardless of charge" trigger (`TIMEOUT`), currently `0`
(disabled) — the closest native equivalent of power-guard's grace timer, but
silent: no bus event, nothing else in Orion sees it happen. power-guard's
grace timer exists to give that same kind of protection *with* visibility,
not to duplicate apcupsd's job.

## Config

See `.env_example` for the full list with defaults. The ones that matter
most:

| Key | Default | What it does |
|---|---|---|
| `POWER_GUARD_UPS_BACKEND` | `nis` | `nis` (USB/apcupsd) or `snmp` (network card). |
| `POWER_GUARD_UPS_HOST` | `host.docker.internal` | NIS host or NMC IP. |
| `POWER_GUARD_SNMP_COMMUNITY` | `public` | SNMPv1 community (snmp backend). |
| `POWER_GUARD_POLL_INTERVAL_SEC` | `5.0` | How often to poll the UPS. |
| `POWER_GUARD_ONBATTERY_GRACE_SEC` | `300.0` | How long on battery before the grace-elapsed event (and shutdown, if enabled) fires. |
| `POWER_GUARD_ENABLE_SHUTDOWN` | `false` | Arm/disarm the real host shutdown. |
| `POWER_GUARD_SHUTDOWN_CMD` | (see above) | The command run when the grace period elapses. |
| `CHANNEL_POWER_EVENTS` | `orion:power:events` | Bus channel for on_battery/grace_elapsed/restored/shutdown_issued/shutdown_failed events. |

Env parity: if you change `.env_example`, sync your local `.env`
(`python scripts/sync_local_env_from_example.py` from repo root) — see
`AGENTS.md` section 7.

## Verifying it's actually working (not just configured)

```bash
# NIS / USB path: UPS status directly from apcupsd on the host
apcaccess status

# power-guard's own poll loop -- should show raw=ONLINE/ONBATT
docker logs --tail 20 ${PROJECT}-power-guard

# Prove the shutdown path can reach the host (harmless -- does NOT shut down)
docker exec ${PROJECT}-power-guard sh -c \
  "ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=5 \
   -i /etc/powerguard/ssh_key root@host.docker.internal 'echo SSH_OK && hostname'"
```

Do not test the real `POWER_GUARD_SHUTDOWN_CMD` end-to-end against a host
you care about — it shuts the host down. Verify SSH reachability (above)
and trust the grace-timer logic via `tests/`, not a live fire.

## Known limitation, not fixed here

`POWER_GUARD_SHUTDOWN_CMD` fuses host, key path, remote user, SSH flags, and
the remote command into one opaque, hand-quoted `shell=True` string. It's the
only setting shaped like this in the repo. A future change (rotating the key
path, a second target host) means hand-editing nested quotes with nothing
catching a broken one until it fails during a real outage. Splitting it into
typed fields (host/key/user) composed with `shlex.join` would remove that,
but it's a bigger reshape than this fix's scope — flagged as a follow-up, not
done.

## Tests

```bash
pytest services/orion-power-guard/tests -q
```

No `evals/` directory — this service's output is a poll loop and a shutdown
trigger, not generated content; the gate tests above are the coverage that
applies here.
