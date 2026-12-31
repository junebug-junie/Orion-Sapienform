# Hermes body Uno flash evidence — firmware v1.2

**Status for Orion:** this is an **in-repo operator evidence note**, not a bus event and not a temporal/body ledger row. Until Phase 2 ships a readable body-state producer, treat the live flash as **UNVERIFIED from Orion’s seat** even though the host boot line was observed.

| Field | Value |
|---|---|
| Host | `hermes` (Tailscale `100.124.50.72`) |
| Device | `/dev/ttyUSB0` |
| Sketch | `firmware/orion-body-uno/orion_body_uno_rc_pi_v1.ino` |
| Tool | `/home/hermes/bin/arduino-cli` upload `--fqbn arduino:avr:uno` |
| When (UTC) | 2026-12-06 (session reflash after Juniper accepted contract recs) |
| Observed boot | `boot orion-body-uno v1.2` |
| Observed telemetry sample | `mode=stop steer=0 throttle=0 left=0 right=0` (repeated) |

## What was **not** done in that verification

- No `m` / `stop` drive on v1.2 (boot banner + idle telemetry only).
- No TX-off + live `m` + Pi killed mid-TTL.
- Wheels on-floor vs lifted: not recorded for v1.2.

## Provenance

Copied from Athena worktree to `~/orion-body-uno/orion_body_uno_rc_pi_v1/` on Hermes, compiled, uploaded, then a short serial read captured the boot line. Operator transcript lives in the coding session that produced PR #4447; this file is the durable in-repo pointer.
