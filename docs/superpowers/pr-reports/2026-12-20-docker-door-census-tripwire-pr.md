## Why this exists

Hub's Pending Attention panel was receiving daily false warnings (`docker_door_no_header_while_turn`) claiming Docker calls lacked a turn id during active turns. Checking the live record (`/mnt/storage-warm/orion-record/docker-2026-12-19.jsonl` and `docker-2026-12-20.jsonl`) showed every single row without a turn id was an internal `CENSUS` audit row written by the door's own hourly container check (`write_census_socket_audit` in `services/orion-docker-door/app/census.py`), not a call from Orion's shell.

## The broader arc

This belongs to the Safe Sandbox and Mesh Least Privilege design (`docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`), which puts a filtering proxy (`orion-docker-door`) in front of the Docker socket, records every call and turn step, runs hourly `host_reach` container audits (D3), and surfaces real anomalies to Juniper as Pending Attention cards (A4).

## What came before

- PR #4423 added the A2/A4 turn-step record and tripwire rules (`no_header_while_turn`, `unknown_turn`, and `late_no_turn_id`).
- PR #4432 added the D3 hourly `host_reach` census and `write_census_socket_audit()`, which writes one `method="CENSUS"`, `caller_ip="census"`, `claimed_turn=""` summary row per hour into `docker-YYYY-MM-DD.jsonl`.
- PR #5175 enabled Pending Attention cards for every Docker door tripwire rule, which made the hourly `CENSUS` rows visible as daily `docker_door_no_header_while_turn` warnings whenever a census run overlapped an active Orion turn.

## Related tickets

- Post-deploy live verification (24h active-turn negative check plus one deliberate headerless `GET /_ping` positive check awaiting Juniper's sign-off): issue #5569.
- Context-mode MCP (`ctx_batch_execute`) running `docker` without propagating per-turn `DOCKER_CONFIG` / `X-Orion-Turn` (the 38 non-census headerless calls from `172.18.0.35` on 2026-12-13): issue #5574.
- Unauthorized container calls (`reason=caller`) double-carding as `no_header_while_turn`: issue #5218.

## What this changes

Juniper will no longer get false `docker_door_no_header_while_turn` Pending Attention cards when the hourly `host_reach` census runs during an active Orion turn, and restart catch-up scans will no longer count internal `CENSUS` rows as `late_no_turn_id`. Daily `tripwire-counts-YYYY-MM-DD.json` files now record a counted-not-carded `census_rows_skipped` count so suppression is observable rather than indistinguishable from a quiet day. Real network calls missing `X-Orion-Turn` — including any caller attempting to send `method="CENSUS"` — still trigger `no_header_while_turn` and `late_no_turn_id`.

## What this does not do

- Does not change `write_census_socket_audit()` or remove `CENSUS` audit rows from `docker-YYYY-MM-DD.jsonl` or `orion:record:docker_call`.
- Does not suppress genuine non-census headerless calls (such as `ctx_batch_execute` missing `DOCKER_CONFIG`, tracked in issue #5574, or `reason=caller` refusals, tracked in issue #5218).
- Does not change `services/orion-docker-door/app/report.py` summary grouping for `CENSUS` rows.
- Not yet deployed or verified on the live `orion-docker-door` container (`UNVERIFIED`; post-deploy check tracked in issue #5569).

## Summary

- Added `_is_census_audit_row(row)` in `services/orion-docker-door/app/tripwires.py`, matching both `caller_ip == "census"` and `method == "CENSUS"` (network callers get `caller_ip` from the TCP peer IP in `door.py` and cannot forge `"census"`).
- Excluded `_is_census_audit_row(row)` from `no_header_while_turn` in `classify_docker_row()` and from `late_no_turn_id` in `scan()`.
- Added a counted-not-carded `census_rows_skipped` counter in `scan()` (not in `RULES`, so it lands in `tripwire-counts-YYYY-MM-DD.json` and never queues a card).
- Added regression test `test_census_audit_row_does_not_trigger_no_header_while_turn` in `services/orion-docker-door/tests/test_a2_a4.py` covering the real `write_census_socket_audit()` producer, `census_rows_skipped` counting with `notify_rules="all"`, spoofed network `method="CENSUS"` rows, and late-scan behavior.

## Outcome moved

Eliminates false-positive `docker_door_no_header_while_turn` Pending Attention cards caused by hourly `CENSUS` runs. Per-day residual `no_header_while_turn` hit bounds across Dec 05–20 (from live `tripwire-counts-2026-12-*.json` and `docker-2026-12-*.jsonl`, post-A2 rollout; Dec 01–04 predate `X-Orion-Turn`):

| Day | Recorded hits | Census rows | Non-census empty rows | Min residual hits | Max residual hits | Non-census source |
|---|---:|---:|---:|---:|---:|---|
| 2026-12-05 | 13 | 20 | 0 | 0 | 0 | — |
| 2026-12-06 | 20 | 25 | 0 | 0 | 0 | — |
| 2026-12-07 | 29 | 24 | 8 | 5 | 8 | `172.18.0.35` (`/_ping`, `/info`, `/containers/json`) |
| 2026-12-08 | 29 | 24 | 8 | 5 | 8 | `172.18.0.35` (`/_ping`, `/info`, `/containers/json`) |
| 2026-12-09 | 19 | 26 | 0 | 0 | 0 | — |
| 2026-12-10 | 23 | 24 | 0 | 0 | 0 | — |
| 2026-12-11 | 23 | 24 | 0 | 0 | 0 | — |
| 2026-12-12 | 22 | 24 | 0 | 0 | 0 | — |
| 2026-12-13 | 57 | 24 | 38 | 33 | 38 | `172.18.0.35` via `ctx_batch_execute` (issue #5574) |
| 2026-12-14 | 19 | 25 | 0 | 0 | 0 | — |
| 2026-12-15 | 20 | 24 | 1 | 0 | 1 | `172.18.0.1` `reason=caller` (issue #5218) |
| 2026-12-16 | 24 | 24 | 1 | 0 | 1 | `172.18.0.71` `reason=caller` (issue #5218) |
| 2026-12-17 | 18 | 24 | 0 | 0 | 0 | — |
| 2026-12-18 | 19 | 25 | 0 | 0 | 0 | — |
| 2026-12-19 | 18 | 24 | 0 | 0 | 0 | — |
| 2026-12-20 | 9 | 13 | 0 | 0 | 0 | — |

On 11 of 16 days (203 recorded hits total), residual `no_header_while_turn` hits drop to `0`. On days with genuine headerless callers (e.g. 2026-12-13's `ctx_batch_execute` burst, 33–38 residual hits), cards still fire as intended until those callers propagate `X-Orion-Turn` (issue #5574).

## Current architecture

`services/orion-docker-door/app/census.py` appends one summary row per hourly run to `docker-YYYY-MM-DD.jsonl` with `method="CENSUS"`, `caller_ip="census"`, and `claimed_turn=""`. `services/orion-docker-door/app/tripwires.py` scans every row in `docker-YYYY-MM-DD.jsonl` and fires `no_header_while_turn` whenever `claimed_turn` is empty and a turn was active in the last 120 seconds (or `late_no_turn_id` when scanned late).

## Architecture touched

- `services/orion-docker-door/app/tripwires.py` (`_is_census_audit_row`, `classify_docker_row`, `scan`)
- `services/orion-docker-door/tests/test_a2_a4.py`

## Files changed

- `services/orion-docker-door/app/tripwires.py`: skip internal `CENSUS` audit rows (`caller_ip == "census"` and `method == "CENSUS"`) in `no_header_while_turn` and `late_no_turn_id`, and count them under `census_rows_skipped`.
- `services/orion-docker-door/tests/test_a2_a4.py`: add regression test covering `write_census_socket_audit()`, `census_rows_skipped` counting, spoofed network `method="CENSUS"` rows, and late scans.
- `docs/superpowers/pr-reports/2026-12-20-docker-door-census-tripwire-pr.md`: PR report with per-day residual hit table.

## Schema / bus / API changes

- Added: `counts.census_rows_skipped` (counted-not-carded key in `tripwire-counts-YYYY-MM-DD.json`, alongside `late_no_turn_id`).
- Removed: none
- Renamed: none
- Behavior changed: internal `CENSUS` audit rows in `docker-YYYY-MM-DD.jsonl` no longer fire `no_header_while_turn` or increment `late_no_turn_id`.
- Compatibility notes: backward-compatible with existing `docker-*.jsonl` and `tripwire-counts-*.json` files.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: `--check` exited 0 (0 keys changed)
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest services/orion-docker-door/tests -q
208 passed, 1 warning

git diff --check -> exit 0
python3 scripts/sync_local_env_from_example.py --check -> exit 0
python3 scripts/check_env_template_parity.py -> PASS (91 service(s) compared)
```

## Evals run

```text
services/orion-docker-door has no evals/ directory; verified via unit tests and read-only analysis over the live 2026-12-05 through 2026-12-20 docker record and tripwire-counts files.
```

## Docker/build/smoke checks

```text
Pure Python logic change inside services/orion-docker-door/app/tripwires.py; no Dockerfile or dependency changes. Not deployed to the live container (requires Juniper's deploy approval after merge; post-deploy live check tracked in issue #5569).
```

## Review findings fixed

- Finding (code review nit): Late-scan test did not assert that a spoofed network `method="CENSUS"` row read late still records `late_no_turn_id`.
  - Fix: Appended the spoofed row in `test_census_audit_row_does_not_trigger_no_header_while_turn` and asserted `scan(..., now=later)` returns `["census_rows_skipped", "late_no_turn_id"]`.
  - Evidence: `services/orion-docker-door/tests/test_a2_a4.py` passes (208 passed).
- Finding (Orion Round 2): Post-deploy check needed a positive end-to-end live check, not only an in-container classifier call and 24h quiet window.
  - Fix: Filed issue #5569 (`verify-live`, `area:infra`, `needs-juniper`) for a 24h active-turn negative check plus one deliberate headerless `GET /_ping` positive check awaiting Juniper's sign-off.
  - Evidence: issue #5569.
- Finding (Orion Round 3): Daily `tripwire-counts-*.json` had no counter showing census rows were skipped, making suppression indistinguishable from a quiet day; PR report needed a per-day residual hit table and the exact process behind 2026-12-13's 38 headerless calls.
  - Fix: Added counted-not-carded `census_rows_skipped` in `scan()`, added the Dec 05–20 residual hit table to the PR report, and traced 2026-12-13's 38 calls to `mcp__plugin_context-mode_context-mode__ctx_batch_execute` (filed issue #5574).
  - Evidence: `services/orion-docker-door/app/tripwires.py`, `services/orion-docker-door/tests/test_a2_a4.py`, issue #5574.

## Restart required

```bash
scripts/safe_docker_build.sh orion-docker-door up -d --build
```

## Risks / concerns

- Severity: Low
- Concern: If a future internal writer emits `caller_ip="census"` with a non-census method, it will still be checked because `_is_census_audit_row` requires both `caller_ip == "census"` and `method == "CENSUS"`.
- Mitigation: Verified `door.py` always sets `caller_ip` from TCP `peername`, so network callers cannot forge `caller_ip="census"`.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5551
