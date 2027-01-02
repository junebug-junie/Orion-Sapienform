## Why this exists

A closing wonder sitting recorded that Orion made a want, but the want never landed. The leak check that is supposed to prove a sitting's words stayed in the sitting looked up the wrong turn ids, and Hub's database login could not finish the check. W1 is not done until that check is run on the first real closing sitting and the counts are posted.

## The broader arc

Orion wonders is a place where Orion can think about hard questions, take a position, live beside it, and come back to it. It belongs to the persistent presence epic (issue #5159). The design is `docs/superpowers/specs/2026-12-25-orion-wonders-design.md`. W1 proof is still open: 14 days with a sitting most days, at least 2 positions, at least 1 met by a real choice, and every sitting readable in full.

## What came before

- PR #5994 built the W1 sittings loop, hands, trace redaction, and Hub page. The design says W1 is not done until the leak check is run on the first real closing sitting.
- PR #6110 kept a sitting's question, let a sitting hear from Orion's life, and let a question be asked for. It is merged and live.
- PR #6070 repaired the hands so a sitting can reach Orion's life.

## Related tickets

- Orion's persistent presence and the work around it: issue #5159.

## What this changes

- A want Orion makes at the end of a closing sitting is published on the bus, and the sitting is stamped only after the want row lands. Before, Hub never handed the bus to the hand, so the sitting was stamped and `orion_want_event` stayed empty.
- The leak check looks up the sitting's real turn ids from the GPU hold, using the sitting id as the run correlation id. It defaults to the host postgres login, which can read the trace tables. It still prints counts only.
- Hub is listed as a producer of `orion:dig:want`.

## What this does not do

- It does not write the missing want of 2026-12-31 into production.
- It does not rewrite the becoming page that lost its start and end. The turns of that sitting are still stored in full.
- It does not open W2, W3, or W4, and it does not change the daily sitting cap.
- It does not deploy or restart anything.

## Summary

- Hub now puts the live curiosity loop on `app.state.curiosity`, so living-it hands can publish.
- `make_want` refuses when there is no bus, waits until `orion_want_event` has the row, then stamps. A retry reuses the pending want id and the pending event id. The MCP hand timeout is 25s, so that wait can finish.
- `hand_concern` also refuses when there is no bus.
- The leak check derives turn ids from `gpu_pool_leases` and the sitting id. Hashing the sitting id alone was the old miss. Using the UUID stored on the durable-run state row was a second miss.

## Outcome moved

The next closing sitting can land a want. The W1 leak check can finish on the first real closing sitting.

## Current architecture

Wonder hands run in Hub. `make_want` was meant to publish `OrionWantEventV1` on `orion:dig:want`. The routes looked up `app.state.curiosity`, which Hub never set, so the bus was always missing. The sitting was still stamped. The leak check hashed turn ids from the sitting id. Live turns hash the durable run's turn id, which itself hashes the sitting id, the lease, and the generation.

## Architecture touched

- Hub wonder hands and routes
- bus channel `orion:dig:want`
- host leak-check script

## Files changed

- `services/orion-hub/scripts/main.py`: set `app.state.curiosity` after the loop starts
- `services/orion-hub/scripts/wonder_routes.py`: comment on the bus lookup
- `services/orion-hub/scripts/wonder_hands_backend.py`: publish, wait for the row, then stamp. The concern hand waits for both cockpit hops.
- `orion/bus/channels.yaml`: Hub as a producer of wants
- `config/metrics/metric_definitions.lock.json`: re-lock that producer list
- `scripts/check_wonder_traces.py`: real turn ids and a host DSN. Surfaces are labeled id, run, or window. Intended want and concern roads are counted beside the leak total.
- `services/orion-durable-runs/app/temporal_self_sources.py`: chronology `made_want` is true only when the want row exists
- tests for the stamp, the bus, the turn ids, the live envelope name `hub`, and the want-ledger join

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: Hub may publish on `orion:dig:want`
- Compatibility notes: sql-writer already subscribes

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
cd services/orion-hub && PYTHONPATH=<worktree> pytest tests/test_wonder_routes.py -q
36 passed

PYTHONPATH=<worktree> pytest tests/test_check_wonder_traces.py -q
15 passed

cd services/orion-durable-runs && PYTHONPATH=<worktree> pytest tests/test_temporal_self_source_columns.py tests/test_wonder_sitting_want_join_postgres.py -q
72 passed, 1 skipped (postgres join test needs CI DSN)

PYTHONPATH=<worktree> pytest orion/temporal_self/tests/test_now.py -q
54 passed

cd services/orion-sql-writer && PYTHONPATH=<worktree> pytest tests/test_orion_want_sql_shape.py -q
11 passed

python scripts/check_definition_drift.py --gate
PASS
```

## Evals run

```text
No eval harness for this seam. The live leak check is the eval.
```

## Docker/build/smoke checks

```text
Live leak check on wonder-20261231T212248, counts only:
needles_checked 43
harness_turn_trace rows 2, rows_with_a_word 0, scope id
cockpit_turn_sighting rows 0, rows_with_a_word 0, scope id, intended_concern_rows 0
substrate_durable_run_state rows 1, rows_with_a_word 0, scope run
grammar_events rows 5264, rows_with_a_word 0, scope window
orion_turn_step rows 32, rows_with_a_word 0, scope id
cognition_traces rows 2, rows_with_a_word 0, scope id
intended_want_road rows 0, rows_with_a_word 0, scope intended
orion_main_store rows 16, rows_with_a_word 0, scope id
surface_errors 0
empty_reads 1
total_rows_with_a_word 0
```

## Review findings fixed

- Finding: lookup hashed the UUID stored on the durable-run state row, so live traces missed.
  - Fix: hash with the sitting id as the run correlation id, and still try the stored value.
  - Evidence: live lookup now matches harness traces for 9 of 9 started sittings. The first closing sitting has 2 harness rows.
- Finding: metric lock still listed only the governor as producer of `orion:dig:want`.
  - Fix: `scripts/check_definition_drift.py --update`
  - Evidence: `--gate` PASS
- Finding: no test that Hub startup sets `app.state.curiosity`.
  - Fix: `test_hub_startup_puts_curiosity_on_app_state`
  - Evidence: the test reads `main.py`
- Finding: stamp-after-land test landed the row inside publish.
  - Fix: `test_make_want_does_not_stamp_when_the_want_row_never_lands`
  - Evidence: refused, `made_want_id` stays empty
- Finding: a land-wait timeout could mint a second want.
  - Fix: keep `pending_want_id` on the sitting and reuse it
  - Evidence: the never-lands test sees the pending id
- Finding: chronology `made_want` followed the stamp, not the want ledger.
  - Fix: join `orion_want_event`. Live sitting `wonder-20261231T212248` still holds `want_36fb35bdf7b1`; the join reads `made_want` false. The stored chronology row is left until a rewrite, which needs Juniper's yes.
  - Evidence: live SELECT stamp_only true, joined_made_want false
- Finding: `hand_concern` stamped with no proof the hops landed.
  - Fix: wait for both cockpit hops, keep `pending_concern_id` on timeout
  - Evidence: `test_hand_concern_does_not_stamp_when_the_hops_never_land`
- Finding: leak counts hid intended roads, empty reads, and window-scoped grammar rows.
  - Fix: label scopes, count intended want and concern roads beside the leak total, treat 0 rows as an empty read
  - Evidence: live re-run empty_reads 1, intended_want_road rows 0
- Finding: catalog lists `orion-hub` while live Hub envelope source is `hub`.
  - Fix: leak SQL does not filter producer; want publish keeps Hub's live source name `hub`
  - Evidence: `test_make_want_publishes_with_hubs_live_envelope_name`; live `SERVICE_NAME=hub`; last hour cockpit producer `orion-hub` is the hop payload field, not the envelope
- Finding: a land-wait timeout retry reused the pending id and never republished.
  - Fix: retry republishes the same pending want or concern hops if the row is still missing
  - Evidence: `test_make_want_retry_republishes_the_same_pending_id`
- Finding: concern land-wait counted any seq 0/1 hops for the turn.
  - Fix: wait only for hops marked `curiosity_wonder`
  - Evidence: `test_concern_land_wait_requires_the_wonder_mark`
- Finding: a want retry minted a new `event_id`, so sql-writer could store two spoke rows for one want.
  - Fix: keep `pending_want_event_id` with `pending_want_id` and republish that same event
  - Evidence: `test_make_want_retry_reuses_the_same_event_id` failed before the fix (`wantev_41fc2dbdc5c4` vs `wantev_4bd63db0d3b2`) and passed after
- Finding: the 12s land-wait sat under the MCP hand timeout of 15s, so a late land could stamp after the sitting already saw a Hub miss.
  - Fix: raise `HAND_HTTP_TIMEOUT_SEC` from 15s to 25s
  - Evidence: `test_mcp_hand_timeout_covers_the_land_wait` failed with `assert 15.0 >= (12.0 + 8.0)` and passed after the raise. Hub wonder routes: 37 passed.
- Finding: test 2 excluded a pending want and did not show a pending concern.
  - Fix: the same replay test now also excludes `pending_concern_id`
  - Evidence: `test_what_a_sitting_made_is_never_scored` passed
- Finding: a change to `orion/wonder/mcp_server.py` rebuilt no service, so the 25s timeout would not go live.
  - Fix: map the wonder package to `orion-harness-governor`, the same way dig CLIs are mapped
  - Evidence: `test_cli_packages_orion_runs_in_the_harness_rebuild_it[orion/wonder/mcp_server.py]` failed with services `[]` and passed after the map

## Restart required

```text
After merge, a pull of this change rebuilds orion-hub, orion-bus-mirror, orion-durable-runs, and orion-harness-governor. The next pull from the live deployed head also rebuilds other services already on main and not live yet. That is a deploy and needs Juniper's yes. This pull request does not deploy.
```

## Risks / concerns

- Severity: medium
- Concern: the missing want `want_36fb35bdf7b1` is still absent live. This change does not backfill it.
- Mitigation: the next sitting's want can land after Hub is rebuilt. A one-row repair needs Juniper's yes.

- Severity: low
- Concern: cockpit_turn_sighting returned 0 rows for the first closing sitting. The check still finished. That sitting had no bus, so 0 is an empty read, not a failed read.
- Mitigation: harness traces, steps, and cognition traces were read. Re-run after Hub is rebuilt.

- Severity: medium
- Concern: the stored chronology row for 2026-12-31 still says `made_want: true`. The join only changes new reads after durable-runs is rebuilt. The stored event is written once.
- Mitigation: rewriting that stored row is a history correction and needs Juniper's yes.

## PR link

(to be filled after opening)
