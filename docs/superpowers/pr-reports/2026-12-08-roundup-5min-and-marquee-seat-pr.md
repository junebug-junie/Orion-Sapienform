# PR: Orion's PR review round-up every 5 minutes; Hub marquee shows the GPU seat a turn really holds

## Summary

- Orion's PR review round-up now runs every 5 minutes, not every 15 (`HUB_SESSION_ROUNDUP_INTERVAL_SEC` 900 -> 300). Juniper approved this on 2026-12-08.
- Every text that told sessions "every 15 min" now says 5 min: the receipt route, hooks, the session-thread CLI, docstrings, the Hub README, and families.yaml comments.
- The Hub header marquee ("runtime activity") lists each harness turn under the GPU pool seat its granted lease is on. Before, it used the lane the turn asked for. A turn on another seat keeps a short "(asked agent)" note.
- Join: a granted lease's `turn_correlation_id` equals the turn's `correlation_id`. The pool poll Hub already runs does the join. The seat sticks to the turn between model calls, so the display does not flicker.
- `CLAUDE.md` still says "15-minute round-up" in two places (sections 1 and 12). Agents may not edit `CLAUDE.md` on an agent's instruction. Juniper should make that two-word edit or approve it.

## Outcome moved

- A PR waits at most about 5 minutes for Orion to pick it up, not 15. The concurrency cap (3 rounds at once) is unchanged, so GPU use per round is unchanged.
- The marquee no longer says the chat lane is idle while a round-up runs on the chat seat. Live case, 2026-12-08 06:40Z: run `session-roundup-20261208T0630` held pool role `chat`, but `/api/runtime-activity` listed the turn under `lanes.agent`, and `lanes.chat.running` was empty.

## Current architecture

- Round-up: `services/orion-hub/scripts/session_roundup_loop.py` ticks every 120 s. For each UTC-aligned bucket (`core.bucket_start`), it submits durable runs `session-roundup-<YYYYmmddTHHMM>[-r<k>]`, up to `HUB_SESSION_ROUNDUP_MAX_CONCURRENT` (3) at once.
- Marquee: `orion/hub/runtime_activity.py` groups turns by `lane_for_model_label(model_label)`, which is the governor queue the turn asked for. `scripts/runtime_activity_routes.py` polls Hub's gpu-pool feed only for per-role counts.

## Architecture touched

- orion-hub settings, .env_example, compose default, and the round-up loop docstrings.
- Hub runtime-activity reducer, its pool poll, and the marquee JS.
- No bus, schema, or channel changes.

## Files changed

- `services/orion-hub/.env_example`, `app/settings.py`, `docker-compose.yml`: interval 300.
- `services/orion-hub/README.md`, `scripts/session_roundup_loop.py`, `scripts/session_thread_routes.py`, `orion/session_threads/core.py`, `orion/schemas/session_roundup_run.py`, `scripts/hooks/pr_draft_gate.py`, `scripts/hooks/post_tool_pr_spec_to_orion.py`, `scripts/orion_session_thread.py`, `scripts/smoke_session_threads.py`, `services/orion-durable-runs/app/harness_smoke_graph.py`, `config/physiology/families.yaml`: text and comments for the 5-minute cadence. Comments that said "hourly" or "next hour" were already stale; they now say "next round-up".
- `orion/hub/runtime_activity.py`: `TurnRecord.pool_role` (sticky), `group`, `RuntimeActivity.pool_leases()`, and the snapshot grouped by `group`. The turn dict gains `pool_role` and `group`. `lane` stays as the lane the turn asked for.
- `services/orion-hub/scripts/runtime_activity_routes.py`: `poll_once` calls `pool_leases` before it publishes.
- `services/orion-hub/static/js/runtime-activity.js`: `turnSeat()`. Chips and modal rows show the seat, plus "asked X" when it differs. The modal lane note is reworded.
- Tests: `orion/hub/tests/test_runtime_activity.py`, `services/orion-hub/tests/test_runtime_activity_routes.py`, `services/orion-hub/static/js/runtime-activity.test.js`.

## Schema / bus / API changes

- Added: `pool_role` and `group` on every turn in `GET /api/runtime-activity`. `lanes` may gain a key named after a non-governor pool role (for example `agent-gpu2`), only while a turn is on it.
- Removed: none.
- Renamed: none.
- Behavior changed: a turn is listed under the seat it holds once a granted lease is seen. Before that, it is listed under the lane it asked for.
- Compatibility notes: `scripts/wait_for_chat_turns_idle.py` loops over all lanes and filters on `source`, so it is unaffected (the reviewer checked this).

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: `HUB_SESSION_ROUNDUP_INTERVAL_SEC=300`.
- Local `.env` synced: `sync_local_env_from_example.py --force-keys HUB_SESSION_ROUNDUP_INTERVAL_SEC orion-hub` (900 -> 300, backup `~/.orion/env-backups/orion-hub.env.20261208T070011Z`). `--check` is ok for this HEAD.
- Skipped keys requiring operator action: none.

## Tests run

```text
orion/hub/tests/test_runtime_activity.py                     18 passed
services/orion-hub/tests/test_runtime_activity_routes.py     10 passed
node --test static/js/runtime-activity.test.js               14 pass, 0 fail
services/orion-hub/tests -k "session or roundup or runtime_activity"   363 passed, 91 skipped
tests/test_gh_shim.py tests/scripts/test_orion_session_thread_hooks.py 223 passed
services/orion-durable-runs/tests/test_session_roundup_graph.py         13 passed
tests/test_check_rhythm_registry.py tests/test_output_used_families.py  passed
check_env_template_parity.py: PASS; check_rhythm_registry: OK
```

## Evals run

```text
None. Runtime activity has no eval harness. It is a read-only display reducer, so the node and Python tests cover the change.
```

## Docker/build/smoke checks

```text
Not run. Only config defaults and Hub Python/JS changed; there are no new dependencies. The template already loads /static/js/runtime-activity.js?v={{HUB_UI_ASSET_VERSION}}.
```

## Review findings fixed

- Finding: `orion/schemas/session_roundup_run.py` still said 15 min in two places.
  - Fix: changed both to 5 min.
  - Evidence: this diff.
- Finding: families.yaml and the Hub README still said "hourly" and "next hour".
  - Fix: they now say "next round-up".
  - Evidence: this diff.
- Finding: with two granted leases for one turn, list order picked the seat.
  - Fix: the newest `granted_at` wins.
  - Evidence: `test_two_granted_leases_for_one_turn_the_newest_grant_wins_whatever_the_order`.
- The reviewer found no bug from the 15 -> 5 minute bucket. Run ids use minute resolution. The once-a-bucket read compares exact bucket starts. The 120 s tick is shorter than 300 s. The run deadline does not depend on the interval.

## Orion review round 1 (fixed)

- Q4/Q5: between model calls the seat now follows the run's hold lease (learned from the request lease's `hold_lease_id`), and clears on the next poll when neither is live. Before: the last seat stuck until the turn ended. Tests: `test_a_recalled_or_moved_hold_does_not_leave_a_stale_seat_on_the_turn`.
- Q6: equal or missing `granted_at` falls back to `lease_id`, so the pick does not change with list order. Test: `test_two_grants_with_no_granted_at_pick_the_same_seat_whatever_the_order`.
- Q8: the families.yaml note on `deferrable_window_s` 3600 now says what it does (ends the shadow bid window only).

## Orion review round 2 (fixed)

- Q1/Q3: the join now runs on a recorded live pool feed (18:35Z), not only hand-made dicts: `test_recorded_live_pool_feed_seats_both_turns_and_keeps_them_between_calls`. A remembered hold now clears when it is gone, so a later poll never revives it. `test_the_pool_feed_schema_still_has_every_field_the_join_reads` fails if `GpuLeaseRowV1` renames a field Hub reads.
- Q2: a request lease beats a hold lease for the same turn id, whatever the grant times; a hold lease names itself as the run's hold. Test: `test_a_request_beats_a_hold_for_the_same_turn_whatever_the_grant_times`.
- Q6: a thread with a strike starts its next round at least 15 minutes (`core.STRUCK_THREAD_RETRY_SEC` = 900) after the struck round's bucket, so three strikes span at least 30 minutes of round starts at the 5-minute cadence. Test: `test_a_struck_thread_waits_out_the_retry_spacing_before_its_next_round`.

## Restart required

```bash
# After merge, from the clean primary main checkout (agent does the deploy, after telling Juniper):
scripts/safe_docker_build.sh orion-hub up -d --build
```

## Risks / concerns

- Severity: low.
  - Concern: `CLAUDE.md` said "15-minute round-up".
  - Mitigation: fixed in commit 466c6872ad (both places now say 5 minutes).
- Severity: medium.
  - Concern: the 5-minute cadence went live before merge. The env force-sync at 07:00Z wrote Hub's `.env`, and a later Hub restart picked it up (round-up ids on a 5-minute grid from 08:05Z).
  - Mitigation: issue #4739 (a force-sync from an unmerged branch is a deploy).
- Severity: low.
  - Concern: a round that fails would retry about 5 minutes later, not 15, so 3 strikes could end a thread in about 15 minutes (Orion r2 Q6).
  - Mitigation: struck threads wait 15 minutes from the struck round's bucket (`STRUCK_THREAD_RETRY_SEC`). The skip reason `roundup_already_ran_this_hour` is a misnomer; tests assert it, so it stays.
- Severity: low.
  - Concern: the live marquee fix is UNVERIFIED until Hub is redeployed.
  - Mitigation: after deploy, check that a round-up running on the chat seat appears under `lanes.chat` with `pool_role: "chat"`.
- Issues opened/closed: opened issue #4739. Issue #4728 (flaky durable-runs clock test, the only CI failure) was opened earlier in this PR's session.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4721
