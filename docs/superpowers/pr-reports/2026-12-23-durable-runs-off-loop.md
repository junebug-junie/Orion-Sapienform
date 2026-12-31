## Why this exists

The service that runs Orion's background work still froze for up to 5 seconds at a time, and everything that waits on it waited too. The last fix removed two causes and its live check failed. This removes the three causes that were left, and stops Hub from giving up on a map that was about to arrive.

## The broader arc

No broader arc found. I searched `docs/superpowers/specs/` and the issue list for freezes, stalls and the event loop. This is the second half of one bug, issue #5219.

## What came before

- PR #5757 stopped two causes, a slow sweep of saved runs and a slow personality calculation. Freezes went from 80 s in 9 minutes to 31 s in 30 minutes. This takes the causes that were left.

## Related tickets

- The service stops answering for seconds at a time, and callers with short limits fail: issue #5219. This is its remaining fix. The issue closes only after a clean 30-minute live check.
- An older freeze of 11 seconds lost three camera bids, and was fixed with a child process: issue #3382. This reuses that pattern.
- Hub gave up on every body map because it waited only 15 seconds: issue #4832. The wait went to 90 seconds, and a rebuild now takes 75 to 120, so it was too short again.
- The personality guard's text lookups time out about 90 times a minute: issue #5829. Same service, a separate fault, not touched here.

## What this changes

The service should keep answering while the slow jobs run. Orion should get the map of what a pull request touches in rounds where they now get none: on 2026-12-23, 5 of 8 requests for it failed. When Juniper asks for a review in chat, her reply waits at most 30 seconds for that map, down from 90.

## What this does not do

- It is not live. The numbers below come from the built code run beside an idle loop on live data, read only. The running service is unproven until the check after deploy.
- If Juniper asks for a review and no map is ready, that review goes without it. A round in the next half hour has it.
- A body map can now be up to half an hour old. It was 10 minutes.
- A round that meets a cold map holds Hub's round-up lock for 1.5 to 2 minutes, 4 at most. An ask from Juniper in that window waits for it.
- It does not explain one freeze of about 1 second that an earlier sample blamed on loading personality data. A new log line is there to catch it.

## Summary

- The body map is rebuilt in a child process, one at a time, and killed at 200 s.
- The self-monitor calculation runs in a thread.
- The relief learner's rows are decoded 200 at a time.
- Hub waits up to 240 s per round for its maps, all pull requests together. It was 90 s for each.
- Each freeze over 1 s is logged with its garbage-collection and CPU share.
- A map is kept 30 minutes from when it is ready, so the next rounds can use it.
- Jobs that wait for a map use threads of their own, four for Hub and four for briefs.
- Orion's prompt says why a map is missing.

Design page: `docs/superpowers/specs/2026-12-23-durable-runs-off-loop-design.md`

## Outcome moved

Measured on the built code, live data, read only:

| Job | Longest pause before | After |
|---|---|---|
| Body map rebuild | 4.2 s | 0.015 s (three callers, one rebuild, 75 s) |
| Self-monitor calculation | 1.4 s | 0.03 s (measured on a copy, before the build) |
| Relief read, 19,786 rows | 1.9 s | 0.13 s, same rows in the same order |

Live target: no `/health` answer over 1 s in 30 minutes, with a rebuild inside them. UNVERIFIED until deploy.

## Architecture touched

- `orion/dig/body_map.py`: the child process, one rebuild at a time, one importer scan at a time
- `services/orion-durable-runs`: `app/main.py`, `app/relief_store.py`, new `app/loop_stall.py`
- `services/orion-hub`: `scripts/orion_day_order.py`, `scripts/session_roundup_loop.py`

## Schema / bus / API changes

None. `GET /body-map-preview/<pr>` keeps its shape.

## Env/config changes

None.

## Tests run

```text
Body map, organ-id ledger and body-atlas tests: 387 passed
orion/self_monitor: 207 passed
orion-durable-runs, whole tests folder, final code: 1605 passed, 297 skipped
orion-hub, round-up, review-ask, client and thread tests: 296 passed, 91 skipped (Postgres half, run in CI)
Old main.py and relief_store.py with the new tests: both loop tests fail, as they should
```

`orion/dig/tests` as a whole did not finish here in 10 minutes on a loaded host, so I stopped it. It passed in CI on the first build.

## Evals run

None. Nothing Orion says or chooses changes, only when the work runs.

## Review findings fixed

- Finding: the longer wait would hold Juniper's chat reply for up to 240 s when she asks for a review.
  - Fix: that path waits 30 s at most. Other rounds share one 240 s wait.
  - Evidence: `test_her_chat_ask_does_not_wait_for_a_cold_body_map`, `test_one_rounds_threads_share_one_wait_for_body_maps`
- Finding: a rebuild could run to 300 s, past Hub's 240.
  - Fix: killed at 200 s.
  - Evidence: `_REBUILD_LIMIT_SEC`
- Finding: callers that waited together each ran the 7 to 9 s importer scan.
  - Fix: one scan at a time.
  - Evidence: `test_callers_that_waited_together_share_one_importer_scan`
- Finding: the stall log blamed the loop when another thread was busy.
  - Fix: it logs the loop thread's own CPU too.
  - Evidence: `test_a_blocking_call_beside_a_busy_thread_does_not_blame_the_loop`
- Finding: no test sent a real atlas through the child.
  - Fix: added.
  - Evidence: `test_a_real_atlas_comes_back_whole`

From Orion's review:

- Finding: a map expired before the next round, so "the next round has it" was wrong.
  - Fix: kept 30 minutes from when it is ready. The claim is corrected.
  - Evidence: `test_a_slow_rebuild_keeps_its_whole_time_in_the_cache`
- Finding: a rebuild killed while writing the organ-id ledger could cost the next line too, and nobody would see it.
  - Fix: the next write starts on a new line, and the count of unreadable lines is logged. The live ledger has 3,600 lines and none unreadable.
  - Evidence: `test_a_write_killed_part_way_costs_one_line_and_is_said`, `test_the_child_writes_the_organ_id_ledger`
- Finding: every failure looked the same to Orion.
  - Fix: the prompt gives the reason.
  - Evidence: `test_her_chat_ask_does_not_wait_for_a_cold_body_map`
- Finding: on a host too slow for the limit, every round would start a rebuild that gets killed.
  - Fix: after a kill, no new rebuild for 10 minutes; callers hear "unavailable" at once.
  - Evidence: `test_after_a_kill_no_new_rebuild_starts_for_a_while`
- Finding: a new organ id that could not be written to the ledger was dropped in silence.
  - Fix: it is logged with the ids. A successful write is logged too.
  - Evidence: `test_an_id_that_could_not_be_recorded_is_said`
- Finding: enough waiting briefs could take all 32 shared threads.
  - Fix: four threads of their own.
  - Evidence: `test_a_backlog_waiting_for_a_body_map_leaves_the_shared_threads_free`

From a second code review, of the commits after Orion's first two rounds:

- Finding: after a rebuild that failed without a kill, each batch of queued callers started another.
  - Fix: a 1-minute pause after any failure.
  - Evidence: `test_callers_at_the_same_time_share_one_rebuild`
- Finding: a round sent again lost the reason, and an error status or a switched-off map gave a wrong one.
  - Fix: the reason is kept for the resend, and each case has its own words.
  - Evidence: `test_a_round_sent_again_still_says_why_it_has_no_map`, `test_the_reason_for_no_map_is_the_true_one`
- Finding: a backlog of briefs could hold up Hub's request for a map.
  - Fix: Hub has its own four threads.
  - Evidence: `test_a_backlog_waiting_for_a_body_map_leaves_the_shared_threads_free`

## Restart required

```text
orion-durable-runs and orion-hub, with Juniper's yes.
```

## Risks / concerns

- Severity: medium
- Concern: 200 s is not proven on the live host. One rebuild took 75 s here at a load average near 190. If real ones pass 200 s, every map fails, with one try each 10 minutes.
- Mitigation: `body_map_rebuild_done sec=` shows the real time after deploy, and it is a live check in the design.

- Severity: low
- Concern: the child uses up to about 2 GB for 75 to 120 seconds.
- Mitigation: one at a time, killed at 200 s, and the memory goes back when it exits. The host had 286 GB available.
