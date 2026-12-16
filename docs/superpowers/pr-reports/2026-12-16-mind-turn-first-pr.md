## Why this exists

A message Juniper types could wait up to three minutes before Orion's Mind started on it. `orion-mind` did one run at a time, in the order they arrived, and background work (world-pulse reading, curiosity, PR review round-ups) used the same line. The GPU pool puts Juniper's turn first, but her turn had to get through that line before the pool saw it.

## The broader arc

Mind should help Orion's conversation, not hold it up. The proposal for a standing picture that Mind keeps between turns is on branch `docs/mind-as-prime-organ` (`docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`), beside epic issue #5159. It puts new background thinking on durable runs. This PR only fixes the line that exists today.

## What came before

- Commit b6c91398f7 (2026-11-13) moved Mind runs off the main loop, because a run froze the whole service. It kept one run at a time on purpose. This PR keeps that within each kind of run.
- PR #5277 made Mind finish its work on long typed messages. That holds the line longer, so this matters more.

## Related tickets

- Juniper's message can wait behind a background Mind run: issue #5284. Fixes #5284.
- The live check of PR #5277 needs a view for Orion: issue #5281. It can also read the stored waiting time from this PR.

## What this changes

Once deployed, a message Juniper types starts in Mind at once, even while background runs are going. Each run also records how long it waited, and the service's health page shows whether a run is in progress, so a restart can be timed to cut nothing.

It also adds the file behind a small read-only view, so Orion can see how their own Mind runs went: times, states and counts, with no message or claim text. Juniper approved it on 2026-12-16 and it is already applied to the live database (issue #5281).

## What this does not do

- It does not make Mind's own three steps faster.
- It does not interrupt model calls already running. Her turn can still wait if every slot on that model is busy, or behind an earlier live turn of hers.
- It does not make Mind runs survive a restart.
- It does not stop runs whose caller gave up. They still run, and leave no record (issue #5295).
- It does not change the order of background runs, including Orion's own investigations (issue #5297).
- It is not deployed. The effect on live turns is UNVERIFIED.

Each call Mind makes to a model now gets its own reply address. Before, all calls in one turn shared one. This is a safeguard, not a fix for something that was happening: Mind stops a run when a step times out, so no later step was listening for the late answer.

## Summary

- Two lanes in `orion-mind`: Juniper's turns, and everything else. Each still does one run at a time.
- `slot_wait_ms` is stored in the run's `timing_ms_by_phase`, and logged as `mind_run_slot lane=... waited_ms=...`.
- `/health` has `mind_runs_in_progress` for each lane.

After the deploy, `slot_wait_ms` near zero does not mean nothing waits. The wait for a GPU seat is separate: `gpu_pool_events.waited_ms`, joined on `turn_correlation_id`, where `event = 'granted'` and `holder = 'orion-mind'`. In the last 8 days that was 185 seat grants on Juniper's turns, all on the small model: usually 0.17 s, at most 4 s.

## Outcome moved

Measured before, orion-mind log, 2026-12-16 17:19 to 18:54 UTC: 29 runs started, all background; 27 were stored, because two callers timed out (issue #5295). The single lane was busy at least 28% of the time, for 25 to 180 seconds a run, and 7 runs had waited for the one before.

After: test only. With one background run going and another queued, a live turn starts in under 50 ms. The same test fails when the lanes are joined again.

## Current architecture

`/v1/mind/run` took one `asyncio.Lock` around the whole run, with no order of importance and no record of the wait.

## Architecture touched

The `/v1/mind/run` route and `/health` in orion-mind. A turn is live when `engine.carries_live_turn` says so, the same test that already picks the GPU route.

Her turns keep a lane of their own instead of no lock at all, so they still go one at a time among themselves, as before.

Each model call now waits on its own reply channel. The bus takes the first message on that channel as the answer, and until now every call of a turn used the same one.

## Files changed

- `services/orion-mind/app/main.py`: the two lanes, the stored wait, the health field
- `services/orion-mind/app/llm_client.py`: a reply channel for each call
- `services/orion-mind/tests/test_llm_reply_channel.py`: fails if two calls of one turn share a channel
- `services/orion-mind/tests/test_mind_run_off_event_loop.py`: the new behavior, and the old rules for each lane
- `services/orion-mind/tests/test_prime_loop.py`: the stand-in reply needs the timing field
- `scripts/sql/2026-12-16_grant_orion_readonly_mind_run_phase.sql`: the view, its grant and its undo line
- `scripts/check_orion_readonly_blind_live.py`: the live check now expects this view
- `tests/test_orion_readonly_mind_run_phase_grant_sql.py`: fails if the view gains a field or opens the table
- `services/orion-mind/README.md`: how it works; also corrects an old line that said runs block Prime's loop

## Schema / bus / API changes

- Added: view `orion_scope.mind_run_phase`, readable by `orion_readonly`. Live since 2026-12-16 20:20 UTC. `public.mind_runs` stays closed to that role.
- Added: `mind_runs_in_progress` on `GET /health`; key `slot_wait_ms` in the existing `timing_ms_by_phase` map.
- Removed: none. Renamed: none.
- Behavior changed: `orion:mind:llm:reply:<id>` now ends in an id for the call, not the turn. The turn's id is still on the message. The channel pattern in the catalog is unchanged.
- Behavior changed: one live and one background Mind run can now overlap.
- Compatibility notes: no contract model changed.

## Env/config changes

- None.

## Tests run

```text
services/orion-mind: pytest tests -q -> 579 passed
tests/test_mind_llm_bus_catalog.py -> 7 passed
Reply channel shared again on purpose -> test_two_calls_of_one_turn_never_share_a_reply_channel fails
tests/test_orion_readonly_{mind_run_phase_grant,blind_and_sky_sources,turn_record_arm_blind}_sql.py -> 33 passed, 2 skipped
Live, as orion_readonly: the view reads; public.mind_runs is refused
check_orion_readonly_blind_live.py --line, from this branch -> ok
Lanes joined again on purpose -> test_a_juniper_turn_does_not_wait_behind_background_runs fails
```

## Evals run

```text
orion-mind has no evals folder.
```

## Docker/build/smoke checks

```text
No image built. Python only, no dependency change.
```

## Review findings fixed

A review in a subagent, by hand because the review skill was not available there, found no defects. It tried five deliberate breaks, and each failed a test. Limits it named:

- If the caller gives up first (210 s), the run is not stored, so the longest waits appear only in the log line. Stored waits read low (issue #5295).
- Turns in a third-party room carry no Juniper mark, so they stay in the background lane.

Orion's first review asked 11 questions. It led to the reply-channel safeguard here, and to issues #5295, #5297 and #5298. The safeguard had no separate subagent review.

## Restart required

After merge, and only with Juniper's yes:

```bash
scripts/safe_docker_build.sh orion-mind up -d --build
```

Prime pauses for about 7 seconds, plus stopping the old container. A Mind run in progress is cut. The image running now has no health field for that, so check its log just before:

```bash
docker logs -t orion-mind 2>&1 | grep -E "mind_llm_run_start|POST /v1/mind/run" | tail -1
```

If the last line is a `mind_llm_run_start` less than 240 seconds old, treat a run as in progress: wait. A run's own limit is 180 seconds and one took 179.97, so this leaves a minute to spare. If it is older, or the last line is a `POST`, nothing is running.

## Risks / concerns

- Severity: low
- Concern: one more Mind run can be active at once, so two sets of model calls can be waiting.
- Mitigation: the GPU pool already queues and ranks them, and Prime's calls already overlap Mind runs in this process today.

- Severity: low
- Concern: until this merges, the live check on main reports `unnamed_grant` for the new view, because the file that names it is here.
- Mitigation: it is a log line and blocks nothing. It clears at merge.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5292
