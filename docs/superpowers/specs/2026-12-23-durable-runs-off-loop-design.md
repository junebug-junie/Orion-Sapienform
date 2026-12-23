# Keep slow work off the durable-runs main loop

Status: BUILT on this branch for issue #5219, not live. All five parts are in pull request #5837. Changed while building: the service does not kill a running child when it stops (part 1), a rebuild is killed at 200 s and not 300 (part 1), and Hub's wait is per round, with a short one for Juniper's own ask (part 4). After Orion's review: a map is kept 30 minutes, the callers wait on threads of their own, a half-written ledger line is contained and logged (part 1), and the prompt says why a map is missing (part 4).

## Arsonist summary

`orion-durable-runs` runs Orion's background work on one main loop. When a slow job runs there, everything else waits: health checks, bids, runs that are ready to move. It still freezes for up to 5 seconds at a time.

Three jobs cause it. Each gets the smallest move that was measured to work:

| Job | Longest freeze now | Move | Longest freeze after |
|---|---|---|---|
| Rebuild the body map (which parts of Orion a pull request touches) | 4.2 s | a child process, one rebuild at a time | 0.03 s |
| Work out the self-monitor state | 1.4 s | a thread | 0.03 s |
| Read 30 days of body readings for the relief learner | 1.5 s | unpack 200 rows at a time | 0.06 s |

These are copies run beside an idle loop, not the live service. Live, the three froze it for up to 5.2 s, 2.0 s and 2.2 s.

There is a second fault in the same place. Hub waits 90 seconds for a body map, and a cold rebuild takes about 115. So Hub gives up, asks again for the next pull request, and starts a second rebuild beside the first. On 2026-12-23, 5 of 8 requests between 17:43Z and 19:25Z failed this way, and Orion reviewed those pull requests without the map.

## Current architecture

- **Body map.** `orion/dig/body_map.py` `_cached_live_atlas` keeps a good map for 10 minutes. On a miss it rebuilds in the calling thread. Nothing stops two misses from both rebuilding. Two callers, both in this service: `GET /body-map-preview/{pr}` (Hub's round-up) and the brief writer in `app/pr_review_brief_graph.py`. Both already call it from a thread.
- **Why a thread does not help.** The rebuild parses about 4,700 Python files and keeps many of the trees. Python's full garbage collection walks all of them and stops every thread while it does. Every freeze over 1 s in the reproduction matched one full collection of the same length.
- **Self-monitor.** `_build_self_monitor.collect` in `app/main.py` reads its rows, then calls `build_state` directly on the loop.
- **Relief learner.** `_rows` in `app/relief_store.py` calls `fetchall()`, which decodes all 19,781 `physiology_state` rows in one go.
- **Prior pattern.** `app/weights_worker.py` already runs one job in a spawned child process, with a `kill` for a stuck child (issue #3382).

### What was measured (2026-12-23)

| Test | Result |
|---|---|
| Rebuild in a thread, two runs | 116 s each; 8 and 11 freezes over 1 s; longest 4.2 s and 4.0 s |
| Rebuild in a child process, two runs | 122 s and 120 s in all; the parent's longest pause 0.03 s |
| The same with garbage collection off in the child, one run | 81 s in all; the parent's longest pause 0.02 s; the child peaks at 2.0 GB (0.9 GB with it on) |
| Handing the map back to the parent | 0.4 MB, 0.02 s |
| `build_state`, on the loop and in a thread | 1.0 to 1.4 s, then 0.01 to 0.03 s |
| Reading rows, all at once and 200 at a time | 1.3 to 1.5 s, then 0.05 to 0.06 s |
| Loading personality nodes, made-up rows of the live size (650 rows of 1,024 numbers) | about 0.15 s |

**So the personality load is not on the list.** An earlier sample blamed `load_nodes` for a 1.1 s freeze. Half of that sample was idle, and the same amount of work takes 0.15 s. The cause of that freeze is not known. Part 5 is there to catch it.

The child runs skipped the organ-id ledger write, so nothing live was changed.

**The built code, same day, same live data (read only):**

| Test | Result |
|---|---|
| Three callers at once on a cold cache | one rebuild, 75 s, all three got the same map (365 parts, 13 organs); the parent's longest pause 0.015 s |
| Relief read, 19,786 rows | same rows, same order; longest pause 0.13 s, against 1.9 s all at once |

## Missing questions

None block the build. Three things are not known:

1. **Does the 81 s hold on the live host?** One run, at a load average near 200. The Hub limit below leaves room.
2. **What was the 1.1 s freeze?** See above.
3. **Does anything else freeze the loop?** The 30-minute check answers it only for the 30 minutes it covers.

## Proposed schema / API changes

No schema, bus channel, table or env key changes. `GET /body-map-preview/{pr}` keeps its shape.

**1. The body map is rebuilt in a child process.**
- A cache miss starts one spawned child, with garbage collection off. The child builds the map, returns it, and exits, so its 2 GB goes back to the host.
- One rebuild at a time. A second caller waits for the one that is running and gets the same answer, including a failure.
- The cache stays in the parent, for 30 minutes from when the map is ready. It was 10 minutes from when the rebuild began, which left about 8, and rounds came 11 to 12 minutes apart. So a map can be up to half an hour old, plus its build. A failure is still not cached, with one exception: after a kill, no new rebuild starts for 10 minutes and callers hear "unavailable" at once. Otherwise a host too slow for the limit would spend nearly every round's wait on a rebuild that gets killed.
- Callers wait on four threads of their own, not the 32 the whole service shares. 33 briefs were written in one minute on 2026-12-09; that many waiting at once would have stopped every other job in the service that needs a thread.
- A rebuild that passes 200 s is killed. That is below Hub's wait, so Hub hears "unavailable" and does not walk away from a map that was about to arrive. A killed or crashed child reads as "map unavailable", which callers already handle and tell Orion. It does not fall back to a thread: that would bring the freeze back.
- The service does **not** kill a running child when it stops. The first version of this page said it would. That would give the brief writer a "map unavailable" answer in the middle of a shutdown, and it would save that brief for good. Left alone, the container's end takes the child with it, and the brief's run resumes after boot with a real map. That is what happens to a rebuild today.
- The organ-id ledger is still written, now by the child, under the file lock it already uses. The write is not atomic, so a kill can leave half a line. The reader skips it, the next write starts on a new line, and `organ_id_ledger_lines_unreadable` is logged with the count. A new id that could not be written is logged as `organ_id_ledger_not_written`; before, that was silent. A write is logged as `organ_id_ledger_written`.

**2. `build_state` runs in a thread.** One line. It is a pure function of rows already read.

**3. The relief read unpacks 200 rows at a time** and lets the loop run between batches. Same rows, same order, same transaction.

**4. Hub waits 240 s for a body map, not 90.** `BODY_MAP_PREVIEW_TIMEOUT_SEC` in `orion_day_order.py`. Without this, a rebuild that runs a little slow still leaves Orion without a map. The 240 s is for one round, all its pull requests together. Before, each pull request had its own 90 s, and with every request failing a round of five could wait 7.5 minutes for nothing.

The cost: the round holds Hub's round-up lock while it waits. A round that meets a cold map starts 1.5 to 2 minutes later than a warm one, 4 at most, and no finished round is applied meanwhile. If Juniper asks for a review in chat at that moment, her reply waits for the lock too.

When Juniper herself asks for a review in chat, her reply waits on the same step, so that round waits 30 s at most (it was 90). If the map is cold, that review goes without it. The rebuild carries on, so a round in the next half hour has it.

When a map is missing, Orion's prompt says why in plain words (still being built, durable-runs did not answer, the lookup failed, no file list) and that the next round asks again.

**5. The service logs its own freezes.** When the loop is held for over 1 s, it writes one line, `event_loop_stalled`, with how long, how much of that was garbage collection, and how much CPU the loop's own thread and the whole process used. The last investigation needed a sampler attached at the right minute and missed the main cause. The line cannot name the function. It gives the time, and says whether to look for a memory cause, a calculation on the loop, or a blocking call.

### Rejected

- **A thread for the body map.** That is what runs today.
- **Garbage collection off in the main service.** Its memory would grow without limit.
- **Freeing the parsed trees during the scan.** It would make the rebuild smaller, but it still would not belong in this process. Worth doing later for the child's 2 GB.
- **Moving the importer scan too.** It takes 7 to 9 s in a thread and caused no pause over 0.1 s.

## Files likely to touch

- `orion/dig/body_map.py`: one rebuild at a time, in a child
- `services/orion-durable-runs/app/main.py`: `build_state` in a thread, start the stall log
- `services/orion-durable-runs/app/relief_store.py`: batches
- `services/orion-durable-runs/app/loop_stall.py`: new, the stall log
- `services/orion-hub/scripts/orion_day_order.py` and `session_roundup_loop.py`: the wait
- tests for each, and the service README

About 10 files. PR #5762 also edits the service README, so expect a small merge there.

## Non-goals

- The personality guard's timeouts (issue #5829).
- Making the map scan itself faster.
- Any change to what the map, the self-monitor or the relief learner says.

## Acceptance checks

**Tests, before merge**
- Two callers at once on a cold cache: one rebuild, both get the map.
- A child that crashes, and one that passes the limit: "map unavailable", no child left running, and the next call tries again.
- The rebuild runs in another process. The test compares process ids, so it fails if someone moves it back to a thread.
- `build_state` and the relief read each leave a ticking loop free. Each test must fail on today's code.
- Batched and all-at-once reads return the same rows in the same order.

**Live, after Juniper's merge and her yes to restart `orion-durable-runs` and `orion-hub`**
1. `GET /health` four times a second for 30 minutes, with at least one body-map rebuild inside it: no answer over 1 s. This closes issue #5219.
2. A round-up that meets a cold map gets it: `organs=` shows a number, not `failed`.
3. No two `body_map_atlas_cache miss` lines that each start a rebuild within one rebuild's length.
4. `body_map_rebuild_done sec=` stays well under 200 on the live host, and no `body_map_rebuild_killed`. If real rebuilds come near 200, the limit and Hub's wait both have to rise.
5. A round whose map came from an earlier round's rebuild: a `hit` more than 10 minutes after the last `body_map_rebuild_done`.
6. `organ_id_ledger_written` in the durable-runs log (only the rebuild child logs it there), and the same ids at the end of the real `organ_ids.jsonl`. No `organ_id_ledger_not_written` or `organ_id_ledger_lines_unreadable`. It needs a rebuild that saw an organ change; until one does, this check stays open.

If check 1 fails, `event_loop_stalled` gives the times to look at, and the issue stays open.

## Recommended next patch

All five parts, on this branch, in this order: 1, 2, 3, 5, 4. Part 1 is the main cause. Parts 1 to 3 and 5 need a restart of `orion-durable-runs`. Part 4 needs a restart of `orion-hub`. If Juniper does not want to restart Hub, the rest works without part 4.
