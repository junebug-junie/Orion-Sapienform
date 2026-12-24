# The personality guard stops asking for the same texts forever (issue #5829)

## Why this exists

The check that stops one of Orion's preferences from taking over could not give a verdict for three hours after the 17:36 UTC restart on 2026-12-23. It needs about 1,600 short texts turned into vectors. It allows each one 1 second, and the machine that does it took 3.5 to 4.8 seconds while athena was short of CPU. So most requests timed out, the answers were thrown away, and the next round asked for the same texts again, about 80 to 90 times a minute. It recovered at 20:42 UTC, once the CPU was free. It will happen again at the next restart on a busy day.

## The broader arc

This repairs one part of Orion's dynamic personality, where Orion's own choices set what Orion values (`docs/superpowers/specs/2026-10-16-orion-dynamic-personality-graph-design.md`, revision 4, Move 2). It is a bug fix, not a new step in that design.

## What came before

- PR #5757 made the guard's comparison fast, so it no longer froze the service. This fixes the step before it, reading the vectors.

## Related tickets

- The guard's text lookups time out about 90 times a minute and never stop: issue #5829. This is its fix. The ticket closes after the live check below, not on merge.
- Turning one text into a vector takes about 5 seconds on athena: issue #5830. This removes most of the wasted requests from one caller. It does not make the embedder faster.
- The service freezes for seconds at a time: issue #5219. Same service, not changed here. PR #5837, merged on 12-23, also edited `app/main.py`, in another place; this branch now contains it.

## What this changes

After a restart, Orion's preferences count again within about 20 seconds of the first read, instead of about 13 minutes. The guard then fills in quietly and gives a verdict when it has read enough. The embedder stops doing work nobody uses. Not verified on the running system: this is not deployed.

## What this does not do

- It does not make the embedder faster.
- It does not keep vectors or caps across a restart. After each restart nothing is capped until 80% of the shown options are read. At 0.08 s a text (21:54 UTC) that is a minute or two. At the 3.5 to 4.8 s seen at 19:40 UTC it is at least 40 to 55 minutes. (No tendency was capped in any refresh since the restart.)
- It does not change how long a bid waits (1 second), or the rule for when a preference is capped.
- It does not make vector-host drop requests whose caller has gone.

## Summary

- The HTTP client waits 30 s instead of 1 s. A bid still gives up after 1 s, and a late answer now reaches the cache for the next bid.
- One background fill embeds the guard's missing texts, one at a time. It outlives the refresh that started it.
- A refresh waits at most 20 s for the fill, then judges what is read.
- The fill reads the most shown texts first. 683 of the 1,605 texts settle 80% of the shown options.
- The fill stops after 3 failures in a row until the next refresh. Texts that failed before go last.
- A cap that was in force stays while the unread options could still decide it.
- Two callers asking for the same text share one request.

## Outcome moved

Requests to the embedder per refresh when it is down: 3, before one for every missing text. On a slow embedder each text is asked for once, before again on every refresh. Both are shown by tests with a fake embedder. The live numbers are still to be measured.

Live, before (2026-12-23): 1,221 failed guard requests in the 15 minutes to 19:40 UTC. Shown options still unread: 3,714 of 5,459 in the first refresh, 3,705 of 5,576 two hours later. Then load fell: the first verdict came at 20:42 UTC and everything was read by 21:06 UTC, still on the old code. Three single requests to the embedder took 4.8, 3.5 and 3.8 s at 19:40 UTC.

## Current architecture

`PersonalityValues._guard` asked for every uncached text, two at a time, inside the refresh, through the client whose 1 s timeout was meant for bids. The refresh ended only when every text had succeeded or failed. vector-host runs one text at a time and finishes requests whose caller has left.

## Architecture touched

`orion-durable-runs` only. No shared code, channel, schema or setting.

## Files changed

- `services/orion-durable-runs/app/personality_values.py`: the background fill, the bounded wait, shared requests, caps kept while undecided
- `services/orion-durable-runs/app/main.py`: the client gets its own 30 s timeout
- `services/orion-durable-runs/README.md`: how the guard reads now
- `services/orion-durable-runs/tests/test_personality_values_market.py`: 12 new test cases

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `guard_embed_failed` in `/health` and in the refresh log now also counts options still waiting to be read. It starts high after a restart and falls. Nothing outside the service reads it. `/health` gains `care_text_cached` and `care_text_new`, bids whose text was already read, and not. The log line `personality_values_guard_embed_failed`, one per text, is replaced by `personality_values_guard_fill`, one per fill. Nothing in the repo reads the old line.
- Compatibility notes: none

## Env/config changes

No keys added, removed or renamed. `PHYSIOLOGY_PERSONALITY_EMBED_TIMEOUT_SEC=1.0` keeps its documented meaning, the most a bid waits. The 30 s, 20 s and 3 are constants in `personality_values.py`.

## Tests run

```text
services/orion-durable-runs: pytest tests -q            1674 passed, 298 skipped
tests/test_personality_values_market.py                 29 passed
tests/test_no_personal_terms.py tests/test_agents_wiki.py   21 passed
scripts/check_env_template_parity.py                    PASS
git diff --check                                        clean
```

That is with main merged in on 12-24 (merge commit bfaa0a2f54), which includes PR #5837. The 298 skipped tests were not looked into.

PR #5845 is not tested together with this branch in its current form. An earlier version (a6926be43) merged cleanly and passed on 12-23. Its newer version (d9bc0efc4b) conflicts with main in six files, none in `orion-durable-runs`. Once those are resolved, repeat the combined run if both go out in one deploy.

With the old reader put back, 7 tests fail, among them the slow-embedder and dead-embedder ones. With the old wiring in `main.py`, the wiring test fails. Removing each of these turned its own test red: the stop, the failed-last order, the most-shown-first order, the cancel on close, the kept cap, the shared request.

## Evals run

```text
Not run. evals/personality_values_replay.py replays decisions and does not use the code that changed.
A timing comparison against the live embedder was not run either, because it would add load to it.
```

## Docker/build/smoke checks

```text
Not run. No dependency, Dockerfile or compose change.
```

## Review findings fixed

- Finding: a previous cap could be lifted while under 20% of options were unread, because a cap needs its share on every day and one day could be mostly unread.
  - Fix: a previous cap stands while the unread options, counted as that tendency's own, would still cap it.
  - Evidence: `test_unread_options_below_the_limit_do_not_lift_a_cap_they_could_decide`, three cases, one where the cap must go.
- Finding: the README said the previous caps stand after a restart, but caps live in memory.
  - Fix: the README says nothing is capped after a restart until 80% is read, and the log line gives the number of caps kept.
  - Evidence: README, "Runaway guard".
- Finding: six bids on one text sent six requests.
  - Fix: one request per text; the others wait on it.
  - Evidence: `test_bids_on_one_text_share_one_request`.

## Restart required

Only with Juniper's explicit yes, after the merge, from the primary checkout on main. `orion-durable-runs` stops while it restarts; its running tasks resume from their checkpoints.

```bash
ORION_DEPLOY_ASK="rebuild and restart orion-durable-runs for issue #5829" bash scripts/safe_docker_build.sh orion-durable-runs up -d --build
```

Live check, then close issue #5829:

- `/health` shows a personality `snapshot_at` within about a minute of the start.
- `personality_values_guard_fill` reports no more failures than a few per refresh, and `guard_embed_failed` falls from refresh to refresh.
- `care_text_cached` and `care_text_new` after a day: how many bids the cache can help.
- `caps_kept` turns false: within a few minutes at normal speed, about an hour if the embedder is as slow as on 2026-12-23.

## Risks / concerns

- Severity: low
- Concern: a deploy on a quiet day does not show the slow case live. Only tests with a fake slow embedder do.
- Mitigation: the refresh and fill log lines show it the next time the embedder is slow.
- Severity: low
- Concern: on a slow day the first bid on a new text still gets care 0; only a later bid on that text has the vector. Of the bids that carried a text, 55 of 183 failed this way on 2026-12-23 (30%), against 4% to 13% on the six days before. How often texts repeat was never recorded, so whether the cache helps bids is UNVERIFIED; `care_text_cached` and `care_text_new` in `/health` will show it after the deploy.
- Mitigation: none here. The cause is the embedder's speed, issue #5830.
- Severity: low
- Concern: the fill keeps one request at vector-host for an hour or more after a restart, so a bid's text can wait behind one guard text.
- Mitigation: before, two were always waiting, without end. The fill ends when the cache is full.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5841
