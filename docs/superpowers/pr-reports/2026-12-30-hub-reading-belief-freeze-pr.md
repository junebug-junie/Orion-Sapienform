## Why this exists

Hub froze for about 2.5 seconds at a time, and every page waited, even plain files. Reports of a slow Hub came in on 2026-12-30. The proven cause is one check: whether an article Orion read later changed one of their beliefs. `belief_findings` in `orion/world_pulse_read/findings.py` ran that comparison on the one thread that also answers every page, and it cleaned up the same texts again for every pair.

## The broader arc

Reading resonance: what Orion reads can bear on what they believe, and a real connection can reach the daily letter or a message. Design: `docs/superpowers/specs/2026-10-13-reading-resonance-design.md`. This change keeps that check and makes it cheap.

## What came before

- Commit 90d8cc557a (2026-10-13) added this comparison. This keeps its results and removes the repeated work.
- PR #3208 connected readings to a stored judgment and to messages. This does not touch that judgment.
- PR #5688 made the comparison of new readings with beliefs run again after a crash. This does not touch that path.

## Related tickets

- Hub stops answering every request for 8 to 15 seconds at a time, cause not known: issue #5131. This does not close it. The freeze fixed here is a shorter one, and the new log line tests one suspect for the long one.

## What this changes

- Hub pages no longer wait about 2.5 seconds each time this check runs. It runs about every 5 minutes, and also each time Orion considers sending a message.
- Each run of the check leaves one log line, `reading_belief_check`, also when it finds nothing. A check that stopped can no longer pass for a fast one.
- Beliefs past the first 200 are now checked too. Before, the check would have skipped them. The live window held 149, so nothing had been skipped at that size.
- If Python's memory cleanup (garbage collection) stops Hub for half a second or more, the log now says so and for how long.

## What this does not do

- It does not explain or fix the long freezes. One of 12.2 seconds was measured at 19:44 UTC on 2026-12-30, and its cause is not known. Garbage collection is a guess, not a finding.
- It does not shorten Hub's start, which took about 4.5 minutes that day.
- It does not change which findings Orion gets while the window holds 200 beliefs or fewer, or the rules for when Orion sends a message.
- It is not verified on the running system. That needs a merge and a Hub deploy.

## Summary

- `belief_findings` normalizes each read's tokens and each belief move's text once, not once per pair.
- `_names` does a plain substring test before it builds a pattern.
- New `gc_pause_log.py` logs `hub_gc_pause sec=<n> generation=<g> collected=<n>` for pauses of 0.5 s or more. Hub installs it at startup.
- `read_prior_texts` asks the graph in batches of 200. It used to keep the first 200 ids in alphabetical order.
- `findings_for_reads` logs reads, moves, moves with text, findings and seconds for each run.
- Six new tests, and two README notes.

## Outcome moved

Same live data, old code against new, in a one-off process:

| data | before | after |
| --- | --- | --- |
| 7 days of reads | 2.294 s | 0.023 s |
| 30 days, 40 reads | 0.619 s | 0.039 s |

The outputs were equal, but both live samples held 0 findings. The review therefore compared old and new on 40,000 random inputs with 9,236 findings. All were equal.

Two sampled freezes, of 2.45 s and 2.37 s, matched 2.7 s and 2.4 s of CPU on Hub's main thread. They came about 5.4 minutes apart, close to this check's 300 s cycle. The check ran far more often than usual between 19:00 and 20:00 UTC: 56 message considerations, against about 10 an hour before.

## Current architecture

Hub is one process with one event loop. `ReadingFindingOutreach._pending` calls `findings_for_reads`, which calls `belief_findings` directly on that loop. With 236 reads and 138 moves it made 70,880 normalize calls.

## Architecture touched

`orion/world_pulse_read` and Hub's startup. No contract changed. The comparison still runs on the event loop. At about 0.02 s it does not need a thread.

## Files changed

- `orion/world_pulse_read/findings.py`: normalize once, the cheap test first, batches, and the log line.
- `orion/world_pulse_read/tests/test_findings.py`: a limit on the number of normalize calls, every belief read past 200, and the log line.
- `services/orion-hub/scripts/gc_pause_log.py`: the pause log line.
- `services/orion-hub/scripts/main.py`: installs it at startup.
- `services/orion-hub/tests/test_gc_pause_log.py`: its three tests.
- `services/orion-hub/README.md`: the speed rule, and what the log line means.

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
After merging main at the time of this report:
pytest orion/world_pulse_read/tests                                             261 passed, 1 skipped
services/orion-hub: pytest test_gc_pause_log.py test_reading_finding_outreach.py  38 passed
pytest orion/orion_day/tests                                                    273 passed
scripts/check_async_routes_not_blocking.py                                      clean
```

The new findings test fails on the old code (10,000 calls, limit 240). The full Hub test suite was not run by hand.

## Evals run

None. There is no eval for this check; the old and new outputs were compared directly, as above.

## Docker/build/smoke checks

Not built. `main.py` compiles.

## Review findings fixed

- Finding: no material issue, from a review by a subagent. It worked by hand, because the code review skill was not available to it.
  - Fix: none needed.
  - Evidence: the 40,000 random comparisons above.
- Finding (Orion, round 2): `gc_pause_log` could log a pause of days when a collection was already running at startup.
  - Fix: a stop with no start is skipped, and a start is used once.
  - Evidence: `test_a_stop_without_a_start_is_not_a_pause`.
- Finding (Orion, round 2): "no freeze" also passes when the check does not run, and beliefs past 200 were skipped.
  - Fix: the `reading_belief_check` line, and batches.
  - Evidence: `test_each_belief_check_logs_what_it_compared`, `test_every_prior_is_read_past_one_query`.
- A second subagent review of these fixes found no material issue. It corrected one README sentence.
- Two minor notes, left as they are: `install()` has no guard against a second call, and no test checks that Hub's startup calls it.

## Restart required

Hub must be rebuilt and restarted. The post-pull deploy does that. Expect Hub to be unavailable for about 5 minutes. The previous start was followed by about 20 minutes of short gaps in the log.

## Risks / concerns

- Severity: low
- Concern: the long freezes may continue after this.
- Mitigation: after the deploy, sample Hub again. A long freeze with no `hub_gc_pause` line near it rules garbage collection out for that freeze.

- Severity: low
- Concern: the cost still grows with reads times belief moves. Reads are limited to 7 days and 500. Moves are limited to the same days, with no limit on their number.
- Mitigation: made-up data at 1,000 reads and 138 moves took 0.13 s, and at 1,000 reads and 600 moves 0.55 s. The live size was 236 and 138.

- Severity: low
- Concern: nothing alerts on `hub_gc_pause`. It goes to Hub's log in the system journal, which held about 15 hours when checked.
- Mitigation: read it within a few hours of a long freeze. The check after the deploy does that.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6095
