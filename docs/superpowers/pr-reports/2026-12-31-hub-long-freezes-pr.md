## Why this exists

Hub stops answering for 8 to 19 seconds at a time, and sometimes for minutes. Every page waits, even plain files. Two causes were measured on the running Hub on 2026-12-31.

## The broader arc

No broader arc found. I searched `docs/superpowers/specs/` and the issue list for Hub freezes. It continues the hunt in issue #5131.

## What came before

- PR #6095 made Hub's belief check fast (about 2.5 s down to 0.03 to 0.07 s live) and added the log line that found the first cause here.

## Related tickets

- Hub freezes for 11 to 15 seconds and every request stalls, cause not known: issue #5131. This fixes two causes. The ticket stays open until the running Hub passes its check: no answer slower than 1 s for 10 minutes.

## What this changes

- Python's memory cleanup should no longer stop Hub for many seconds.
- A request for the Concept Atlas summary no longer holds every other page while the graph reloads. The atlas itself still waits for the reload.
- Every time memory is set aside, Hub's log says so, with Hub's memory size. Silence no longer means both "fixed" and "not running".
- When the graph cannot be read, the atlas says so. It used to show zero concepts.
- `python3 scripts/check_hub_freezes.py` runs the check from issue #5131 against the live Hub in 10 minutes. It only reads. It also fails when the nightly let-go did not run, or when memory keeps rising. Nothing schedules it: it is run by hand after the deploy, on athena itself. It cannot run in a container.
- A burst of requests for the atlas's other graph pages can no longer take all of Hub's shared threads. At most four run at a time.
- A check in CI refuses a graph reload inside a route that runs on the thread that answers every page.

## What this does not do

- It keeps one pause of about 14 s a day, at 11:30 UTC (4:30 or 5:30 in the morning in Denver). That is the price for not letting memory grow. The length is a guess from the live pauses.
- It does not make a graph reload faster. A reload still takes minutes, runs in a thread, and can still cause short stalls.
- It does not explain two busy background threads seen for about 2 minutes after the 08:36 UTC reload on 2026-12-31.
- It does not shorten Hub's start.
- It is not verified on the running system. That needs a merge and a Hub deploy.

## Summary

- `gc_pause_log.py`: when a full collection takes 0.25 s or more, its survivors are set aside with `gc.freeze()`, so later collections do not walk them again. Every night all of it is let go and collected once. Log lines are written from a thread, never inside a collection.
- What was loaded before Hub's start, both graphs, is set aside before the first request. A short collection follows each set-aside, so the next full one is not a quarter of the heap long.
- `concept_atlas_summary` and `concept_atlas_network` are plain `def` routes, so FastAPI runs them in a thread. The summary takes one snapshot, not two. At most four summaries wait for a reload; the next gets `graph_reloading`.
- `/structure`, `/neighborhood` and `/path` share four places in the other thread pool. The next gets `graph_busy`.
- `check_async_routes_not_blocking.py` flags `store.snapshot()` reached from an async route. It is narrow on purpose: that one method, in Hub's scripts folder only.

## Outcome moved

Live before: 36 full collections of 7.6 to 19.3 s between 07:05 and 20:19 UTC, 398 s together, on a heap of about 13 GB. They freed 407,274 objects together, at most 41,221 at once. An earlier version of this report said "at most a few thousand" each. That was true for the first hour and a half only. One atlas request held Hub from 08:33:52 to 08:36:35.

Trial on Hub's own image (Python 3.10.12), the real store class, 150,000 made-up concepts, replaced six times:

| | longest pause | memory after round 6 | old graphs still held |
| --- | --- | --- | --- |
| before | 1.39 s | 1,451 MB | 0 |
| after | 0.33 s | 1,450 MB | 0 |

On the same image, a full collection over 6,000,000 made-up objects took 0.75 to 0.83 s before the set-aside and 0.0000 s after it.

The live heap is far larger than that trial. A second trial matched its pause: 72,000,000 made-up objects, Python 3.12.3 (not Hub's 3.10.12, but the same rule for when a full collection starts), each graph replaced once:

| | first full collection after the start | longest pause in the next graph reload |
| --- | --- | --- |
| this branch before Orion's third review | 8.2 s | 1.3 s |
| this branch now | 0.0 s | 0.3 to 0.4 s |

So the earlier version would still have paused Hub for about 8 s once after each start, and for over 1 s in the first reload after a start or a nightly let-go. The live pause is UNVERIFIED.

How much memory the set-aside can strand in a day, from the live numbers: 407,274 objects in 13.2 hours is about 740,000 a day. In a trial, objects of the usual kinds took 100 to 130 bytes each, so about 90 MB a day. At 1,000 bytes each it would be about 700 MB. This counts every freed object as stranded, which is too many: only those alive at the moment of a set-aside are. It does not cover an object that holds a very large text. The real number is `freed=` on the nightly line.

## Current architecture

Hub is one process with one event loop. It keeps two whole concept graphs in memory and replaces each one on a reload. A full collection walks every tracked object while all threads wait.

## Architecture touched

Hub only. No contract changed.

## Files changed

- `services/orion-hub/scripts/gc_pause_log.py`: sets survivors aside.
- `services/orion-hub/scripts/concept_atlas_routes.py`: the two routes, and the cap for the other three.
- `scripts/check_async_routes_not_blocking.py`: the new rule.
- `scripts/check_hub_freezes.py`: the live check.
- `services/orion-hub/tests/`: tests for all three, and one direct caller updated.
- `services/orion-hub/README.md`: both rules.
- `services/orion-hub/scripts/main.py`: Hub's shutdown stops the watch.

## Schema / bus / API changes

- Behavior changed: `GET /api/substrate/concepts/summary` answers `available: false` with the reason `snapshot_failed` or `graph_reloading`. `/structure`, `/neighborhood` and `/path` can answer `graph_busy`. The atlas page already shows a reason.

## Env/config changes

None.

## Tests run

```text
services/orion-hub: pytest tests      7,797 passed, 1,048 skipped, 2 failed
check_async_routes_not_blocking.py    clean
After Orion's third review, by hand: 7,700 passed, 1,236 skipped, 18 failed. 16 of the failures need `node`, which that shell did not have. The other two are the ones below.
After Orion's second review: 236 passed, in the touched files and every atlas test. The full suite above is from before the first review. CI ran it again on the new code: 7,818 passed, 1,050 skipped, 1 failed. The failure was a new test that counted objects left by other tests; the test is fixed.
```

The two failures: `test_the_real_repo_is_clean` uses paths from the repo root and passes when run from there. `test_pdf_fills_fields_and_saves_nothing` also fails in the worktree of PR #6095, without this change.

The new route test fails on the old code for both routes. The new rule flags the old summary route.

## Evals run

None. There is no eval for Hub's response time. The trial above stands in for one.

## Docker/build/smoke checks

The trial ran in throwaway containers from the live Hub image, without network. No image was built.

## Review findings fixed

- Finding: no material issue, from a review by a subagent.
  - Fix: none needed.
  - Evidence: it also ran graph reloads on Python 3.10.12 with a freeze in the middle, and replaced graphs were freed.

- Finding (Orion, round 1): no log line showed that the fix runs, nothing bounded the memory, one test could not show a shorter pause, a failed read looked like an empty graph, and the live check had no command.
  - Fix: all five, as above.
  - Evidence: `test_gc_pause_log.py`, `test_concept_atlas_reload_off_loop.py`, `test_check_hub_freezes.py`.
- Finding (second subagent review): logging inside a collection can hang Hub. The version live today has that risk too, for pauses of 0.5 s or more. The reviewer made it happen on Python 3.10 with extreme settings only.
  - Fix: the callback only takes a note, and a thread logs it.
  - Evidence: `test_nothing_is_logged_inside_a_collection`.
- Finding (second subagent review): the nightly let-go could be skipped on a quiet night, and the live check hid a log it could not read.
  - Fix: a thread does the let-go on time, and an unreadable log gives exit code 2.
  - Evidence: `test_everything_is_let_go_every_night_with_no_slow_collection`, `test_a_log_without_the_new_lines_is_not_ok`.
- Finding (Orion, round 2): the freed count in this report was wrong, the live check would fail on the planned let-go, memory had one limit and no trend, three atlas pages had no cap, and the scope of the CI rule was not written down.
  - Fix: all five. Logging the size of what is set aside each time was not done: counting it stops every thread for about a seventh of a full collection (measured: 0.14 s against 0.96 s, and 0.52 s against 3.53 s). The nightly line has it.
  - Evidence: `test_a_wait_the_nightly_let_go_explains_is_planned`, `test_memory_that_rises_three_nights_running_is_a_warning`, `test_a_let_go_that_did_not_run_fails`, `test_only_a_few_graph_reads_hold_a_thread`.
- Finding (third subagent review): the live check could excuse a second freeze next to the let-go, and the freed count also held ordinary garbage.
  - Fix: only the part of a wait that the let-go covers is excused, and ordinary garbage is counted apart.
  - Evidence: the same first test, and `test_ordinary_garbage_is_not_counted_as_stranded`.

- Finding (Orion, round 3): nobody had said where the live check can run, the first set-aside moves the whole live heap, and a test left the watch's thread running, which could do the nightly let-go inside another test.
  - Fix: the check says where to run and stops at once without a journal. It names the longest set-aside, and exits 2 when no let-go is left in the log. `stop()` ends the watch, in the test and in Hub's shutdown. The question about the first set-aside also led to the two pauses in the second trial above, both fixed.
  - Evidence: `test_without_a_journal_it_says_where_to_run`, `test_the_longest_set_aside_is_named`, `test_a_stopped_watch_leaves_nothing_behind`, `test_what_loaded_before_the_start_is_set_aside_before_it_is_walked`, `test_a_full_walk_does_not_make_the_next_collection_long`.
- Finding (fourth subagent review): no test covered the set-aside at the start, and one message of the live check could be false.
  - Fix: both.
  - Evidence: the fourth test in the line above.

## Restart required

Hub must be rebuilt and restarted. The post-pull deploy does that. Expect about 5 minutes without Hub, and any reply in progress is cut off.

## Risks / concerns

- Severity: low
- Concern: a reference cycle that is alive when survivors are set aside is freed only by the nightly let-go. One known case: a refused graph row keeps its error and one page of nodes (`orion/substrate/falkor_store.py`, `decode_page`).
- Mitigation: `hub_gc_let_go` logs memory before and after each night. Over 16,000 MB after it, or three nights running with 100 MB or more on top of the night before, means that this failed (about 13,000 MB before the change). The 100 MB is a guess: normal change from night to night is not measured yet. Fixing that case touches a shared file and would restart many services, so it is left out.

- Severity: medium, later
- Concern: on Python 3.12 the same case held nearly a whole replaced graph.
- Mitigation: clear those errors before Hub's Python is upgraded.

- Severity: low
- Concern: athena's journal held about 18 hours of log on 2026-12-31. Between about 05:00 and 11:30 UTC the live check may not find the last let-go.
- Mitigation: it then exits 2 and says so. Run it after 11:35 UTC.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6119
