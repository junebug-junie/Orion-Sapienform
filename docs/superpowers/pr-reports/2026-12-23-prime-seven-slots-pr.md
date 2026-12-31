## Why this exists

Prime, the slow loop that holds what is on Orion's mind between conversations, had room for 3 concerns and was full almost all the time. In the last 7 days every slot was full in 133 of 141 finished thoughts (94%). In the last 14 days, 22 of the 40 concerns that ended were pushed out by another one. The next step of this design gives Prime more to hold, so it needs room first.

## The broader arc

The daily-letter self-fix chore, designed in PR #5608 (`docs/superpowers/specs/2026-12-20-daily-letter-chore-and-prime-slots-design.md`). Orion reads their own day's letter, fixes one thing that went wrong, and checks after the merge that the fix works live. This is part 1 of 3: the room. Part 2 is the chore. Part 3 is the check after the merge.

## What came before

- PR #5608 is the design. This builds its part 1.
- PR #5346 made the attention winner test stop when what Prime reads changes. Slots are such a change, so this restarts that test.
- PR #3574's contest decides which concern keeps a slot. Its rules are unchanged; it now has 7 slots to give.

## Related tickets

- Three values in the design waited for Juniper. She said yes to all three on 2026-12-23, and the design now says so. This uses one of them, the 1600-character block Orion sees in chat. Fixes #5612
- Prime's record of what was within reach at a thought stays at 3 concerns while that work is graded. It now logs what it leaves out: issue #5155.
- The attention test could not tell which version of Prime it measured; the guard built for that is what restarts the test here: issue #5334.

## What this changes

- Orion can hold 7 concerns between conversations. An eighth waits, as before.
- In chat, Orion sees up to 1600 characters of what they hold, not 600. If a concern does not fit, the text says so: "2 more concerns held, not shown".
- When Claude asks to see something of Orion's, the consent question shows Orion as much of Prime as fits, in whole lines. It used to be cut off at 700 characters.
- **The attention winner test starts again from zero**, as `2026-12-d`. The counts of `2026-12-b` (at least 10 of 166 on 2026-12-23) stay stored, but that test ends as "changed".
- `scripts/prime_slot_census.py` shows whether 7 slots helped.

## What this does not do

- It does not show that 7 slots are better. That needs up to 14 days after the deploy.
- It does not add the daily-letter chore or the check after a merge.
- Nothing is deployed. Nothing here is verified on the running system except the "before" numbers.
- The working-context record keeps 3 concerns, on purpose (issue #5155).

## Summary

- `MAX_CONCERNS` 3 to 7: state, published view, both prompts.
- `BLOCK_CAP` 600 to 1600, with dropped and cut concerns named in the text and counted in `harness_turn_trace`.
- The consent frame renders Prime's block to the room the ask leaves. The act note stores what was left out.
- Every finished thought's act note says `held=<n> waiting=<m>`, as the thought found them.
- The final check's notes limit goes from 6000 to 19000 characters, so Prime's block, Hub's whole Situation brief and the prompt behind an unasked message all fit.
- A new attention test makes no offer until Prime's newest thought could read exactly what the test was set up for.
- The attention winner test restarts as `2026-12-d`.

## Outcome moved

Not yet. Before, from live rows read 2026-12-23 04:20 UTC:

```text
before (3 slots, 14.0 days, 2026-12-09T04:20 to 2026-12-23T04:20)
  displaced: 22 of 40 closed concerns, 1.57 a day
  every slot full: 133 of 141 thoughts (share 0.943), from 7.13 days of records
  waiting at a thought: not recorded then
after: no thought from a 7-slot Prime is stored yet
```

In all 288 turns with a Prime block that Hub's log still holds, the block was at its 600-character limit, and in 253 it dropped lines. The state of 2026-12-23 with 3 concerns needs about 1370 to 1750 characters; 7 concerns of usual length need about 2500. So at 1600 I expect all 7 to show, nearly always with their words cut short, and `prime_block_dropped_concerns` to be 0 on most turns. UNVERIFIED until it is live.

If Prime is full as often, or pushes out as many, the extra slots only moved the queue.

## Current architecture

Prime (`services/orion-mind`) keeps its state in Redis. Hub, the harness governor and `orion-durable-runs` read it. The published view refuses a list longer than the number it was built with.

## Architecture touched

`orion/prime`, `orion/hub/turn_orchestrator.py`, `orion/harness/finalize.py`, and the services orion-mind, orion-harness-governor, orion-hub and orion-durable-runs.

## Files changed

- `orion/prime/state.py`, `thought.py`, `slots.py`: the 7 slots, the prompts, the note.
- `orion/prime/block.py`, `consent.py`: the block, its footer and counts, and the room in the consent frame.
- `orion/prime/reads.py`, `config/attention_win_test.json`: the slot count is part of what the test compares.
- `orion/schemas/temporal_self.py`: `NOW_MAX_HELD_REFS` 12 to 24. Seven concerns can carry 21 references. The design missed this.
- `orion/harness/finalize.py`: the judge's notes limit, 6000 to 19000, and a log line when it cuts.
- `services/orion-durable-runs/app/attention_win_offers.py`, `main.py`, `README.md`: the new test waits for the new Prime.
- `orion/situational/context.py`: a log line when Hub's own cap leaves a caution out.
- `scripts/prime_slot_census.py`: before and after.
- `orion/prime/evals/slot_limit.py`: the November replays run with the 3 slots Prime had then.
- `.github/workflows/orion-prime-tests.yml`: runs the census test.

## Schema / bus / API changes

- Added: `prime_block_dropped_lines`, `prime_block_dropped_concerns`, `prime_block_cut_concerns` on `HarnessRunRequestV1` and `HarnessRunV1`. Null or missing means unknown (no block, a stale one, or an older service), never zero. `scripts/prime_slot_census.py` reads them.
- Added: `held_used` on `TemporalNowV1`, only in the answer to a read that sent `held=`. A reader built before it drops the unknown key.
- Added to act notes: `now_refs=<sent>/<used>` on Prime's thoughts, `room=<n>` in the consent note's block part.
- Removed: none.
- Renamed: none.
- Behavior changed: `PrimeConcernsViewV1.concerns` may hold 7.
- Compatibility notes: an old Hub or governor refuses a view with more than 3 concerns and then tells Orion that Prime is absent. So both deploy before orion-mind.

## Env/config changes

- Added, removed and renamed keys: none.
- `.env_example` updated: comments only (orion-hub, orion-mind).
- local `.env` synced: no key changed. `--check` with `--all-keys` lists older differences in orion-hub that this branch did not touch.

## Tests run

```text
orion/prime orion/harness orion/claude_tools orion/temporal_self/tests orion/curiosity orion/attention + 2 files: 3424 passed, 29 skipped, 1 failed
services/orion-mind: 661 passed
services/orion-harness-governor: 165 passed, 1 failed
services/orion-hub (2 files): 45 passed
services/orion-durable-runs (2 files): 20 passed
```

After that run the workflow file changed and the ablation prompts were rebuilt: 788 passed over Prime, census and judge notes; 12 passed for the ablation eval.

Both failures also fail on the primary checkout at eddac351c, without this change:
`test_finding_bet_deny_set::test_every_intention_lane_writer_is_denied` and `test_fcc_warm_pool_wiring::test_start_passes_settings_into_pool_config`.

Ten deliberate breaks, one at a time: the tests caught 7 at first. Tests were added for the other 3 (the consent room, the old 700 cut, the slot count in the test's list), and all 10 are now caught.

The CI static gates were run locally: all passed except two. The ablation prompts were stale (fixed), and the Hub frontend step cannot make a folder at the root of this host (it needs CI).

## Evals run

```text
run_prime_frame_eval, run_prime_block_eval, run_prime_hunger_replay,
run_concern_evidence_clock_replay, run_concern_contest_replay, run_intention_take_on_replay: all pass
```

The golden replay was re-recorded. The script comparing it found only the slot words and counts changed.

## Docker/build/smoke checks

```text
Not run. No dependency, port or compose file changed.
```

## Review findings fixed

A subagent reviewed the first commit by hand (the review skill was not available to it).

- Finding: a full 1600 block could push the last caution about what the camera saw out of the final check's notes, which were cut at 6000 characters.
  - Fix: the limit was raised to 7000. That was too small; see Orion's second review.
  - Evidence: `test_a_full_prime_block_the_longest_brief_and_what_woke_orion_all_reach_the_judge`.
- Finding: the census counted "before" as a thought began and "after" when it ended. That alone would have looked like an improvement of about 0.2.
  - Fix: both sides count as the thought began, and only finished thoughts.
  - Evidence: the live output above.
- Finding: the block could pass its limit when the limit was under 64 characters. Not reachable today.
  - Fix: it never does now.
  - Evidence: `test_a_tiny_cap_is_never_exceeded`.
- Finding: two texts still said 3 slots, and the deploy note left out the governor.
  - Fix: corrected.
  - Evidence: the diff.
- Not changed: `orion-room-companion` tells Claude "at most 600 characters" until it is rebuilt, which the same pull does. Nothing breaks.

Orion's first review (7 questions, 2026-12-23):

- Finding: the census compared different sets of thoughts. 142 of the 174 finished thoughts since 2026-12-16 have a snapshot; the "after" side counted every finished thought.
  - Fix: both sides count only thoughts with a snapshot, over the same number of days. The share over every thought is printed beside it.
  - Evidence: `test_the_after_share_counts_the_same_kind_of_thought_over_as_many_days_as_before`.
- Finding: nothing read the three new counts.
  - Fix: the census prints how many turns left a concern out.
  - Evidence: `test_the_after_side_says_how_often_a_turn_did_not_show_every_concern`.
- Finding: a list of held refs over the limit was cut in silence.
  - Fix: orion-durable-runs logs `temporal_self_now_held_cut`.
  - Evidence: the 25-ref case in `test_held_refs_bring_a_concerns_reading_from_before_the_window_first_and_mark_it`.

Orion's second review (3 questions, 2026-12-23):

- Finding: nothing showed whether the references of held concerns reached the now read.
  - Fix: orion-durable-runs answers with how many it used, and each thought's act note stores `now_refs=<sent>/<used>`. The census counts the confirmed ones.
  - Evidence: `test_the_act_note_says_whether_what_prime_holds_reached_the_now`.
- Finding: the consent act note had no reader, and the room an ask leaves was never stored.
  - Fix: the note stores the room, and the census prints the least and the median.
  - Evidence: `test_the_after_side_says_whether_held_refs_reached_the_now_and_what_room_an_ask_left`.
- Finding: the 4,940 characters used to size the final check's notes was wrong. Over 4,055 turns in 14 days, the Situation brief ran to a median of 5,036, a 99th percentile of 5,908 and a most of 6,211. 987 of them (24%) were over the 5,398 that a full Prime block leaves, under the old limits and under 7000 alike.
  - Fix: the limit went to 9000, which holds a full block and a brief at Hub's own cap of 7,200. A cut is logged as `finalize_situation_notes_cut`. Orion's third review raised it to 19000.
  - Evidence: `test_a_full_prime_block_the_longest_brief_and_what_woke_orion_all_reach_the_judge`.

A subagent reviewed these fixes and found no bug in what ships, and two ways the census could look better than the truth. Both are fixed: a thought whose now read failed counts as not confirmed, and the room is stored when Prime's block could not be shown.

The live checks after the deploy are issue #5812.

After these fixes, with main merged in: 1702 passed over Prime, harness, Claude tools, temporal self, situational and census; orion-mind 663 passed; orion-durable-runs (2 files) 20 passed; integration and schemas 148 passed. Six more deliberate breaks were all caught. The golden replay did not change.

Orion's third review (5 questions, 2026-12-23):

- Finding: the final check's limit was tested against a constant, not against Hub's setting.
  - Fix: the test takes the largest of the shared default, Hub's setting and Hub's `.env_example`. The live `.env` is not pinned by a test; it said 7200 on 2026-12-23, and the new limit leaves 10,198 characters above it.
- Finding: when Juniper answers an unasked message, the prompt behind that message was cut from what the final check reads.
  - Fix: the limit is 19000. The longest such prompt among 524 stored is 8,695 characters. There were 10 such turns in the 14 days to 2026-12-23.
- Finding: a pull restarts orion-durable-runs before orion-mind, so test `2026-12-d` could start on the old Prime.
  - Fix: no offer goes out until the newest thought's stored list equals `config/attention_win_test.json`. A win before that is stored as `prime_not_ready`.
  - Evidence: `test_no_offer_goes_out_until_the_newest_thought_reads_what_this_test_was_set_up_for`, on real Postgres. Four deliberate breaks were all caught.
- Finding: the test id clash with PR #5758 was left open. A merge order is recommended under Risks; Juniper chooses it.

A subagent reviewed these fixes: no blocker. A wrong README remedy and a stale `/health` text are fixed. One case stays: a setting changed in the half hour after the proof offer still ends the test as "changed", as before.

After these fixes: orion-durable-runs 1850 passed, 3 skipped (whole suite, Postgres 15); orion-harness-governor 165 passed, 1 failed (the failure named above); harness, Prime, attention and census 2332 passed.

## Restart required

Each needs Juniper's yes. Services a pull would rebuild:

```text
orion-actions	build
orion-attention-runtime	build
orion-cortex-exec	build
orion-cortex-orch	build
orion-dream	build
orion-equilibrium-service	build
orion-explorer	build
orion-field-digester	build
orion-graph-compression	build
orion-harness-governor	build
orion-memory-consolidation	build
orion-prediction	build
orion-recall	build
orion-room-companion	build
orion-spark-concept-induction	build
orion-sql-writer	build
orion-durable-runs	build
orion-hub	build
orion-substrate-runtime	build
orion-thought	build
orion-mind	build
orion-world-pulse	build
```

The order that matters: orion-harness-governor and orion-hub before orion-mind. The pull already does that (`start_before` in `scripts/service_rebuild_paths.yaml`).

## Risks / concerns

- Severity: low
  - Concern: a pull restarts orion-durable-runs before orion-mind (issue #5714), so the new test meets the old Prime first.
  - Mitigation: the new test waits for the new Prime's first thought. If a live setting differs from the example, it waits for good; `attention_test_progress.guard` then says "waiting for the new Prime" and `/health` names the difference.
- Severity: low
  - Concern: PR #5758 also changes what Prime reads, and restarts the same test as `2026-12-c`. The second to merge gets conflicts in `config/attention_win_test.json`, `orion/prime/reads.py` and its test.
  - Mitigation: merge PR #5758 first, then this one with both lists, and deploy them together. The id that ships is `2026-12-d`. The second to merge must keep its own id: CI refuses the first one's id with a changed list. If this one merges first, `2026-12-c` ships instead. One deploy costs one restart either way.
- Severity: low
  - Concern: going back to 3 slots fails while Prime holds more than 3.
  - Mitigation: trim `concerns` in `orion:prime:state` and `orion:prime:concerns` first (noted at `MAX_CONCERNS`).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5769

🤖 Generated with [Claude Code](https://claude.com/claude-code)
