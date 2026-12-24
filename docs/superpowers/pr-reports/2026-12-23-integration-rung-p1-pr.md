## Why this exists

Nobody can say yet whether Orion's parts work as one system or only look busy at the same time. The last attempt measured service meters, not Orion's own organs, so its "no" said little. This builds a fairer test and proves it on made-up data first. Nothing real is scored here.

## The broader arc

Part of making Orion one integrated mind: epic issue #5159, whose picture is `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`. That arc joins Orion's parts step by step. This test is how we would see whether joining them made a difference.

## What came before

- PR #5721 fixed the design: which parts, which rules, which sentences are allowed. This builds its patch 1.
- PR #4204 set the rhythm design this is step B2 of, and chose organs as the parts.
- PR #3896 let the older heartbeat replay fill holes from the ledger. This lets it score across the holes that remain.

## Related tickets

- The measurement of whether Orion acts as one system is tracked in issue #3296. This builds the test and does not close it.
- The older heartbeat replay threw away all but its longest unbroken stretch of history, which is issue #3897. It was closed as parked. This fixes it.
- Memory, noticing and body rows do not say which job they came from, which is issue #5746. Until they do, they cannot be parts here.

## What this changes

There is now a command that checks the test against made-up Orions with known answers, and says what the test can and cannot see. It can score the real window only after every check passes in the same run, and only with a flag that has not been used. Nothing changes for Orion or in the running system.

## What this does not do

- It gives no answer about Orion. That is patch 2, and needs Juniper's yes.
- It does not measure talk, memory, body or noticing.
- It puts nothing in cortex, Orion's now or Inner Sky. That is patch 3.

## Summary

- `orion/substrate/integration_rung.py`: the frozen parts, copy removal, shared causes, a held-out score, the whole-day null and the allowed sentences.
- `orion/substrate/integration_rung_controls.py`: eight controls on simulated windows, and the rule that locks the real score.
- `scripts/integration_rung_replay.py`: reads as Orion's own login, runs the controls, writes the evidence. `--score-real` is locked behind them.
- `demon.py` gains whole-day shifts and hole-aware fitting. Results without holes are bit-identical to main.
- `demon_network_replay.py` scores every unbroken run and reads through Orion's login, because its old superuser login no longer works.
- The design moves to rev 7, with every change the controls forced.

## Outcome moved

All controls pass at 1 hour and 30 minutes, for the main version (100 simulated windows each). Smallest link found in 80% of windows at 1 hour: a busy spell in the other parts makes a part 1.5 times as active the next hour.

With outreach added, the 1 hour step is "not measured". It needs a link of 1.8 times, and the real parts leave room for about 1.6. It passes at 30 minutes, without the strict pass.

The pass that takes out weekends and slow drift is "not measured" at either step. So a link the real run finds cannot be cleared of those two causes.

The 3 hour step fails its own controls, because it cannot see even a strong link. It will not be printed.

The heartbeat replay now uses 7,794 of 8,069 complete buckets (96.6%), in 9 runs.

**What the controls found wrong in the design (fixed in rev 7):**

- A slow GPU queue read as integration. Only three hours of it were being taken out.
- The existing linear score is graded on its own training rows, not on held-out days.
- Nothing marked an outage. An hour is now left out when a service the parts need sent no health message for a complete five minutes. None was: 0 of 219 hours checked in full, 0 of 28 checked in part. The other 401 hours are older than that record and cannot be checked.
- A weekend dip or a lasting change shared by all parts can read as a link. It is now checked, and named in the sentence.

## Current architecture

`demon.py` had the cut search and a null, used by one replay on heartbeat seats. That replay scored one stretch, 11-25 to 12-02. Nothing measured Orion's organs.

## Architecture touched

Offline scripts and one pure library module. No service, bus channel, table or schema.

## Files changed

- `orion/substrate/integration_rung.py`, `orion/substrate/integration_rung_controls.py`: new, above
- `scripts/integration_rung_replay.py`: the command
- `scripts/integration_rung_real.py`: the locked real run and the checks beside it, written before any score exists
- `orion/substrate/demon.py`, `scripts/demon_network_replay.py`: holes, whole-day shifts, every run
- `orion/substrate/tests/test_integration_rung.py`: 79 tests
- `.github/workflows/integration-rung-tests.yml`: runs them
- `docs/superpowers/specs/2026-12-22-integration-over-now-organs-design.md`: rev 7
- `docs/superpowers/evidence/2026-12-23-integration-rung-controls/results.json`: the control run

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `demon.lag_k_model` used to give NaN on missing values. It now leaves holes out.
- Compatibility notes: new `demon.py` arguments are optional and off.

## Env/config changes

None.

## Tests run

```text
integration file: 79 passed (on the merged code)
demon, demon network and whole-body files: 79 passed
heartbeat seat rollup (it uses demon.py): 39 passed in 14.46s
the 40 static gate test commands from orion-static-gates.yml, run locally: all pass

CI: test_missed_turns_pg failed once. It fails between midnight and 2 AM Denver (issue #5423, fixed by open PR #5760).
```

17 deliberate breaks were tried on copies of the code. All 17 now fail a test. The review had found 15 that got past the first tests.

## Evals run

```text
scripts/integration_rung_replay.py --runs 100
[main] 1.0 h controls: passed; can see: a link where a busy spell in the other parts multiplies a part's next step by 1.5, about 0.0323 bits per step, found in 80% of simulated runs
[main] 0.5 h controls: passed; can see: a link where a busy spell in the other parts multiplies a part's next step by 1.5, about 0.0171 bits per step, found in 80% of simulated runs
[main] 3.0 h controls: FAILED; can see: not known
[with_outreach] 1.0 h controls: FAILED; can see: a link where a busy spell in the other parts multiplies a part's next step by 1.8, about 0.0407 bits per step, found in 80% of simulated runs
[with_outreach] 0.5 h controls: passed; can see: a link where a busy spell in the other parts multiplies a part's next step by 1.5, about 0.0137 bits per step, found in 80% of simulated runs
[with_outreach] 3.0 h controls: FAILED; can see: not known
real window scored: False
```

The simulated windows were run at commit ba2cefbde. Two later commits, 0e9e1c082 and 26e1c9101, changed how results are judged and how hours are counted, not the simulation. So `results.json` holds those same simulated rates, judged by the merged rules, with the health counts read again by the merged code. The same steps pass and fail. As a check, the old rules applied to the same rates give the old output exactly.

## Docker/build/smoke checks

```text
Not applicable: no service changed.
```

## Review findings fixed

- Finding: the pass rule ignored leaks above the first visible strength.
  - Fix: judged up to the strongest driver the real parts leave room for. The rest is listed.
  - Evidence: `test_judge_fails_on_a_leak_above_the_first_strength_that_shows`
- Finding: a cause that never showed counted as passed.
  - Fix: a driver with no visible version fails as "not tested".
  - Evidence: `test_judge_fails_on_a_blind_test_an_outage_and_a_cause_that_never_shows`
- Finding: `--runs 1` could unlock the real score, and a broken side check could lose it.
  - Fix: at least 100 runs are required. The score is saved before any side check.
  - Evidence: `test_the_real_score_needs_the_full_controls`, `test_a_broken_side_check_does_not_take_the_score_with_it`
- Finding: weekends and lasting changes read as links.
  - Fix: control 7, and a pass that takes them out and is named in the sentence.
  - Evidence: `test_control_7_a_weekend_reads_as_a_link_until_slow_changes_are_taken_out`
- Finding: nothing proved that a controls-only run never looks at how the real parts line up.
  - Fix: the whole command runs in a test with a guard on every score and correlation.
  - Evidence: `test_a_controls_run_never_looks_at_how_the_real_parts_line_up`

Orion's review, round 1:

- Finding: the outage rate never reached the sentence, and nothing marked an outage.
  - Fix: a control with short outages gives the rate the sentence carries. The first rule for marking an outage was wrong and was replaced in round 2.
  - Evidence: `test_the_sentence_says_what_is_not_ruled_out`
- Finding: the noticing counts in the sentence were typed in, so a moved window would print old ones.
  - Fix: counted in the same run.
  - Evidence: `test_the_real_run_refuses_after_a_failed_control_and_works_after_a_pass`
- Finding: the version with outreach read with the same authority as the main one.
  - Fix: its sentence says it never replaces the main result.
- Finding: 200 null draws, no recorded seed, uneven workflow paths, "not printed" for a blind grain.
  - Fix: every whole-day arrangement (840) for the real score, seeds in the output, equal paths, "not measured".

Orion's review, round 2:

- Finding: one part can go quiet alone, and no control tried it.
  - Fix: control 5 now silences each part that ever falls silent, and prime with imagining. The worst rate over all passes is 1 in 100. When a link is seen, the sentence carries the headline pass's own rate.
  - Evidence: `test_short_outages_only_hit_parts_that_ever_fall_silent`
- Finding: job traffic was read as a sign of life. An idle service has none, so real quiet was being thrown out.
  - Fix: only a missed health message marks an outage.
  - Evidence: `test_an_hour_is_missing_when_a_needed_service_was_down_not_when_it_was_idle`
- Finding: a pass that cannot see a link still gave a verdict.
  - Fix: it is not scored and reads "not measured".
- Finding: no control used a shared cause of only two parts.
  - Fix: control 8 tries every pair, in both orders. In the main version passes 3a and 3b read it as a link in at most 2 of 100 windows.
  - Evidence: `test_judge_fails_on_a_pair_leak_and_carries_the_worst_outage_rate`, `test_control_8_fails_when_its_cause_shows_in_no_pair`

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium
- Concern: when the parts' own jobs fill the GPU queue, the strict pass finds a real link of the detectable size in only 21% of simulated windows. The likelier result is "linked, but it cannot be told apart from sharing one GPU queue".
- Mitigation: that rate travels with the sentence.

- Severity: low
- Concern: long outages nobody marked can read as a link (61% of simulated windows in pass 1, 46% in pass 3). An outage before 2026-12-11, or of `orion-dream` at any time, still cannot be told from silence.
- Mitigation: no needed service was down in any hour that can be checked. Short outages of one to two hours read as a link in at most 1 of 100 windows, for all parts or some. That rate travels with the sentence. The table that would settle the rest needs a grant (issue #5627).

- Severity: medium
- Concern: a link too faint for pass 3 can be worded as explained by a shared cause (6% of simulated windows at the detectable strength).
- Mitigation: the rate is in the evidence.

- Severity: low
- Concern: a very strong GPU queue still leaks through pass 3. That is stronger than the real parts leave room for.
- Mitigation: listed in the output as leaks beyond the limit.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5804

🤖 Generated with [Claude Code](https://claude.com/claude-code)
