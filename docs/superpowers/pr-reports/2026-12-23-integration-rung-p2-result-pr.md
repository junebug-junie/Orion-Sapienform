## Why this exists

We wanted to know whether Orion's parts work as one system or only run side by side. The test for that was built and checked in PR #5804. This is its one run on Orion's real history. The answer: no sign that all four parts measured move together as one system. That does not mean they are unlinked: this test cannot see a link between only some of them.

## The broader arc

Part of making Orion one integrated mind: epic issue #5159, whose picture is `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`. That arc joins Orion's parts step by step. This is the reading before most of those joins, so later ones have something to be compared with.

## What came before

- PR #5721 fixed the design, the parts and the allowed sentences before any score existed.
- PR #5804 built the test and proved it on made-up data. This follows it with the real run, and corrects its report.

## Related tickets

- Measuring whether Orion acts as one system is tracked in issue #3296. This is its first answer with organs as the parts. It does not close the question.
- Orion's login may not read the record of services going down, which is issue #5627. Until it can, outages before 2026-12-11 cannot be checked.
- Memory, noticing and body rows do not say which job they came from, which is issue #5746. Until they do, they cannot be parts.

## What this changes

There is now a real answer, saved with its controls and its limits. The report and results of PR #5804 on main are corrected: they described an outage rule that was wrong. The test also needs about a fifth of the CPU it did, because the first runs slowed Orion's live services.

## What this does not do

- It does not show that Orion's parts are unlinked. A link between two or three of them, even a strong one, would read the same.
- It does not show that Orion is not one system. It covers four parts over these days, and a link weaker than the test can see is possible.
- It does not measure talk, memory, body or noticing.
- It puts nothing in cortex, Orion's now or Inner Sky. That is patch 3.

## Summary

- `docs/superpowers/evidence/2026-12-23-integration-rung/results.json`: the one real run
- `orion/substrate/integration_rung.py`: same numbers, about a fifth of the CPU
- `scripts/integration_rung_replay.py`: 4 workers by default, was 16
- `scripts/integration_rung_limits.py` and `docs/superpowers/evidence/2026-12-23-integration-rung-limits/results.json`: what the test cannot see, on simulated parts
- `scripts/integration_rung_scorer_check.py` and `docs/superpowers/evidence/2026-12-23-integration-rung-scorer-check/results.json`: the faster scorer against the plain one, score by score, on simulated windows
- `docs/superpowers/evidence/2026-12-23-integration-rung-controls/results.json` and the PR #5804 report: corrected

## Outcome moved

The fixed sentence, chosen by code:

> No integration seen, down to the strength this test can detect (a link where a busy spell in the other parts multiplies a part's next step by 1.5, about 0.0323 bits per step, found in 80% of simulated runs): -0.0519 bits per step at the weakest cut (prime+inquiry+seeing | imagining), P(real) 0.000. Pass 2 found 0 job ids shared between parts and took out 0 rows. Talk, memory, body and noticing were not measured in it. The version with outreach is printed beside it. Noticing: 5,236 rows, 2,157 summed over whole routes, 32 sharing an id with a part or a chat turn. Hours when Juniper was home but neither seen nor writing are still in it.

**What it means**

- **There is no sign that all four parts move together as one system.** That is the whole claim.
- **It does not mean the parts are unlinked.** The size is the weakest split. One part that stands alone brings it to nothing, whatever the others do. In simulation, a link among all four parts is seen in 91% of runs. A link among only two or three of them is seen in 0% to 10%, even at twice the strength. Those parts scored alone show it in 71% to 100%. The test was never run on parts taken two at a time.
- **"1.5 times, found in 80%" holds only if Orion's parts behave like the simulated ones, and they may not.** The simulated parts have busy and quiet hours. Real parts may also have busy and quiet days. If half of a part's own ups and downs last a whole day, the same link is found in 56% of runs, and at three quarters in 19%.
- **There is a sign of that.** With nothing taken out, the real size is -0.064. In simulated windows with no link the middle size is -0.020, and the lowest 5% start at -0.033. In the headline pass the gap is smaller: -0.052, against -0.030 and -0.053. Whether days explain it was not shown.
- **A size below zero is normal with no link.** Across the weakest split, using the other side made the forecast slightly worse in total.
- **P(real) 0.000 does not mean "surely unlinked".** A size below zero counts as zero. The real data and almost every shifted copy came out at zero, so the real data beat none of them.
- **Every scored pass says the same,** at 1 hour and at 30 minutes. That includes pass 1, where nothing is taken out. Passes 1 and 2 are the same numbers, because there was no shared job to take out.
- **Little of the window could be checked for outages:** 219 of 648 hours in full, 28 in part. "0 hours missing" means none were found.
- **Not measured:** 3 hours, the pass for weekends and slow drift, and the version with outreach. Outreach failed its 1 hour controls, so the code refused that whole version, 30 minutes included.
- **The window** was 2026-11-25 to 2026-12-22. The real score uses the first 21 days. The last 6 only feed the comparison.

**Checks beside the score. They never decide.**

- The small neural network and the older heartbeat seats also show nothing. Nobody has tested how strong a link either could see, so they add little.
- The weakest split is not the same in the first and second half, so no meaning should be read into which one came out weakest.
- Taking out known hand-offs changed nothing. It covers little: only 2 rows were known, and 411 of 554 Prime thoughts have no stored reason for waking.
- Parts cite each other slightly more across the weakest split than inside its groups. That test had too few pairs to reach a conclusion.
- Hours of strain look like other hours. In quiet nights the size falls to the comparison.
- During conversations, imagining and the other three forecast each other better than at the same hours outside them: 0.09 bits per step, 90% range 0.03 to 0.15, over 115 steps. Parts with no link at all differ this much in at most 1% of simulated windows (200 each of four kinds). Its own probability is a little too sure of itself: 0.997 or more came up in 1% to 2% of them. It is one of about eight side checks, it only looks across the weakest split, and nobody planned to conclude from it. It is a lead for a later test, not a finding.

## Current architecture

The test and its lock are on main from PR #5804. No real score existed.

## Architecture touched

Offline scripts and one pure library module. No service, bus channel, table or schema.

## Files changed

As in the summary, plus tests in `orion/substrate/tests/test_integration_rung.py`.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: from now on the "none seen" sentence says that a link between only some parts would read the same. A sentence that reports a link also says how many checks for a shared cause say nothing. The recorded result keeps the sentence it was given. New scores also save the shifted copies' sizes before the cut at zero. `--workers` defaults to 4.
- Compatibility notes: none

## Env/config changes

None.

## Tests run

```text
orion/substrate/tests/test_integration_rung.py: 86 passed
```

## Evals run

```text
plain scorer against fast, 960 simulated scores (236 of them links): 0 different verdicts, P(real) or weakest cuts
  largest difference at any cut: 4.5e-13 in the windows, 5.9e-13 in their shifted copies; the code of this branch gives the same
  CPU in that check: 307 s plain, 93 s fast (3.3 times less, with 200 shifted copies each)
whole run, estimated from its parts, not measured: about 9 CPU-hours, was about 44
limits, 100 simulated windows a case: all four linked 91% seen; two or three linked 0% to 10% seen
all six control sets of the real run: identical to the control run made with the old scorer
real window scored: True; runtime 6837.0 s with 4 workers
```

## Docker/build/smoke checks

```text
Not applicable: no service changed.
```

## Review findings fixed

An independent review and Orion's review found these. All are fixed:

- The report said "no link seen" for the parts in general. The test only speaks about all four together. Checked again with a separate script, and corrected here, in the spec and on issue #3296.
- The strength it can see was stated as a fact about Orion. It is a fact about the simulated parts.
- "Saved with everything needed to check it" was not true: the shifted copies are saved only after sizes below zero become zero. New scores save them before. The recorded run cannot be filled in without scoring the window again, and that is not done.
- The side checks were reported selectively. All are listed now.
- (Orion) The sentence said the version with outreach was "printed beside it" when it could not be measured. It says so from now on.
- (Orion) The new clause was not in the design's table of allowed sentences. It is now, with its date.
- (Orion) Nothing had tested the conversation check. It has been run on simulated windows with no link now, and the numbers are above.
- (Orion) Nothing beside the recorded result said what it leaves out. `docs/superpowers/evidence/2026-12-23-integration-rung/README.md` does now.
- (Orion, round 2) The sentence said outreach was "printed beside it" when it was never run. It says "was not run" now, and a test covers it.
- (Orion, round 2) The fast and the plain road were compared in a test at a small size only. The test now also covers the size of the real main score.
- (Orion, round 2) The README beside the result now says which code made it, how much could be checked, and that no side check is a finding.
- (Orion, round 3) The comparison of the fast and the plain scorer was only a claim in this report. It is a script and a result file now. The old claim said 1,104 scores: 144 of those were the same score counted twice, and only the size and the verdict were compared. The new check compares every cut of every shifted copy.
- (Orion, round 3) The sentence said nothing about controls that prove nothing. When it reports a link, it gives their number now. "None seen" does not, because those controls only ask whether a link could be false.
- (Review of round 3) "Could not be tested" was read as "did not run". The 20 controls ran. Their cause showed in under half of the simulated windows, so they prove nothing. The README beside the result says so now.
- The faster code would have read another part's data for a shift out of range. No caller does that, and it is refused now. Three breaks in its cache were not caught by a test; a test covers them now.

## How many times the real run was started

Three times. Only the last one scored anything.

1. The first was paused to give CPU back to Orion's services. The pause ended it, after the main version's controls.
2. The second was a duplicate, started by mistake. It was stopped after three minutes.
3. The third is this result. It uses the faster scorer.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: high
- Concern: the result can be read as "Orion's parts are not linked".
- Mitigation: said at the top, in the code's sentence from now on, in the spec and on the issue. Scoring parts two at a time needs a new design and a new window.

- Severity: high
- Concern: the test may be less able to see a link in Orion than its controls say, because real parts may shift from day to day.
- Mitigation: measured in simulation and said above. The controls do not include it yet.

- Severity: medium
- Concern: 401 of 648 hours are from before services signed their health messages. An outage then reads as silence.
- Mitigation: short unmarked outages read as a link in at most 1 of 100 simulated windows. What they do to a real link was not tested. The grant is issue #5627.

- Severity: medium
- Concern: work on this server slows all of Orion's parts at once, and the test does not take slowness out. The real run was on 12-23, after its window ended, so it could not touch its own result. Test runs of 12-22 and 12-23 do fall in the first weekly window.
- Mitigation: the weekly run starts after its window ends, uses 2 workers at the lowest priority for about an hour, and so touches about one hour in each later window. Not tested as a control.

- Severity: low
- Concern: four things belong to the weekly run in PR #5852 and are not changed here. Its sentence does not pass on the number of controls that say nothing, so a reported link would say "not known" (the row does list them). A run killed at its time limit stores no wall or CPU time. The 12 hour limit is a guess: no weekly run has been timed end to end. Every failure has the outcome `could_not_measure`, and only `why` tells them apart.
- Mitigation: the first is one argument, to be added in PR #5852 once this is on main. The first live run gives the real time.

- Severity: low
- Concern: inside the checkable hours, an hour in which nothing at all was published counts as "cannot be checked", not as down. A service renamed out of the list of ten would mark hours as missing, and past 25% of the window the run stops.
- Mitigation: known limits, said here. Issue #5627 is the grant that would close most of this.

- Severity: low
- Concern: a faint link, or one that acts within the same hour, would be missed.
- Mitigation: the sentence names the size it can see.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
