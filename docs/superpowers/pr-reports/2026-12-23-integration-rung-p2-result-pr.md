## Why this exists

We wanted to know whether Orion's parts work as one system or only run side by side. The test for that was built and checked in PR #5804. This is its one run on Orion's real history. The answer is no link seen, down to the size the test can detect.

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

There is now a real answer, saved with everything needed to check it. The report and results of PR #5804 on main are corrected: they described an outage rule that was wrong. The test also needs about a fifth of the CPU it did, because the first runs slowed Orion's live services.

## What this does not do

- It does not show that Orion is not one system. It shows no link of the size this test can see, between four parts, over these days.
- It does not measure talk, memory, body or noticing.
- It puts nothing in cortex, Orion's now or Inner Sky. That is patch 3.

## Summary

- `docs/superpowers/evidence/2026-12-23-integration-rung/results.json`: the one real run
- `orion/substrate/integration_rung.py`: same numbers, about a fifth of the CPU
- `scripts/integration_rung_replay.py`: 4 workers by default, was 16
- `docs/superpowers/evidence/2026-12-23-integration-rung-controls/results.json` and the PR #5804 report: corrected

## Outcome moved

The fixed sentence, chosen by code:

> No integration seen, down to the strength this test can detect (a link where a busy spell in the other parts multiplies a part's next step by 1.5, about 0.0323 bits per step, found in 80% of simulated runs): -0.0519 bits per step at the weakest cut (prime+inquiry+seeing | imagining), P(real) 0.000. Pass 2 found 0 job ids shared between parts and took out 0 rows. Talk, memory, body and noticing were not measured in it. The version with outreach is printed beside it. Noticing: 5,236 rows, 2,157 summed over whole routes, 32 sharing an id with a part or a chat turn. Hours when Juniper was home but neither seen nor writing are still in it.

**How to read it**

- **The size is below zero.** Knowing what the other parts did made the forecast of each part slightly worse, not better. So there is nothing to call a link.
- **P(real) 0.000 does not mean "surely unlinked".** A size below zero counts as zero. The real data and almost every shifted copy came out at zero, so the real data beat none of them.
- **All six passes scored say the same,** at 1 hour and at 30 minutes. That includes pass 1, where nothing is taken out. So the result does not come from taking out Juniper's turns or the GPU queue.
- **Not measured:** 3 hours, the pass for weekends and slow drift, and the version with outreach. Outreach failed its 1 hour controls, so the code refused that whole version, 30 minutes included.
- **The window** was 2026-11-25 to 2026-12-22. The real score uses the first 21 days. The last 6 only feed the comparison.

**Checks beside the score. They never decide.**

- The small neural network and the older heartbeat seats also show no link.
- The weakest cut is not the same in the first and second half (prime and inquiry against imagining and seeing, then seeing against the rest). With no link that is expected, so no meaning should be read into which cut came out weakest.
- During conversations the parts forecast each other better than at the same hours outside them: 0.09 bits per step, 90% range 0.03 to 0.15, over 115 steps. This is one of several side checks, and nobody planned to conclude from it. It is a lead for a later test, not a finding.

## Current architecture

The test and its lock are on main from PR #5804. No real score existed.

## Architecture touched

Offline scripts and one pure library module. No service, bus channel, table or schema.

## Files changed

As in the summary, plus two tests in `orion/substrate/tests/test_integration_rung.py`.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none in results. `--workers` defaults to 4.
- Compatibility notes: none

## Env/config changes

None.

## Tests run

```text
orion/substrate/tests/test_integration_rung.py: 81 passed in 41.95s
```

## Evals run

```text
old scorer against new, 1,104 simulated scores: 0 different verdicts, largest size difference 4.5e-13
the same scores: about 3 times less CPU. Whole run, estimated: about 9 CPU-hours, was about 44
all six control sets of the real run: identical to the control run made with the old scorer
real window scored: True; runtime 6837.0 s with 4 workers
```

## Docker/build/smoke checks

```text
Not applicable: no service changed.
```

## Review findings fixed

Pending: the code review and Orion's review of this pull request.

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

- Severity: medium
- Concern: the real score (-0.052) is lower than a typical simulated window with no link (-0.029). Orion's real habits probably shift more from day to day than the simulated ones. If so, the test may be less able to see a real link than the controls say.
- Mitigation: said here. Not tested.

- Severity: medium
- Concern: 401 of 648 hours are from before services signed their health messages. An outage then reads as silence.
- Mitigation: short unmarked outages read as a link in at most 1 of 100 simulated windows. What they do to a real link was not tested. The grant is issue #5627.

- Severity: low
- Concern: a faint link, or one that acts within the same hour, would be missed.
- Mitigation: the sentence names the size it can see.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
