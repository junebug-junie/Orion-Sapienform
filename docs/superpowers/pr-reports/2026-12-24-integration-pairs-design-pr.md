## Why this exists

Orion's parts are meant to act on each other's work, and mostly they do not. This design shows where that breaks, from Orion's own records, and proposes how to find the first fix.

## The broader arc

Epic issue #5159, Orion's persistent presence and mesh cognition. This arc is trying to find out by measurement whether Orion's parts work as one system or only run side by side.

## What came before

- PR #5721 designed the four-part test. This design adds to it and changes nothing in it.
- PR #5804 built its rules and controls on made-up data. This uses the same simulator.
- PR #5844 ran it once on real data and found no sign that the four parts move as one. That result could not speak about pairs, which is why this was asked for.
- PR #5852 made it a weekly run, live since 2026-12-24. Nothing here touches that code.

## Related tickets

- The question of whether Orion's parts form one system was asked and first answered in issue #3296, now closed.
- Orion's lasting presence across the machines is the epic this belongs to, issue #5159.
- Reading the first weekly result on Monday 2026-12-28 is issue #5867. A finding here adds one step: if it says yes, check how uneven that window's days were.

## What this changes

Nothing in the running system. Juniper gets a table of which part uses whose work, the reason sight is hardly used, and one side trial to run after 2027-01-06. For most of these four weeks Orion's only room camera looked at an empty room, and 663 of the 694 camera items Prime was offered were the same furniture list.

## What this does not do

- It does not propose the first fix any more. "Tell Prime what changed" was replayed on 531 readings and does not work.
- It does not run the trial. That needs Juniper's yes.
- It does not prove influence. "Used" means a part named an item as something it drew on.
- It does not change the live weekly test.

## Summary

- The goal, in plain words: what Orion sees, reads and dreams should change what they think and do next.
- What the records say: the four parts were offered each other's work 5,660 times in four weeks and used it 120 times.
- The weakest links are sight to Prime (788 offered, 2 used) and sight to inquiry (623 offered, 2 used).
- The first fix, offering a camera item only when the room changed, was replayed and dropped: the list of things flickers, and the freed places stay empty.
- Proposed instead: once the laptop camera has two weeks of records, try on the side whether Prime uses that camera's captions, which it is never offered today, more than its lists of things.
- The first version, a test of timing patterns between two or three parts, was tried on made-up data and dropped. Its notes and script stay as evidence.
- That work also checked the live weekly test. It can say "one system" when the parts only share very uneven days. With days as uneven as Orion's really are, that happens in about 1.5% of made-up windows.

## Outcome moved

The arc now has a named broken link, one fix ruled out before it was built, and a way to test the next.

## Current architecture

`experience_shown` and `experience_use` record what each part was offered and used. The coverage report gives each part's totals, not who used whose work.

## Architecture touched

None at runtime. One offline script, its tests, evidence, a design, and one CI job that now runs the tests.

## Files changed

- `docs/superpowers/specs/2026-12-24-integration-pairs-and-triples-design.md`: the design
- `scripts/integration_pairs_probe.py`: the made-up-data trial (`--hint`, `--swings`, `--live-swings`)
- `orion/substrate/tests/test_integration_pairs_probe.py`: its tests
- `docs/superpowers/evidence/2026-12-24-integration-pairs-probe/`: the queries, the replay of the first fix (`what_changed_replay.py`, `what_changed.json`), and the notes and results of the dropped version
- `.github/workflows/integration-rung-tests.yml`: runs the new tests
- `orion/sentience_striving_program/instruments.yaml`: the overdue review note, same text as in PR #5912
- `docs/superpowers/pr-reports/2026-12-24-integration-pairs-design-pr.md`: this report

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
test_integration_rung.py, test_integration_rung_load.py, test_integration_measure.py, test_integration_pairs_probe.py
134 passed in 74.24s (0:01:14)
```

## Evals run

```text
scripts/integration_pairs_probe.py --out <evidence>                    11 no-link cases of 300 reported windows, link cases of 120
scripts/integration_pairs_probe.py --hint --out <evidence>
scripts/integration_pairs_probe.py --swings --runs 200 --out <evidence>
scripts/integration_pairs_probe.py --live-swings --runs 400 --out <evidence>
```

## Docker/build/smoke checks

Not run. Nothing in a service image changes behavior.

## Review findings fixed

- Finding (Juniper): the design described a test and never said what we are trying to do.
  - Fix: rewritten from the goal, with Orion's own records in place of the timing test.
  - Evidence: the design, `used_by_part.sql`

- Finding (Orion): the real day-to-day swing was never measured.
  - Fix: measured, and the live test tried on it. False yes in 1.5% of windows, not 26% to 84%.
  - Evidence: `real_daily_swings.json`, `live_swings.json`
- Finding (Orion): a rounding slip, an unnamed pass, zeros where a rate does not apply, no record of the inputs.
  - Fix: all four corrected.
  - Evidence: the notes, `results.json`, `inputs.json`

- Finding (Orion, second review): what counts as "the room changed", and what takes the freed places?
  - Fix: replayed on 531 readings. The rule fails on both, so it is dropped.
  - Evidence: `what_changed_replay.py`, `what_changed.json`
- Finding (while answering): the table counted uses that code adds by itself.
  - Fix: only uses a part named itself are counted. 136 of 6,355 became 120 of 5,660.
  - Evidence: `used_by_part.sql`
- Finding (Orion, second review): one check was true by construction, one had a shrinking base, and one could be the same count twice.
  - Fix: the checks are rewritten, with a floor of 200 offers and no target.
  - Evidence: the design

- Finding (Orion, third review): the trial could be too small, could not be checked against pictures, and named the wrong source.
  - Fix: the useful sentences are separate caption records that Prime is never offered, so the trial now compares a list with a caption on the same reading. It says what size of gain it can see, that truth cannot be checked, and what stays private.
  - Evidence: the design

The rest are about the dropped version:

- Finding: shared daily or daytime levels pass for links.
  - Fix: measured with days that start at midnight in Denver, and the timing test was dropped.
  - Evidence: `swings.json`, `test_a_shared_daytime_that_differs_each_day_reads_as_a_link_until_slow_waves_are_out`
- Finding: the design's own acceptance checks contradicted its measured rates, and "found" allowed endless tries.
  - Fix: one limit for every case, 1,000 windows a case, and one try at repeating.
  - Evidence: the notes in the evidence folder
- Finding: some rates were shown without their worse neighbours, and one range was wrong (86% to 96%, really 86% to 94%).
  - Fix: a column added, three cells marked, the range corrected, the hint softened.
  - Evidence: `results.json`, `hint.json`
- Finding: six ways to break the script that no test caught.
  - Fix: four new tests, one of them against a plain slow version of the rule.
  - Evidence: each of the six breaks was put in and is now caught.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: the live weekly test can say "one system" in a window whose days are much more uneven than the published one, such as Christmas.
- Mitigation: written in the design, in the notes and on issue #5867. Not fixed here.
- Severity: low
- Concern: the trial cannot tell whether captions are true, because full pictures are kept five minutes. It is also not known yet whether a stored reading can be rebuilt well enough to ask again.
- Mitigation: both are in the design. If a reading cannot be rebuilt, the trial does not run.
- Severity: low
- Concern: "Static repo gates" fails on a review date that passed 90 days (`rpt_lamme_recurrence`), not on this change.
- Mitigation: this carries the same review note as PR #5898, PR #5909, PR #5911 and PR #5912.
- Severity: low
- Concern: the made-up swings may be larger or smaller than Orion's real ones.
- Mitigation: the notes say so and rest no claim about Orion on them.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5902

🤖 Generated with [Claude Code](https://claude.com/claude-code)
