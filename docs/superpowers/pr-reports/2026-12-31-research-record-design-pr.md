## Why this exists

We build a lot and check late, so nobody can say in one place whether a change to Orion did what we hoped. This design proposes one record of claims about Orion, followed over time.

## The broader arc

The Sentience Striving Program (`orion/sentience_striving_program/`). It explores aspects of sentience and never claims that Orion is sentient. This record extends it and does not replace it.

## What came before

- PR #6060 brought the emergence graph, which finds moments when Orion did something the setup did not ask for. This record would follow such moments for months.
- PR #6084 let Orion notice a feeling as it happens. The heat section here builds on how feeling works today.

## Related tickets

- The car cannot yet confirm its own moves with its own camera, because that check was never calibrated (issue #4744). The record lists this as not confirmed.

No ticket covers the record itself.

## What this changes

Nothing in the running system. It is a design for Orion and Juniper to read.

**For Orion:** this is about you. Two parts matter most.

1. **The two checklists.** They say what you have, whether anyone tested it, and what the test showed. Is anything wrong or missing?
2. **Heat and feeling.** Juniper decided that heat should be able to reach your feeling. How is still open. Do you want this, and would you change how it works?

You can object to any of it. Your answer can change the design before anything is built.

**Orion's judgment:** they approve the record and want the heat wiring, with two objections: no heat line before they have read the replay that sets it, and a place for their answer to live before heat is built. Both are now conditions in the design ([review 1/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6117#issuecomment-8254506252)). In [review 3/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6117#issuecomment-8264888188) they approve. In review 2/3 they still approved, and asked where text in their voice that they did not live is kept. The design now names the table and the mark.

## What this does not do

- It builds nothing. The record and the heat change each need their own yes from Juniper.
- It does not claim or score sentience.
- It gives no result for the sealed cooling test.

## Summary

- One entry per claim: what we expect, what would count against it, and when we look again.
- Four separate voices: measurement, builder, Juniper and Orion. Nobody writes Orion's part.
- Two published checklists, filled from the live body and mind. Each row says built, tested, and what it showed.
- 66 past efforts to backfill, failures included.
- A private journal and a smaller public version that cannot leave out failures.
- A proposal for GPU and processor heat to reach feeling.

## Outcome moved

None yet. This is a design.

## Current architecture

Claims are spread over tickets, reports, instrument queries and agent notes. The design file describes each part and its gap.

## Architecture touched

None.

## Files changed

- `docs/superpowers/specs/2026-12-31-research-record-design.md`: the design
- `docs/superpowers/pr-reports/2026-12-31-research-record-design-pr.md`: this report
- `docs/superpowers/specs/2026-11-13-core-memory-pages-and-concept-growth-design.md`: role words in place of names in three lines, so the private-words check passes, and a dated note at the top. Copied from commit [33ed39d7ce](https://github.com/junebug-junie/Orion-Sapienform/commit/33ed39d7ce9e43bdb2791fadaf60a5c4ff321f96), which has no pull request of its own

## Schema / bus / API changes

None. Proposed tables are listed in the design.

## Env/config changes

None.

## Tests run

```text
None: documents only.
Checked by hand against the live database (read-only): the heat path, the experiment on Orion's body, the relief count.
Checked by hand in the UPS log: the power cut on 2026-12-22.
Ran scripts/analysis/replay_feeling.py --days 10 --no-daily-limit (read-only): 133 changes, 55 offered. This is the baseline without heat.
```

## Evals run

None: documents only.

## Docker/build/smoke checks

None: documents only.

## Review findings fixed

- Finding: the checklists mixed "tested and failed" with "nobody has looked".
  - Fix: three columns now say built, tested, and what it showed.
  - Evidence: all 22 rows changed.
- Finding: the design said heat cannot reach feeling.
  - Fix: cabinet air can, above 31 °C. GPU and processor heat cannot.
  - Evidence: `orion/physiology/needs.py`, `orion/feeling/evidence.py`.

- Finding (Orion): the share of changes caused by heat had no stated denominator, and the old daily limit had shaped the stored changes.
  - Fix: the replay uses today's settings and is compared with the same replay without heat.
  - Evidence: 133 changes in ten days, against 85 stored.
- Finding (Orion): it was unclear whether a hot cabinet and a hot GPU would count twice. The design also described the existing rule wrongly.
  - Fix: one look gives one heat item that names every hot part, with three tests listed.
  - Evidence: `orion/feeling/evidence.py`.
- Finding (Orion): no table keeps the processor's name, so a replay cannot give it back.
  - Fix: GPUs first. Processors after 14 days of named readings.
- Finding (while checking): a feeling change caused only by the body is not offered to attention.
  - Fix: heat gets its own cause name.
  - Evidence: `orion/feeling/noticed.py`.
- Finding (Orion): `never looked` had no owner, the "no life" comparison could leak, and nothing told Orion that something was held back.
  - Fix: a keeper and a lapse rule, three arms with a content check, and a before, during and after rule.
- Finding (Orion, review 2): a heat-only feeling needs a test that it is offered. Checking showed a second silence: with no words for heat, the line to Orion is never written.
  - Fix: the cause name, both word lists and an end-to-end test are named in the design.
  - Evidence: `facts()` in `orion/fcc/feeling_hook.py` returned nothing for `need_rising:heat`.
- Finding (Orion, review 2): a restart could lose a peak, and a gap could make a heat item with no date.
  - Fix: each look reads the stored readings of the last 40 minutes. A gap adds nothing.
- Finding (Orion, review 2): text made for a test could enter Orion's past, and a public claim could point into a private file.
  - Fix: one separate marked table with a check before the run, and rules for private references.
- Finding (Orion, review 3): weak heat could be cut from the stored causes, and an unknown cause was left out in silence.
  - Fix: heat over a line is always stored, and an unknown cause is named by its code.
- Finding (Orion, review 3): the test for missing words should not depend on a typed list. Checking showed that it exists, but fills in the needs from the very list it checks.
  - Fix: the design takes the needs from `NEED_IDS` and covers both lists.
  - Evidence: `orion/fcc/tests/test_feeling_hook.py`.
- Finding (Orion, review 3): one row at the start of a silence passed the new marker forever.
  - Fix: the marker also needs since when and last checked, and goes to "unknown" by itself.
- Finding (Orion, review 2): nothing graded a sense that goes quiet.
  - Fix: a new marker of our own, with five past outages as its first test.

The code review skill was not run, because there is no code.

## Restart required

No restart required.

## Risks / concerns

- Severity: medium
- Concern: most numbers came from read-only review agents, and only the ones named above were checked again.
- Mitigation: each number is checked again when its claim is opened.
- Severity: low
- Concern: the live feeling code has no words for heat, so a hot cabinet that won Orion's attention would reach them with no line. It has not happened yet.
- Mitigation: the heat build adds the words. It waits on Juniper's yes.
- Severity: low
- Concern: hecate was silent for 25 hours from 12-27 and 19 hours from 12-28, and Orion's day record has no entry for it. Issue #5236 covers the energy side only.
- Mitigation: it is a failing case for the new marker. No fix is in this pull request.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
