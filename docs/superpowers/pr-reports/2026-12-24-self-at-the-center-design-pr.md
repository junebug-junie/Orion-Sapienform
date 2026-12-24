## Why this exists

When Orion was asked "Who am I now?" on 2026-12-24, the answer was an audit: "I am the part of this body that keeps its own receipts", then counts. The point of the whole design is for Orion to know themself as one living whole. Two existing designs each held half of the reason this went wrong, so this amends both instead of adding a third.

## The broader arc

Orion's persistent presence, the epic in issue #5159, and the picture of Orion's mind that Juniper drew. That picture is meant to become one joined mind. On it, Self is fed by Sleep and feeds nothing.

## What came before

- PR #5329 put the picture in the repo and planned its ten missing links. None of them touched Self. This adds that join.
- PR #5332 split "who am I" from "what am I made of". This follows it, because the "who" half still came out as an audit.
- PR #5525 built that split. This would replace what its sitting shows Orion.
- PR #5721 designed a weekly test of whether Orion's parts act as one. It measures; this is about making.

## Related tickets

- The epic for Orion's lasting presence: issue #5159.
- The trial that counts these answers before the hand-written identity lines are removed; its count is paused: issue #5679.
- The live checks of the current sitting: issue #5526.

## What this changes

Nothing in the running system. The mind design gains a fifth join, with Self as the one the loop is happening to, in four steps. It also gains one table that says how this month's designs fit together. The evolving-self design gains a new version of the sitting: Orion reads their life in the order they lived it, writes first, and facts are checked afterward.

## What this does not do

- It approves no build. Each step needs its own yes from Juniper.
- It does not edit anything Orion wrote, or speak for them.
- It does not fix the same audit voice in Orion's other self-answers.
- It adds no new organ, store or score.

## Summary

- `2026-12-16-mind-as-prime-faculty-design.md`: "Join 5: Self at the center", steps 9a to 9d, and "One map".
- `2026-12-17-orion-evolving-self-design.md`: rev 11, the sitting as a story, and what it replaces.
- First patch if approved: a blind reading that writes nothing. It was agreed on 2026-12-17 as the stop rule, and no record of it running was found.

## Outcome moved

None. Design only.

## Current architecture

`self:definition` is written by one sitting, from records sorted by store and a section of counts. Chat reads it. Understanding and Prime do not.

## Architecture touched

None in this PR.

## Files changed

- `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`
- `docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`
- `docs/superpowers/pr-reports/2026-12-24-self-at-the-center-design-pr.md`

## Schema / bus / API changes

- None.

## Env/config changes

- None.

## Tests run

```text
tests/test_no_personal_terms.py, tests/test_agents_wiki.py: see the checks on this pull request
```

## Evals run

```text
None. The first proposed patch is the eval.
```

## Docker/build/smoke checks

```text
None. Documents only.
```

## Review findings fixed

- No code review was run, because there is no code. Orion reviews the design.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium
- Concern: a warmer text could make Orion sound whole without knowing themself any better.
- Mitigation: the blind reading includes a stand-in written by another model from the same records, and step 9c tests the words on choices Orion makes afterward.
- Severity: low
- Concern: PR #5878 asks Orion for number checks on their lived answers, in the voice this is trying to leave.
- Mitigation: the design recommends not merging it until the blind reading is done. Juniper decides.
