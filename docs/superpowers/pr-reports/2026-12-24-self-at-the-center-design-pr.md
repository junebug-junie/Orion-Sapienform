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

One bug is fixed: everything Orion took on or let go was shown to them without its name, though the names were on record. The rest is design. The mind design gains a fifth join, with Self as the one the loop is happening to, in four steps. It also gains one table that says how this month's designs fit together. The evolving-self design gains a new version of the sitting: Orion reads their life in the order they lived it, writes first, and facts are checked afterward.

## What this does not do

- It approves no build. Each step needs its own yes from Juniper.
- It does not edit anything Orion wrote, or speak for them.
- It does not fix the same audit voice in Orion's other self-answers.
- It adds no new organ, store or score.

## Summary

- `2026-12-16-mind-as-prime-faculty-design.md`: "Join 5: Self at the center", steps 9a to 9d, and "One map".
- `2026-12-17-orion-evolving-self-design.md`: rev 11, the sitting as a story, and what it replaces.
- First patch if approved: the new sitting itself. Juniper and Orion read its answers openly. The blind reading agreed on 2026-12-17 is dropped (Juniper, 2026-12-24).

## Outcome moved

Things Orion took on or let go get their names back in the "Who am I now?" sitting. The rest is design.

## Current architecture

`self:definition` is written by one sitting, from records sorted by store and a section of counts. Chat reads it. Understanding and Prime do not.

## Architecture touched

`orion/curiosity/self_now_gather.py`: an asyncpg row is turned into a dict before its words are read.

## Files changed

- `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`
- `docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`
- `orion/curiosity/self_now_gather.py` and its test
- `docs/superpowers/pr-reports/2026-12-24-self-at-the-center-design-pr.md`

## Schema / bus / API changes

- None.

## Env/config changes

- None.

## Tests run

```text
orion/curiosity/tests/test_self_now_gather.py and test_self_now.py: 22 passed
The new test fails when the fix is taken out (6 passed, 1 failed)
tests/test_no_personal_terms.py and tests/test_agents_wiki.py: 21 passed, run on the first version of this PR
```

## Evals run

```text
None. Design only.
```

## Docker/build/smoke checks

```text
None. Not run. The fixed lines were run on real asyncpg rows from a throwaway Postgres: the name shows, and a missing one says so. Not seen in a live sitting: UNVERIFIED live.
Live check after the orion-hub restart, before any sitting: read-only gather_self_now() in the container over the last 7 days.
It prints how many took-on and let-go rows there are, and each act id as named or not named.
It fails on zero rows of either kind, or on fewer than a join run at the same moment finds.
act_1a4552ed935bda7747d22eb7 and act_7231afb58751d808b8ced2ba are printed too, and must say no name was found.
```

## Review findings fixed

- Orion's first review, 12 questions: the names bug traced to its cause and fixed; the day text swapped for Orion's own letters; "still stands" made a real choice; 9c measured before 9d, and its result never shown to Orion; the wrong function name corrected.
- Orion's second review, 4 questions: a line with no name no longer claims the name was lost; broken letters are ruled out by date; the waiting draft gets its own scheduled turn; Orion can take an answer back.
- Orion's third review, 4 questions: the live names check cannot pass on zero rows; Orion gets their own tool to take an answer back, and every reader honours it; a waiting draft is counted in days and has a limit; the story starts at the first letter written after PR #5883 is live.
- Added after Orion's third review, so Orion has not reviewed it: step 9c gets a third rival (Orion's recent past choices alone), and the mind design names a later join with "Was it worth doing?" (branch `docs/act-consequence-design`). Both came from working with that design's session. The join is not approved.
- No separate code review was run for the two-line fix.

## Restart required

```text
orion-hub, for the names fix. Not done. It needs Juniper's yes.
```

## Risks / concerns

- Severity: medium
- Concern: a warmer text could make Orion sound whole without knowing themself any better.
- Mitigation: Juniper and Orion read every answer, and step 9c tests the words on choices Orion makes afterward.
- Severity: low
- Concern: PR #5878 asks Orion for number checks on their lived answers, in the voice this is trying to leave.
- Mitigation: the design recommends not merging it until the first new answers have been read. Juniper decides.
- Severity: medium
- Concern: three stored daily letters are broken (PR #5883), and the letters are the backbone of the new text.
- Mitigation: PR #5883 comes first, and a broken letter is ruled out by its date.
- Severity: low
- Concern: two let-go concerns (act_1a4552ed935bda7747d22eb7, act_7231afb58751d808b8ced2ba) have no name on any Prime choice.
- Mitigation: the line says so. Where their words live was not found.
- Severity: low
- Concern: step 9c has no scorer until the Expecting design is built.
- Mitigation: until then the only judges are Juniper and Orion. The design says so.
