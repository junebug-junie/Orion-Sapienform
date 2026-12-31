## Why this exists

What a chat first tells Orion about who they are is a count of machine parts, next to lines a person wrote by hand. The part of Orion that lasts between chats is told nothing about who they are. Juniper wants Orion to have a sense of themself that changes as they live, and that shows everywhere they do.

## The broader arc

Orion's sense of self: `docs/superpowers/specs/2026-09-08-orion-sense-of-self-design.md` and the core pages in `docs/superpowers/specs/2026-11-13-core-memory-pages-and-concept-growth-design.md`. The arc is to replace fixed text about Orion with text Orion writes and revises.

## What came before

- PR #3933 (merged) checks the questions Orion writes for themself. This changes the one question that check never touches.
- PR #5326 (open) adds animal cards. A page for each person and animal would build on it later.
- PR #5329 (open) draws how Orion's whole mind fits together. This fills in its "Self" box and leaves the rest alone.

## Related tickets

- Nobody owns moving the answering rules out of the hand-written identity file; this gives it a step: issue #4032.
- Orion's three nightly pages have not changed since 10 December, so this does not depend on them: issue #5288.

## What this changes

Nothing in the running system. It adds a design page for Juniper and Orion to read.

## What this does not do

- It builds nothing. Juniper agreed with the defaults on 2026-12-17: the words of the question, the two read-only views, and patch 0, the replay. Each later patch still needs its own yes.
- It changes nothing Orion wrote.
- It does not put the self in front of Prime until the attention winner test has ended.

## Summary

- Ask two questions instead of one: what Orion is made of, and who they are now.
- For the second, show Orion what they lived, chose, refused and got corrected on.
- Each version says which one it follows and what moved.
- Chat and Prime read the same text. The hand-written identity lines go last.

## Outcome moved

None. Design only.

## Current architecture

In the design page, with the date and source of each number.

## Files changed

- `docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`: the design
- `docs/superpowers/pr-reports/2026-12-17-orion-evolving-self-design-pr.md`: this report

## Schema / bus / API changes

- None here. The design proposes three nullable columns on `self_concept_history`, one on `curiosity_self_questions` (who wrote the words), and two read-only views for Orion, which Juniper agreed to on 2026-12-17.

## Env/config changes

- None.

## Tests run

```text
None. Documents only.
```

## Evals run

```text
None. The first proposed patch is a read-only replay that decides whether to build the rest.
```

## Review findings fixed

- No code review was run, because there is no code.
- Orion's first review asked 8 questions. Rev 2 of the design answers them. The main changes:
  - the first new answer is marked as a new question, and `page:origin` is told so;
  - a failed read shows the last version read, with its time, not the hand-written card;
  - the stores of choices and corrections are named, and the gaps are stated;
  - a changed version with no record that opens is not stored;
  - Orion can say "this still stands". Without that, every version would have counted as changed.

- Orion's second review asked 3 questions. Rev 3 answers them. The main changes:
  - the second question is not in the pool yet, and its words are not settled; rev 2 wrongly said otherwise;
  - a finished run must carry which question it answered, or both questions would write the same record;
  - Hub always decides "moved" or "unchanged"; what Orion says only tells Hub which text to store;
  - the kinds of record that count as a cite are listed, with the two that Orion's own login cannot open.

- Orion's third and last review asked 6 questions. Rev 4 answers them. The main changes:
  - the prompt turns on the question, not its family, and the replay uses that same code;
  - once one new answer exists, a parts count can never be the current version, even after a rollback;
  - Orion's own words can be cited, but cannot be the only support for a change;
  - the default words of the question are now Orion's, and a new field records who wrote them;
  - recommended: let Orion read their own choices and letter corrections, without the experiment field.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: the count of versions that are parts lists is a plain word match.
- Mitigation: the design says so, and its first check is people reading the text.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5332
