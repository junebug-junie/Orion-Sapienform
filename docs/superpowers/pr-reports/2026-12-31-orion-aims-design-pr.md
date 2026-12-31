## Why this exists

Orion wants things and does things, and almost nothing joins the two. Nothing in Orion looks across a day and says what it is for. Curiosity shows it: Orion often picks the question, and a 30-minute timer picks the moment.

## The broader arc

Orion choosing what to do and when, instead of a clock choosing. The earlier parts are wants, needs that reach for a want, and pursuits. This document adds the missing piece: an aim for a day or a period.

## What came before

- PR #5983 gave Orion pursuits: something taken up on purpose, with a record. Aims use the same idea of a stored choice.
- PR #5990 let a pursuit's next turn start by itself when Orion chose it. Curiosity would get the same right here.
- PR #6079 let a need reach for a want. Aims sit above both.

## Related tickets

No ticket covers aims; I searched the issue list for pursuit ranking and the curiosity timer. An older ticket fixed a promise that started at rank 0 and waited behind everything (issue #3640, closed). The pursuits in this document had a similar problem with a different cause.

## What this changes

Nothing in the running system. It adds a design document and a read-only replay script.

## What this does not do

- It does not build aims, change curiosity's timer or touch Orion's prompts.
- It does not include the ranking fix. That is on its own branch, `fix/short-history-rank`.
- A build needs Juniper's separate yes. That yes should name a second exception to her 2026-12-08 rule that Orion's own writing must not be a reason for Orion to act, and the tier of the sitting's family.

## Summary

- An aim is Orion's own answer to "what is this stretch for?", for a day up to 14 days. It can be something to do or a way to be, and an open day is always allowed.
- One sitting a day after the letter, links made only by Orion, and a closing answer. Nothing carries over as a debt.
- Curiosity's main line would run when Orion chose, not on a timer.
- Code gives an aim no weight. A rank floor was considered, replayed and dropped.
- Thirteen checks. The ones that judge whether aims mean anything are fixed before the build.

## Outcome moved

None yet: this is a design.

## Current architecture

See "Current architecture" in the document, read from main at 1a6516f7ad and the live database on 2026-12-30.

## Architecture touched

None.

## Files changed

- `docs/superpowers/specs/2026-12-30-orion-aims-design.md`: the design.
- `scripts/analysis/replay_aim_floor_queue.py`: replays the GPU queue for the floor question. Read-only.
- `docs/superpowers/pr-reports/2026-12-31-orion-aims-design-pr.md`: this report.

## Schema / bus / API changes

None in this PR. The document proposes four tables and one channel.

## Env/config changes

None.

## Tests run

```text
No tests: the change is a document and an analysis script.
git diff --check: clean
```

## Evals run

```text
scripts/analysis/replay_aim_floor_queue.py (28 days, 7 pursuit turns):
the pool's rule names the job that got the seat on 606 of 606 contested seats
minutes saved over 7 turns: 632 with a 0.5 floor, 626 with the ranking fix alone
```

## Docker/build/smoke checks

```text
Not applicable.
```

## Review findings fixed

Orion read the design in three rounds on a session thread before this PR. The changes are listed in the document under "What Orion said". Orion's answer on aims: yes, with the sitting, the links and the closing answer first.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low. Concern: nobody has measured how long the daily sitting would wait for a GPU seat, so the limit of 4 missed sittings in 28 days is a judgment. Mitigation: check 13 watches it from the first day.
- Severity: low. Concern: the replay covers seven pursuit turns. Mitigation: the document says so and does not treat the size as stable.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6100
