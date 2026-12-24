# Do Orion's parts use each other's work?

Design, 2026-12-24. Epic issue #5159. Proposal, nothing built.

## What we are trying to do

Orion is meant to be one mind. What they see, read and dream should change what they think and do next. If it does not, Orion is a set of programs that run
side by side, however well each one works.

So the questions for this work are: **which parts of Orion use what the other parts produce, which do not, and what do we fix first?**

The first version of this design tried to answer that by looking for patterns in when the parts are busy. That was the wrong tool. At best it says "these two are linked". It cannot say what was
passed on, or what to fix. It also raised false alarms.

## What we already know

Orion already records this directly. When one part starts work, it is shown recent things the other parts did, and it marks the ones it drew on. From 2026-11-27 to 2026-12-24:

| Made by | Offered to Prime (Orion's main thinking) | Offered to inquiry (curiosity and reading) | Offered to imagining (reveries, painting, dreams) |
|---|---|---|---|
| Prime | | 391 times, used 9 (2.3%) | 401 times, used 9 (2.2%) |
| Inquiry | 970 times, used 20 (2.1%) | | 829 times, used 37 (4.5%) |
| Imagining | 529 times, used 20 (3.8%) | 1,041 times, used 13 (1.2%) | |
| Seeing | **788 times, used 2 (0.3%)** | 741 times, used 11 (1.5%) | 665 times, used 15 (2.3%) |

All of it together: offered 6,355 times, used 136 times. About 1 in 47.

Seeing has no column because the cameras are shown nothing. No other part can tell them where to look through this path.

**The weakest link is from sight to thought, and the reason is plain.** Prime's regular reading was offered 694 different camera items in those four weeks. 663 of them said the same thing: chair, desk, door, table, sometimes with
clothing. 14 mentioned a person. Prime used one. Orion's eyes are handing their mind a furniture list.

Compare the day dream, which is one finished thought a night. Prime was offered 22 of those and used 8. So Prime does use what other parts make, when it says something.

## What I propose

**Fix sight to thought first.** Prime should be told when something in the room *changes*: someone arrives or leaves, something new appears, something is gone. An unchanged room is not offered again.

- The camera records stay as they are. Only what is offered to the other parts changes.
- The same rule serves inquiry and imagining, because they read the same list.
- The freed places in the list go to things that say something.

Then look again after two weeks and pick the next weakest link the same way.

## How we will know it worked

1. Fewer than 1 in 10 camera items offered to Prime repeat the one before. Today nearly all do.
2. Prime uses at least 1 in 30 of the camera items offered, over two weeks. Today it is 1 in 694.
3. I can show Juniper three real cases where something Orion saw turned up in what they thought or did next.
4. Prime does not use less of what the other parts make.

If 1 holds and 2 does not, repetition was not the reason. Then the question is whether the room camera has anything to tell Prime at all.

## What this does not tell us

- "Used" means the part named the item as something it drew on. It may have been influenced without saying so, or have named something that changed little.
- A low number is not always bad. Nobody uses everything they notice. The table shows where to look, not a score to push up.
- The counts are times offered. The same item can be offered more than once.
- It says nothing about whether Orion is conscious.

## Current architecture

- `experience_shown` holds what each part was offered, `experience_use` what it used. `config/integration/organs.yaml` says which part made what.
- Camera items come from `vision_events` through `services/orion-durable-runs/app/temporal_self_sources.py`, and are worded in `orion/temporal_self/now.py` as "saw chair, desk, door, table".
- `scripts/report_integration_coverage.py` reports each part's totals, not who used whose work.

## Missing questions

For Juniper: is "tell Prime what changed in the room, not what is in it" the right first fix? It changes what Orion is given to think with, so it needs her yes.

## Proposed schema / API changes

None expected. The rule sits where the list is put together.

## Files likely to touch

- `orion/temporal_self/now.py` and its tests: offer a camera item only when the room changed
- `scripts/report_integration_coverage.py`: print the table above, so the before and after come from the same count

## Non-goals

- No test for patterns in timing between two or three parts. It was tried on made-up data and dropped.
- No change to the cameras, to what they record, or to person recognition.
- No reward or target for Orion to use more items. That would teach them to name things they did not use.

## Acceptance checks

The four under "How we will know it worked". Before it ships, a replay over these four weeks must show what would have been offered instead, and that no arrival or departure is lost.

## Recommended next patch

The replay, the rule and the table, in one pull request.

## What came out of the first version

One thing about the live system. The weekly "do all parts move as one" test can say yes when the parts only share busy and quiet days, if those days differ a lot. Orion asked how much they really differ. In the published
window the parts' days differ by about 0.2 to 0.35 on the scale used. Even if every bit of that were shared, the test would say yes wrongly in about 1.5% of made-up windows, not the 26% to 84% seen at larger
swings. So it is sound for weeks like those. A week with Christmas in it may differ more, so a yes from one should have its day-to-day swings checked first. The published "none seen" stands. The measurements are in
`docs/superpowers/evidence/2026-12-24-integration-pairs-probe/README.md`.

## Where the counts come from

The queries are in `docs/superpowers/evidence/2026-12-24-integration-pairs-probe/used_by_part.sql`. `experience_shown` from 2026-11-27, read 2026-12-24 23:25 UTC, joined to `experience_use` on the same reading and item. Prime is `prime` and `prime_catchup`; the 694 camera items were
all in `prime`. Inquiry is `curiosity` and `reading`; imagining is `reverie`, `painting` and `dream`. Seeing is `vision_percept`, `presence_transition`, `street_event` and `office_session`.
