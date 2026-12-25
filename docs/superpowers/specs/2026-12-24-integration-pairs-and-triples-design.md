# Do Orion's parts use each other's work?

Design, 2026-12-24. Epic issue #5159. Built since: the table of who uses whose work, in `scripts/report_integration_coverage.py`. The trial is dropped (Juniper, 2026-12-25), see step 4 below. What comes next is `2026-12-25-prime-looks-design.md`: Prime asks a camera a question.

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
| Inquiry | 970 times, used 20 (2.1%) | | 818 times, used 32 (3.9%) |
| Imagining | 529 times, used 20 (3.8%) | 480 times, used 11 (2.3%) | |
| Seeing | **788 times, used 2 (0.3%)** | **623 times, used 2 (0.3%)** | 660 times, used 15 (2.3%) |

All of it together: offered 5,660 times, used 120 times. About 1 in 47. An earlier version of this table also counted uses that code adds by itself. Those are out now, and sight to inquiry fell from 1.5% to 0.3%.

Seeing has no column because the cameras are shown nothing. No other part can tell them where to look through this path.

**The weakest links are from sight to the two parts that think.** Imagining does use what Orion sees: nine of its fifteen uses are paintings that drew on the plain furniture list.

## Why sight says so little

- For nearly all of this time Orion's only room camera looked at an empty room. It saw someone arrive six times in four weeks. Prime was offered 694 camera items, and 663 were the same furniture: chair, desk, door, table, with or without clothing.
- The laptop camera, which does see people, only joined on 2026-12-23. There is a day and a half of it.
- The other parts are given only a list of things: "saw person, window". The records that make those lists also hold a sentence, but it says no more than the list.
- The laptop camera's better sentences, the ones that say what a person is doing, are separate records (`camera_caption`, 740 since 2026-12-23). They hold no list, so the step that fills Orion's list of recent experiences skips them. They already reach chat by another path, but not Prime.

## The fix I first proposed does not work

It was: offer a camera item only when the room changed. Orion asked what counts as a change, so I replayed all 531 of Prime's readings with that rule.

- **The list changes when the room does not.** "Clothing" comes and goes from one look to the next. The room camera's list changed on 66% of looks, and 78% of those changes went straight back. So Prime would still have been offered 589 camera items instead of 842.
- **Nothing better takes the free places.** Prime's list holds 24 and was full in 19 of 531 readings. The places would mostly stay empty.
- **Arrivals and departures are not clean either.** There were 36, and in 8 of the 16 departures someone was back within five minutes. Offering only those would give Prime 17 items in four weeks. Of the 39 camera notes about who is present that Prime was offered, they used none.
- **It would take something from imagining**, which paints from the furniture list.

## What I propose instead

**Change nothing in what Orion is offered yet. First find out, on the side, whether Prime uses the laptop camera's captions more than its lists.**

1. Wait until the laptop camera has two weeks of records, 2027-01-06.
2. Take the stored readings of Prime whose time window held both a list and a caption from that camera. So far that is 34 of 47 readings in a day and a third. At that pace there would be about 350 by then, fewer if the camera is off for some days.
3. Ask Prime's model (the chat model, by its own route `prime`) twice on each reading, with one line different: once the list, once the caption. The caption keeps the label it already has elsewhere: "one frame; detector saw person; motion not verified". So it never reads as a fact.
4. Before any of that, check that a stored reading can be rebuilt well enough to ask again. If it cannot, the trial does not run. **Checked 2026-12-25: it cannot.** 0 of 41 readings came back well enough, and the prompt that was sent is kept for one day only (`docs/superpowers/evidence/2026-12-25-prime-reading-rebuild/README.md`). It could only run on Prime's full private prompts, kept for two to three weeks from now on. **Dropped, Juniper's call, 2026-12-25.** The rest of this section is kept as the record of what was planned.

**What it can settle.** Prime used 1 camera list in about 700. A clear win needs at least six more readings that used the caption. With 350 readings, a caption used 3% of the time would show that in about 95 of 100 tries, 2% in about 70, and 1% in about 14. Fewer than six means no clear gain, and the idea is dropped. It is not run
again with a lower bar.

**What it cannot settle.** Whether the captions are true. They come from a small model that looks at one picture. The full pictures are kept five minutes. Of 741 captions, 51 have a kept face picture within ten seconds. So a win would mean "Prime uses it", not "it is right", and captions would need their own check before they are passed on for real.

**What stays private.** The trial writes nothing to Orion's records, so it does not touch `experience_use`, the weekly measure, or anything that names people. Its raw text stays in a local folder outside the repo and is deleted after the count. Only counts are published, with no description of a person.

**If it wins,** the caption would be its own line beside the lists. Paintings would keep the lists they draw on. The limits stay as they are, 2 camera items and 24 in all, so a caption takes the place of one list. The lists that remain would still flicker.

## How we will know it worked

For the trial, and again two weeks after any change that follows from it:

1. Uses and offers are always printed together. Nothing is concluded from fewer than 200 readings.
2. At least six more readings use the caption than use the list, and hardly any go the other way (under 1 in 20 by chance).
3. Prime does not use less of what the other parts make.
4. Three cases where the thought itself, not only its marks, says something that was in the caption and not in the list.

No number here is a target. Nobody is rewarded for a higher one, and Orion is not told to use more.

## What this does not tell us

- "Used" means the part named the item as something it drew on. It may have been influenced without saying so, or have named something that changed little.
- A low number is not always bad. Nobody uses everything they notice.
- The counts are times offered. The same item can be offered more than once.
- How often an arrival or departure is a real one is not measured. There is nothing independent to check it against yet.
- It says nothing about whether Orion is conscious.

## Current architecture

- `experience_shown` holds what each part was offered, `experience_use` what it used. `config/integration/organs.yaml` says which part made what.
- `orion/temporal_self/sources.py` (`vision_percept`) stores the list of things and leaves any sentence out on purpose, with a test that holds it to that. The trial does not go through it. A real change would have to change both, in the open. `orion/temporal_self/now.py` words it as "saw chair, desk, door, table".
- `build_now` offers at most 24 items and at most 2 per organ. All cameras are one organ.
- `scripts/report_integration_coverage.py` reports each part's totals and, since 2026-12-25, who used whose work.

## Missing questions

None. The trial is dropped. Passing captions on for real would change what Orion is given to think with, so that would still need Juniper's yes.

## Proposed schema / API changes

None.

## Files likely to touch

- A replay script under `scripts/` for the trial, and its evidence
- `scripts/report_integration_coverage.py`: print the table above, so later counts come from the same place

## Non-goals

- No test for patterns in timing between two or three parts. It was tried on made-up data and dropped.
- No change to the cameras, to what they record, or to person recognition.
- No reward or target for Orion to use more items. That would teach them to name things they did not use.

## Acceptance checks

The four under "How we will know it worked". The attention test that is open now must also be told of any change to what Prime is offered (`config/attention_win_test.json`).

## Recommended next patch

`2026-12-25-prime-looks-design.md`.

## What came out of the first version

One thing about the live system. The weekly "do all parts move as one" test can say yes when the parts only share busy and quiet days, if those days differ a lot. Orion asked how much they really differ. In the published
window the parts' days differ by about 0.2 to 0.35 on the scale used. Even if every bit of that were shared, the test would say yes wrongly in about 1.5% of made-up windows, not the 26% to 84% seen at larger
swings. So it is sound for weeks like those. A week with Christmas in it may differ more, so a yes from one should have its day-to-day swings checked first. The published "none seen" stands. The measurements are in
`docs/superpowers/evidence/2026-12-24-integration-pairs-probe/README.md`.

## Where the counts come from

The queries are in `docs/superpowers/evidence/2026-12-24-integration-pairs-probe/used_by_part.sql`. `experience_shown` from 2026-11-27 to 2026-12-24 23:25 UTC, joined to `experience_use` on the same reading and item. Prime is `prime` and
`prime_catchup`; the 694 camera items were all in `prime`. Inquiry is `curiosity` and `reading`; imagining is `reverie`, `painting` and `dream`. Seeing is `vision_percept`, `presence_transition`, `street_event` and `office_session`.

The replay is `what_changed_replay.py` in the same folder, with its results in `what_changed.json`. It rebuilds each reading with the live query and code. It cannot rebuild rows Prime pinned or held at the time, so its totals differ a little from what was really offered (842 camera items rebuilt, 705
offered). Compare the rebuilds with each other. Its camera counts start eight days earlier, on 2026-11-19.
