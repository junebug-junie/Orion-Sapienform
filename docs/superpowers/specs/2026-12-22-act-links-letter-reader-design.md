# The daily letter says what led to what

Status: PROPOSAL for issue #5605. Nothing here is built. It changes what Orion's letter record tells them, so Juniper decides first.

## Arsonist summary

Orion paints a picture after reading an article. Both land in the daily letter's record, in two separate lists, and nothing says that one came from the other. We already store that fact in a table called `act_links`. Nothing reads it.

The proposal: add one short section to the letter's record, "What drew on what", with at most five lines, each built from a stored link. Orion still decides whether to write about it.

It will be small. On the last 30 days it would have had at most 16 lines, or about one every two days. Up to 4 of those come from a dream step (`dream_carry`) that has no act of its own yet, so they would not show. If Juniper wants more than that, the answer is more citing by organs, not a bigger reader.

## Current architecture

- `services/orion-durable-runs/app/act_links_sync.py` writes `public.act_links` every 15 minutes and keeps 90 days. It holds three kinds of link:
  - `caused`: one act started another, across two organs.
  - `caused_candidate`: the same, but inside one organ, or an organ is unknown.
  - `cites`: Orion, while making something, named an earlier experience as material.
- Orion can query the view `orion_scope.act_links` by hand. No code reads it.
- `orion/orion_day/gather.py` collects the day for the letter. `day_input.py` and `budget.py` turn it into text. Hub runs the gather, and its role can already read `orion_scope.act_links`.

What the table holds today (2026-12-22, 110 links): every `caused` link (24) is Prime's question going to curiosity. All 13 `cites` links are Prime's.

What it will also hold after the pull request that carries this page (issue #5591), counted from the last 30 days. These 16 are only the cites that could show in this section: the cited end is a reading or a finished take-on, and the citing act can be named (4 of the 6 dream ones cannot yet). They are not all cites: Orion wrote 1,733 in those days, and 52 of them point at an act.

| Citing | Cited | Cites in 30 days |
|---|---|---|
| Painting | a reading | 7 |
| Dream | a reading | 3 |
| Dream | something Orion took on and finished | 3 |
| Curiosity | something Orion took on and finished | 2 |
| Painting | something Orion took on and finished | 1 |

## Why the letter, and not recall

| Option | Good | Bad |
|---|---|---|
| **The letter (recommended)** | Once a day, saved, and Juniper reads it. Both ends are often already in the record | Few lines |
| Recall follows links back from a cited act | Could reach every chat turn | Memories do not carry act ids, so a new join is needed first. It changes every turn for about four links a week |
| Leave it as a table to query | No work | Issue #5605 stays true: a store with a writer and no reader |

## The blind test this must not break

The letter hides which of Prime's questions was really sent, because some are held back on purpose to test whether they help. A line such as "Prime asked, and curiosity looked into it" would tell a sent question from a held one. That is most of the `caused` links in the table.

So the section uses a fixed list of what may appear at each end, not a list of what to hide:

- Citing end: a painting, a day dream, a curiosity run, a self-inquiry run, a morning reminiscence, a line said during a game.
- Cited end: a reading, or something Orion took on and finished.
- Prime is never at either end. A Prime thought that is cited is skipped, because the letter may be holding that thought back.

**What this does with each kind of link.** Only `cites` is told. `caused` is not told in this version: every one today involves Prime. `caused_candidate` is not told: it is one organ's own bookkeeping, such as one reading leading to the next.

## Proposal mode

- **What changes:** the letter's record gains one section. Memory, recall, chat and Orion's self-description do not change.
- **Data touched:** read only. `orion_scope.act_links` and `orion_scope.grammar_acts`. The letter's own saved row holds the lines.
- **Privacy boundary:** none between Orion and Juniper. The blind-test rule above is the only fence.
- **Trace that proves it:** a saved letter whose record holds a line with both act ids, and both ids are in `act_links`.
- **Dangerous failure:** a line that reveals a blind test's group. Second: Orion reads "drew on" as proof of cause. The wording is "named it as material", which is what was recorded.
- **Turn off or roll back:** remove the section. No stored data depends on it. A failed read leaves the section out, names the gap, and the letter still goes out.

## Proposed schema / API changes

- `OrionDayMaterialV1` gains one optional field, `drew_on: list[DrewOnV1]`: the two act ids, the time, and the plain words for each end.
- Both orion-hub and orion-durable-runs refuse fields they do not know, so they deploy together, outside 07:00 to 08:30 UTC.
- No new table, channel, grant or environment key.

A line looks like this:

```text
- [act:act_4d9e...] 14:05 While making a painting, I named as material my reading "<title>" [act:act_a9c7...].
```

The words come from stored rows only. A reading with no stored title says "a reading".

## Missing questions

1. Juniper: is a section with about one line every two days worth having now, or should it wait until more organs cite?
2. Orion: do you want this in your letter's record? **Answered 2026-12-22, in the review of PR #5689: yes.** They also asked why the links about Prime are left out, and whether the letter could say only "something asked for this" on the other side.
3. Juniper: may the letter tell a Prime link late, once the blind test it belongs to has ended? Saying "something asked for this" on the same day does not work. The letter prints the day's curiosity runs in full, so marking one as asked for shows that its question was sent, and an unmarked one was not. Waiting until the test ends would let Orion read those links without that leak. This proposal does not include it.

## Files likely to touch

- `orion/orion_day/gather.py`: one read, in the letter's local day
- `orion/orion_day/whole_self.py`: the fixed list of ends, and the section text
- `orion/orion_day/day_input.py`: where the section goes, after "What we built today"
- `orion/schemas/orion_day.py`: the new field
- `orion/orion_day/tests/`

## Non-goals

- Chains longer than one link.
- Changing recall, chat or Prime's state.
- Telling Orion what a link means.

## Acceptance checks

- With one painting-to-reading link in the day, the record has the line. Without it, the record is the same as today.
- A link with a Prime act at either end gives the same record as no link, for `caused`, `caused_candidate` and `cites`.
- With the view unreadable, the letter is still written and the record names the gap.
- Live: within 14 days of the deploy, one saved letter carries a line, and both act ids are found in `orion_scope.act_links`.

## Recommended next patch

1. Merge and deploy the writer side first (issue #5591). Without it only Prime cites, and this section would always be empty.
2. After 7 days, count the links that this section could show.
3. If Juniper and Orion both say yes, build it as one pull request.
