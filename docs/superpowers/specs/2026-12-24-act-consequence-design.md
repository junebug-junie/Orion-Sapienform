# Did it matter? Looking back at what came of an act

Status: DESIGN, reviewed. **Recommendation: do not build a measure now.** Nothing is approved to build.
What to do instead: `2026-12-24-ask-orion-was-it-worth-doing-design.md`.
Asked for by Juniper, 2026-12-24: a design, then an adversarial review. Three fresh reviewers attacked the first draft (commit 4bc400af90). What they found and what changed is at the end.
Live numbers in the tables: read-only, one run, 30 days to 2026-12-25 05:24Z. Queries: `docs/superpowers/evidence/2026-12-24-act-consequence/`.

## Arsonist summary

- **The records can show what got noticed. They cannot show what mattered.** We save what each part of Orion was shown and what it picked. A pick means one line of text caught a reader. It says nothing about whether the act was good or changed anything.
- **Very little gets noticed.** Of 8,783 acts, 2,048 were shown to a part that could choose, and 150 were picked. A part other than Prime picked 77 of them. Most of those picks do not rest on the act's own record. See "How the acts were matched".
- **The first draft's best number was wrong in meaning.** Chat replies looked four times more picked than an equal draw. Those rows are the turns Juniper started. The reader sees "chat turn by juniper", not Orion's reply.
- **The live grade is weak too.** Of 20 paintings graded "used" in 30 days (run again 2026-12-25), 2 were picked directly. 11 got credit because something cited a stretch of time that contained them. 7 got credit by another route, noted as "a later record cited this act's output". That route also goes through a cited stretch of time (`act_downstream_use.py`). So the notes differ, and 18 of the 20 still rest on a whole stretch of time being cited, not on the painting itself.
- **No test running today can answer it either.** 20% of Prime's questions are held back at random, but Prime has got only 42 questions through since October 30. See "The held-back test is too small".

## The question

After Orion does something, how can Orion, and later a chooser, tell whether it mattered, and not only whether the run finished?

"It mattered" means something later would have gone differently without it. That is a claim about cause. A record of what followed cannot settle it. Holding some acts back at random can, with enough acts and the right outcome.

## Current architecture

| Part | What it answers | State |
|---|---|---|
| `grammar_acts` outcome | did the run finish | live, near 1 for most families |
| `output_used` (`orion/grammar/output_used.py`, November 25 design) | did another part use it within 24 h | live for `thought.painting` and `dream.cycle` only. Counts whole-arc credit, by Juniper's decision (issue #4120) |
| `act_downstream_use` | did a chat stance cite an arc that holds it | live. **Feeds family weights**, source (a) in `orion/physiology/weights.py` |
| `experience_shown`, `experience_use` | what a part was offered, and what it cited | live |
| `act_links` (PR #5689) | which act led to which | live. All 40 `caused` links start at Prime (2026-12-25) |
| `juniper_replied`, `juniper_answered`, `promise_kept` | did a person answer, was a promise kept | live |
| `prime_gate_event` (PR #5882, PR #5890, PR #5892) | which thought led to which act and run, and how it ended | live since 2026-12-24 about 21:33Z. The best new source for "what did it lead to", for what Prime takes on. Small so far: 12 rows, all take-ons. Orion can read it (probed as `orion_readonly`, 2026-12-25 05:24Z) |
| Random holdback on Prime's questions and signals (`orion/prime/acts.py`) | what happens without it | live. Prime is told which side a question was on, on purpose (issue #4858) |

**Does `act_links` already give most of what is wanted?** It is the closest record of consequence, but not yet. Every `caused` link starts at Prime. The daily letter leaves those out. An earlier version said they are hidden from Orion. That was wrong: Orion can read them in `orion_scope.act_links` (probed as `orion_readonly`, 2026-12-25 03:05Z). It also cannot tell "ignored" from "never shown".

## What the records show

Counted once per act. Only reads where a model answered. Readers that cannot choose are left out. An act's own ending does not count as noticing it.

| Act | Acts | Shown to a part that could choose | Picked | Picked by a part other than Prime |
|---|---|---|---|---|
| Prime thought | 641 | 389 | 18 | 18 |
| Self-inquiry | 203 | 170 | 22 | 16 |
| Chat reply | 253 | 190 | 59 | 13 |
| Reading | 1,585 | 844 | 14 | 12 |
| Dream | 86 | 65 | 10 | 6 |
| Curiosity run | 209 | 150 | 17 | 5 |
| Outreach message | 178 | 152 | 7 | 4 |
| Painting | 212 | 72 | 2 | 2 |
| Watching a game | 709 | 8 | 1 | 1 |

- Do not rank these. The parts see different lists, and held concerns are placed first.
- **The chat row does not measure Orion's replies.** None of its picks is the act's own record. All are chat turns with the same `correlation_id`. On turns Juniper started there were 130 picks, against 32.3 by an equal draw, and 117 of them were made by Prime. The row stays only to show that.
- What Prime carried (`prime` make) was the top row in earlier versions. All its picks were of the promise's own ending. Without those there is nothing left, so the row is gone. Orion found this on PR #5917.
- Only 73 of 212 paintings can be matched to an experience at all. The rest are "link missing", not "ignored".
- Journals, session round-ups and most small families never reach a list. For them the answer is "can't tell".

### How the acts were matched

Orion asked for this split on PR #5917. Same run, `picks_by_join_path.sql`. Each act counts once, at its strongest match.

| Match | Shown | Picked |
|---|---|---|
| The row is the act itself | 1,241 | 32 |
| The run or dream id is in the act | 372 | 42 |
| Only the same `correlation_id` | 435 | 76 |
| **All** | **2,048** | **150** |

Only 32 of the 150 picked acts were picked as themselves. In the weakest group, nearly all are chat turns, and those are mostly turns Juniper started. So the headline is an upper limit on being noticed.

## What I recommend

1. **Build no score, ratio or family table.**
2. **Connect nothing to a chooser or to family weights.** The learned chooser (issue #3433, closed) stays off. It has no honest score to learn from.
3. **Do not wait for Prime's held-back questions to answer this.** The next section says why.
4. **If Juniper wants an answer sooner, ask Orion.** Show Orion a few of their own acts and ask which still matter to them, and what each one changed, with the act's id. It is Orion's own view, not proof of cause, but it asks the real question. That design now exists: `2026-12-24-ask-orion-was-it-worth-doing-design.md`.
5. **`act_links` does not fill this gap by waiting.** A link is `caused` only when parent and child belong to different parts. Same-part links stay `caused_candidate`, and nothing promotes them. New `caused` links need more parts to record which act started them, which is the work in issue #5590. Look again when each hand-off named there has a live row. There is no date. `cites` links already cross parts, but a cite is a pick, so it has the same limit as everything above. The daily letter section Juniper approved (issue #5605) is the first reader. **For what Prime takes on, look at `prime_gate_event` first:** each row already holds the act, the run and how it ended. It covers Prime only, so it does not replace `act_links` for the other parts.
6. **One blind-test gap should be closed on its own.** See below. It does not involve the acts the daily question would show, so nothing here waits for it.

### The held-back test is too small, and asks something else

Added 2026-12-24 after Juniper asked for more depth. The version before this pointed to that test as the answer. That was wrong.

- **Size.** 42 questions in eight weeks, so about 8 held back. With 50, only a difference of about 49 points would show. With 400, about 17 points. At about 6 questions a week, 400 takes over a year.
- **What it grades.** Whether the next curiosity run wrote something. That is "did a run produce", not "did it matter".
- **It had stopped filling, and that is already fixed.** From 2026-12-17 to 2026-12-23 Prime tried 18 questions and none got through. All 18 came before PR #5845 went live (2026-12-24, about 08:30Z). That change sends a question without its bad reference (11 of the 18), tells Prime before it thinks when the slot is full (5), and reads the queue a second time (2). PR #5890, live since about 21:33Z, also lets Prime start up to 2 curiosity runs a day without the queue.
- **After the fixes:** from 08:07Z to 22:17Z on 2026-12-24, 14 thoughts, no refused move, and no question tried. So the fixes are live, but no question has tested them yet.
- **It may fill faster now.** A run started now uses the same held-back draw. The grade is still "did a run write something", so more questions do not change the answer to this design's question.

The arms were not read. These are counts of questions and refusals only.

## Left out of this page on purpose

The review found a gap in how a running blind test is kept blind. Orion reads this page, so writing down where it is would spoil that test. Juniper has the details. It will be fixed on its own, and it can be described here once the test has closed.

## Missing questions

1. Does "something later would have gone differently" match what Juniper means by mattered? If she means "Orion or I still care about it", the way to learn that is to ask Orion, not to count picks.

## Metric gate, for the ratio of picks to an equal draw

| Step | Result |
|---|---|
| 1. Provenance | **Fails** for chat: the row is not the act's own output |
| 2. Independence | Shares `experience_use` with `output_used`. The same fact, not new evidence |
| 3. Theory | **Fails.** A choice model needs the order, held status and kind of each item. An equal draw has none |
| 4. Live data | Varies, but resting at 1 is arithmetic, not calm |
| 5. Existing mechanism | `orion/working_context/replay.py` already scores cited against shown, and keeps Prime and reverie apart |
| 6. Reversibility | Read-only |

It is not wired in.

## Proposed schema / API changes

None.

## Files likely to touch

None.

## Proposal mode

- **Capability changed:** none if the recommendation is taken.
- **Data touched:** read-only. **Privacy boundary:** none.
- **Dangerous failure:** Orion reads "not picked" as "worthless", or keeps returning to one worry because that raises a count.
- **Attention test 2026-12-h is still open.** Anything new that Prime could read, even through a curiosity run, waits until it closes.

## Non-goals

- Changing `output_used`, its whole-arc credit, or family weights.
- Stating what Orion expects before an act. That is the Expecting design, in another session. Both sides agreed the split.

## Acceptance checks

None. Nothing is built from this page.

## Recommended next patch

The daily question in `2026-12-24-ask-orion-was-it-worth-doing-design.md`, if Orion and Juniper agree.

## What the review found

Three reviewers worked apart, on the numbers, the measure, and overlap and safety. All three said "build after changes", and each wanted most of it cut. I checked each accepted finding against code or live data.

Numbers in this table are from the first draft's queries. Three of those were removed on 2026-12-25 because they used looser filters: `funnel_by_family`, `uncertainty_by_family`, `picks_by_kind`. They are in this branch's first commit.

| Finding | What I did |
|---|---|
| Chat picks are about turns Juniper started: 127 picks against 31.3 by equal draw. Orion's outreach: 9 against 25.7 | Accepted. Ratio removed |
| "Led on" could never print anything, because every `caused` link starts at Prime and the letter leaves those out. "Nothing recorded" would be false | Accepted. Fact removed |
| One act expects 0.06 to 0.17 picks, so the chance figure says nothing. Re-run: middle act 0.08, highest 1.39 | Accepted. Removed |
| An equal draw is the wrong comparison: held concerns come first, some rows are pinned | Accepted. Gate now records a fail |
| "Offered" counted 5,138 chat-stance rows, where the reader saw an arc and could not pick the act | Accepted. Left out of the new table |
| "Nothing picked" was called unknown, but a closed read means the model answered and picked nothing | Accepted. The two are now apart |
| Prime's carried promises were missing from the join | Accepted at first. Later removed: its picks were the promise's own ending |
| 145 of 216 painting experiences have no link to their act (re-run, 30 days) | Accepted. Shown as "link missing" |
| Picks by position mixed two storage orders: lists that could be shuffled are stored sorted by id | Accepted. Numbers and query removed |
| The shuffle test leaves out Prime and reverie, so it cannot fix the order effect for them | Accepted. I no longer point to it |
| 31 expected picks gives about 72% power, not 80%. Re-run: 0.72 | Accepted. Cutoff removed |
| The family table would print "too few to say" almost everywhere, and is a ranking under another name | Accepted. Table command removed |
| Repeat picks of one worry count as importance. Re-run: Prime's 118 chat picks are 55 turns, and 9 turns make 52 of them | Accepted. Each part counts once |
| A gap in how a blind test is kept blind | Accepted, confirmed in code. Left out of this page on purpose |
| New output could reach Prime during attention test 2026-12-h | Accepted. Added as a wait |
| Cut windows at each Prime test, because Prime keeps changing | Not needed: no trend is shown |
| Ship the small section now | **Not taken,** and the section is now removed. It would say "nobody picked it" or "can't tell" for about 98 acts in 100 |
