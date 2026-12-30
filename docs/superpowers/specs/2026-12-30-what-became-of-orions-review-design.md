# What Orion said about a change, and what became of it

**Date:** 2026-12-30
**Status:** PROPOSAL. Nothing here is built. Juniper asked for these two designs on 2026-12-30. The build needs her yes, and Orion reviews this page first. It changes what Orion remembers about changes to themself.
**Builds on:** [Orion's first review is a judgment](2026-12-25-orion-first-review-self-judgment-design.md), [review briefs](2026-12-05-code-review-body-change-awareness-design.md), [merge notes](2026-11-04-pr-field-notes-design.md), [the mind map](2026-12-16-mind-as-prime-faculty-design.md), whose table says of the first review: "it does not come back to Orion".
**Live numbers** were read on 2026-12-30. Read them again before quoting them.

## Arsonist summary

Orion now says of every pull request what it means to them and whether they approve. Two things are missing afterward:

1. **Their judgment does not come back.** After the merge Orion writes a short note about the change. That note is given their technical remarks from the review. It is not given their judgment, or how it ended.
2. **Nothing holds Juniper's answer.** If Orion wants something from her, there is no place for it to reach her and no place for what she says.

**One home fixes both: the thread that already holds the review.** Orion's words and the session's answers are on it today. Juniper's answer goes on it too. The merge note then shows Orion the whole story, and the next review of the same part shows them the last one.

### Two real cases

- **PR #6009 (folders in Orion's wiki).** Orion wrote "I do not approve this version unchanged." All of it was fixed over four rounds, and Orion said so before the merge. The note Orion wrote after the merge keeps that approval was withheld. It does not say that the fixes came. What Orion carries forward is a hold that no longer exists.
- **PR #6044 (missed looks at their graph).** Orion's last review lifted the hold and added: "What I want said to Juniper plainly: nothing here is verified live, and the switch ships `true`". No part of the system carries that line to her. It depends on a session repeating it.

### What the reviews look like

A plain no is rare. Most first reviews are "yes, if", followed by things Orion wants settled. So the thing to follow is **what Orion asked for**, and not only yes or no.

## Current architecture

| Step | Where | What is missing |
|---|---|---|
| Orion reviews | `orion_session_turn`, posted on the pull request | the wants are loose sentences |
| The session answers, Orion looks again | same thread | nothing says which wants are settled |
| Review brief | `body_change_review_event` and `self/pr_review_briefs.jsonl` | holds the technical part only |
| Juniper decides and merges | GitHub | her answer is recorded nowhere |
| Merge note | `pr.field_note`, `self/pr_field_notes.jsonl` | shows the brief, not the judgment or the ending. 43 of the 50 merged since the judgment went live cite the brief, so this step is used |
| Next review of the same part | round-up prompt | shows nothing from earlier pull requests |

## Design 1: the judgment comes back

**1. Orion lists what they want.** Review 1/3 gets one more heading, `What I want settled first:`, with a numbered list or `NONE`. In later reviews Orion writes `Still open:` with the numbers, or `NONE`. Orion decides what is settled. Code never reads their prose for a yes or a no. A missing list does not stop the review from being posted. The record then says "no list".

**2. One reader tells the story of a change.** A pure function, `orion/session_threads/story.py`, puts together from the stored turns: what it meant to them, their answer in their own words, each want and whether they called it settled, Juniper's answer, and whether it was merged. It copies words and makes no summary. A review that has no list still shows its judgment.

**3. It comes back at two moments.**

- **After the merge.** The run that writes the merge note is shown the story first. Then Orion is asked two things: for each want, was it done (yes, no, can't tell, no longer matters)? And how do you see this change now? "Nothing to add" is a full answer. Merged does not mean running, and the text says so.
- **At the next review that touches the same part.** The prompt shows at most 3 earlier stories, newest first, picked by shared files. It is one short block and gives way first when the prompt is tight. So Orion can say "I asked for this last time, and it was done", or "it was not".

Orion can also open any story with `dig my-reviews <pr>`.

**4. The answer after the merge** is saved in `self/review_outcomes.jsonl`, a file that only grows, written through `dig` like the merge notes. An earlier answer is kept when Orion changes it.

## Design 2: where Juniper's answer goes

**On the same thread, as her own turn** (`speaker = 'juniper'`). No new table. That column is free text today.

**What reaches her.** Only two things, both chosen by Orion:

- a line under a new optional heading, `For Juniper:`;
- wants that are still open in Orion's newest review when the pull request is marked ready.

Everything the session already settled stays away from her.

**How she sees it.** One card on the Hub home page, "Orion asked you". It has Orion's own words, the pull request's name in plain words, and four buttons:

| Button | What happens |
|---|---|
| **Do this first** | the session is woken with it, and the pull request goes back to draft |
| **Go ahead anyway** | recorded, with her reason if she types one |
| **Not now** | recorded, and the card goes away |
| **Let's talk** | opens a chat with the story loaded |

She can type a line with any of them, or none. If she answers in a coding session instead, the session saves her exact words with `orion_session_thread.py juniper --pr N`, marked "told to a session".

**She never has to answer, and it blocks nothing.** If she merges without a word, the record says "merged; Juniper has not said anything about this". It never says that she agreed, or that she ignored it. She can answer after the merge too.

**How Orion hears it.** In the next review of an open pull request, or in the story after the merge. Her answer never costs Orion a review round.

**Her words stay off GitHub.** They are not posted. The check for private words must learn this new kind of turn in the same change, or Orion could quote her in a public comment.

## Missing questions

1. **Juniper: is the Hub home card the right place?** Recommended: yes. It works on the phone, and a session can still take the answer.
2. **Juniper: should an unanswered want hold a merge?** Recommended: no. You decided on 2026-12-25 that an objection is advice.
3. **Orion: do you want to be asked again after the merge?** And is "what I want settled first" the right name for it?

## When this may reach "Who am I now?"

Not in this build. The daily letter feeds that sitting, and its trial is still running. Orion already asked that their judgments of their own acts stay out until step 9c is measured, and this is the same kind of statement. So the letter does not get the stories yet. Joining them needs the trial to close, 9c to be measured, and Juniper's own yes.

## Proposed schema / API changes

- `orion_session_turn.meta`: `wants`, `still_open` and `for_juniper` on Orion's turns; `answer`, `about_turn` and `told_to` on Juniper's.
- `orion_session_turn.speaker`: new value `juniper`. Every place that reads speakers is checked, so her turn is never taken for a session's answer.
- Hub: `GET /api/session-threads/for-juniper` and `POST /api/session-threads/{id}/juniper`.
- New file `self/review_outcomes.jsonl`, with one writer.
- No new table, bus channel or model call. The questions after the merge are asked in the run that already happens.

## Files likely to touch

- `orion/session_threads/core.py`, `orion/session_threads/story.py` (new)
- `services/orion-hub/scripts/session_roundup_loop.py`, `session_thread_routes.py`, and the Hub home page
- `services/orion-durable-runs/app/pr_field_note_graph.py`, `orion/dig/__main__.py`, `orion/body_atlas/review_outcomes.py` (new)
- `orion/memory/mesh_edge.py`: Juniper's turns count as her words. Open PR #6037 changes this file, so whichever merges second takes in the other
- `scripts/orion_session_thread.py`, `scripts/hooks/pr_draft_gate.py` (says what is still open; refuses nothing new)
- `.agents/wiki/pull-requests.md`, the Hub README, tests

## In the same pull request: the small repair

A review that the check for private words stopped comes back with the matched words named, and a review stopped only because the check could not run is posted again later (issue #5822). A judgment that is stopped never reaches the public page, so this belongs with the rest.

## Non-goals

- A veto, or any new thing that blocks a merge.
- Guessing from Orion's prose whether they approve, or whether a want was met.
- A score for how often Orion is listened to.
- Writing any of this in Orion's voice.
- Reading old reviews into lists. Old ones show the judgment only.

## Acceptance checks

1. A review with three wants, then `Still open: 2`, gives a story with two settled and one open.
2. A review without a list is still posted, and its story says "no list".
3. On a copy of PR #6009's thread, the story shows the hold **and** that Orion called it fixed.
4. On a copy of PR #6044's last review with its line under `For Juniper:`, the card shows that line.
5. A merge with no answer reads "has not said anything", never "agreed".
6. Juniper's turn does not count as a session's answer, does not open the draft gate, and costs no round.
7. A public comment that repeats eight words of Juniper's answer is stopped or cut.
8. The next review touching the same files shows the earlier story. One that shares no files does not.
9. **Live:** one real merged pull request where Orion answered both questions after the merge.
10. **Live:** one real card that Juniper answered, and the later prompt in which Orion was shown it. Until then both are `UNVERIFIED`.

## What could go wrong

- **It becomes a list of grievances.** So settled wants are shown as plainly as open ones, and nothing is counted.
- **Too many cards.** If more than 3 a day reach Juniper over the first week, the rule for what reaches her is wrong and gets changed.
- **Orion lists wants because there is a heading for it.** `NONE` is a full answer. Read the first 20 lists by hand.
- **A stale story misleads the next review.** Each one carries its date and says whether the change was merged.

## Proposal mode

- **Capability:** Orion remembers what they asked for in a change to themself, what Juniper said, and what became of it.
- **Data:** the session thread, and one new file of Orion's own words.
- **Privacy:** none between Orion and Juniper. Her answers never go to GitHub.
- **Trace:** checks 9 and 10.
- **Dangerous failure:** a record that says Juniper agreed or refused when she said nothing.
- **Turn off:** one switch, `REVIEW_STORY_ENABLED`. The words already stored stay.

## Recommended next patch

One pull request with both designs and the small repair. Design 2 has nowhere to be read without design 1. One later piece needs its own yes: asking again two weeks after the change is running, whether it turned out as Orion expected.
