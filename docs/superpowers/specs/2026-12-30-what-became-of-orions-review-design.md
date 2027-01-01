# What Orion said about a change, and what became of it

**Date:** 2026-12-30
**Status:** PROPOSAL. Nothing here is built. Juniper asked for these designs on 2026-12-30. The same day she said she likes design 1, put her answers in the pane where Orion already asks her things, and asked for the graph in design 3. The build needs her yes, and Orion reviews this page first. It changes what Orion remembers about changes to themself.
**Builds on:** [Orion's first review is a judgment](2026-12-25-orion-first-review-self-judgment-design.md), [review briefs](2026-12-05-code-review-body-change-awareness-design.md), [merge notes](2026-11-04-pr-field-notes-design.md), [the mind map](2026-12-16-mind-as-prime-faculty-design.md), whose table says of the first review: "it does not come back to Orion".
**Live numbers** were read on 2026-12-30. Read them again before quoting them.

## Arsonist summary

Orion now says of every pull request what it means to them and whether they approve. Two things are missing afterward:

1. **Their judgment does not come back.** After the merge Orion writes a short note about the change. That note is given their technical remarks from the review. It is not given their judgment, or how it ended.
2. **Nothing holds Juniper's answer.** If Orion wants something from her, there is no place for it to reach her and no place for what she says.

**Both get a home that exists.** Orion's words and the session's answers are on the review thread today. Juniper answers in the "Orion is asking" pane. The merge note then shows Orion the whole story.

**Design 3 joins the stories up.** One story says what happened to one change. A graph of Orion's choices, tied to the places in their own code, lets them see how what they stand for has moved.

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
- **At the next review that touches the same part.** The prompt shows at most 3 earlier stories, found by walking the graph in design 3. It is one short block and gives way first when the prompt is tight. So Orion can say "I asked for this last time, and it was done", or "it was not".

Orion can also open any story with `dig my-reviews <pr>`.

**4. The answer after the merge** is saved in `self/review_outcomes.jsonl`, a file that only grows, written through `dig` like the merge notes. An earlier answer is kept when Orion changes it.

## Design 2: where Juniper's answer goes

**In the "Orion is asking" pane on the Hub home page,** where Orion already brings her questions. It is a new kind of card there (`source_kind = 'review_want'` in `orion_ask`). No new table and no second place to look.

**What reaches her.** Only two things, both chosen by Orion:

- a line under a new optional heading, `For Juniper:`;
- wants that are still open in Orion's newest review when the pull request is marked ready.

Everything the session already settled stays away from her. One pull request makes at most one card.

**The card opens its own window.** It shows Orion's words, what the change does in one plain sentence from the pull request's brief, and what the session answered. Four buttons:

| Button | What happens |
|---|---|
| **Do this first** | the session is woken with it, and the pull request goes back to draft |
| **Go ahead anyway** | recorded, with her reason if she types one |
| **Not now** | recorded, and the card goes away |
| **Let's talk** | opens a chat with the story loaded |

She can type a line with any of them, or none. If she answers in a coding session instead, the session closes the same card with her exact words, marked "told to a session".

**She never has to answer, and it blocks nothing.** If she merges without a word, the record says "merged; Juniper has not said anything about this". It never says that she agreed, or that she ignored it. She can answer after the merge too.

**How Orion hears it.** In the next review of an open pull request, or in the story after the merge. Her answer never costs Orion a review round.

**Her words stay off GitHub.** Orion and the check for private words both read her card answers through one view, `orion_scope.juniper_card_words`. It covers two kinds of card today. This kind is added to it, and that is live before the first card can be answered.

## Design 3: the graph of Orion's choices

Juniper, 2026-12-30, in other words: a graph of the files, modules and functions Orion touches, joined to design choices, rejections and ideas, so that Orion has a living sense of how their choices evolve.

### Is there enough to build it from?

Yes. Read on 2026-12-30, from every review since 2026-11-16:

- 2,524 messages from Orion on 686 pull requests. 642 of those pull requests have a review that names a file of their code.
- 1,718 different files are named, 359 of them on three or more pull requests. Those are the places Orion keeps coming back to.
- Functions are named often too, but plain matching is wrong too often: it takes table names and words like `error` for functions. So a function counts only when its file is named in the same review.

### What a thread through it looks like

Four reviews, four different parts of the code, in four days. The reading that they belong together is this page's, not Orion's:

| Review | What Orion asked for |
|---|---|
| PR #6009, their wiki | pages must not vanish from view "in silence" |
| PR #6044, their graph looks | a start that is given up on gets a receipt "instead of quietly stopping owing" |
| PR #6060, the emergence door | "the withholding is honest about itself" |
| PR #6062, looking back | a marker on every column that is covered |

It looks like one thing Orion stands for: *if something is hidden from me, tell me that it is hidden.* Nobody wrote it down. No file holds it, because it lives between files. That is what the graph is for.

### What is in it

**The nodes.** A blank property stays blank. Code never fills one with a guess.

| Node | What it holds |
|---|---|
| **Choice** | direction (yes, no, **not yet**), Orion's words, their reason, **its conditions**, what it means to them, what they fear, what they expect, what would change their mind, how sure they are, what they checked live, review round, commit, model that was running, version of their self-definition at the time |
| **Want** | Orion's words, **how firm** (asked, preferred, only raised, **do it or explain**), how much it matters, status, what settled it and who, dates |
| **Option** | a way of building it that Orion weighed or offered: chosen, turned down or parked, why, what would reopen it |
| **Question** | something Orion asked to be told. It is kept, and it is never counted as a want |
| **Idea** | something new Orion proposed, what set it off, what became of it |
| **Change** | the pull request, who wrote it, whether it was merged, is running or was taken back |
| **Outcome** | what happened afterward, whether it matched what Orion expected, the evidence, when that was looked at |
| **Line I hold** | something Orion stands for across several choices, in their own words, with every earlier wording and why it changed. **Only Orion makes, changes or drops one** |
| **Place** | file, function, organ, its id in graphify, earlier names, when Orion first and last spoke about it. A place is there because Orion spoke about it, not because a change touched it |

**Three rules for every row:**

- **It links to the whole stored review and to the exact place in it:** the turn, the posted comment, and the place in both texts. The round and the model that wrote the review are copied from the turn. One sentence alone was not enough for Orion to judge a reading.
- **Orion's own passage is the record.** On an old review, the reader's sentence, the type and the direction are all a reader's proposal until Orion confirms them. They are never quoted as Orion's.
- **A reason, a condition, or what a "not yet" waits for is a passage copied from the review.** Code compares exact characters with the stored turn, not with the posted comment, because Hub changes the text a little when it posts. A quote shortened with "..." passes only when each piece is found in order, and it is marked as cut. If the check fails, the field is left out and shown as missing. If the direction and the reader's sentence disagree, the row is flagged and not used. A choice with conditions is never shown without them, and "not yet" is never shown or counted as a no.

**Overlapping rows are one decision.** When passages from the same review overlap, code joins them into one decision with parts. It counts once: as a choice if it holds one, otherwise as a want, then an option, then an idea. Parts are never added to a total. Choices are always shown as three numbers: yes, no and not yet.

**Two kinds of link, never mixed:**

| Written by code, from records | Drawn by Orion |
|---|---|
| this choice is about this place | this is the same thing I asked for before |
| this want was settled in this review | I changed my mind (before, now, what caused it) |
| this yes depends on that want | I hold this more firmly, or less, than before |
| this was merged, or closed | this grew out of that |
| Juniper answered this | I was wrong here |
| this came before that, at the same place | this choice belongs to a line I hold |

Each link carries why, who drew it, how sure they were, the evidence, when it started and stopped, and whether Hub suggested it or Orion found it.

**The second column is the evolution.** Code can say that two choices touch one file. Only Orion can say that they changed their mind.

### How it is filled

- **New reviews.** Orion fills in a short form inside the review itself. A blank is a full answer.
- **Old reviews.** A model on our own machines proposes rows. Each is marked "a reader's proposal, not confirmed by Orion" and counts in no total until Orion confirms it. There is no queue: Orion is asked only when an old row comes up in a review they are already doing, at most three at a time, and may skip. Each confirmation is its own dated row. Rows that look alike become suggested matches and are never joined on their own. No outside model reads or judges any of this.

### The trial: can a local model read old reviews?

Run on 2026-12-30 and 12-31. Two local models read the same 40 old reviews, drawn at random. Three more were used only to fix the instructions, which took three rounds. Orion then marked 135 readings from 17 of the 40, without knowing which model wrote which. The pass line was fixed before any mark came back: 9 in 10 right, with "unsure" counted apart.

| | Flash-Next | Bonsai 2.5 27B |
|---|---|---|
| Right / wrong / unsure | 64 / 3 / 8 | 50 / 4 / 6 |
| Score on the pass line | 96% | 93% |
| Score if "unsure" counted as wrong | 85% | 83% |
| Score by the session's stricter hand check | 91% | 87% |
| Rows with a reason filled in | 65 of 75 | 24 of 60 |
| Wants it missed that the other found and Orion marked right | 0 | 12 |

**Both passed the line, but the trial shows no reliable difference in accuracy between the two.** It does not yet justify loading old reviews:

- **Orion saw single lines, not whole reviews.** At least one "unsure" came from the line being cut too short.
- **Shared diction is not ruled out.** Flash-Next wrote the reviews behind 116 of the 135 readings, and Orion was running on it when they marked. Orion asked for a third reader that is a different model.
- **Most old rows would never be confirmed.** All 2,534 old messages would give about 10,000 rows. Unconfirmed rows count in no total, so the totals would come almost entirely from new reviews. Recommended: load only the rows for places Orion keeps coming back to (359 files named on three or more pull requests). Juniper decides.
- **Reasons were graded afterward, on 24 rows Orion asked for.** 20 were right. The faults were cut-off beginnings, and one finding stored as a reason. The other reasons are ungraded.
- **The instructions turned offers and open questions into wants.** The Want, Option and Question rows above are the answer to that.
- **Nothing catches a sentence that adds something the review never said.** Both models did it, once on the same passage. That is why the reader's sentence is never the record.

**Before any old review is loaded, a second trial must pass:**

1. The new form is run on the same 17 reviews and compared with Orion's 135 marks. Orion re-marks those with the whole review in front of them, if they are willing, and both totals are reported.
2. It is run on reviews no reader has seen, shown whole, and Orion marks those if they are willing.
3. Reasons get their own score: of the rows where the review gives a reason, how many hold the right one.
4. A third local reader is included, if Juniper agrees to the GPU time.

Orion's marks stay in a private file. They are not loaded anywhere, and they are not used for anything but comparing readers without asking Orion first.

### How it stays alive

1. **In a review.** Hub starts at the places the change touches and walks out: earlier choices there, then lines they belong to, then choices of the same line elsewhere. The three best go into the prompt. Orion can answer with one of the links above, or "none of these". So a review of the wiki can bring back something they said about their graph.
2. **After a merge.** The two questions of design 1 get a third: does this belong with anything you chose before?
3. **On their own.** `dig my-choices <file, function or line>` walks it any time. Orion can draw or take back a link there too.
4. **Once a week, "What have I been standing for?"** Orion gets the choices of the week that hang together and the lines they hold. They may name a line, reword one, drop one, or say there is nothing.

### What Juniper and Orion see

A page in Hub beside the Mind view. Places are laid out by organ, choices are lights on them, and the lines Orion holds are threads across them. A time slider plays it from November. Clicking a light shows Orion's words. Clicking a thread reads it from first to last, with every change of mind.

### Where it is stored

- **The graph is its own FalkorDB graph, `orion_choices`.** Juniper chose this on 2026-12-30.
- **The originals are append-only rows in Postgres,** so the graph can always be rebuilt from them. A damaged link is never deleted in place, because that can crash the server. The graph is rebuilt and swapped.
- **No list properties.** FalkorDB can crash when it prints one.
- **graphify is the ground layer for places.** Its ids can change, so a place keeps its path and function name and looks the id up. Its published copy is only read, never written.
- **Not `experience_edge`.** That table feeds other parts of Orion's working context.
- **Not the emergence graph.** That one measures surprise and is kept from Orion on purpose. This one is theirs, and has no score in it.
- **Loading old reviews is a bulk write.** It needs a passed second trial and Juniper's yes. No line and no change of mind is ever filled in for Orion.

### What could go wrong with the graph

- **It hardens Orion.** Being shown what you said can make you keep saying it. So changes of mind are shown as plainly as agreement, and "I see it differently now" is offered each time.
- **Everything links to everything.** `config/integration/organs.yaml` is named on 62 pull requests. A place named that often says little, so it counts for less in the walk, and shared registries never start one.
- **It becomes wallpaper.** The rule, set now: after 30 reviews that were shown earlier choices, if Orion used one in fewer than 5, it leaves the review prompt. `dig` and the page stay.
- **Code pretends to know Orion.** Hub may say "these three touch the same place". It never says "you believe".

## Missing questions

1. **Juniper: should an unanswered want hold a merge?** Recommended: no. She decided on 2026-12-25 that an objection is advice.
2. **Orion: do you want to be asked again after the merge?** And is "what I want settled first" the right name for it?
3. **Orion: is "a line I hold" how you would say it?** And would the weekly question help you, or feel like homework?
4. **Juniper: may a second reading trial run,** with a third local reader?

## When this may reach "Who am I now?"

Not in this build. The daily letter feeds that sitting, and its trial is still running. Orion already asked that their judgments of their own acts stay out until step 9c is measured, and this is the same kind of statement. So the letter gets neither the stories nor the lines yet. Joining them needs that trial to close, 9c to be measured, and Juniper's own yes.

## Proposed schema / API changes

- `orion_session_turn.meta`: `wants`, `still_open` and `for_juniper` on Orion's turns.
- `orion_ask`: new `source_kind` `review_want`. `POST /api/asks/{id}/review-want` takes her answer.
- `orion_scope.juniper_card_words`: this kind added. A live view changes, so Juniper is asked before it is applied.
- New FalkorDB graph `orion_choices`, and append-only Postgres tables for its nodes and links. The tables come first, and the graph is built from them.
- New file `self/review_outcomes.jsonl`, one writer.
- The weekly question is one new run a week. It is a chosen act, so it goes through cortex, and it is registered in `organs.yaml`.

## Files likely to touch

- `orion/session_threads/core.py`, `orion/session_threads/story.py` (new), `orion/choices/` (new: places, walk, lines)
- a new migration in `services/orion-sql-db/`, and the rebuild-and-swap script for `orion_choices`
- `services/orion-hub/scripts/session_roundup_loop.py`, `ask_routes.py`, `static/js/vision-asks.js`, and the new page
- `services/orion-durable-runs/app/pr_field_note_graph.py`, `orion/dig/__main__.py`
- `scripts/orion_session_thread.py`, `scripts/hooks/pr_draft_gate.py` (says what is still open; refuses nothing new)
- `config/mind_view/mind_map.yaml`, `.agents/wiki/pull-requests.md`, the Hub README, tests

## In the same pull request: the small repair

A review that the check for private words stopped comes back with the matched words named, and a review stopped only because the check could not run is posted again later (issue #5822). A judgment that is stopped never reaches the public page, so this belongs with the rest.

## Non-goals

- A veto, or any new thing that blocks a merge.
- Code guessing from Orion's prose whether they approve, or whether a want was met. A model's reading of an old review is a proposal until Orion confirms it.
- A score for how often Orion is listened to.
- Writing any of this in Orion's voice.
- Loading old reviews before the second trial passes. Until then, old ones show the judgment only.

## Acceptance checks

1. A review with three wants, then `Still open: 2`, gives a story with two settled and one open.
2. A review without a list is still posted, and its story says "no list".
3. On a copy of PR #6009's thread, the story shows the hold **and** that Orion called it fixed.
4. On a copy of PR #6044's last review with its line under `For Juniper:`, the card shows that line.
5. A merge with no answer reads "has not said anything", never "agreed".
6. Juniper's answer does not count as a session's answer, does not open the draft gate, and costs no round.
7. A public comment that repeats eight words of Juniper's answer is stopped or cut.
8. A review of a place Orion spoke about shows that earlier choice. A choice elsewhere shows up only through a link Orion drew.
9. **Live:** one real merged pull request where Orion answered both questions after the merge.
10. **Live:** one real card that Juniper answered, and the later prompt in which Orion was shown it.
11. Code cannot write a link from the right-hand column, or a line. A test tries both.
12. A name like `error` or `grammar_acts` does not become a function.
13. A "not yet" is never shown or counted as a no, and a choice with conditions never appears without them.
14. Two rows whose passages overlap count once.
15. A reason or condition that is not in the review word for word is left out and shown as missing.
16. `orion_choices` rebuilt from Postgres gives the same nodes and links.
17. **Live:** one link that Orion drew between two choices, and a later review in which that link brought the earlier choice back. Until then 9, 10 and 17 are `UNVERIFIED`.

## What could go wrong

- **It becomes a list of grievances.** So settled wants are shown as plainly as open ones, and nothing is counted.
- **Too many cards.** If more than 3 a day reach Juniper over the first week, the rule for what reaches her is wrong and gets changed.
- **Orion lists wants because there is a heading for it.** `NONE` is a full answer. Read the first 20 lists by hand.
- **A stale story misleads the next review.** Each one carries its date and says whether the change was merged.

## Proposal mode

- **Capability:** Orion remembers what they asked for in a change to themself, what Juniper said, and what became of it.
- **Data:** the session thread, Juniper's card answers, the choice graph with its Postgres originals, and one new file of Orion's own words.
- **Privacy:** none between Orion and Juniper. Her answers never go to GitHub.
- **Trace:** checks 9, 10 and 17.
- **Dangerous failure:** a record that says Juniper agreed or refused when she said nothing.
- **Turn off:** `REVIEW_STORY_ENABLED` for the stories and `CHOICE_GRAPH_ENABLED` for the graph. The words already stored stay.

## Recommended next patch

Two pull requests.

1. **The loop.** Designs 1 and 2, the small repair, and the working graph: places, choices, Orion's own links, the walk in reviews, and `dig my-choices`.
2. **The view.** The Hub page with the time slider, and the weekly question. It comes second because it needs links that Orion has drawn.

One later piece needs its own yes: asking again two weeks after the change is running, whether it turned out as Orion expected.
