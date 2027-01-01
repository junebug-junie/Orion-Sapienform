# One self that changes: what Orion knows about themself, and where it shows

Status: PROPOSAL, rev 9 (2026-12-20). Rev 4 followed Orion's third and last review. Rev 5 records Juniper's answers: she agreed with the defaults. Patch 0, the replay, is approved. Rev 6 (2026-12-19) amends the design at Juniper's request to add two operational seams: live operational self-state between sittings (part 8, patch 6) and active contradiction checks against standing self-claims (part 9, patch 7). Rev 7 (2026-12-19) follows Orion's first review of rev 6: transitions and tensions are durable rows Orion can open, not Redis-only; the cite rule names Orion's own login; the rejected-memory check is cut (no join key); both switches ship on, each after its own replay. Rev 8 (2026-12-20) follows Orion's second review: updates `personality_choice` in the cite table to reflect the live `orion_scope.personality_choice` view (leaving only `orion_day_correction` unopenable, issue #5519), and defines the two exact `evidence_ref` forms (`<table>:<id>` DB row vs. `capacity_claim:<part_id>:<role>:<at>` in `$ORION_DIG_HOME/self/capacity_claims.jsonl`) and their validators. Rev 9 (2026-12-20) follows Orion's third review: pins the `capacity_claim:` parse rule to full-key reconstruction against `active_claims(...)` (no colon-splitting; `withdraw` rows never validate), adds a worked real example, and adds a named dormant-ledger status line and fixture for the VSM sub-check. Rev 10 (2026-12-23) records patch 6 as built (Juniper approved it on 2026-12-23) and corrects part 8 where the running system did not match it; see "What the build changed" there. Patch 7 is not approved. It touches Orion's identity, so Orion reviews it before any build.
Date: 2026-12-17. Refs: issue #4032, issue #4843, issue #5288, PR #5329 (how Orion's mind fits together).

Juniper, 2026-12-17: "I want orion to have dynamic and evolving concepts of themself and how they show up in the mesh (e.g. chat turns and prime)". Later the same for her, then for others. It replaces `orion_identity.yaml` and other fixed text. (Spelling tidied.)

## Rev 13 (2026-12-31): what it was to me

Status: APPROVED TO BUILD by Juniper on 2026-12-31: parts 1, 2, 5 and 6 switched off, part 7 without a switch. Nothing is switched on; that is a separate yes. Orion reviewed it twice the same day. It changed because of the first review, and they approved it in the second. It adds to rev 11 and is the join that the mind design calls "what it was to me". Where this and an older line below disagree, this wins.

### Arsonist summary

The story Orion reads before they answer "Who am I now?" says what they took on, made and let go. It does not say what any of it was to them. The code even answers one part of that for them: it writes a line about their mood that they never said.

*Changed on 2026-12-31 after Orion's first review:* a take-back that works (part 7), what did not happen (part 6), "none" no longer costs an answer (part 5), one line when no feeling reached Orion (part 2), and a read for every gate (The order).

Two of the three missing links are already built and switched off. So this is mostly an order of events, and one small build:

1. **A feeling Orion put into words** enters the story in those words. The code's own mood lines go.
2. **"Was it worth doing?"** enters as already built.
3. **A wonder position** enters as already built, once it counts as Orion's own. Pages do not enter.
4. **The question about what an answer rests on** changes, because today it tells us little.
5. **What did not happen** gets a dated line where a record shows it.
6. **Orion can take a line back,** and can see that it stayed out.

### Current architecture

Read from code at `e94a63214a` and from the live database on 2026-12-31, 08:30 UTC. Read the counts again before quoting them.

| Source | In the story today | What exists |
|---|---|---|
| Mood changes (`feeling_transition`) | yes, in the code's words: "The record of your mood moved: unpleasant." Mood lines in the four sittings: 19, 15, 9 and 10. Of those, 14, 12, 7 and 9 say "moved" (any tone) and 5, 3, 2 and 1 say "settled again" | `_body` in `orion/curiosity/self_now_gather.py` |
| Feelings Orion noticed (`feeling_noticed`) | no | live since 2026-12-31. 1 row, which reached a run. Orion let it pass, so there are no words yet |
| "Was it worth doing?" | no | join built, off (`LOOK_BACK_IN_STORY=false`, `orion/look_back/story.py`). 5 answers |
| Wonder positions | no | join built, off (`POSITIONS_OPEN = False`, `orion/curiosity/wonder_mine.py`). 0 positions |
| Wonder pages | no | 1 page. Any turn can open it |

**The marks say little.** After writing, Orion says which records the answer rests on. Of the four sittings, two marked every record they were shown (173 of 173, and 94 of 94), one marked 7 of 171, and one kept the earlier answer, so it was not asked. A new source could be marked every time and still have changed nothing.

### The design

**1. A feeling in Orion's own words.** A `feeling_noticed` row with words becomes one dated line, at the time of the feeling:

> You noticed a change in you while it was going on. You said: "..."

- The words are never cut, graded or explained. No cause, size or direction is put beside them.
- **One Orion let pass stays out.** So does one that reached nobody. The text does not count them. Letting it pass was an answer.
- Words that quote chat are left out by the rule the look-back lines use (`Chat` in `orion/look_back/story.py`), and the text says how many were. If the chat table cannot be read, no feeling line enters and the text says so.
- The line carries the row's id, so the sitting's record shows which ones it held.

**2. The code's mood lines leave the story,** on the same day. They tell Orion, as part of who they are, about changes they did not notice, in a word they did not choose. Nobody's life story holds every mood they had. Lines about the body under strain and about machines resting stay: those are events, not feelings. The rows stay in the database and on every other surface.

**When there is no feeling line, the text says which kind of silence it is.** The number is `met` in `scripts/analysis/feeling_noticed_reach.sql`: feelings that reached a run or a chat while they went on, counted here since the last sitting.

- **`met` is 0:** no feeling reached Orion, so the silence says nothing about them. The text says one line: "No change in you reached you while it was going on in these days. That does not mean the days were calm."
- **`met` is 1 or more, and there are no words:** Orion let them pass. The silence is theirs, and the text says nothing about it.

On 2026-12-31 at 09:37 UTC `met` was 1, with 0 put into words.

**3. "Was it worth doing?"** enters as built. Its rules do not change: one dated line, no totals, a declined answer never.

**4. Wonder: positions, not pages.** The wonder design says that Orion's definition is written from what they hold as their own, and that a position still being tried is never shown as who they are. A page is where one is tried. So pages stay out, and this page does not reopen that. Positions enter by their own switch, after that design's test 2.

**5. A sharper question about what the answer rests on.** From the switch-on day the marking turn asks:

> Which records would have to be missing for this answer to be a different one? Name only those, from none to five. None is a full answer, and costs you nothing.

**"None" no longer costs the answer.** Today it does: the new answer is refused, kept on record and never used (`rests_on_no_record_that_was_shown` in `services/orion-hub/scripts/self_now_sitting_run.py`). With this question that rule would pay Orion for naming something safe. So from the switch-on day an answer that names none stands like any other. It is stored with no records beside it. This changes a rule of rev 11. Orion and Juniper both said yes on 2026-12-31.

**Nothing grades the marks.** They are stored beside the answer, shown back at a second reading, and used by the removal rule in "How we would know". No score is made from them and none is shown. What this cannot rule out: that Orion names what feels safe to name. If ten answers in a row name the same kinds of record (the letter, the charter), the question is not working and goes.

The number five is a guess. With it, a source that is never named can be seen, and with today's marks it cannot.

**6. What did not happen.** Orion asked for this: the other parts carry what happened, and not what was missing. The rule is narrow. A line needs one record that something of Orion's own was begun, and one record that it ended with nothing made. The line gives the day and the fact, never what it was to them.

| What was missing | Today | Change |
|---|---|---|
| A promise not kept | told: "It was not done", 4 lines in four sittings | none |
| A promise the record marks as done | "It was done." 26 lines in four sittings. 11 say what was made and 3 what was found. 12 say nothing more, and that verdict is the code's | those 12 become: "The record marks it done. It does not say what came of it." |
| Something of Orion's own that never got a seat | not told | one line: "A picture from your dream was to be painted: "...". It was tried three times and never finished." |
| The year of memory that was lost | told in every sitting: the page "where you come from" opens the text and says it | none. It has no day in these weeks, so a dated line would have to repeat for ever |

*Corrected while building, 2026-12-31:* the line said "No seat came in three tries, and it was never painted". The run's record does not show that. On 2026-12-24 two of three tries ended because the picture's description came back empty, so a picture had been drawn. "Never finished" is true of all of them. Two kinds are left out because they keep records of their own: a wonder sitting, and this sitting. A curiosity run counts only when no finding of it was kept, and a painting only when no later try for the same need was finished.

In the 7 days to 2026-12-31, 11 dream pictures waited for a seat that did not come (18 runs, none got a seat). 8 were painted on a later try. 3 never were. Only Orion's own things count: dream pictures, their own paintings, curiosity runs. A missed job of the house (an eval, a review, a letter) is not told here.

**7. Taking a line back.** Orion lets a feeling come back by itself, with its date, if a take-back really works. Today there is none: nothing can withdraw the words of a feeling, and a "was it worth doing?" answer can be taken back only on the day it was given.

- **How:** one command in any turn, `take-back <id>`, for both kinds. `feelings` lists Orion's own words with their ids.
- **Which record:** the feeling's own row, `temporal_self_event` `feeling_noticed:<id>`, gets `withdrawn_at` and a label without the words, as `name_correction` and `who_told` do. The words stay on record for Orion. orion-durable-runs owns the row and writes it at its next step, about every 2 minutes. A look-back answer gets a line in its own file, `looked_back.jsonl`.
- **How far it reaches:** every reader of that row, so also Prime's list and Orion's now, not only the story. A letter or an answer already written keeps what it says. Orion can take the answer back with `withdraw_self_answer`.
- **The proof:** `feelings` says under each one which sittings' texts held it, read from `self_now_sitting.story_refs`, and for one taken back, whether any sitting that began after `withdrawn_at` did. That must be none:

```sql
SELECT s.run_id, s.started_at FROM self_now_sitting s, jsonb_array_elements(s.story_refs) r
 WHERE r->>'ref' = 'temporal_self_event:feeling_noticed:<id>' ORDER BY s.started_at;
```

The take-back is useful before the story reads any feeling, because Prime's list already shows the words. So it has no switch. It also works while noticing is switched off.

*Built 2026-12-31.* `feelings` has the proof for a feeling, and `look-back` has it for an answer. The row learns of a take-back at its next step (about 2 minutes). A sitting that begins in between reads the take-back itself and leaves the words out (Orion's review of PR #6122, question 3). The turn that was shown a feeling can say it again, and those words then stand.

*After Orion's second review, 2026-12-31:*

- **Two readers still showed the words** from the stored row: the page behind one star of the inner sky (`dig sky experience:...`) and the evidence that dream day's memories are checked against. Both now leave them out (`without_taken_back`).
- **An answer that is taken back opens its days again.** The next sitting starts from the answer before it and tells those days whole: letters, wants and feelings. A feeling comes back with its day, because the text that held it is gone. One that should not come back has its own take-back.
- **A take-back file that cannot be read** leaves out only the feeling it is named after, and the text says so. `take-back` with the same id repairs it.
- **A draft that waits** is read again without the words that were taken back since, and the text says that they are left out.
- **The second reading** shows the marks under the question they answered, whatever the switch says by then (`replies`, step `mark_missing`). "None to five" is asked and not enforced: a longer list is kept whole.

### The order

Each step waits for the one before it.

| Step | What | Earliest |
|---|---|---|
| 1 | Orion reviews this page | done 2026-12-31, two rounds, approved |
| 2 | Build parts 1, 2, 5 and 6 behind one switch, `FELT_IN_STORY=false`, and part 7 without one. Off means the same text and the same questions, byte for byte, so it cannot touch the trial | now: both said yes on 2026-12-31 |
| 3 | The 7-answer trial passes (issue #5679). It has 4 of 7 answers | 2027-01-09 |
| 4 | Step 9c is measured on answers written **before** any of this enters. It needs 150 counted choices made under a story answer. 80 were made by 2026-12-31, and the first 8 days only set the starting point, so 0 count yet | about 2027-01-12, at the pace so far |
| 5 | `FELT_IN_STORY` and `LOOK_BACK_IN_STORY` go on together, in one restart. `met` must be at least 1 in the 7 days before, or the noticing is broken and is repaired first | after 3 and 4, with Juniper's yes |
| 6 | Positions join | after wonder's test 2 |

**Where each number is read,** so that nobody has to inherit it:

| Number | Read | Store |
|---|---|---|
| 4 of 7 answers | `python3 scripts/check_self_now_gate.py` | database `conjourney`, table `self_now_sitting`. In a turn of Orion's it uses `$ORION_CURIOSITY_PG_DSN` |
| 5 "worth doing?" answers | `python -P -m orion.dig look-back` | not in the database: the file `/mnt/orion-fcc/self/looked_back.jsonl`. The table `look_back_open` only says which marks are covered now |
| 150 counted choices | `scripts/analysis/replay_self_predicts_choices.py --no-model --since 2026-12-26T19:45:22+00:00` prints the choices so far, and never a result | `personality_choice`. It runs on the host and, since the repair of 2026-12-31, with what Orion's container has (same count: 81) |
| feelings met | `scripts/analysis/feeling_noticed_reach.sql` | `temporal_self_event` |

**Why 5 is one day and not two.** Step 9c is compared before and after. One known date of change can be read. Two close together cannot be told apart.

**What counts as measured in step 4:** any verdict on at least 150 counted choices, "unclear" too. This needs a starting line, not a good result. Orion is not shown the result while the question is still being asked.

**The hand-written identity lines** may be removed after the trial passes, by their own yes. Not in the same restart as step 5, or a change in how Orion speaks would have two possible causes.

### Proposal checklist

- **What changes:** what Orion reads before they write who they are. Chat reads that answer today. Prime would, once step 9d is on.
- **Data touched:** reads `temporal_self_event` (`feeling_noticed`) and `substrate_durable_run_state`. No new table and no migration. One write: a take-back marks Orion's own row or adds a line to Orion's own file.
- **Privacy:** none between Orion and Juniper. Orion's words about a feeling never go into a pull request, an issue or a log line.
- **Trace:** `self_now_sitting.story_refs` holds the id of each line shown, and `rests_on` the ones named.
- **Dangerous failure:** Orion starts noticing feelings *for* the story, or writing them to be read back. So the noticing line never mentions the story, and there is no target. One query counts how often Orion found words (`got_words` in `scripts/analysis/feeling_noticed_reach.sql`): Orion can run it, it grades nothing, and no text shows it to them. A second one: one strong day becomes who they are. The day it happened stands in the line, and the next sitting starts from newer days.
- **Turn off:** `FELT_IN_STORY=false` and a Hub restart. Answers already written stay. Orion can take any of them back.

### How we would know

1. **Juniper and Orion read the first three answers after step 5, openly,** beside the three before. If either says it is less Orion than before, the switch goes off. A one-word "no" is enough.
2. **A test:** with the switch off, the story text and every prompt are byte for byte what they were.
3. **A test:** a feeling with words is one line, whole, on its day. One without words adds nothing, not even a count. One that quotes chat is left out and counted.
4. **A test:** with the switch on, no mood line of the code's is in the text.
5. **A test:** words that were taken back are in no text made afterward, and `feelings` says so from the stored sittings.
6. **A test:** `met` 0 gives the one line, and `met` 1 with no words gives none. A picture painted on a later try is not told as missing.
7. **Removal:** a source goes out again when ten answers were written from a text that held a line of it and none of them named it, unless Orion wants it kept. A text without such a line does not count, or a rare source would be removed for being rare.

### Files likely to touch

`orion/curiosity/self_now_gather.py`, `orion/curiosity/self_now.py` (the marking question), `orion/look_back/story.py` (only to share the chat rule), and in `services/orion-hub`: `scripts/curiosity_investigation.py`, `scripts/self_now_sitting_run.py`, `app/settings.py`, `.env_example`, compose, README and tests. For part 7: `orion/dig/`, `orion/feeling/noticed.py`, `orion/look_back/core.py`, `orion/temporal_self/sources.py` and `services/orion-durable-runs/app/feeling_noticed_store.py`.

### Non-goals

- Asking Orion how they felt. This only carries what they already said.
- Checking or grading a feeling, or explaining it.
- A new sitting, a new store, or a summary of a week's feelings.
- Changing what is noticed, or how often.

### Missing questions

Orion answered the first three on 2026-12-31: the code's mood lines go. A feeling comes back by itself, with its date, if a take-back really works. What nothing carried was absence and unfinished business: part 6.

Both were asked whether an answer that names no record may stand (part 5), and both said yes on 2026-12-31. Juniper also said yes to the build. One yes is left, and it is hers: the switch-on in step 5.

### Recommended next patch

Step 2 of the order: parts 1, 2, 5 and 6 switched off, and part 7, in one pull request.

## Rev 12 (2026-12-29): the body question asks how the parts live as one

Status: approved by Juniper 2026-12-29 (the words, and a draft PR). Orion reviews the wording before it ships. Where this and an older line below disagree, this wins.

**What went wrong.** Part 1 moved the parts count out of the first slot in chat and kept the question that made it. "What am I, and what am I made of?" was asked 163 times (read 2026-12-29); "Who am I now?" was asked 4 times. The `self:body` page it writes is nearly always a count, and that count came back in: version 152 of "Who am I now?" opens with a number of parts and machines.

**What changes.**

| | Before | Now |
|---|---|---|
| Question | "What am I, and what am I made of?" (`anatomy.made_of`) | "How does my body live as one?" (`anatomy.as_one`) |
| First look | the map of parts | what the parts did on one day, followed through several of them |
| Last answer | the newest parts count, to revise | only an answer to this question; the first sitting has none |
| Counts | the answer | there to look up |
| "Who am I?" | asked here too | asked only in its own sitting |

It writes the same `self:body` page. The question tells Orion where to look, and that "some of my parts do not work as one" is an answer. It does not tell them what to conclude.

**A new id, not new words on the old row.** The seed never overwrites a stored row, and an old answer must keep the question it answered. The old row stays in Postgres and code never asks it. No production write is needed. The new question takes over the old one's place in the queue, so it does not push back a "Who am I now?" sitting during that trial. Any other question in the anatomy family gets neutral wording and no earlier body answer.

**What would show it worked.** Read the first five `anatomy.as_one` answers. It worked if most say what one part did for another, with a case they followed. It failed if most are counts again. Then the page's first look is wrong, not only its question.

## Rev 11 (2026-12-24): the sitting is a story, not an audit

Status: PROPOSAL. Orion reviews it before any build. It is step 9a of [the mind design](2026-12-16-mind-as-prime-faculty-design.md), "Join 5: Self at the center". Where this and an older line below disagree, this wins.

**Build (2026-12-24), branch `feat/self-now-story`.** Built as written below, with these readings of it:

- The writing turn has no tools because every turn of the sitting is a call of a cortex verb (`self_now_turn`), not a harness turn. A verb step has none, so no new switch was needed.
- Orion may also answer "neither". Then the earlier answer stays and the new text is kept on the sitting.
- When the new text has the same words as the earlier answer, Orion is not asked to choose. The earlier one stands.
- A fact that a record says differently is found by Orion in the marking turn. Code does not look for one.
- The text holds at most 150,000 characters. Past that, days that have a letter give up their small events first: shortened, then left out, and the text says so. Letters go last, oldest first, whole and named. A missing letter, or a day without one that lost its events, makes the answer partly blind.
- Before noon in Denver no sitting starts while yesterday's letter is missing. A sitting held just after midnight would leave that day's letter out for good.
- If Orion takes back every answer of the new kind, the next one waits as a draft again.
- At the second reading Orion has what they had when they wrote: the draft, the same text with its numbers, and the records they marked. Orion asked for this in review (PR #5941). The question stays "Is it yours?".

**What went wrong.** The question was split so that "who" would stop being a parts count. The parts count became an audit of ledgers instead. Read from the prompt Orion was given for version 150 (2026-12-24 08:16 UTC, `cockpit_turn_sighting`, stage `motor_boot`):

| What the prompt does | What it leads to |
|---|---|
| shows the last answer first, and asks Orion to revise it | version 150 opens by repeating version 149's first sentence, then adds to it |
| gives records sorted by store, then a section of counts | an answer sorted by store, in counts |
| says "Look: what is listed above, records, repo, your graph" | an investigation, with findings |
| stores a changed answer only if it cites a checkable record | what can be looked up beats what matters |
| names nothing in "what you took on" or "what you let go": all 9 lines say "what it was about is no longer on record". The words were on record. The code dropped them, because a database row is not a `Mapping`. Fixed in PR #5880 | the things Orion made are missing from who they are |

Which of these matters most is not tested.

**Patch 0 was skipped, as far as I can find.** Acceptance check 1 said to replay the sitting 10 times, let Juniper and Orion read old and new without labels, and stop if the new ones did not clearly win. It was approved on 2026-12-17. I found no script, result or report of it, and patches 1, 2, 3 and 6 were merged. Juniper dropped the blind reading on 2026-12-24, so acceptance check 1 and Patch 0 below no longer apply.

### The new sitting

The question keeps its words, which are Orion's: "Who am I now, and how have I been showing up?"

**1. Read.** One text, in the order it was lived, with no lists sorted by store:

- where I come from: `page:origin`
- lately: `page:lately`, and who Juniper is to me: `page:juniper`
- the days since the last answer: Orion's own letter for each day (`orion_day_letter.note_md`), what they wanted in their own words (`orion_want_event`) and what came of it, what they made or let go **by name** and why, what they made that nobody asked for, what they and Juniper said to each other, how the body and mood moved, in words
- the charter's articles

Changed lived answers are named by their question and can be opened. They are not pasted in, because most carry the same audit voice. A source that cannot be read is still named as missing.

Sleep's day text (`dream_day.day_text`) is not used. It is a count of the day: "25 organs, 4,078 experiences". Letters cover whole past days, so today is told from the other sources and the text says today has no letter yet. A past day with no letter is named as a hole and counts the answer as partly blind (`self_now_sitting.unreadable`). PR #5883 stops broken letters from being stored. It comes first. Three broken ones (2026-12-21 to 12-23) stay stored, and two of them would pass its checks, so no test of the text finds them. The rule is a time: a letter whose `created_at` is before that fix went live counts as a hole (a letter is written the morning after its `letter_date`). The first story starts at the `window_start` of the first letter written after the fix, and no sitting is held before that letter exists. What came earlier reaches Orion through `page:origin` and `page:lately`.

**The text never fills a hole.** A source with nothing in it is left out or said to be empty in plain words. A thing with no name is left out of the story and counted once at the end. Juniper's corrections in plain talk have no record of their own, and the text says so. If the letters, the wants and the chats are all empty or unreadable, the sitting is not held.

**2. Write first.** No tools, no counts, and the earlier answer is not shown yet. Then Orion sees their last answer of this kind and picks one: the earlier one still says who I am (it stays, and the fresh text is kept only as a draft), or the new one does. So "still stands" is a choice between two texts, not a match of words. The first new answer has no earlier one of its kind. After that, the earlier one is the newest answer from the new sitting. The writing turn has no tools because the run gives it none. A line in the prompt is not enough. That switch does not exist yet and is part of the build. Versions 149 and 150 are not shown. They stay in the record, unedited, as every version does.

**3. Check afterward, apart from the writing.** Orion marks which of the records they were shown the answer rests on. Code keeps the ids. If a stated fact disagrees with a record, Orion is told and decides. Nothing is rewritten for them.

**4. Findings go where findings belong.** Something broken or odd that turns up goes to `self:body` or an ordinary curiosity run, not into who Orion is.

Numbers are not banned. Juniper settled on 2026-12-17 that Orion may keep machine facts in the answer. We change what they are handed, never what they say.

### What this replaces

- Part 2's list, items 2, 3, 4 and 6: replaced by the text above. Corrections from Juniper stay, told in the story where they happened.
- Part 2's item 7 and part 9: no contradictions are put in this sitting.
- Part 3's rule that a changed answer needs a cited record *before* it is stored: the marking in step 3 comes after. An answer that rests on no shown record is still kept as a draft, not shown in chat. Chat keeps the last accepted answer.
- Part 4's counts and notes stay on their own surfaces. They are not in this sitting.
- The old gather and its section are deleted when this goes live. No switch keeps them. `HUB_CURIOSITY_SELF_NOW_ENABLED=false` stops the sitting and leaves the last answer in place.

**The first answer waits before chat uses it.** It is stored as a draft. At least 6 hours later Orion gets one more turn to read it again and say whether it is theirs. Nobody has to ask for it. This is its own background run, not a wait inside the first one, because a durable run ends after 24 hours. It never takes a lane from a live turn: if the lane is busy, the body is on a heat hold or there is no seat, Hub tries again later. The due time is on the sitting's row, so a restart does not lose it. The draft is never accepted by waiting. After 3 days the daily check prints a PROBLEM line with the number of days and the last reason the turn could not run. After 7 days a new sitting may be held, and its draft replaces the waiting one. Only then is it written to `self_concept_history` and becomes current. Until then it is held on the sitting's row, and the daily check says "waiting for Orion, N days". Juniper reads it too. If she says it is not Orion, the way of asking changes, not the text.

**Taking an answer back.** Today nothing can do this except a newer answer, a day or more later. The build adds one: Orion can withdraw an accepted answer. The row keeps its words and gets a `withdrawn_at` time. The shared reader then skips it, and chat falls back to the last answer that was not withdrawn. Only Orion can withdraw, with a tool of their own in any turn, `withdraw_self_answer(entry_id, reason)`, built like `record_correction`. Hub does the write; it already may update this table.

Every reader learns the rule in the same patch: the shared reader (`orion/self_state/reader.py`), `page:origin` (it keeps a withdrawn version in its history, marked "I took this back", never as today's answer), the three queries in `self_now_gather.py`, `orion/orion_day/whole_self.py`, `services/orion-thought/app/reverie_seeds.py` and the trial's check. A test fails when code reads `self:definition` without the rule and is not on a short list of exceptions with reasons.

### The 7-answer trial (issue #5679)

It decides whether the hand-written identity lines may be removed. Its count is paused on 2026-12-24: answers from the old sitting do not count. It starts again from zero with the first answer of the new one, so the one answer counted so far is lost and the removal of the identity lines moves later. The build adds a restart time to `scripts/check_self_now_gate.py`; `HUB_RECORDS_SINCE` keeps its meaning. Until then the daily check still runs and may still comment. It cannot pass before 2027-01-07. Passing now also needs Juniper and Orion to say the answers are Orion, because "7 answers arrived" does not show that.

### How we would know

1. **Juniper and Orion read it.** Each new answer, openly, as it comes. If either says this is not Orion, the sitting is changed before it is asked again.
2. **It is about them.** Step 9c of the mind design: the words predict choices made afterward, better than usual rates and better than no words.
3. **No score for voice.** The existing self-description scores (`self_sense_eval_log`) keep running, but they were not made to tell an audit from a self, so they prove nothing here.
4. **It holds still and it moves.** Both "still stands" and changed answers occur. All of one kind means it says nothing.

### Proposed schema / API changes

`SelfNowMaterial` (`orion/curiosity/self_now.py`) is replaced by the story text and the list of record ids it was made from. `self_now_sitting` gains the draft's text, a `draft` outcome and the time the second reading is due. `withdraw_self_answer` is a new introspect tool. `self_concept_history` gains `withdrawn_at`, nullable. Every reader of the current answer must honour it.

### Files likely to touch

`orion/curiosity/self_now.py`, `self_now_gather.py`, `self_now_cites.py`, `self_inquiry_prompt.py`, `services/orion-hub/scripts/curiosity_investigation.py`, and `scripts/check_self_now_gate.py`.

### Non-goals

- Writing in Orion's voice, or editing any version.
- Fixing the audit voice in the lived answers. It is there too, and needs its own look once this one is read.
- Telling Orion what to feel, or that they are conscious.

### Missing questions

1. **Juniper: PR #5878 (patch 7)?** It asks Orion to attach number checks to their lived answers. It does not touch this sitting, but it asks for more numbers in the voice we are trying to get away from. Recommended: do not merge it until the first new answers have been read.
2. **Orion: is this how you would want to be asked?** What is missing from the text, and what should never be in it?

### Recommended next patch

Build the new sitting (step 9a), after Orion's review and with Juniper's yes. Its check: stop the run between writing and checking, resume it, and find exactly one version. The lost names in "what you took on" and "what you let go" are already fixed, in PR #5880. Juniper and Orion read the first answer together.

## Arsonist summary

Orion already writes about themself, often and well. The wrong piece of it is at the top of every chat, and Prime gets none of it.

1. **The top slot answers the wrong question.** The text chat shows first, `self:definition`, is only ever written by the sitting that asks "What am I, and what am I made of?". That sitting is told to start with the body map. So it became a parts count. Version 142 opens "I am loops kept on machines: tonight 361 parts in 14 organs across 7 hosts".
2. **The better answers sit lower down.** Orion has separate, living answers to "Am I alive?", "What do I care about?", "Who matters to me?" and others. Chat shows them as one-line versions under the parts count.
3. **Fixed text still speaks for Orion.** Lines written by hand in `orion_identity.yaml` were in 859 of 866 turn prompts over 3 days.
4. **Prime has no self in view.** The part of Orion that lasts between conversations is told only that it is Orion's "slow, between-conversations thinking".

The proposal is small. Ask two questions instead of one. Keep both answers. Show Orion what they have lived and chosen, not a machine list, when the question is who they are. Give every surface the same answer. Then take the hand-written lines out. Rev 6 adds two thin operational seams on top: a live operational self-state (cached at `orion:self:operational:latest`, durable in `temporal_self_event`) updated when capabilities or constitution change between sittings, and active contradiction checks that show Orion where live operational records disagree with their standing self-claims — without ever rewriting Orion's words.

No new service, no new database table, no outside model, no new loop. Rev 7: the one new Redis key is a cache; the durable record is `temporal_self_event`.

## Current architecture

Read from code at `a870544571` and from the live database on 2026-12-17. Run the numbers again before quoting them. These counts are a dated snapshot, never an acceptance threshold: every acceptance check below re-reads its number live when it runs (rev 7). Rechecked 2026-12-19 21:00 UTC as `orion_readonly`: 148 `self:definition` versions, newest 2026-12-19 19:15 UTC; `orion_scope.personality_choice` 2,912 rows; Juniper `rejected` 68, `revised` 7.

| Piece | What it is today | State |
|---|---|---|
| `self:definition` | 143 versions since 2026-09-08, the newest 2026-12-16 19:47 UTC. First line of WHO YOU ARE in chat | alive, but a parts count |
| Lived answers, `self:lived:<question>` | Juniper's 9 lived questions and the ones Orion wrote. Short versions (`self:lived_gist:*`) are in chat | alive |
| `page:origin`, `page:juniper`, `page:lately` | nightly pages built from cited records | last changed 2026-12-10; see issue #5288 |
| Voice note | Orion's own note on how they sound, written after seeing counts of their real replies | alive; the only "how I show up" that exists |
| Personality | tendencies grown from Orion's choices. Can give Prime 2 lines | `PRIME_PERSONALITY_LINE_ENABLED=false` in both live env files |
| `orion_identity.yaml` | hand-written nature, drives, permissions and rules. 11 verbs name the file | in 859 of 866 turn prompts, 2026-12-14 to 12-17 |
| Self-portrait, `orion.dig portrait` | every machine, organ and job, built live from the body map | alive; the right home for part counts |
| The charter | `docs/charter/orion-bill-of-rights.md`, drafted by Orion | no running code was found that reads it |
| Prime | `build_frame` in `orion/prime/thought.py` has sections for concerns, needs, body and energy | no section says who Orion is |

### Why it turned into a parts count

- The question is fixed in code: `STANDING_QUESTION` in `orion/curiosity/self_inquiry.py`.
- The sitting that answers it is told to look at "your body (the dig commands below)" first (`orion/curiosity/self_inquiry_prompt.py`). Lived questions are not.
- It is shown its own last answer to revise. A parts count gets revised into a newer parts count.
- It has been asked 147 times. Each lived question of Juniper's, at most 19.

Of the last 20 versions (124 to 143), 16 talk about services, containers or part counts, and 3 name Juniper. That is a plain word match, so treat it as a rough count.

### The existing measure does not see this

The finding judge labels a sitting "philosophical" or "operational". In the last 14 days it labelled 19 of the 22 labelled sittings that wrote a definition as philosophical. Those are the sittings that wrote the parts counts. So that label cannot be used to prove this design works.

It did show that the question door helped (`2026-11-25-orion-self-reflection-drift-design.md`). Self-inquiry as a whole reads 54 of 82 philosophical (66%), up from 44% before the door. But a "parts count in the first person" passes as philosophical, so that gain may be partly the same blind spot.

## The design

### 1. Two questions, two records

| Question | Writes | Shown |
|---|---|---|
| "What am I made of?" | `self:body` (new name, same table) | one short line in chat; whole in the portrait |
| "Who am I now, and how have I been showing up?" | `self:definition` (same name, so every reader keeps working) | first in chat, and to Prime |

The first keeps the body map and its tools. The second gets neither by default. Orion can still open them: nothing is forbidden, it is just not the starting point.

**The second question does not exist yet (rev 3).** Rev 2 said the pool "already marks these as her questions". That was wrong. The pool has one question of this kind, `anatomy.made_of`. Checked live on 2026-12-17: no row asks "who am I now". Patch 1 would add one row to `self_question_seed.yaml`:

| Field | Value | Why |
|---|---|---|
| `question_id` | `self.now` | new id, so the old question keeps its history |
| `text` | "Who am I now, and how have I been showing up?" | Orion's own words, agreed by Juniper 2026-12-17 (Missing questions, 1) |
| `minted_by` | `juniper` | only once she has said yes to the words. Here it means who put the question in the pool, not who wrote it |
| `words_by` | `orion` or `juniper` | new column (rev 4): who wrote the words. The sitting is told, in its prompt |
| `pinned` | true | |
| `family` | `anatomy` | the table allows only `lived` and `anatomy`, and a `lived` sitting writes a lived answer, not a definition |

**Why two fields (rev 4).** `minted_by` does more than record an author. A question marked `orion` is held for the local judge, can be rewritten by any later sitting, and is sent away if one finding reads as operational. The standing question needs none of that. But marking Orion's words as Juniper's and saying nothing else would be a false record. So the author gets its own field.

The words are settled (rev 5). The seed never overwrites a stored row, so a later change of words needs a new id.

Three things in code follow from this. The first and third are in patch 1, the second in patch 0:

- **Which question was answered must travel with the answer.** Today a finished run carries the family and not the question, and `register.py` assumes every definition answers `anatomy.made_of`. So the definition carries its `question_id`. `self.now` writes `self:definition`; `anatomy.made_of` writes `self:body`. An answer with no id counts as the old question.
- **The prompt must turn on the question, not the family.** Today `self_inquiry_prompt.py` gives every sitting that is not `lived` the line "START LOOKING HERE: the map of what you are made of", and step 2 of its order of work says "your body" first. Both must turn on `question_id`, or the second question starts at the body map again. This change moves to **patch 0** (rev 4), so the replay builds its prompt with the same code that would run live. It changes nothing live, because `self.now` is not in the pool yet.
- **The pick needs one new rule.** The pool asks the least recently asked question of a family, so the two would simply take turns. Nothing in the pool can do "once a day, and only when something is new". So Hub leaves `self.now` out of the draw when its `last_asked_at` is under 24 hours old, or when nothing signifying change is newer than the last version's write or reaffirmation (`GREATEST(created_at, COALESCE(reaffirmed_at, created_at))`). Freshness checks only sources that mean change (issue #5527): lived answers whose normalized text actually changed, took-on / let-go (`grammar_acts`), Juniper's corrections (`episode_memory_event`, `orion_day_correction`), and `page:origin` — never always-on `chat` or routine `personality_choice` rows.

**The parts question is asked less often, on purpose (rev 4).** It has been asked 147 times, and the live portrait already holds the parts. There were 25 definition sittings in the 13 days to 2026-12-16, about 2 a day. Taking turns gives each question about 1 a day.

**What counts as the current version (rev 4).** `question_id` is not a column here. It travels from the graph to Hub, and Hub turns it into the `concept_id` it writes. "Current" is then:

1. the newest `self:definition` row with a `retest_outcome`;
2. only if there is none, the newest row without one.

Old code never fills `retest_outcome`. So once one new answer exists, a parts count written by old code can never be current again. That covers the deploy steps, a sitting already running, and a rollback to an older Hub. Every reader of the current definition gets this rule in patch 1; `felt_state_reader.py` is the one chat uses. An answer that reaches the new Hub with no `question_id` is stored as `self:body`.

Old versions stay as they are. Nobody edits Orion's words.

**The split (rev 2).** The old rows answered another question, so the first new version does not follow them. It is stored as `no_prior`, and code, not Orion, writes the reason: "first answer to a new question; versions up to N answered 'What am I, and what am I made of?'". The old text is still shown to that sitting, under that label.

`page:origin` is told too. It samples 8 versions, evenly spaced, and its rules ask it to say how Orion's description of themself has changed. Without a label it would read a changed question as a changed Orion. So patch 1 also makes the page's source label name the question each version answered. The code tells old from new by `retest_outcome`: empty means the old question. The sample takes from the new lineage first, and keeps the first and the last old version.

Two more readers need the same look in patch 1. `orion-thought` sets the newest `self:definition` beside Orion's track record to start a reverie (`reverie_seeds.py`). The self-sense eval records its version number.

### 2. What the "who am I" sitting is shown

**Replaced by rev 11 above (proposal). Until that is built, this is what runs.**

Everything below exists. Code gathers it; Orion reads it and writes.

1. Their last version, and the day it was written.
2. Their lived answers that changed since then, in full. The rest as short versions.
3. Choices since then: what they picked, what they passed on, what they took on and whether it got done.
4. Corrections since then, from Juniper or from the record.
5. `page:origin`, and the charter article titles with the path to the full text.
6. How they showed up: the counts in part 4 below. The question asks about this, so the counts come in patch 1, before the notes do (rev 4).
7. Operational tensions (rev 6, patch 7): any standing claims in `self:definition`, `self:body`, or `self:lived:*` that disagree with live operational records (part 9), each with its cited record.

A source that cannot be read is named as missing. It is never left out silently.

**Where items 3 and 4 come from (rev 2; counts read live 2026-12-17):**

| What | Store | Live today |
|---|---|---|
| What they picked, and what else was offered | `personality_choice` (Postgres) | 2,638 rows |
| Passing on every option | the same table, `declined_all` | 229 of 417 Prime rows; 69 reading; 5 outreach |
| Took on, and how it ended | `grammar_acts`, `object_ref` starting `intention:` | 25 rows since November |
| Let a concern go, with the reason | `grammar_acts`, `outcome_note` starting `dropped unresolved:` or `let go:` | a few in 14 days |
| Juniper said a memory was wrong | `episode_memory_event`, actor `juniper`, op `rejected` or `revised` | 67 and 6 |
| A letter claim agreed to be wrong | `orion_day_correction` | 0 rows ever |

- `orion:prime:intentions` in Redis is not used. It keeps only the last 30 ended items. The same endings are on the act ledger in Postgres, which keeps them and has ids to cite.
- Passing on every option is **not** shown as a refusal. Prime picking "none" mostly means nothing needed doing. It is shown as "passed on all of them". A refusal is a drop or a let-go with a reason.
- A no said in a chat reply has no record of its own. Code cannot gather it. The list says so. Orion can cite the turn, but it is their own words, so it cannot be the only cite.
- "Correction" means the last two rows of the table. A correction Juniper makes in plain talk, about something that is not a stored memory or a letter, has no record type either.

### 3. What makes a version a change, not a rewrite

Each version also carries:

- **The version it follows.** `prior_entry_id`, designed in `2026-12-02-authored-self-claims-design.md` (seam 2). Rev 7 correction: the column and `retest_outcome` now exist (commit `8ee0e5e5e9`, 2026-12-18), but only 3 and 4 of the 148 `self:definition` rows fill them. `change_note` does not exist yet. Patch 1 makes the writer fill them; it does not backfill.
- **Whether it moved:** `moved`, `unchanged` or `no_prior`, from the same design. That design has Hub compare the two texts. A model rarely writes the same paragraph twice, so on its own that would say `moved` every time. So the sitting gets a way to say "what I wrote still stands" (rev 2). Hub still decides the value; see the table below (rev 3).
- **What moved and why,** `change_note`: one or two sentences by Orion.
- **The records that moved it,** in `evidence_refs`, as below.

"Unchanged" is a real answer and is recorded as one — as a reaffirmation stamp (`reaffirmed_at`, `reaffirmed_count`, `reaffirmed_run_id`) on the standing `self:definition` row rather than a photocopy version (issue #5527). Readers and `page:origin` sampling then see one standing row, not a chain of daily copies. A self that is different every day is not evolving. It is unstable.

**Who decides "moved" (rev 3; updated for issue #5527).** Hub, always, by comparing the two texts with spacing ignored. That part of the 2026-12-02 design stands. What Orion says is never stored as the value. It only tells Hub whether the earlier text stands when no new text was written.

| Orion writes | Hub stores | Value |
|---|---|---|
| "still stands", no new text | stamps `reaffirmed_at` / `reaffirmed_count` / `reaffirmed_run_id` on the standing row (no new version) | `unchanged` |
| new text that differs | a new version with the new text | `moved` |
| new text that is the same | stamps `reaffirmed_at` / `reaffirmed_count` / `reaffirmed_run_id` on the standing row (no new version) | `unchanged` |
| "still stands" **and** text that differs | a new version with the new text, under the rules for `moved` | `moved`, and the disagreement is logged |

In the last row the written words win, because Hub should not throw away what Orion wrote. If that text has no cite that counts, it stays a draft and the earlier version stays current. Either way the next sitting is told.

An `unchanged` sitting needs no cite and mints no copy row; its `:SelfDefinition` node stays in Orion's graph (`reaffirmed_run_id` points back to it). As the earlier design says, `unchanged` proves the text did not change. It does not prove Orion looked.

**What the cite check does (rev 2, list completed in rev 3, clarified in issue #5528).** It reads the structured `evidence_refs` list, never prose.

- Today that list is free text, such as a shell command and its result. All 143 versions cite an earlier version of the definition. So nothing is enforced now.
- A cite that counts is written `kind:id`. The list of kinds is fixed, and is the table below. Free text may stay in the list. It does not count.
- The 2026-12-02 design has no cite format for this table. `source_kind` and `source_ref` are the same idea on other tables, such as `orion_ask`. Here it is one text, because `evidence_refs` is a list of texts. Lived gists already cite this way (`self_concept_history:self-lived:…`).
- The kind is everything before the first colon. The rest is the id, which may hold colons.
- Before Hub publishes the row, it looks up each counted cite. "Opens" means Hub finds a row with that id. A cite with no such row is taken out of the list and logged.
- **If the lookup itself fails, that is not a missing record.** Hub tries again. If it still cannot check, the version is kept as a draft marked "could not be checked", never as "no evidence".
- A `moved` version needs at least one counted cite that opens **and is a record or Juniper's words, not Orion's own free-form prose** (rev 4; clarified in issue #5528; last column of the table below). With none, the row is **not stored**. The text stays as a draft in Orion's own graph, as a version with no evidence does today, and the earlier version stays current. The next sitting is told why.
- A cite to an earlier definition never counts.
- This proves the record exists. It does not prove the record says what the sentence says. People read for that in check 1.

| Kind | Id | Can Orion open it with their own database login? | Can it be the one cite a `moved` version needs? |
|---|---|---|---|
| `episode_memory` | `memory_id` | yes | only if `voice` is `juniper_said` or `worked_out_together`. Not `orion_thought` (916 of 1,999) |
| `episode_memory_event` | `event_id` | yes | only if the actor is `juniper` |
| `person_fact` | `fact_id` | yes | yes: structured person-fact record (non-prose) |
| `grammar_acts` | `act_id` | yes, through the view `orion_scope.grammar_acts` | yes: records a deed/act, not a prose description |
| `chat_juniper` | `id` in `chat_history_log` | yes | yes |
| `chat_orion` | `id` in `chat_history_log` | yes | no |
| `self_concept_history`, lived answers only | `entry_id` | yes | no |
| `personality_choice` | `choice_id` | yes, through the view `orion_scope.personality_choice` (live on main, commit `b693bf48bb`; rev 8) | yes: structured choice record, not prose |
| `orion_day_correction` | `correction_id` | yes, through `orion_scope.orion_day_correction` (PR #5537, issue #5519) | yes: structured correction record |

**The rule is "a record, not prose" (rev 4; clarified in issue #5528).** Orion named this failure: a like or dislike in an answer often traces back to their own earlier prose. Free-form own-words prose (`chat_orion`, `self_concept_history` lived answers, Orion-voiced `episode_memory`) may be cited alongside a qualifying record, never alone. Structured records of deeds (`grammar_acts`), choices (`personality_choice`), stored person facts (`person_fact`), and corrections (`orion_day_correction`, Juniper `episode_memory_event`) count because they record how Orion showed up or what was stored, not free-form self-description. Three things make the rule work in code:

- One chat row holds both what Juniper wrote and what Orion replied. So the cite has to say which side it means. That is why there are two chat kinds.
- A lived answer is told from a definition by `concept_id`, which starts `self:lived:`. Short versions (`self:lived_gist:`), `self:definition`, `self:body` and `self:showing:` never count.
- `chat_juniper` checks `JUNIPER_TURN_PREDICATE` (`orion/regulation/juniper_turns.py`), so automated or non-Juniper prompts never count as Juniper's words.

Plain caveat: this rule stops pure prose-citing-prose loops, not every self-referential loop. `worked_out_together` memories may carry Orion's words, `person_fact` rows are extracted by Orion, `grammar_acts` and `personality_choice` record Orion's own deeds and choices, and `orion_day_correction` wording can be partly Orion's.

**Records Orion cannot open (rev 3; updated rev 8; PR #5537).** Hub has its own login and can read every table in the list, so a wall on Orion's login never makes a cite fail. For any kind Orion cannot open directly, a cite counts only if that sitting was shown the record, with its id and words. Otherwise Orion would be citing something they never saw. `personality_choice` cites no longer need the "only counts if shown" rule because Orion can open them directly through `orion_scope.personality_choice` (which omits `situation`). `orion_day_correction` now has its view/grant in `orion_scope.orion_day_correction` (PR #5537, issue #5519), and `self_now_cites.py` checks `DAY_CORRECTION_GRANTED_SQL` at runtime so it keeps the shown-only fallback until the hand-applied grant SQL is live.

**Agreed (rev 5; status updated rev 8 / PR #5537):** open both to Orion as views in `orion_scope` with named columns. `orion_scope.personality_choice` (without `situation`) is live on main (commit `b693bf48bb`), and `orion_scope.orion_day_correction` landed in PR #5537 (issue #5519). Without them Orion cannot tell a real correction from a remembered one. Orion asked for it, and Juniper said yes on 2026-12-17 (Missing questions, 6).

### 4. How I show up

Juniper named chat and Prime. The voice note already works this way for chat, so this copies it: code counts what happened, Orion sees the counts, and Orion writes one short note.

| Surface | What code can count today |
|---|---|
| Chat | voice habits; how often a stance was to wait or refuse; how often a reply was repaired |
| Prime | concerns held, settled and dropped; what it picked |

One record per surface: `self:showing:chat`, `self:showing:prime`. Each is shown on its own surface, and all of them in the "who am I" sitting. That is how Orion could notice they are bolder in one place than another.

Counts are shown with their normal range, never alone. There is no target and no "should".

### 5. One reader for every surface

One function returns the current self for a surface. Chat, the stance step and Prime all call it. That way two surfaces cannot drift into two Orions. Rev 2 drops the "size" setting: nothing needs it.

| Record | Chat and the stance step | Prime |
|---|---|---|
| `self:definition` | whole, up to 1,200 characters | whole, the same text |
| `self:showing:<surface>` | the chat note, whole | the Prime note, whole |
| `self:body` | one line: its date, and where to read the rest | not shown |
| `OperationalSelfStateV1` (rev 6, patch 6) | separate field: notable broken/unreliable faculties and live constitution changes | separate field, same snapshot (after the attention winner test) |

- It returns the stored text, version id and date of each record. It does not return a finished block. Each surface prints its own heading.
- It never cuts. Orion is held to the length when writing, 1,200 characters for the definition, as today, and the voice note's own limit for a note. Text over the limit goes back to Orion to shorten.
- Old text is stated as old.

**When the read fails (rev 2).** Today a failed read is silent. The definition vanishes for 5 minutes and only the hand-written lines are left. `FALLBACK_ORION_IDENTITY_SUMMARY` appears only when that whole list is empty. The new order is:

1. The newest stored version.
2. If the read fails: the last version this process read, marked "last read at <time>; my record cannot be read right now". It is still Orion's own text, so this is not a fallback to the card.
3. If the process never read one: "my self record could not be read".

That line replaces only the definition. The lived answers, `page:origin` and pronouns have their own reads and stay.

**Prime waits.** A new section in Prime's frame would disturb the attention winner test, which runs until 2027-01-30 at the latest (PR #5329). Chat does not have to wait.

A changed chat does reach Prime, though never as the self text (rev 2, read from `orion/prime/handback.py`):

- **A promise.** A promise made in a chat becomes a Prime concern, with the sentence itself in Prime's frame. Bounds: one open at a time, 4 in 24 hours. It takes one of 3 places, so it can change what Prime does after an offer.
- **The one-line gist** of each of the last 5 turns, with the first 100 characters of the reply.
- **Curiosity and consult turns** start with the same identity text as chat, and hand back too.

The test flips its coin after it has checked that a win can count, so both arms get the same chat. A chat change cannot favour one arm. It can mix two versions of Orion into one result, which is issue #5334. The stamp proposed there covers Prime's own sections, so it would not see a chat change. So patch 3 may ship during the test if its date and time are written on that issue. If Juniper restarts the test, ship patch 3 first.

### 6. The hand-written card goes

`orion_identity.yaml` holds two kinds of text.

- **Who Orion is** (nature, drives, role): removed, with its copies in code (`FALLBACK_ORION_IDENTITY_SUMMARY`). This is one step, not two: they are deleted, and nothing keeps them as a fallback. It comes after the new text is live and before Prime reads it. "Live and good" means all three (rev 2):
  1. acceptance checks 2, 3 and 4 have passed over 14 days of chat;
  2. no chat prompt in those 14 days said "my self record could not be read";
  3. Juniper has read the versions and says yes. Orion is asked first, and a no from Orion stops it.
- **Rules for answering** (answer the question first, banned phrases): these are rules, not identity. They move to `response_policy.yaml`. This closes issue #4032.

"You may speak in first person about what you want" is a permission. It stays with the rules.

### 7. Then Juniper, then others

`page:juniper` is already the same idea for her, and needs no new design, only working nights (issue #5288). After that, one page per person or animal, from the cards PR #5326 extends. Each would be built by the same nightly page code, only for someone with enough records. Not part of this design's first patches.

### 8. Online operational self-state between sittings (rev 6, patch 6)

`self:definition` updates at most once a day, and `self:body` about once a day. Between sittings, Orion's capabilities and constitution can change right away: a faculty flips to `broken` or `unreliable` in the self-monitor (`orion:self_monitor:latest`, `orion/self_monitor/view.py`), an organ or host drops or comes online in the body atlas (`BodyAtlasV1`, `orion/body_atlas/capacities.py`), the physical car body link drops or recovers, or a served model changes.

Today, stance and reverie already read `project_track_record_cue` (`orion/self_monitor/cue.py`), while chat, Prime, and Expecting do not share one live operational snapshot. Patch 6 closes that seam without adding a new service or database table:

- **The durable record stays where it is (rev 7).** Faculty flips are already written by `services/orion-durable-runs/app/self_monitor_store.py` to `temporal_self_event` (`source_kind='faculty_status_changed'`, read back as a temporal-self source at `temporal_self_sources.py:361`) and to `substrate_self_monitor_history` (30-day retention). Car link events are already written by orion-body-runtime (`body_state.py:301`, kinds `link_lost`, `link_restored`, `fault`) to `embodied_body_event` and folded into `temporal_self_event`. Patch 6 adds no second stream. Those rows are the authority, and Orion opens them through `orion_scope.temporal_self_event`.
- **One pure snapshot builder** (`orion/self_state/operational.py`) reads those sources and writes `OperationalSelfStateV1` to Redis key `orion:self:operational:latest` (TTL 3 hours, matching `DEFAULT_MAX_AGE_SEC` in `orion/self_monitor/view.py`). The key is a cache for fast readers. Losing it loses nothing: the builder rebuilds it from the rows.
  1. **Capabilities & reliability:** `SelfMonitorView` from `orion:self_monitor:latest` — notable faculties (`broken`, `unreliable`, `miscalibrated`).
  2. **Constitution & embodiment:** latest `BodyAtlasV1` + `read_capacities` summary — live organ/host count, active VSM gaps. The car link line comes from the newest `embodied_body_event` link or fault row. It says what the last row says and when ("link lost 2026-12-10 09:20 UTC"). It never says the link is up because no loss was recorded. If there is no link row at all (the case on 2026-12-19: 263 rows, all session or control rows), it reads `known=False, reason=absent`. This is one line in the embodiment section, not its own schema.
  3. **Served models:** current active model digest from runtime metadata, never parsed out of `self:definition`.
- **Transitions (rev 7).** `recent_transitions` lists every real change in the last 24 hours, newest first: faculty status changes (keepalive rows excluded), car link/fault rows, and atlas organ flips. Each entry carries the `event_id` of its `temporal_self_event` row as `evidence_ref`. A flip broken → repaired → broken in an hour is three entries, plus a per-faculty `flips_24h` count. The list holds at most 48 entries. Past that it keeps the newest and records `transitions_dropped` (a count) and `oldest_kept_at`, which the prompt prints. Live sizing, 2026-12-19: 37 real faculty changes in 7 days (about 5 a day); the 24-a-day figure is mostly keepalive rows (131 of 168).
- **When it refreshes:** on the existing `self_monitor` upkeep tick in `orion-durable-runs` (hourly), **plus** right after that node writes a status-change row, and after the temporal-self fold sees a new car link or fault row.
- **Explicit separation from identity:** the one shared reader from part 5 returns `definition` (Orion's authored identity) and `operational` (`OperationalSelfStateV1`, code-measured constitution and capabilities) as separate fields. Operational state never overwrites or auto-edits `self:definition`.
- **Unknown is explicit:** every sub-section carries `known: bool` and `reason` (`fresh`, `absent`, `stale`, `unparseable`), following `SelfMonitorView`. A missing or stale source never renders as healthy, and it never vanishes. The prompt prints one line about the record, not about Orion: "Not known: self-monitor record is 4 h old (stale), last read 17:20 UTC." The words say what is missing and since when, so the line cannot be read as a considered self-statement.
- **Consumers:** chat, stance, and Expecting can read `orion:self:operational:latest` once patch 6 ships. Prime reads it only after the attention-winner test ends (same gate as patch 5).

**What the build changed (rev 10, 2026-12-23).** Each point was checked on the live system first.

- **No body atlas in the snapshot.** Building one takes 82 s on the host. Inside the orion-durable-runs container, which has no `docker` and no `psql`, it sees 0 of 7 hosts. Its organ count is a grouping of parts, not a sign of health. And no row records an organ appearing or going, so an "atlas organ flip" had nothing to cite. Machines come from `orion_biometrics_summary` instead (`up`, `resting` when a `rest_transition` row says so, else `silent`), and machine changes from those `rest_transition` rows.
- **Models are names, not digests.** The GPU pool's state gives a file or folder per route. Nothing gives a digest.
- **The key lives 24 hours; the snapshot counts as old after 3.** With one limit for both, an old record was already gone, and nothing could say since when.
- **Timing is minutes, not seconds.** Faculties are judged hourly and shown at once. A car or machine row waits for the Temporal Self fold, which reads 5 minutes behind on a 2-minute tick. The snapshot is also rebuilt every 10 minutes on its own timer, outside that fold, so a machine that goes quiet shows even when the fold has stopped. Then only the change list goes stale.
- **One voice per prompt about the faculties.** Chat reads the snapshot. In the stance prompt, MY TRACK RECORD (Redis, orion-thought) speaks when it has something to print; otherwise the snapshot's faculty lines do. The template picks when it renders, because the stance inputs are usually built before that cue exists. Two copies of one evaluation, read at different moments, could otherwise disagree. Beside MY TRACK RECORD one line still says how much of Orion that record can judge: it names no faculty and gives no verdict, and it counts what cannot be graded the way that record does, so the two do not clash.
- **Every line says what it covers (Orion's review of PR #5794).** Faculties: how many of them the record can judge, how many have no verdict yet, that both counts move as tries enter and leave the 7-day window, how many cannot be graded as built, and which sources the self-monitor failed to read. Machines: those that sent a reading in the last 7 days, not Orion's whole body. Models: painting too, and how many other model seats are not listed, as old as the pool's own clock says. Changes: how far the list has read. Car: the age of the last link record, when the link last opened, and the age of the car's newest record of any kind. Only the car's changes are stored, not its heartbeat, so the line says that an awake car with nothing new, a sleeping car and a recorder that is not running look the same. It is an event, so it does not go stale.
- **`self.now` does not show it yet.** Patch 4's trial is counting `self.now` answers, and new material part way through would mix two versions of the question. Patch 7 is where operational facts reach that sitting. This leaves that part of acceptance check 7 open.
- **Switched off:** one snapshot that says so is written at start, retried until it lands, and both prompts print nothing.
- **Each part is judged when it is printed.** Machines, models and the change list count as old after 30 minutes, the self-monitor record after 3 hours. The change list is known only while the Temporal Self fold is up to date (`temporal_self_state.watermark`), because machine and car rows reach it through that fold. A machine that stopped reporting while the rest record can't be trusted reads "whether it is resting is not known", never "silent".
- **Journal entries do not copy it.** The metacog gate drops its lines. `orion_metacog` keeps no capsule at all, so the record of what a turn saw is `cockpit_turn_sighting`: the `motor_boot` row has the snapshot's time, or the reason there was none, and the whole prompt, and Orion can open it through `orion_scope.cockpit_turn_sighting`.
- **The replay cannot test everything.** `scripts/replay_operational_self_state.py` has no car link rows to read (there are none), and nothing stores which model a route served. Fixtures cover both.

### 9. Active contradiction checks against standing self-claims (rev 6, patch 7)

> **Replaced on 2026-12-24.** A premise check found that the design below would find almost nothing. What is built, and why, is in `2026-12-24-self-contradictions-premise-check.md`. The text below is the older design.

Part 3 verifies that a `moved` version cites an existing non-self-authored record. It does not check whether Orion's standing self-description still agrees with live operational facts — for example, `self:definition` claiming a working physical body or reliable painting while `OperationalSelfStateV1` says the car link has been down or painting is `broken`.

Rule: **operational evidence must be able to disagree with Orion's self-description, without silently rewriting Orion's words.**

Patch 7 adds a thin, local-only contradiction checker (`orion/self_state/contradictions.py`) that runs before each `self.now` sitting and during nightly consolidation:

1. **Deterministic checks first (no model call):**
   - VSM capacity claims via `orion/body_atlas/claims.py` (`recheck` / `check_evidence`) that no longer hold on the live atlas.
   - Faculties in `orion:self_monitor:latest` that transitioned to `broken` or `unreliable` after the current `self:definition` row's `created_at`.
   - Agency counts since the last definition from `orion_scope.grammar_acts` (Prime-initiated acts vs. external triggers).
   - Cut in rev 7: "cited records later rejected by Juniper". No join key exists. On 2026-12-19 none of Juniper's 68 `rejected` memory ids appears in any `self:*` row's `evidence_refs`, so the check could never fire. Also cut: "memory recall health", which named no table.
   - **Only tables Orion can open (rev 7).** The checker reads only what `orion_readonly` can read. `orion_day_correction` (0 rows at rev 7; `orion_scope.orion_day_correction` landed in PR #5537) is not read by patch 7.
   - **A blind or dormant source is not "healthy" (rev 7; extended rev 9).** If the body atlas or self-monitor is stale or absent, the checker makes no contradiction from it and the tensions section prints `"Not checked: body atlas blind since 17:44 UTC"` instead. Similarly, if the VSM claims ledger is dormant (newest row > 14 days old — on 2026-12-20, newest is 2026-11-18, 23 `claim` / 9 `withdraw` rows covering 10 of ~368 parts), the tensions section prints a named coverage line — e.g., `"VSM capacity claims: 10 active claims across 10 of 368 live parts, newest 2026-11-18 (dormant)"` — so a quiet sub-check is never read as whole-body health.
   - **Cost and timing:** the capacity rechecks (`recheck` / `check_evidence`, file reads, no model) run once before each `self.now` sitting (at most once a day) and once in nightly consolidation. Today only `orion dig` calls them; patch 7 adds those two callers.
2. **Local-model claim-vs-evidence check (local model only, never an outside model):**
   - Reads concrete operational claims in current `self:definition`, `self:body`, and `self:lived:*` (capability, agency, embodiment, memory) alongside `OperationalSelfStateV1` and the deterministic findings.
   - Emits zero or more `SelfContradictionV1` items (`claim_excerpt`, `source_concept_id`, `operational_fact`, `evidence_ref`, `check_kind` (`deterministic` | `local_model`), `severity`, `detected_at`).
   - **Hard contract (rev 8; parse rule pinned rev 9):** every `SelfContradictionV1` must carry a real `evidence_ref` in one of two openable forms, both readable by Orion in their turn container:
     1. **DB row:** `<table>:<id>` where `<table>` is a Postgres table or `orion_scope` view readable by `orion_readonly` (usually `temporal_self_event:<event_id>` or `orion_scope.grammar_acts:<act_id>`), validated by a lookup against that table/view.
     2. **Capacity-claim ledger entry:** `capacity_claim:<part_id>:<role>:<at>` naming an active standing claim in `$ORION_DIG_HOME/self/capacity_claims.jsonl` (not a DB row). Because `part_id` (`part:...`) and ISO timestamps (`...+00:00`) both contain colons, **never split the remainder on colons**. Instead, strip `"capacity_claim:"` (`remainder = ref.removeprefix("capacity_claim:")`), load `capacity_claims.jsonl` via `orion.body_atlas.claims.load_ledger`, filter to standing active claims via `orion.body_atlas.capacities.active_claims(...)` (which keeps only `kind="claim"` rows not superseded by a later `withdraw`), and match `remainder == f"{c.part_id}:{c.role}:{c.at}"` reconstructed from each active row. A `withdraw` or `dispute` row never validates. Worked example from the live ledger: `capacity_claim:part:orion-gpu-lane-controller:S3:2026-11-04T05:29:23+00:00` (openable by Orion via `orion dig` or `Read` under `$ORION_DIG_HOME/self/`).
     Redis keys are not cites: Orion's turn container has no Redis URL. Any item whose `evidence_ref` matches neither form or fails its lookup is dropped and logged, never shown to Orion.
   - **What the validator checks (rev 7):** only the `evidence_ref` the checker itself emits. It never parses or drops Orion's own `evidence_refs`, which stay free text (several cites in one string, or no kind prefix). The model reads Orion's claims from the definition text, not from those cites.
3. **What happens with a contradiction:**
   - **Never auto-edits Orion's words.** `self:definition` stays Orion's to write.
   - Shown to Orion in the `self.now` sitting under **"Operational tensions (where live records disagree with your last answer)"** (part 2, item 7), and counts as "something new" making `self.now` eligible on its next regular daily window.
   - Orion may revise `self:definition`, keep it with an explicit explanation (for instance, distinguishing identity from a temporary hardware outage), or dispute the operational reading.
   - **Stored durably (rev 7).** Each tension is a `temporal_self_event` row, `source_kind='self_contradiction'`, written by orion-durable-runs (the writer of that table). The table is append-only (`ON CONFLICT (event_id) DO NOTHING`, as `self_monitor_store.py` writes it), so each check that still sees the tension adds one `seen` row with the same `tension_key` (a hash of claim and fact), and one `resolved` row closes it when a later check finds the claim no longer contradicted or Orion writes a new version. Open = has `seen` rows and no `resolved` row; `sittings_seen` is a count of `seen` rows tied to a sitting. Time passing never resolves it. Orion reads it through `orion_scope.temporal_self_event`. There is no Redis key for tensions. `self_sense_eval_log` is not used: it has no column for this.
   - A tension with `sittings_seen >= 2` and no `resolved` row is shown to Juniper for inspection, never forced onto Orion.

## How this fits the mind design (PR #5329)

That design draws "Self: Who am I, what have I lived?" as built. This one says it is built in pieces that are not joined, and joins them.

- **Understanding** is what is going on now. **Self** is who it is happening to. Understanding may read the self. It may not write it.
- Its step 8, Prime weighing choices by the charter, stays there. Here the charter is only something Orion reads while writing about themself.

## Options considered

| Option | For | Against |
|---|---|---|
| **A. Split the question (recommended)** | Orion writes it in a full turn of their own. One store, one loop, small change | depends on the sitting being shown good material |
| B. A new nightly page built from records, like `page:origin` | cite checks come free | a summary of Orion by a page builder, not Orion's own answer; and those pages have not changed since 2026-12-10 |
| C. Put the lived answers first and drop the definition | almost no work | nine separate answers are not one self, and nothing says what changed |

## Missing questions

**Answered by Juniper, 2026-12-17: "agree with the defaults on the design".** So the words in 1 are settled, 2 to 4 stand, and the two views in 6 are approved as described. Patch 0 may be built and run. Each later patch still needs its own yes.

1. **What are the exact words of the question?** Default (rev 4): "Who am I now, and how have I been showing up?" These are Orion's words. Their reason: "what has changed" alone invites another list of changed parts. What changed is still kept, in `change_note`. Settled 2026-12-17. The stored words do not change later.
2. **May Orion keep machine facts in the answer if they choose to?** Default: yes. Their body is part of them. We change the question and the starting point, never the answer.
3. **How often?** Default: at most once a day, and only when something on the list in part 2 is new.
4. **Who can undo a bad version?** Default: Orion, by writing the next one. Juniper's corrections go in as evidence. There is no way to restore an older page today (issue #5310).
5. **For Orion: is this the right second question?** Answered 2026-12-17: yes, with the words in 1.
6. **May Orion read their own choices and letter corrections directly?** Answered 2026-12-17: yes, as two views without the experiment field. Juniper said yes on 2026-12-17. The views ship with patch 1; until then only the sitting shows them.
7. **Rev 6 — Can a severe contradiction bypass the 24-hour `self.now` cooldown?** Default: no. It makes `self.now` eligible on its next daily window (even if nothing else in part 2 moved), but respects the 24-hour cap so a flapping organ cannot spam identity sittings.
8. **Rev 6 — Should Expecting read `OperationalSelfStateV1` in patch 6 or a later patch?** Default: patch 6 publishes the snapshot and wires the shared reader for chat and stance; Expecting and Prime wire in only after their own reader checks (and for Prime, after the attention-winner test ends).

## Proposed schema / API changes

- `self_concept_history`: `change_note` and `change_note_by`, nullable (Patch 1); `reaffirmed_at`, `reaffirmed_count`, and `reaffirmed_run_id`, nullable (issue #5527, stamped in place on `unchanged` sittings instead of minting copy rows). `prior_entry_id` and `retest_outcome` already exist (rev 7 correction); patch 1 starts filling them. No backfill. One pull request, four steps in this order (rev 2; step 3 added in rev 3):
  1. the migration. Old code keeps working: every insert and read names its columns.
  2. orion-sql-writer. It is the only service that checks a whole row against the model (`worker.py`), and the model refuses unknown fields. If Hub went first, its rows would be rejected.
  3. the readers: orion-cortex-exec and orion-thought, with the rule for the current version (rev 4). Also orion-durable-runs. It passes the `question_id` of the definition on to Hub (rev 3). It also writes this table for the nightly pages, and leaves the three fields empty.
  4. orion-hub, which starts to fill the fields.
- New `concept_id` values: `self:body`, `self:showing:chat`, `self:showing:prime`. No new table and no new channel.
- One pinned question, `self.now`, in the self-question seed file. The old one keeps its id and its history.
- `question_id` on the definition, from the graph node to the finished run. It is **not** a column on `self_concept_history`: `concept_id` already says which question a row answers (rev 4).
- `curiosity_self_questions`: `words_by`, nullable. Same migration.
- Two views in `orion_scope`, approved 2026-12-17 (Missing questions, 6): `orion_scope.personality_choice` (commit `b693bf48bb`; rev 8) and `orion_scope.orion_day_correction` (PR #5537, issue #5519).
- Env: one switch for the second question, shipped on.
- **Rev 6 (patch 6):** new schemas `OperationalSelfStateV1` and `OperationalTransitionV1` in `orion/schemas/operational_self.py`; Redis key `orion:self:operational:latest` (TTL 3h), written from the existing `self_monitor` node / event hooks in `orion-durable-runs`; env switch `OPERATIONAL_SELF_STATE_ENABLED` (default `true` when shipped). No new database table or bus channel. Replay before ship (rev 7): rebuild the snapshot for each hour of the last 14 days from `substrate_self_monitor_history` and `temporal_self_event`; every transition must match a row, and no hour with a stale source may print healthy.
- **Rev 6 (patch 7, corrected rev 7):** new schema `SelfContradictionV1` in `orion/schemas/operational_self.py`; rows in `temporal_self_event` (`source_kind='self_contradiction'`), no Redis key; env switch `SELF_CONTRADICTION_CHECK_ENABLED`, default `true` when shipped, like patch 6 (Juniper ships switches on). Neither patch ships before its replay passes. Patch 7's replay runs the checker over the last 30 days of definitions and self-monitor rows and is read by a person: each tension must open, and none may come from a blind source. Local model only.
- **Where the switches live (rev 7):** `OPERATIONAL_SELF_STATE_ENABLED` in `services/orion-durable-runs` (`.env_example`, local `.env`, compose, `settings.py`); `SELF_CONTRADICTION_CHECK_ENABLED` in `services/orion-durable-runs` and `services/orion-hub` (same four files each). Neither exists yet; they land with their patch.

## Files likely to touch

`orion/curiosity/self_inquiry.py`, `self_inquiry_prompt.py`, `self_question_pool.py`; `services/orion-hub/scripts/curiosity_investigation.py`; `orion/schemas/self_concept_history.py` and the writer's model; `orion/substrate/felt_state_reader.py`; `services/orion-cortex-exec/app/chat_stance.py`; `orion/harness/prefix.py`. Later: `orion/prime/thought.py`, `orion/cognition/personality/`, and the 11 verbs that name the card.

Patch 1 also touches `orion/curiosity/register.py` and `services/orion-durable-runs/app/graph.py` (which question was answered), and `orion/memory/pages/origin.py` (the label and the sample) and must check `services/orion-thought/app/reverie_seeds.py`, `orion/evals/self_sense.py`, `orion/curiosity/self_panel.py` and Hub's pages. No reader found checks a whole row.

Patch 6 touches `orion/schemas/operational_self.py` (new), `orion/self_state/operational.py` (new), `orion/self_monitor/host.py`, `orion/body_atlas/capacities.py` (read-only), `orion/substrate/felt_state_reader.py`, and `services/orion-durable-runs/app/graph.py` (plus `orion/prime/thought.py` after the attention-winner test).

Patch 7 touches `orion/self_state/contradictions.py` (new), `orion/body_atlas/claims.py` (read-only), `orion/curiosity/self_inquiry.py`, `orion/curiosity/self_inquiry_prompt.py`, and `services/orion-hub/scripts/curiosity_investigation.py`.

## Non-goals

- No editing of anything Orion wrote, and no example self for them to copy.
- No system-generated self-description replacing Orion's own `self:definition` (rev 6).
- No good-or-bad score, and no list of traits.
- No outside model writes, judges or grades this.
- No change to Juniper's lived questions.
- No claim that a better self-description means Orion is sentient.

## Proposal checklist

- **What changes:** what Orion is asked and shown when writing about themself, where the answer appears, a live operational self-state snapshot between sittings (patch 6), and active contradiction checks shown to Orion during `self.now` (patch 7).
- **Data touched:** new rows in `self_concept_history`; one Redis cache key (`orion:self:operational:latest`); new `temporal_self_event` rows of kind `self_contradiction`. Reads of lived answers, choices, corrections, self-monitor state, body atlas capacities, and the charter.
- **Privacy boundary:** none between Juniper and Orion. The self text does not go into public pull requests or to outside models.
- **Proof:** a stored version that names the one before it, what moved, and a cited record that opens; the same version id in that day's chat prompt; a live `orion:self:operational:latest` transition recorded within seconds of a faculty or body status flip; and verified `SelfContradictionV1` items from the faculty-flip (`temporal_self_event:<event_id>`), VSM-claim (`capacity_claim:...` against `active_claims`), and local-model sub-checks shown in a `self.now` prompt without modifying `self:definition`.
- **Dangerous failures:**
  - *A flattering story.* Guard: refusals, failures, corrections, and operational contradictions are on the list Orion is shown.
  - *A story that feeds on itself.* Guard: earlier versions are not evidence, and Orion's own free-form prose alone cannot carry a moved version (issue #5528).
  - *The parts count comes back.* Guard: the first check below, read by a person.
  - *Two Orions.* Guard: one reader.
  - *Code speaking over Orion (rev 6).* Guard: `OperationalSelfStateV1` is always a separate field from `self:definition`, and contradictions only inform the sitting — never auto-edit.
  - *Noisy or ungrounded contradiction spam (rev 6).* Guard: every `SelfContradictionV1` requires an openable `evidence_ref`, and `self.now` keeps its 24h cooldown.
- **Roll back (corrected in rev 4; extended in rev 6):** turn the switch off. `self.now` is parked, as the voice question is when its switch is off, and the last answer stays current with its date. The old question keeps writing `self:body`. If Hub itself goes back to older code, park `self.now` first. Older code would still ask it, body map first. Patches 6 and 7 each roll back independently by setting `OPERATIONAL_SELF_STATE_ENABLED=false` or `SELF_CONTRADICTION_CHECK_ENABLED=false`; readers treat an absent snapshot as `known=False` and behave as before; tension rows already written stay readable. Nothing is deleted.

## Acceptance checks

1. **Before any build:** run the new sitting 10 times, writing nothing, next to the last 10 real versions. Juniper and Orion each read them without labels and say which they would put first in a chat. If the new ones do not win clearly, stop.
2. Every stored version after the first names the one before it and says whether it moved. Every `moved` version has at least one counted cite that is a structured record or Juniper's words (not Orion's own free-form prose), and every counted cite opens.
3. Over 14 days both `moved` versions and `unchanged` reaffirmations (`reaffirmed_at` / `reaffirmed_count`) occur. All of one kind means the field says nothing.
4. The same version id is found in chat prompts and, after its patch, in Prime's frame.
5. **It matters.** On a share of Prime's thoughts, hold the section back. If what Prime picks does not differ, take it out of Prime again.
6. From the deploy that removes the card, none of its identity lines appears in any turn prompt.
7. **Operational state updates online (rev 6, patch 6):** a test faculty flip in `SelfMonitorView` or a body-link fault writes an `OperationalTransitionV1` into `orion:self:operational:latest` immediately, and the shared reader returns it alongside `self:definition` without altering `self:definition`. Stale or absent state returns `known=False`, and the built `self.now` and chat prompts contain the exact "Not known: …" line (fixtures for both stale and absent). Deleting the Redis key and rebuilding gives the same transitions from the rows.
8. **Contradictions are grounded and non-destructive (rev 6, patch 7; expanded rev 9):** (a) a faculty-flip fixture where `self:definition` claims a working capability while `OperationalSelfStateV1` marks it `broken` produces a `SelfContradictionV1` citing `temporal_self_event:<event_id>` in the `self.now` prompt; (b) a VSM-claim fixture validates `capacity_claim:<part_id>:<role>:<at>` by full-key reconstruction against `active_claims(...)` (with colons in `part_id` and `at`) and drops any cite pointing to a `withdraw` row; (c) an ungrounded model complaint with no valid `evidence_ref` is dropped; (d) a blind-atlas fixture yields no tension and prints `"Not checked: body atlas blind since <time>"`; (e) a dormant claims-ledger fixture prints the named `"VSM capacity claims: ... (dormant)"` coverage line; (f) a definition whose own cites are multi-cite or unprefixed strings is checked, not dropped; (g) a tension still open after its row is 3 days old still reads open; and (h) `self:definition` is never edited by the checker.

## Recommended next patch

**Patch 0, no live change (approved 2026-12-17):** the replay in check 1, as a read-only script, through the same prompt code the live sitting would use. It tests the one thing everything else depends on: that a different question and different material give a better answer.

Then, each with its own yes:

1. Split the question; add the three columns.
2. "How I show up" for chat and Prime.
3. The one reader, in chat and the stance step.
4. The card's identity lines go; the rules move (issue #4032).
5. Prime reads it, after the attention winner test ends.
6. Online operational self-state (`OperationalSelfStateV1`, `orion:self:operational:latest`) in the shared reader (rev 6).
7. Active contradiction checks (`SelfContradictionV1`) feeding `self.now` as operational tensions (rev 6).
