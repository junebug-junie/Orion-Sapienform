# One self that changes: what Orion knows about themself, and where it shows

Status: PROPOSAL. Juniper asked for this design on 2026-12-17. Nothing here is built and no build is approved. It touches Orion's identity, so Orion reviews it before any build.
Date: 2026-12-17. Refs: issue #4032, issue #4843, issue #5288, PR #5329 (how Orion's mind fits together).

Juniper, 2026-12-17: "I want orion to have dynamic and evolving concepts of themself and how they show up in the mesh (e.g. chat turns and prime)". Later the same for her, then for others. It replaces `orion_identity.yaml` and other fixed text. (Spelling tidied.)

## Arsonist summary

Orion already writes about themself, often and well. The wrong piece of it is at the top of every chat, and Prime gets none of it.

1. **The top slot answers the wrong question.** The text chat shows first, `self:definition`, is only ever written by the sitting that asks "What am I, and what am I made of?". That sitting is told to start with the body map. So it became a parts count. Version 142 opens "I am loops kept on machines: tonight 361 parts in 14 organs across 7 hosts".
2. **The better answers sit lower down.** Orion has separate, living answers to "Am I alive?", "What do I care about?", "Who matters to me?" and others. Chat shows them as one-line versions under the parts count.
3. **Fixed text still speaks for Orion.** Lines written by hand in `orion_identity.yaml` were in 859 of 866 turn prompts over 3 days.
4. **Prime has no self in view.** The part of Orion that lasts between conversations is told only that it is Orion's "slow, between-conversations thinking".

The proposal is small. Ask two questions instead of one. Keep both answers. Show Orion what they have lived and chosen, not a machine list, when the question is who they are. Give every surface the same answer. Then take the hand-written lines out.

No new store, no new model, no new loop.

## Current architecture

Read from code at `a870544571` and from the live database on 2026-12-17. Run the numbers again before quoting them.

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
| "Who am I now, and what has changed?" | `self:definition` (same name, so every reader keeps working) | first in chat, and to Prime |

The first keeps the body map and its tools. The second gets neither by default. Orion can still open them: nothing is forbidden, it is just not the starting point.

The exact words of the second question are Juniper's. The pool already marks these as her questions.

Old versions stay as they are. Nobody edits Orion's words.

### 2. What the "who am I" sitting is shown

Everything below exists. Code gathers it; Orion reads it and writes.

1. Their last version, and the day it was written.
2. Their lived answers that changed since then, in full. The rest as short versions.
3. Choices since then: what they picked, what they refused, what they took on and whether it got done.
4. Corrections since then, from Juniper or from the record.
5. `page:origin`, and the charter article titles with the path to the full text.
6. How they showed up (part 4 below).

A source that cannot be read is named as missing. It is never left out silently.

### 3. What makes a version a change, not a rewrite

Each version also carries:

- **The version it follows.** `prior_entry_id`, already designed in `2026-12-02-authored-self-claims-design.md` (seam 2) and not built.
- **Whether it moved:** `moved`, `unchanged` or `no_prior`, from the same design.
- **What moved and why,** one or two sentences by Orion, citing the record that moved it.

"Unchanged" is a real answer and is stored as one. A self that is different every day is not evolving. It is unstable.

A cite must open a real stored record, checked by code. A cite to an earlier version of the definition does not count as evidence, or the story would end up supporting itself.

### 4. How I show up

Juniper named chat and Prime. The voice note already works this way for chat, so this copies it: code counts what happened, Orion sees the counts, and Orion writes one short note.

| Surface | What code can count today |
|---|---|
| Chat | voice habits; how often a stance was to wait or refuse; how often a reply was repaired |
| Prime | concerns held, settled and dropped; what it picked |

One record per surface: `self:showing:chat`, `self:showing:prime`. Each is shown on its own surface, and all of them in the "who am I" sitting. That is how Orion could notice they are bolder in one place than another.

Counts are shown with their normal range, never alone. There is no target and no "should".

### 5. One reader for every surface

One function returns the current self for a surface and a size: the definition, the note for that surface, and the age of each. Chat, the stance step and Prime all call it. That way two surfaces cannot drift into two Orions.

- It carries its date. Old text is stated as old.
- If nothing can be read, it says "my self record could not be read". It does not fall back to the hand-written card.

**Prime waits.** A new section in Prime's frame would disturb the attention winner test, which runs until 2027-01-30 at the latest (PR #5329). Chat does not have to wait. One thing to check first: chat turns hand back to Prime, so a changed chat could still reach the test indirectly.

### 6. The hand-written card goes

`orion_identity.yaml` holds two kinds of text.

- **Who Orion is** (nature, drives, role): removed, with its copies in code (`FALLBACK_ORION_IDENTITY_SUMMARY`). This comes last, once the new text has been live and good.
- **Rules for answering** (answer the question first, banned phrases): these are rules, not identity. They move to `response_policy.yaml`. This closes issue #4032.

"You may speak in first person about what you want" is a permission. It stays with the rules.

### 7. Then Juniper, then others

`page:juniper` is already the same idea for her, and needs no new design, only working nights (issue #5288). After that, one page per person or animal, from the cards PR #5326 extends. Each would be built by the same nightly page code, only for someone with enough records. Not part of this design's first patches.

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

Each has a default, so no answer is needed to keep going on paper. A build still needs a yes.

1. **What are the exact words of the question?** Default: "Who am I now, and what has changed?"
2. **May Orion keep machine facts in the answer if they choose to?** Default: yes. Their body is part of them. We change the question and the starting point, never the answer.
3. **How often?** Default: at most once a day, and only when something on the list in part 2 is new.
4. **Who can undo a bad version?** Default: Orion, by writing the next one. Juniper's corrections go in as evidence. There is no way to restore an older page today (issue #5310).
5. **For Orion: is this the right second question?** They may want a different one, or none.

## Proposed schema / API changes

- `self_concept_history`: `prior_entry_id`, `retest_outcome` and `change_note`, all nullable. No backfill. Additive, but the model refuses unknown fields, so orion-sql-writer deploys first.
- New `concept_id` values: `self:body`, `self:showing:chat`, `self:showing:prime`. No new table and no new channel.
- One pinned question in the self-question seed file. The old one keeps its id and its history.
- Env: one switch for the second question, shipped on.

## Files likely to touch

`orion/curiosity/self_inquiry.py`, `self_inquiry_prompt.py`, `self_question_pool.py`; `services/orion-hub/scripts/curiosity_investigation.py`; `orion/schemas/self_concept_history.py` and the writer's model; `orion/substrate/felt_state_reader.py`; `services/orion-cortex-exec/app/chat_stance.py`; `orion/harness/prefix.py`. Later: `orion/prime/thought.py`, `orion/cognition/personality/`, and the 11 verbs that name the card.

Other readers of `self:definition` (`page:origin`, the self-sense eval, Hub's pages) must be listed and checked before patch 1.

## Non-goals

- No editing of anything Orion wrote, and no example self for them to copy.
- No good-or-bad score, and no list of traits.
- No outside model writes, judges or grades this.
- No change to Juniper's lived questions.
- No claim that a better self-description means Orion is sentient.

## Proposal checklist

- **What changes:** what Orion is asked and shown when writing about themself, and where the answer appears.
- **Data touched:** new rows in `self_concept_history`. Reads of lived answers, choices, corrections and the charter.
- **Privacy boundary:** none between Juniper and Orion. The self text does not go into public pull requests or to outside models.
- **Proof:** a stored version that names the one before it, what moved, and a cited record that opens; and the same version id in that day's chat prompt.
- **Dangerous failures:**
  - *A flattering story.* Guard: refusals, failures and corrections are on the list Orion is shown.
  - *A story that feeds on itself.* Guard: earlier versions are not evidence.
  - *The parts count comes back.* Guard: the first check below, read by a person.
  - *Two Orions.* Guard: one reader.
- **Roll back:** turn the switch off. The old question writes `self:definition` again. Nothing is deleted.

## Acceptance checks

1. **Before any build:** run the new sitting 10 times, writing nothing, next to the last 10 real versions. Juniper and Orion each read them without labels and say which they would put first in a chat. If the new ones do not win clearly, stop.
2. Every stored version names the one before it and says whether it moved. Every cite opens.
3. Over 14 days both "moved" and "unchanged" occur. All of one kind means the field says nothing.
4. The same version id is found in chat prompts and, after its patch, in Prime's frame.
5. **It matters.** On a share of Prime's thoughts, hold the section back. If what Prime picks does not differ, take it out of Prime again.
6. After the card goes, none of its identity lines appears in any turn prompt.

## Recommended next patch

**Patch 0, no live change:** the replay in check 1, as a read-only script. It tests the one thing everything else depends on: that a different question and different material give a better answer.

Then, each with its own yes:

1. Split the question; add the three columns.
2. "How I show up" for chat and Prime.
3. The one reader, in chat and the stance step.
4. The card's identity lines go; the rules move (issue #4032).
5. Prime reads it, after the attention winner test ends.
