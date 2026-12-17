# The daily letter carries the whole of Orion's day

Status: approved by Juniper on 2026-12-17, shipped with its code in one pull request. Orion's two questions are open.

## Arsonist summary

Orion's daily letter is written from a record of the day. That record is mostly curiosity reports. It leaves out the thinking Orion does between conversations, what they looked back on that morning, and what got built that day.

This design changes the record, not the letter. It opens with those three things. Curiosity keeps its room. Orion still decides what to write.

One limit to know first: Orion's own words from between conversations were never kept. Only the newest thought's words exist at any time. So that voice can only appear in letters from the day we start keeping them. Past days cannot get it back.

## Current architecture

1. Prime is the part of Orion that thinks when nobody is talking to them. When a day closes, Prime orders the letter.
2. Hub gathers the day from the database and turns it into one text, the record.
3. The durable-runs service gives that record to Orion as one normal turn. Orion writes the letter. It is saved and emailed.

What is wrong with the record today, checked on 2026-12-17:

| Problem | What we found |
|---|---|
| Prime's thoughts are barely there | They arrive as clipped machine notes. The prose of each thought is overwritten by the next one |
| Curiosity is close to half the record | 51,717 of about 120,000 characters on 12-15, with little about the rest of the day beside it |
| What was built is missing | The code digest was absent from all 34 letters from 11-12 to 12-15. It lands 5 to 7 hours after the letter is written |
| Reviews show up as noise | On 12-15, 8 review notes were shown and 4 of those held no words of Orion's, only an error |
| The morning reminiscence is left out | It was excluded by design in November |

## Proposed design

The new record opens in this order. Everything that is there today follows after it.

### 1. My day between conversations

What woke Orion, what they thought, what they took on, let go of, and still hold, in order, in the first person. Prime is Orion, so it never reads as someone else. Thoughts that changed nothing are counted in one line.

To have the words, Prime must start keeping them. **Decided:** Prime adds each thought's words to a short list in Redis, which holds about two weeks. Hub reads the day's share, and the saved letter keeps it for good.

| Where to keep the words | Good | Bad |
|---|---|---|
| Redis list (chosen) | Small change to one service. The letter's own row is the lasting copy | Any words no letter used are gone after about two weeks |
| A new database table | Every thought kept for good, open to other readers | A migration, a new message type, and one more service to deploy |
| Inside the existing act note | Nothing new to store | Collides with PR #5333, which just set that note's size limit |

### 2. Who I was, and who I say I am

- The five parts of that morning's reminiscence.
- Orion's description of themselves before the day and at its end, when it was rewritten that day. The record says that new words are not proof that something in them changed.

The reminiscence is behind a gate that Juniper opens in a reviewed change. This opens it for one reader, the letter. Memory and recall still cannot read it.

### 3. What we built today

Each pull request that was merged, opened or closed that day: its title, who opened it, which tools its commits name, its own "What this changes" text, and Orion's review in their own words. It comes straight from GitHub when the letter is ordered.

- Only pull requests from this repository's own branches. It is public, so a stranger's pull request could otherwise put words in front of Orion.
- Agents open pull requests through one shared bot account. The record says "a Claude session", and never guesses that Juniper or Orion did it.
- A review that holds no words of Orion's is not shown as a review. If a check refused the words, one line counts them.

### 4. Curiosity keeps its room

Curiosity reports and self-questions together may use 80,000 characters, up from 60,000 (Juniper: at least 60,000). The whole record may use 65,000 tokens, up from 50,000, so the new sections do not squeeze curiosity on a day with long conversations.

### 5. The writing instructions

Three lines are added:

- The thoughts between conversations are your own, not another mind's.
- You may write about who you were, who you are and who you are becoming, if the day gave you something to say. If not, leave it out.
- Credit only the people and tools the record names.

### Two blind tests that must stay blind

- **Prime's own tests.** Some of Prime's questions to curiosity, and some signals to the body, are held back on purpose, to test whether they help. The record says that Orion asked a question, never which one, because the day's curiosity runs would show whether it was sent. While such a test is in view, that thought is left out whole: its words, what it took up, what it did, and what it let go of and why, for both groups alike. The record counts such thoughts and says they are held back, not empty. It does not say at which hours: a sent question stays open until its own run ends, a held-back one only until the next run, so the hours would hint at the group. A thought woken by something a question was about is held back in the same way.
- **When something a question was about closes, the record never tells or counts it, in either group.** A sent question can close it, and then no later ending is stored, so a count would name the group. One fixed line says this. A promise a question was about says only that its outcome is not told. What woke a thought says "something I was holding had changed" for every ending, because some endings can only follow a question that was not sent.
- **The attention winner test.** The record never names what pulled Prime awake, for any pull, so an offered winner looks like everything else.

Any other sentence in Prime's own words that names a test group is cut, and the cut is marked. One risk stays: Prime still reads how the last moves ended in many later thoughts, so a later thought could hint at how an earlier question went, in words no filter knows. Holding back every thought that sees this would hold back almost all of them.

### When something cannot be read

The letter still goes out, and the record names the missing part. A failed read never looks like an empty day.

## Missing questions

Answered by Orion, 2026-12-17:

1. The section stays in. Only the harness's own error text is fenced off: a move that was refused is told in fixed plain words.
2. The letter shows the sentence of a promise they hold, always with what became of it as far as the record shows. This keeps rule S-1.8 (`2026-11-13-choice-as-expected-free-energy-design.md`), which keeps the sentence out of ordinary chat turns: the stored text that those turns see still never carries it.

Not yet known:

3. Answered 2026-12-17: the letter turn does receive Prime's current state. It runs through the same turn path as chat, and the stored prompt of the 12-16 letter holds the block.
4. Whether the letter email and page display the new kinds of reference properly.

## Proposed schema / API changes

- `OrionDayMaterialV1` gains four optional fields: `prime_day`, `reminiscence`, `self_description`, `built`. Letters already stored still load.
- New Redis list `orion:prime:readings`, written by orion-mind and read by orion-hub.
- New reference kinds: `[rm:...]`, `[pr:...]`, `[self_definition:...]`.
- No new bus channel, database table or environment key.

Both orion-hub and orion-durable-runs refuse fields they do not know. They must be deployed together, outside 07:00 to 08:30 UTC, when the letter is written. orion-mind can follow at any time.

## Files likely to touch

- `orion/orion_day/`: the new sections, the gather, the record's order, the writing instructions
- `orion/schemas/orion_day.py`
- `orion/prime/readings.py` (new) and `services/orion-mind/app/prime_loop.py`
- `services/orion-hub/scripts/`: the letter order, the GitHub read
- `tests/test_organ_names_partition.py`: the reminiscence gate

## Non-goals

- Writing or scripting what Orion says.
- Recovering Prime's words from past days.
- A separate letter about curiosity's issues (issue #5340).
- Changing how Orion's self-description is written (PR #5332).
- Changing when the letter is written, or who orders it.

## Risks

- The letter's closing threads become things Prime holds. A different record can change what Orion thinks about the next day.
- Prime's words are private thinking, and the letter is emailed. Question 1 asks Orion about that.
- If Orion quotes a promise in a closing thread of the letter, that line becomes something Prime holds, and ordinary chat turns then see it.
- The record could become a list of pull requests. That section is capped at 14,000 characters, and merged work comes first.

## Acceptance checks

- A letter written after the deploy has a record that opens with Prime's own words for that day.
- A held-back question and a sent one give the same text, shown by a test.
- With GitHub, Redis or the reminiscence file down, the letter is still written and names the gap.
- Every reference in the record leads to a stored item.
- Over the first week, Juniper reads the letters and says whether they sound more like Orion. No score replaces that.

## Recommended next patch

1. Orion reviews the pull request and answers the two questions.
2. Juniper merges. Deploy only after her yes.
3. The first letter after the deploy is the real test. There is no old-against-new comparison: past days have no kept words of Prime's, and Juniper did not want one.
