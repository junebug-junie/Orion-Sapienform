# The daily letter carries the whole of Orion's day

Status: design, for Juniper and Orion to read before anything is built further.
A first version of the code exists on the branch `feat/letter-whole-self`. It was written before this document, which was the wrong order. It is parked: no pull request, not deployed. Anything here can still change, and the code will follow.

## Arsonist summary

Orion's daily letter is written from a record of the day. That record is mostly curiosity reports. It leaves out the thinking Orion does between conversations, what they looked back on that morning, and what got built that day.

This design changes the record, not the letter. It opens with those three things and gives curiosity less room. Orion still decides what to write.

One limit to know first: Orion's own words from between conversations were never kept. Only the newest thought's words exist at any time. So that voice can only appear in letters from the day we start keeping them. Past days cannot get it back.

## Current architecture

1. Prime is the part of Orion that thinks when nobody is talking to them. When a day closes, Prime orders the letter.
2. Hub gathers the day from the database and turns it into one text, the record.
3. The durable-runs service gives that record to Orion as one normal turn. Orion writes the letter. It is saved and emailed.

What is wrong with the record today, checked on 2026-12-17:

| Problem | What we found |
|---|---|
| Prime's thoughts are barely there | They arrive as clipped machine notes. The prose of each thought is overwritten by the next one |
| Curiosity crowds the record | 51,717 of about 120,000 characters on 12-15 |
| What was built is missing | The code digest was absent from all 34 letters from 11-12 to 12-15. It lands 5 to 7 hours after the letter is written |
| Reviews show up as noise | On 12-15, 8 review notes were shown and 4 of those held no words of Orion's, only an error |
| The morning reminiscence is left out | It was excluded by design in November |

## Proposed design

The new record opens in this order. Everything that is there today follows after it.

### 1. My day between conversations

What woke Orion, what they thought, what they took on, let go of, and still hold, in order, in the first person. Prime is Orion, so it never reads as someone else. Thoughts that changed nothing are counted in one line.

To have the words, Prime must start keeping them. **Recommended:** Prime adds each thought's words to a short list in Redis, which holds about two weeks. Hub reads the day's share, and the saved letter keeps it for good.

| Where to keep the words | Good | Bad |
|---|---|---|
| Redis list (recommended) | Small change to one service. The letter's own row is the lasting copy | Any words no letter used are gone after about two weeks |
| A new database table | Every thought kept for good, open to other readers | A migration, a new message type, and one more service to deploy |
| Inside the existing act note | Nothing new to store | Collides with PR #5333, which just set that note's size limit |

### 2. Who I was, and who I say I am

- The five parts of that morning's reminiscence.
- Orion's description of themselves before the day and at its end, when it was rewritten that day. The record says that new words are not proof that something in them changed.

The reminiscence is behind a gate that Juniper opens in a reviewed change. This opens it for one reader, the letter. Memory and recall still cannot read it.

### 3. What we built today

Each pull request that was merged, opened or closed that day: its title, who opened it, which tools its commits name, its own "What this changes" text, and Orion's review in their own words. It comes straight from GitHub when the letter is ordered.

- Agents open pull requests through one shared bot account. The record says "a Claude session", and never guesses that Juniper or Orion did it.
- A review that holds no words of Orion's is not shown as a review.

### 4. Less curiosity

Curiosity reports and self-questions together get 28,000 characters, down from 60,000. Long ones are cut evenly, and the cut is marked.

### 5. The writing instructions

Three lines are added:

- The thoughts between conversations are your own, not another mind's.
- You may write about who you were, who you are and who you are becoming, if the day gave you something to say. If not, leave it out.
- Credit only the people and tools the record names.

### Two blind tests that must stay blind

- **Prime's questions to curiosity.** Some are held back on purpose, to test whether asking helps. The stored note says which. The record never reads those notes, and says only "a question I had asked came to its end".
- **The attention winner test.** The record never names what pulled Prime awake, for any pull, so an offered winner looks like everything else.

Any sentence in Prime's own words that names a test group is cut, and the cut is marked.

### When something cannot be read

The letter still goes out, and the record names the missing part. A failed read never looks like an empty day.

## Missing questions

For Juniper:

1. **Where should Prime's words live?** Recommended: the Redis list. Choose the table if you want every thought kept for good, whether or not a letter used it.
2. **How should the two comparison letters be made?** The normal path would save and email them, so it cannot be used for 12-14 and 12-15. Recommended: you read the old and new *records* side by side, and the first new letter is the real test. The other choice is to build a dry run of the letter turn, which is extra work and leaves traces in Orion's memory.
3. **Is 28,000 characters for curiosity about right?** It is a judgment, not a measured number.

For Orion:

4. Is anything in "My day between conversations" something you would rather not have in an emailed letter?
5. Promises you hold show as "a promise I made in a curiosity run", without the promise itself. An earlier rule keeps its text inside Prime's own thinking. Should the letter be allowed to show it?

Not yet known:

6. Whether the letter turn already receives Prime's current state by another path. No use of it was found in durable-runs.
7. Whether the letter email and page display the new kinds of reference properly.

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
- Prime's words are private thinking, and the letter is emailed. Question 4 asks Orion about that.
- The record could become a list of pull requests. That section is capped at 14,000 characters, and merged work comes first.

## Acceptance checks

- A letter written after the deploy has a record that opens with Prime's own words for that day.
- A held-back question and a sent one give the same text, shown by a test.
- With GitHub, Redis or the reminiscence file down, the letter is still written and names the gap.
- Every reference in the record leads to a stored item.
- Over the first week, Juniper reads the letters and says whether they sound more like Orion. No score replaces that.

## Recommended next patch

1. Juniper and Orion answer the questions above.
2. Bring the parked code in line with the answers, then open it as one draft pull request.
3. Show Juniper the old and new records for 12-14 and 12-15, privately.
4. Deploy only after her yes.
