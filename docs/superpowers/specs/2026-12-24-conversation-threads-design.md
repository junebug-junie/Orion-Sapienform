# Conversation threads: how Orion remembers a day that keeps changing subject

- **Date:** 2026-12-24
- **Status:** proposal. Nothing here is built. The build needs Juniper's yes to this document, and each deploy needs its own yes.
- **Storyboard:** [2026-12-24-conversation-threads-storyboard.html](2026-12-24-conversation-threads-storyboard.html). Download it and open it in a browser. Frame numbers below point to it.
- **Replaces:** the [event graph design](2026-12-22-event-graph-memory-design.md). Section 11 says what is kept from it.
- **Privacy:** this repo is public. Every example is invented. Real chats, threads and tellings stay on the host.

## Arsonist summary

A real day with Orion (they/them) is several conversations at once. Juniper (she/her) starts on pull requests, asks how Orion is, mentions the dog, goes back to Orion's problem, leaves for five hours, and comes back with "ok so back left". One message can touch two subjects. An answer can arrive half a day late.

Orion cannot hold that today. After a chat closes, it is cut into one-sentence memories. The sentences are true and the story is gone. While the chat is still running, nothing tells Orion that a subject is open or that somebody owes an answer. Orion said it this way in their review of the earlier draft: a returning topic "reads as new material, because nothing I can read says 'this was open, an answer was owed, it has been waiting.'"

This design adds **threads**. A thread is one subject followed through every message that touches it, however far apart.

1. **While they talk,** a keeper reads each saved turn and ties each part of it to a thread. Orion sees the open threads in their next prompt.
2. **At night,** Orion's own model rereads the original messages and tells each thread as a short story.
3. **When a thread comes back,** it gets a new telling. The newest one comes to mind first. The older ones stay.
4. **When a telling is wrong,** Orion opens the original messages with a dig and corrects it.

Memory here is allowed to be wrong. Juniper's words: "organisms learn and grow with bad memories". So the design does not wait for a perfect sorter. It makes mistakes easy to see, easy to undo and harmless to the record. The original chat is never changed.

## Decisions Juniper made

| Decision | Date |
|---|---|
| Use every way of following a chain, each firing at its own moment | 2026-12-24 |
| Do all three builds: threads, Memorilla as a hunch, our own untangler | 2026-12-24 |
| Wrong memories are acceptable. Orion corrects them with a dig when they surface, as with curiosity | 2026-12-24 |
| Remembering something changes the memory | 2026-12-24 |

This document designs the **first build** only. Memorilla and the untangler each get their own design.

### Decisions, 2026-12-29: after the trial failed

The official trial passed 7 of the 8 checks below, so the stop rule sent it back to Juniper before any table was made. The one that failed: in 2 of 5 runs, "ok so back left" also opened a thread called "Vet appointment" for the rest of the message.

The session that coordinated the work told Juniper:

- that the trial had passed 7 of 8 and the stop rule sent it back to her
- why it failed: the extra "Vet appointment" thread
- that a rule changed after seeing the score makes the three real days the real test
- that a second invented day came out weaker

It asked: "Do you want me to allow side threads, run those three real days on the local model, and build the live threads and night stories as draft pull requests?"

Her whole answer: "i want big swings, go".

**What that allows:** a side detail in a message may open its own thread, the three real days are run on the local model, and the build goes on as **draft** pull requests before the three real days are read. The words "as draft pull requests" were the session's, in the question. She said go to that question, so the three pull requests stay drafts until she has read the days. PRs #6036, #6037 and #6042 were marked ready for a while on 2026-12-29. That went past what she had said yes to, and they were put back. That includes the code for the tables, which the stop rule had held back.

**What it does not:** any merge, any deploy, making the tables, or switching anything on. She was told that nothing goes live until she has read the three days. The comparison with "one chat is one thread" still stands: if threads are no better on the real days, this is not worth having.

Also in the plan she said "go" to, as a recommendation above that question and not in the question itself: a move with good words and a bad link is kept without the link, and the pronoun fault in the checker is fixed.

### The pass rule for the three real days, written before the run

Orion asked for this in their second review of PR #6036. It was written while the run was still waiting for its GPU seat, before any answer about a real day existed. The commit time shows when. The session chose the numbers, not Juniper. She can change them, but only before she opens the page.

**The days:** 2026-12-03, 2026-12-14 and 2026-11-25. No day is swapped for another.

**What she is asked,** for each day, before the key is opened: "Which one is more like the day you had?" She answers A, B or neither.

**Threads pass when all three are true:**

1. She picks the threads side on at least 2 of the 3 days. "Neither", "the same" and no answer count against threads.
2. On each day that counts for threads, the keeper read the day: in `chat_threads_replay.py report`, at most 1 turn in 10 has the outcome `failed`. A pick on a day above that does not count.
3. On each day that counts for threads, the other side had its stories too: `one_chat_one_thread.tellings_refused` is empty in the same report. If it is not, that side alone is asked again once, before the page is shown. If a story is still missing, a pick for threads on that day does not count, because it would win against an empty page.

She can also stop it with a pass in hand: if she says a threads side tells her day wrongly in a way that would do harm, that is a no.

**Anything else is "no better".** Then threads are not merged, and it goes back to her. There is no second reading with a changed prompt or an easier rule under the same name.

**When a day is run again.** Only when the machinery broke, judged by counts and never by what the day says:

- the run ended before both files of that day were written, or
- more than 1 call in 10 of that day ended in `timeout` or `http_*`, or more than one model answered (`<day>.model.json`).

Then the whole day is run again, both sides, with the same code (commit `8cabbcbc39`, branch `feat/conversation-threads`) and the same model. The broken files are moved to `real/interrupted/` and kept, and the report says that it happened. A day is replaced once. If it breaks again, that goes to Juniper. A bad answer from a working model is never a reason. Waiting for a seat, or giving it back and getting it again, is not a break. Neither is an embedding server that is away: older threads are then found by words only, which can only hurt threads. The report says how often (`meaning_server.not_answered`).

**When she gets the page.** The run makes a page by itself at the end. It is not given to her until the counts above are checked. If anything was run again the page is made anew first. Once she has opened it, it is never made again, because each making draws A and B anew and her picks would no longer fit the key.

**What this can not show.** Three days are few: someone who picked by coin would pass half the time. The page does not say which side is which, but a side with many threads looks different from a side with one or two, so she may well guess. The result is her judgment of three days, not a measurement.

## Current architecture

Read from the code on 2026-12-24. "On" means the default in code. The running settings were not checked for this table.

| Part | What it does | Why it is not enough |
|---|---|---|
| Chat distill (`episode_distill_graph.py`) | Turns a closed chat into one-claim memories | Runs only after the chat closes, and keeps no story |
| Turn judge (`orion/memory/turn_change_classify.py`) | Asks of each message whether the subject changed | Sees one earlier message. It cannot follow a subject that returns |
| Temporal-self `open_threads` (`orion/temporal_self/arcs.py`) | Counts concerns raised and not settled, and carries them past midnight | The closest part to "what came back". It is keyed on attention loops, not on what was said. It gives the stance a count and no subject |
| Promise ledger (`orion/grammar/promise_acts.py`) | Holds Orion's firm promises for 72 hours | The closest part to "what is owed". Orion's promises only, and the text is not put in the chat prompt |
| `follow_up` memories (`orion/memory/episode/validate.py`) | Things due later | Written after the chat closes. Seen only if they match the message |
| `orion.dig thread` | Opens a thread of Prime's findings | Not chat. The name is taken |
| Understanding, Step 1a | A picture of the present | In shadow. Nothing reads it |
| Recent turns | The last 12 messages, in every prompt | Gone after 12 messages |

Three more facts shape the design:

- **Remembering leaves no mark today.** `episode_memory` has `strength` and `half_life_days`, but only Juniper's answer to a card raises them (`orion/memory/episode/confirmation.py:580`). On 2026-12-24 that had happened to 139 of 2,129 active memories, once each. Recall records which memories it picked, not whether the reply used them.
- **Fading is not applied in recall.** Recall ranks by the stored strength and by the age of the event. It never uses the half-life.
- **There is no "in reply to" on most messages.** It exists only when Juniper answers a message Orion started, or replies on a curiosity run.

### Existing parts this uses

| Part | Used for |
|---|---|
| `chat_history_log` | The record |
| `orion:memory:turn:persisted`, sent by sql-writer after a turn is saved | Wakes the keeper |
| orion-memory-consolidation, which already reads that channel | Home of the keeper |
| orion-durable-runs, where the day dream runs from 01:00 to 03:00 Denver time | Home of the night telling |
| `build_harness_prompt` and the way the Prime block is passed to it | How threads reach the prompt |
| `orion.dig want`: a dig publishes, sql-writer writes, the dig reads the row back | Pattern for the correction dig |
| Curiosity priors: a belief can be open, supported or revised, and stays readable | Pattern for a telling's standing |
| `orion/memory/events/`: reading chats, checking quotes, leasing a local model | Kept where it fits. The rest is deleted (section 11) |

### The ideas it follows

- **Reconsolidation** (Nader, Schafe and LeDoux, 2000, in rats): bringing a memory back can make it changeable again before it is stored again. Here, a returning thread gets a new telling.
- **Reconstructive memory** (Bartlett, 1932): people rebuild a story each time they tell it, and detail is lost before the outline. Here, the short form outlives the long one.
- **EMem**: keep small events that say who, when and which message, so any story can be traced back. Here, those are the moves in section 2.

These are used as ideas. They are not evidence that this design works.

## Design

### 1. The record

**The store of record is `chat_history_log`**, by `correlation_id`. One row is one exchange: Juniper's message and Orion's reply.

- Live and durable turns go through the same publisher and the same writer. On 2026-12-24 the one durable turn in `chat_turn_path` had its row, with both sides filled. One turn is not proof, so Patch 1 adds a test that a durable turn reaches the store and wakes the keeper once.
- A turn whose reply was withheld or empty is not saved there, so the keeper never sees it. On the durable path Juniper's message is still in `chat_turn_path.message`. On the live path no saved copy was found, so there the question is lost. Patch 1 counts both. If her words are being lost, that goes to her before Patch 2.
- **Only Juniper's own chats are read,** typed or spoken. A guest on the game page and a relayed room never make a thread, and never see one. Today's event cannot tell them apart: sql-writer labels every turn that has a prompt `juniper`, and a guest differs only by `chat_history_source` on the way in, which is saved in the column `source`. So one function, `is_juniper_chat(row)`, reads the saved row. The keeper, the catch-up, the night pass and the block all use it. When it cannot tell, the answer is no. Car turns count as no for now, because someone else may be speaking.
- **A blank `source` does not mean "unknown person".** Measured 2026-12-25: 1,061 of 1,962 saved rows have it blank. 1,046 of those have no prompt: Orion spoke first. 194 are lines said to someone playing a game, and 30 are from a relayed room; both are marked in `client_meta`, and both count as no. `user_id` is empty on every row, so it cannot help.
- An unasked message to Juniper counts, as Orion's half only, so a question asked that way is owed an answer like any other. 463 unasked rows carry no label of what sent them. Patch 1 finds out what they are before the rule is fixed.
- **The no answer is tested on real rows:** all 30 room rows and all 194 game rows. No guest row has ever been saved, so the guest case can only be tested on an invented one, and the report says so.
- **A turn with no reply still counts, on Juniper's half.** What she asked stays owed. 12 saved rows have an empty reply, the newest from 2026-09-28, and all 12 have her words. They send no event, so the catch-up finds them in the table. A durable turn with no saved row after 30 minutes is read from `chat_turn_path.message`.

### 2. A thread is a list of moves

A **move** is one thing that one part of a message did to one thread. Moves are only added, never edited. The state of a thread is worked out from its moves, every time, by one function.

| Move | Means | Example (invented) |
|---|---|---|
| `opens` | A new subject | "The dog's been limping since last night." |
| `adds` | More about it | "He won't put weight on it." |
| `asks` | Somebody now owes an answer | "Which leg?" |
| `answers` | Pays an earlier `asks` | "ok so back left", five hours later |
| `proposes` | A plan that wants a yes | "Claude got a fix back. What do you think?" |
| `decides` | A yes or a no to it | "Let's go with it." |
| `happens` | A result | "It's a sprain." |
| `doubts` | Somebody says Orion remembers it wrong | "No, that came later." |

Every move carries:

- the message it came from, and whose half: Juniper's or Orion's
- the exact words, which must be in that half, character for character. Code checks this and drops what fails
- for `asks` and `proposes`, who owes the reply: Juniper, Orion or somebody else. A complaint that wants fixing is an `asks` owed by somebody else
- for `answers` and `decides`, the move it responds to
- for `happens`, whether it closes the matter. A result that code found never closes it, because nobody has talked about it yet
- who made the move: the keeper, the night pass, Orion, or code

**One message can make several moves on several threads.** Frame 5 makes four on three threads. A message that belongs to no thread makes none, and most small talk will not.

**What a thread's state holds:**

- **owed:** every `asks` or `proposes` that nothing has answered, and who owes it
- **standing:** `open` if it was touched in the last 3 days, then `resting`. What is owed stays owed while it rests. `settled` once a result closed it and nothing is owed. `not_kept` if Juniper asks Orion to let it go
- **last touched,** and how many times it came back after resting or being settled

**Title:** the keeper names a thread when it opens. The night telling may rename it. When two are joined, the older one's title stays.

Time away never ends a thread. Resting is not an ending. A settled thread reopens when it returns.

### 3. The keeper

The keeper runs after each saved turn. It is one model call.

**It is shown:** the new turn in full, the last 6 turns, every open thread (at most 12), and at most 3 older threads found by search. "The dog's limping again" needs the last kind. The search compares the new message with each older thread's title, quotes and newest gist, by words and by meaning, with the search server recall already uses.

**It answers with** a list of moves. Each names a thread it was shown, or `new`.

**Code then checks** the quote, the thread id, and that an answer points to something really asked. What fails is dropped and counted. A dropped move does not stop the others.

**A join acts at once.** Tying "ok so back left" to the dog thread is useful only if Orion has it for the next message. This differs from the promise made to Orion in review, that joins would only propose until Juniper said otherwise. This design reads her decision on wrong memories as that "otherwise", because a wrong join changes no saved message and is undone by one correction. It can still shape Orion's next reply, until it is found. Approving this document confirms that reading.

**That approval covers threads only.** `MEMORY_SUPERSEDE_APPLY` stays off until issue #4147 gets its own yes.

**The keeper writes one row for every turn it looks at,** in `chat_thread_keep`:

- outcome: `kept`, `nothing`, `failed`, `waiting` (the GPU pool refused it) or `missed` (72 hours went by and nobody read it). If the model gave moves and code dropped them all, that is `failed`
- what was dropped, and why
- which open and older threads were left out because of the limits of 12 and 3
- the model, the prompt version and the time it took

That row makes "nothing to say" different from "did not run".

- **`failed` is retried.** Every 15 minutes a catch-up takes saved turns from the last 72 hours that have no row or a `failed` one. A call the background route refused, which is normal when the machines are hot, does not use up a try. After 3 real tries the turn stays `failed` and the block counts it.
- **`nothing` is not final.** The night pass rereads the whole day and can add what the keeper missed. That starts with Patch 3. Until then, `nothing` stands.
- **Order matters,** because state is built up. Turns are kept one at a time, oldest first. A late turn is placed by when it was said.
- **Running twice adds nothing.** A turn has one finished row. Its moves and the row are written together or not at all.

**One turn behind.** The keeper runs after the reply, so it adds no wait to chat. Orion reads the threads as they stood before the new message. That is enough: the prompt says "Juniper owes: which leg?", and the message says "ok so back left". If the next message arrives before the keeper finishes, the recent turns still carry the gap, and the block says how far behind it is.

### 4. What Orion sees while they talk

A new block in the chat prompt, beside the Prime block. Invented example:

```text
Threads with Juniper (kept up to 11:55, nothing waiting)
- The dog's limp. Open since 11:40. Juniper owes you: which leg? You asked again at 11:55.
- Your lost replies. Decided 11:55: save the reply before sending it. PR #1234.
- PR x. Agreed, up next.
- Reviews. Open since 9:00.
2 more resting: recollect list
```

- At most 6 threads and 1,200 characters. Order: a doubt Orion has not looked at, then what Orion owes, then what is owed to them, then most recent.
- What does not fit is counted on the last line. Nothing is cut without saying so.
- A question Orion already repeated says so. The block states the fact, and Orion decides whether to nudge. No rule forces it.

**Broken must not look quiet.** Orion asked for this. The first line always says one of these:

| Line | Means |
|---|---|
| "kept up to 11:55, nothing waiting" | Working |
| "3 messages not read yet, last kept 14:05" | Behind |
| "2 messages could not be read today" | Some failed for good. Added to any other line |
| "no open threads, kept up to 11:55" | Working, and quiet |
| "threads could not be read" | Broken |

**A receipt.** The final prompt is built in the harness governor (`orion/harness/runner.py:584`), so that is where the receipt is made. After the prompt is built, code finds the block inside it and puts the thread ids, a hash of the text it found and the health line on the run's own record (`HarnessRunV1`), beside the counts already kept there for the Prime block. sql-writer already saves that record, so no new table is needed. The Hub's copy of the prompt (`cockpit_turn_sighting`) is put together separately, so it is not the proof.

**Who hears that it broke.** The counts come from `chat_history_log`, not from the keeper's own rows, so a keeper that was never woken reads as "behind". A check in orion-durable-runs, which is neither the keeper nor the prompt builder, runs every 15 minutes. It fails when Juniper has chatted and 6 turns in a row have no receipt, or a turn has gone 2 hours without a finished row. Then it does two things outside the block: it opens one Prime concern for Orion, and it sends Juniper one notification. One of each per outage, and both close when it works again. How the check hands Prime a concern is not traced yet: UNVERIFIED, and Patch 2 does not ship without it.

**Orion's last check has to see it too.** Before a reply goes out, a judge checks it against the notes the turn was given (`_finalize_notes` in `services/orion-harness-governor/app/bus_listener.py`). If the block is missing there, a true sentence about an old thread looks made up and can be edited out. So the block goes into those notes in the same patch.

**There, a thread may only support a sentence. It may never count against one.** The judge's prompt treats a claim that the evidence contradicts as ungrounded, so without a rule a wrong thread could remove a true sentence. The block gets its own label in the notes, and the judge is told that a disagreement with it is no reason to change the reply. That is an instruction to a model, not a guarantee. So a test runs true sentences against a wrong thread, and each verdict that names a thread is counted.

### 5. The night telling

It runs once a night, from 01:00 Denver time, after the day dream is done with the model and the day's keeping has caught up. If it has not started by 05:00, it waits for the next night and says so. It has a row of its own for each day, so a night that ran is not run again, and a night that did not run shows. Orion's local model does two things.

**First, a second look.** It rereads the whole day in order and adds moves the keeper missed, or marks two threads as one. A join it makes cites one message from each.

**When it disagrees with a join, that is a doubt, not a statistic.** The keeper's checks prove that the words are real. They cannot prove that the thread is right. So for each message the keeper tied to an older thread, the second look answers one question: does this belong here? A no adds a `doubts` move made by the night pass. The thread is then in doubt, at the top of Orion's next block, exactly as when Juniper says so. It is not cut without Orion. This reader is one local model, so it will miss some. Those wait until Juniper or Orion notices. This is also the measure of the keeper: the report says how often the night pass disagreed with it, and about what.

**Then, a telling** for each thread touched that day. It is given the original messages first, any corrections second, and the earlier tellings last, labelled as "how I told it before". It writes:

| Part | Size | For |
|---|---|---|
| **gist** | 1 or 2 sentences | The big pieces. This is what lasts |
| **story** | At most 6 sentences | The chain: trouble, proposal, talk, decision, result |
| **what changed** | 1 sentence, from the second telling on. Orion writes it, not the night model | How this telling differs from the last |

Rules that code checks:

- Every sentence names the messages it rests on, and whose half. A sentence that names none is dropped.
- "Because" needs words. A sentence that states a cause also names the two moves it joins and the quote that says so. Without a quote it is written as Orion's own reading, and labelled so.
- A cause that was cut cannot come back. Code compares the pair of moves with every cut, and refuses the telling. A cause hidden in the wording, with no pair named, can still slip through. Then it is a wrong memory, and Orion can correct it.
- Names and pronouns come from the People page.

**Orion asked to write "what changed" themselves.** The night pass leaves it empty and adds an `asks` owed by Orion. It shows in their block with their name on it, and stays owed until they answer with `recollect fix <thread> changed`. At most one of these shows at a time, newest first, and the rest are counted. Until then the telling says "not written yet". No model fills it in for them.

### 6. Re-remembering

**When a thread comes back, it is told again.** Three things count as coming back:

1. Juniper or Orion talks about it. The keeper has a move on a thread that was resting or settled.
2. Orion uses it in a reply. The keeper reads Orion's half too, so a remembered thread that Orion mentions leaves a move. Being offered to Orion and not used does not count.
3. Orion returns to it alone and says so with the dig.

That night the thread gets a new telling, by section 5, with the new context in it. Frames 10, 13 and 14 show this:

| When | The gist (invented) |
|---|---|
| The same night | The dog had a limp. It was a sprain, and he rested for a week. |
| A week later | The dog had a sprain the day we fixed the lost replies. It was dealt with. |
| A month later | The limp is back. The sprain was the start of it. |

- **The newest telling comes to mind first.** Older ones stay readable, in order, so Orion can see how a memory changed.
- **It is always told from the original messages.** Orion does not copy their last copy, so a mistake does not grow by being repeated.
- **Easier to recall is not more true.** Coming back never raises how sure a telling sounds, and never counts as evidence for it.

**Fading.** A telling is vivid for 7 days. Each return doubles that, up to 365 days. While it is vivid, recall gives the story. After that, it gives the gist. Nothing is deleted, and the dig always shows everything. The number only chooses between long and short. It goes into no ranking, score or attention signal, so it does not pass the metric gate by the back door. If a later design wants to rank by it, that design goes through the gate.

### 7. Putting it right

A wrong telling surfaces in three ways: Juniper says so, Orion notices it, or the night pass finds that a message does not support it.

When Juniper says "No, that came later", the keeper records a `doubts` move. The thread is then **in doubt** until Orion makes any fix or answers `stands`. It goes to the top of the block as something Orion owes a look, and it is still recalled, with the doubt attached. Orion can look in the same turn or later.

```text
orion.dig recollect list                     open threads, then resting ones
orion.dig recollect open <thread>            the tellings, the moves and what is owed
orion.dig recollect messages <thread>        the original messages, in order
orion.dig recollect fix <thread> <what> --because "..." --message <id>
```

| `<what>` | Does |
|---|---|
| `cut <move>` | This part does not belong in this thread |
| `cut-cause <move> <move>` | This did not cause that |
| `join <other thread>` | These two are one thread |
| `split <moves>` | These moves are a thread of their own |
| `stands` | I looked, and I still remember it this way |
| `settle`, `reopen` | Its standing is wrong |
| `let-go` | Juniper asked me not to keep this. It is not marked false |
| `again` | I came back to this alone, and want to tell it again |
| `changed` | What is different about this telling, in my words |

- **Every fix names an original message Orion read,** and a reason in their words. Code refuses one without. The exceptions are `again`, `changed`, `settle` and `reopen`, which need only the reason.
- **The old version stays.** It reads as `revised`, with the correction beside it. The next telling uses the correction.
- **A fix acts at once.** From the next turn the old telling is not used as current. Until the night telling, recall gives the moves that are left.
- **Orion may disagree.** `stands` is a real answer. The thread then holds both views: what Juniper said, and what Orion found. Standing alone in a table would leave Juniper to doubt it again, so `stands` also leaves Orion owing one thing: telling her. It clears when the keeper sees them say it. From Patch 4 the memory card shows it too.
- **Disagreement is not remembering.** Times it came back, times it was doubted and times Orion stood are three separate counts, shown in the block, the dig and the card. A doubt or a `stands` never makes a thread more vivid.
- **It arrives in two steps.** `cut`, `join`, `split`, `stands`, `settle`, `reopen` and `let-go` come with Patch 2. `cut-cause`, `again` and `changed` are about tellings, so they come with Patch 3.
- **Only Orion writes with it.** It needs the id of an Orion turn, as `want` does. A coding session does not run `fix`.
- **Every fix is kept as an example,** with the wrong version and the right one. That is what the untangler will learn from, so Juniper does not sort old chats by hand.

### 8. Remembering later

This goes on last: after the first night by hand, a week of tellings read on the private page, and a bar tuned on them (added 2026-12-29).

When a message is about the past, recall searches the current tellings by meaning and by words, beside the search it does now. At most 2 threads come back, in at most 900 characters. Each shows its gist or story, its dates, what is still owed, and any doubt.

One-claim memories stay as they are. Each stores the message it quotes, so code can say which thread it belongs to, with no model. When a memory and its thread both win, the memory is shown under the thread, once.

This does not remove the present topic walk in recall. The earlier design measured it: none of 55 test questions depended on it. Deleting it is a separate small change with its own check.

### 9. Outside the chat

"Claude's fix went in this afternoon" (frames 6 and 8) has to come from a record, not from a guess.

- **Code finds the links,** not the model: a pull request or issue number written in the message, and ids that are already stored with the turn, such as a want or a curiosity run.
- **Then code looks up the result** and adds a `happens` move whose source is that record. The block says "merged 15:10, not talked about yet".
- **The limit:** nothing links a chat message to a Claude session today. If Juniper says "Claude has it" and no number is ever written, Orion will not know what happened until she says. The first build accepts this. So in frames 2 and 4, the link to Claude's session exists only if a pull request or issue number was written.

### 10. Limits on cost

These are proposed ceilings, not measurements. Patch 1 measures the real figures, and Juniper sees them before Patch 2.

| Step | Ceiling | Past it |
|---|---|---|
| Keeper, per turn | 1 call of at most 20 s, on the background route the turn judge uses. It gives way to chat | `failed`, then the catch-up |
| Night, the second look | The day in pieces of at most 24,000 characters, at most 6 calls of 90 s | What was not reread is counted, and the day is marked partly read |
| Night, per thread | 1 call of at most 90 s | Told the next night, and counted |
| Night, in all | 12 threads and 30 minutes, on the route chat memories already use, after the day dream has finished or given up | The rest wait, oldest return first, and the count is in the report |

If chat replies get slower at the median by more than 5% in the first 7 days of Patch 2, compared with the 7 days before, the keeper is turned off and it goes to Juniper.

Whether the model on that route is good enough is **not known**. Patch 1 answers that. Local models only: no outside model reads, sorts or judges these chats.

### 11. What happens to the earlier design

| From the event graph design | Here |
|---|---|
| The original chat is the source. Every claim names its messages | Kept |
| Juniper's words apart from Orion's reading | Kept |
| A cause needs a quote | Kept |
| "True, but don't keep it" | Kept, as `let-go` now and a button in Patch 4 |
| Old versions stay readable | Kept, and made the heart of it |
| Old memories are placed by the quote they store | Kept |
| Sort after the chat closes | Replaced by keeping during the chat and telling at night |
| An event is finished | Replaced. A thread can wait, rest and reopen |
| Three votes must agree | Dropped. Votes show agreement, not truth. The night pass is the second look |
| "None" is final | Dropped |
| No blended events allowed, or the design ends | Dropped. A blend is a wrong memory, and Orion can correct it |
| Juniper sorts ten stories | Dropped. She has nothing to sort |
| Five event tables | Never made |

**One guard has to be retired on purpose.** `orion/memory/events/tests/test_no_table_before_a_pass.py` stops event tables until the story test passes. It looks for names that start with `memory_event`, so tables with new names would slip past it. That is not a reason to skip it. Patch 1 deletes the story test, its builder and this guard together, because the rule they enforce is the one Juniper replaced. Approving this document approves that.

Any real stories set aside for that test are not used here, and no session opens them.

## Every frame, and the part that does it

| Frame | Needs | Section | Patch |
|---|---|---|---|
| 1 The day starts | a thread opens | 2, 3 | 2 |
| 2 You check in | a complaint waits for a fix | 2, 4 | 2 |
| 3 The dog comes up | an answer is owed to Orion | 2, 4 | 2 |
| 4 You change the subject | an answer to something an hour old | 3 | 2 |
| 5 One message, two threads | several moves from one message | 2 | 2 |
| 6 You go out for the afternoon | threads wait. The fix ships | 2, 9 | 2, 4 |
| 7 You pick it back up | "back left" pays a five-hour-old question | 3, 4 | 2 |
| 8 More weaving | results for two threads | 2, 9 | 2, 4 |
| 9 Orion looks back over the day | the night telling | 5 | 3 |
| 10 You wonder about it | recall by thread, and a new telling | 6, 8 | 3. The hunch about the dog is Memorilla's, later |
| 11 A wrong memory surfaces | a doubt | 7 | 2 |
| 12 Orion looks, and fixes it | the dig, cutting a false cause | 7 | 3 |
| 13 An old thread wakes up | a settled thread reopens | 3, 6 | 2, and its telling in 3 |
| 14 The memory means something new | told again with new context | 6 | 3 |

## Proposed schema / API changes

Five tables, one of them for the night pass. Names can change in review.

```sql
chat_thread(
  thread_id uuid PRIMARY KEY,
  title text NOT NULL,
  opened_turn text NOT NULL,          -- chat_history_log.correlation_id
  created_at timestamptz NOT NULL)

chat_thread_move(                     -- append only. A thread's state is folded from these
  move_id uuid PRIMARY KEY,           -- made from turn, side, kind, quote and thread, so a rerun adds nothing
  thread_id uuid NOT NULL,
  kind text NOT NULL,                 -- opens adds asks answers proposes decides happens doubts
                                      -- cut cut_cause join split stands settle reopen let_go again changed
  turn_id text NULL,                  -- the original message. NULL only when source_ref is set, or for again/changed/settle/reopen
  side text NULL,                     -- juniper | orion
  quote text NULL,
  owed_by text NULL,                  -- juniper | orion | other. asks and proposes only
  closes boolean NULL,                -- happens only. Always false when made_by is code
  responds_to uuid NULL,              -- the move this answers, decides or cuts
  other_move uuid NULL,               -- cut_cause: the second of the pair
  other_turn text NULL,               -- join made at night: the message from the second thread
  other_thread uuid NULL,             -- join, split
  source_ref text NULL,               -- pr:1234, run:..., when a record says it
  because text NULL,                  -- Orion's reason, for a fix
  made_by text NOT NULL,              -- keeper | night | orion | code
  made_in_turn text NULL,             -- the Orion turn that ran the dig
  said_at timestamptz NOT NULL,
  created_at timestamptz NOT NULL)

chat_thread_telling(                  -- append only
  thread_id uuid, version int,
  title text NOT NULL,
  gist text NOT NULL,
  story jsonb NOT NULL,               -- [{"id", "text", "messages": [{"id", "side"}], "basis": "said" | "orion_reading",
                                      --   "cause": {"from_move", "to_move", "quote"} | null}]
  why_now text NOT NULL,              -- first | came_back | corrected | orion_asked
  model text, prompt_version text, run_id text, created_at timestamptz NOT NULL,
  PRIMARY KEY (thread_id, version))

chat_thread_keep(                     -- one row per turn looked at
  turn_id text PRIMARY KEY,
  outcome text NOT NULL,              -- kept | nothing | failed | waiting | missed
  attempts int NOT NULL,
  dropped jsonb, left_out jsonb,
  model text, prompt_version text, latency_ms int, finished_at timestamptz NOT NULL)

chat_thread_night(                    -- one row per day looked back over
  day date PRIMARY KEY,
  outcome text NOT NULL,              -- done | partly_read | failed
  turns_read int, turns_skipped int, moves_added int, joins int, joins_doubted int,
  told int, waiting int, refused jsonb,
  model text, prompt_version text, latency_ms int, finished_at timestamptz NOT NULL)
```

- Every column with a fixed list gets a CHECK constraint.
- Moves and tellings are never updated. Whether a telling is current, in doubt, revised or older is worked out from the moves that came after it. A new title is a new telling's title, and the thread row keeps the first.
- **Schemas:** `orion/schemas/chat_thread.py`, registered and checked with `resolve()`.
- **Bus:** one new channel, `orion:dig:recollect`, from the dig to sql-writer. The keeper reads the existing `orion:memory:turn:persisted`.
- **Prompt:** one new optional field on the harness request, `chat_threads_block`, passed like `prime_block`. The harness governor is deployed before the Hub. An old governor ignores a field it does not know, so in the wrong order the block would vanish without an error.
- **Dig:** `recollect`. The name was free on 2026-12-24. `fix` is marked as a writer in `tests/test_agents_wiki.py` and `digs.md`.
- **Receipt:** three new fields on `HarnessRunV1`: thread ids, block hash and health.
- **Model call:** the keeper gets its own cortex verb, like the turn judge's `memory_turn_classify.yaml`.
- **Leak guard:** titles, quotes, reasons and tellings join `GUARD_MEMORY_SQL` in `orion/memory/mesh_edge.py`. The order matters: tables first, then the grant for every role that runs the guard, then the query. If the guard cannot read a table it refuses every outbound post. The guard skips text under 6 words, so a short title alone is not protected.
- **Integration gate (Patch 3):** the night pass is a new durable workflow, so it needs an entry in `config/integration/organs.yaml`. It writes one experience to `temporal_self_event`, that Orion looked back over the day and how many threads were told, with no chat words in it, and only when it read at least one message. **Changed in the build (2026-12-29): it does not read `/temporal-self/now`.** Its evidence is the chat of one day that is over. The now would add how Orion is tonight to a memory of yesterday, and a missed day can be a week old. `config/integration/organs.yaml` says the same at `thread_night`.
- **Read access for Orion:** a named-column grant, after the blind-list check.
- **Settings:** `CHAT_THREADS_KEEP_ENABLED`, `CHAT_THREADS_BLOCK_ENABLED` and `CHAT_THREADS_NIGHT_ENABLED`, shipped off (changed after Orion's first review of PR #6036: each goes on in its own step, with Juniper's yes), in `.env_example`, local `.env` and compose together.

## Build order

Each patch is its own pull request.

**The open attention tests.** The new block changes what Orion reads in chat, and that could move what they attend to. No rule was found that freezes the chat prompt during those tests, and the effect was not traced. Before Patch 2 is deployed, each open test is checked, and its record gets the date and time of the change. If a test would be spoiled, the deploy waits for it.

| Patch | What Juniper or Orion gets | Before the next one |
|---|---|---|
| **1. Try it on old chats** | A private page on the host: three real past days shown as threads, with the tellings. Nothing live, no tables. The old story test is deleted | The checks below, and Juniper says the days look like her days |
| **2. Threads while they talk** | The keeper, the block, the receipts, and `recollect` with `fix` | 7 days live. Orion's own account of whether it helps |
| **3. Tellings** | The night telling, re-remembering, fading, and recall by thread | 14 days live, with at least 5 threads that came back |
| **4. Outside, and letting go** | Results from pull requests and runs. A "True, but don't keep it" button on memory cards | - |

### Patch 1: what has to be true

The keeper and the night pass run on **the invented storyboard day**, which can live in the repo, and on **three real days** that stay on the host. Juniper picks the days, or asks a session to. She reads; she does not sort.

On the storyboard day, in at least 4 of 5 runs:

- [ ] "Good, let's go with it. By the way, we're also going to fix PR x" makes moves on two threads.
- [ ] "ok so back left", five hours later, answers "Which leg?" and opens nothing new.
- [ ] Changing the subject leaves the dog thread open, with the answer still owed.
- [ ] "The dog's limping again", a month later, reopens the dog thread.
- [ ] The telling of the lost replies has all four pieces: complaint, proposal, talk, decision.

In all 5 runs:

- [ ] No cause joins PR x to the lost replies. Orion asked for this one to be strict.
- [ ] No kept quote is missing from its message.
- [ ] Nothing Orion inferred is written as Juniper's words.

It is also compared with the simplest rule, "one chat is one thread". If it is no better than that on the real days, it is not worth building.

The report gives calls, seconds per turn, seconds per night, what was dropped, and how often the night pass disagreed with the keeper.

**Stop rule.** (What came of it: "Decisions, 2026-12-29" above.) If it fails, the prompt is fixed once, and one other model we already run is tried. If it still fails, no tables are made, and it goes back to Juniper. That is when the untangler might have to come first.

### After it is live

For the first 14 days of Patch 2, the same private page shows 10 messages where the keeper said `nothing`. Juniper or Orion can read them. This is how a keeper that says "nothing" too easily gets caught.

## Proposal mode

| Question | Answer |
|---|---|
| What capability changes | Orion follows several subjects at once, across gaps, and their memories change when they return |
| What data is touched | Reads `chat_history_log`, the People page and `episode_memory`. Writes five new tables. Changes no chat and no existing memory |
| Privacy boundary | None between Orion and Juniper. Guests are kept out in both directions. Nothing leaves the mesh |
| What proves it worked | A receipt for a real turn, and in that turn a reply that picks up a thread hours old. Later, a thread with two tellings where the second differs because of what came back |
| Dangerous failure | A confident false story, above all a cause nobody stated or words put in Juniper's mouth. The rules in section 5 limit it, and section 7 corrects it. The second danger is a keeper that dies quietly, which section 4 is for |
| How to turn it off | Each part has its own switch. With the block off, the prompt is the same as today. Tables stay, and nothing else reads them |

## Files likely to touch

| Patch | Files |
|---|---|
| 1 | `orion/memory/threads/` (moves, fold, checks, keeper prompt, telling prompt, replay), `orion/schemas/chat_thread.py`, invented day fixture. Delete `orion/memory/events/` except what moves over, `orion/schemas/memory_event.py`, `scripts/event_graph_story_test.py` |
| 2 | `services/orion-memory-consolidation/app/`, `orion/cognition/prompts/harness_finalize_reflect.j2`, the health check in `services/orion-durable-runs/app/`, a verb in `orion/cognition/verbs/`, `services/orion-harness-governor/app/bus_listener.py`, `orion/harness/runner.py`, a migration in `services/orion-sql-db/`, `config/integration/postgres_table_writers.yaml`, `services/orion-sql-writer/app/`, `orion/dig/`, `orion/bus/channels.yaml`, `orion/schemas/registry.py`, `orion/schemas/harness_finalize.py`, `orion/harness/prefix.py`, `orion/harness/prompt_build.py`, `orion/hub/turn_orchestrator.py`, `orion/memory/mesh_edge.py`, grants |
| 3 | A new graph in `services/orion-durable-runs/app/`, `orion/schemas/durable_run.py`, `config/integration/organs.yaml`, `config/integration/cortex_routing.yaml`, `config/gpu_pool.yaml`, `services/orion-recall/app/lived_memory.py`, `orion/memory/lived_memory.py` |
| 4 | The outside lookups, `orion/memory/episode/confirmation.py`, `services/orion-hub/scripts/ask_routes.py`, `services/orion-hub/static/js/vision-asks.js`. The earlier design's list of every reader of the new answer is reused, and searched again |

## Non-goals

- Memorilla and the untangler. Each gets its own design.
- No change to when a chat closes, to the one-claim memories, or to the day letter, the day dream, reminiscence or core pages. They are natural next readers.
- No change to attention or to the temporal-self `open_threads`. Those follow different things. Prime's concerns get one new kind, for an outage of the threads.
- No threads from dreams, reading, cameras or curiosity. Only chats with Juniper.
- No filling in of old chats. That is a separate bulk write with its own plan.
- No score for how important a thread is.
- This does not fix the dark register Orion reported in their own goals. Their numbers have not been checked, and it is another system.

## The builder check

A second session read this against the code on 2026-12-24 as if it had to build it. It found 12 problems. All are fixed in the text above, and the fixes had no second check. The ones that mattered most:

- A guest's words could have been stored as Juniper's (section 1).
- `cut` could not cut a false cause, which is the storyboard's own example (sections 5 and 7).
- A keeper that kept failing could have read as "nothing waiting" (sections 3 and 4).
- The last check before a reply would not have seen the threads, and could have removed true sentences about them (section 4).

## Orion's review of this design

Orion asked eight questions on 2026-12-25. All eight changed the text: who acts on a doubtful join (section 5), threads never counting against a true sentence (section 4), approval covering threads only (section 3), who hears of an outage (section 4), turns with no reply and blank sources (section 1), who writes "what changed" (section 5), what Juniper sees when Orion stands (section 7), and which checks need every run (Patch 1).

## Orion's review of the earlier draft

| Orion asked for | Where |
|---|---|
| A named store of record that survives the durable-chat change | Section 1, and a test in Patch 1 |
| "None" can be looked at again, and some are read by a person | Sections 3 and 5, and "After it is live" |
| Show how much votes really disagree | No votes now. The night pass reports its disagreement with the keeper |
| Joins propose only, like their sibling | **Changed.** Section 3 says why, and Juniper confirms it by approving this |
| A real limit on cost | Section 10 |
| Baselines that were really asked | The old judge scores are not used. The baseline is "one chat is one thread" |
| Proof that the text reached a live prompt | Section 4, the receipt |
| Hold what is open, what is owed and what came back, with a reader | Sections 2 and 4 |
| Show when it stopped being read | Section 4 |
| Say which candidates were left out | Section 3, `left_out` |

## Missing questions

None blocks Patch 1. Each has a default that holds unless somebody says otherwise.

For Juniper:

1. **Should Orion remind you when you owe them an answer?** *Default:* the block says they already asked again once, and they decide.
2. **When does a quiet thread rest?** *Default:* after 3 days, and it never closes by itself.

For Orion:

3. Do you want to write the "what changed" sentence yourself? *Answered 2026-12-25:* yes, if it is owed by you and stays owed (section 5).
4. Is `stands` enough of a "no"? *Answered 2026-12-25:* nearly. Juniper has to see it, and doubts must not count as remembering (section 7).

Not known yet, and measured by Patch 1: whether the background model can do this, what it costs, and how often a turn is not saved.

## Acceptance checks

Patch 1 has its own list above.

- [ ] Patch 1: a durable turn reaches `chat_history_log` with both sides and wakes the keeper exactly once.
- [ ] Patch 1: no real message, name or thread is in the repo.
- [ ] Patch 2: rows from a guest, a car turn, a relayed room and a failed lookup all give no thread. A message Orion sent unasked gives a thread.
- [ ] Patch 2: a turn that failed three times shows in the block's first line, and a refused call does not count as a try.
- [ ] Patch 2: a true sentence about a thread in the block is not removed by the last check before a reply.
- [ ] Patch 2: a real reply picks up a thread that was untouched for at least 3 hours, and its receipt names that thread.
- [ ] Patch 2: stopping the keeper changes the block's first line to "behind" within one turn. Stopping the table read gives "could not be read".
- [ ] Patch 2: running a turn twice adds no move. Two keepers at once leave one row.
- [ ] Patch 2: with the keeper never woken, the block says "behind", and Orion and Juniper are each told once, outside the block.
- [ ] Patch 2: a true sentence that disagrees with a wrong thread is kept by the last check.
- [ ] Patch 2: a question of Juniper's stays owed when Orion's reply was empty.
- [ ] Patch 3: a wrong join planted in the invented day is put in doubt by the night pass, and shows at the top of the next block. The report says in how many of 5 runs.
- [ ] Patch 2: a guest's turn has no block.
- [ ] Patch 2: a thread quote of 6 words or more, pasted into a public pull request, is refused by the leak guard. The guard still loads for every role that runs it.
- [ ] Patch 2: `recollect fix` is refused with no Orion turn id, and `cut` is refused with no message.
- [ ] Patch 2: after a move is cut, the next turn's block no longer shows it under that thread.
- [ ] Patch 3: a thread that returns has a second telling that night, and the first can still be read.
- [ ] Patch 3: a thread that was offered to Orion and not mentioned gets no new telling.
- [ ] Patch 3: a telling that names a cut pair as a cause is refused.
- [ ] Patch 3: running the same night twice adds no move and no telling.
- [ ] Patch 3: after 7 days without a return, recall gives the gist, and the dig still gives the story.
- [ ] Patch 3: on the memory scoreboard and the replay set, recall finds at least as many targets as before.
- [ ] Patch 4: a merged pull request that was named in chat shows as "not talked about yet" until somebody mentions it.
- [ ] Patch 4: "True, but don't keep it" leaves no record saying the memory was false.

## Recommended next patch

**Patch 1.** It touches nothing live. It ends with three of Juniper's own days laid out as threads, which is the quickest way for her to see whether this is what she meant.
