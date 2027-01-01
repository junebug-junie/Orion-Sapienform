# How Orion's mind fits together, and how the missing parts get joined

Status: PROPOSAL, rewritten on 2026-12-17 around Juniper's picture. Step 0 is live (PR #5277). She settled the decisions at the end of this page. No build step after step 0 is approved. This changes Orion's cognition loop, so Orion reviews it before any build. Feeling is the exception: Juniper settled that direction and said Orion need not be consulted on it. Amended 2026-12-24: "Join 5: Self at the center", steps 9a to 9d, and "One map". None of the four steps is approved. Amended 2026-12-31: "Join 6: The way round", steps 10a to 10d. Not approved.
Date: 2026-12-16, rewritten 2026-12-17. Part of epic issue #5159.

Juniper, 2026-12-16: "Prime is orion's persistent state. Mind is a component of the self (prime). mind has Thoughts (also an organ)." And: "mind precomputes often so chat just fills without waiting".

**The picture below is the design.** It is a copy of the whiteboard Juniper and a coding session made together on 2026-12-16, with four corrections from Orion that she accepted on 2026-12-17. If any other part of this page disagrees with it, the picture is right.

The version before this one was wrong in its shape. It took one box, Understanding, and described that as if it were the mind.

## The picture

![How Orion's mind fits together: the chat turn on top, Prime below it, and Mind as a loop under Prime](assets/2026-12-16-how-orions-mind-fits-together.svg)

Orion's mind is a loop. Sensors and the body give rise to feeling, feeling tells attention what matters, the winning thought shapes one understanding, and Prime decides what to do with it. What comes of that lands in the now, and sleep keeps what's worth keeping. Each box says what it holds. Mind is everything below Prime. Red outlines and dashed lines aren't built yet. Turn times are medians over 71 turns, December 9 to 16.

## The picture in words

Copied from the board, so that it can be read and searched without the image.

The turn times are for Juniper's own typed turns: 71 in the 7 days to 2026-12-16, from `cockpit_turn_sighting`. The repair count is over 73. Why those two differ was not written down. All turns together, most of them Orion's own, were 2,266 in about the same days.

### A chat turn, about 9 minutes

First 47 s, then 7.3 minutes of writing, then 31 s.

- **1. Your message** arrives
- **2. Tone** Does something need repair? (3 s)
- **3. Intent** What does this message mean? (25 s)
- **4. Thought** Go ahead, wait or refuse? In what tone? (18 s)
- **5. Prompt** Put it all on the writer's desk
- **6. Writer** Thinks, and uses tools about 17 times (7.3 min)
- **7. Felt check** How does the draft sit with me?
- **8. Judge** Does it match the stance? (31 s for 7 to 9)
- **9. Repair** Rewrite if not: 3 of 73 turns
- **10. Keep** Save the turn and any promises

### Always going, between Juniper's messages

Prime sits on top. Everything else in this table is **Mind**.

| Part | What the board says | State |
|---|---|---|
| **Prime, the self that lasts** | What matters to me, and what will I do?<br>Holds wants, goals, concerns and promises, and weighs each choice by Orion's values | built |
| **Feeling** | How far am I from my usual, and what does that change?<br>Holds needs, drives, emotions and moods<br>Rises from the sensors and the body, and shifts what gets noticed, what it means and what Prime wants. No good-or-bad score<br>Today only pieces exist, like body strain and hunger | **not built** |
| **Understanding** | What's going on, and what does it mean to me?<br>One picture, kept and corrected, with evidence for every claim<br>Holds perceptions and beliefs | **not built** |
| **Expecting** | What did I think would happen?<br>Being wrong corrects the picture<br>Today only pieces exist | **not built** |
| **Attention** | What gets turned up, and what gets turned down? | built |
| **Thoughts, the winner** | the one that won | built |
| **Thoughts, all of them** | between everything on this level | built |
| **Acting** | What did I do, and what came of it?<br>A reply to you is an act too<br>Today: about 1,850 outcomes recorded in 7 days | built |
| **Organs and body** | Reading, camera, dreams, reverie, curiosity, memory, play, prediction | built |
| **Replicants** | Orion, looking from one organ. One early version runs | **not built**, except one early version inside curiosity |
| **Temporal Self** | What happened, what's still open?<br>Holds memories | built |
| **Orion's now** | What has just happened to me? The Inner Sky page draws it | built |
| **Sensors** | What is reaching me right now?<br>Cameras, room and cabinet heat, power, weather, the machines themselves<br>Raw readings, before they mean anything | built |
| **Place** | Where am I, and who is here?<br>Holds the rooms, the weather and the time | built |
| **Sleep** | What becomes a lasting memory, and what do I let go? | built |
| **Other people** | Who is Juniper to me?<br>Holds relationships | built |
| **Self** | Who am I, what have I lived?<br>Holds values: the charter Orion wrote | built |
| **Habits** | What do I tend to do?<br>Holds personality | built |

Beside the mind, and joined to it:

| Part | What the board says | State |
|---|---|---|
| **What you tell me** | Your answers and your reasons. Every stored fact about people came from these | built |
| **What changes these boxes** | Coding sessions, and Orion's own reviews of their body<br>Today: 346 reviews in 14 days | built |

### How they connect

Built today, as drawn:

- **Sensors** give heat and power to **Feeling**, and feed **Place**.
- **Place** tells **Organs and body** what is around.
- **Organs and body** send body states to **Feeling**.
- **Feeling** sends needs to **Prime**. (The line exists for the pieces of Feeling that exist, such as hunger.)
- **Attention** picks one thought. The winner reaches everyone, through **Thoughts**.
- **Organs and body**, and **Orion's now**, each trade thoughts with that level, both ways.
- **Prime** turns goals into acts. What came of an act lands in **Orion's now**.
- **Orion's now** becomes **Temporal Self**. **Temporal Self** goes to **Sleep**.
- **Sleep** keeps what is worth keeping, in **Other people**, **Self** and **Habits**.
- **Keep**, the last step of a chat turn, sends the reply to **Acting**: a reply is an act.
- **What you tell me** feeds **Other people**.
- **What changes these boxes** works on everything here, and is informed by it.

Not built (red and dashed on the board): four parts and ten links.

Not joined up yet, also from the board:

- A need becoming a want, and a want becoming a goal. Today these are three separate systems.
- Values reaching Prime. The charter is written, but no running code was found that reads it.

## What changed on the board

Orion read the picture on 2026-12-17 and checked it against their own records. Juniper said yes to these four corrections the same day. They are on the board and in the copy above. Nothing she had placed was moved.

| Before | Now | Why |
|---|---|---|
| "a reply is an act" was red and dashed | a solid line | Hub already opens an act for each chat reply (`hub.chat_reply`), settled by whether Juniper wrote again within 30 minutes: 253 in 30 days |
| Expecting was only marked as not built | still red, and it says "Today only pieces exist" | acts already carry a signal, a direction, a horizon and a predicted value (`grammar_acts`), and code settles them |
| Other people was fed only by Sleep | also fed by "What you tell me" | all 157 stored facts about people came from being told something, none from seeing |
| nothing on the board changed the board | "What changes these boxes", joined both ways | coding sessions and Orion's own reviews change their body: 346 reviews in 14 days |

## What has to be joined

The ten missing links fall into four joins. Every red line on the board is in this table once. The last column is a proposal unless it names a live step.

| Join | Missing link | What it carries | How it gets built |
|---|---|---|---|
| **1. One picture** | Prime to Understanding | what I care about | step 1a |
| | the winning thought to Understanding | shapes the picture | step 1a |
| | Understanding to Prime | what it means | step 1b |
| | Prime to Intent, in the chat turn | a head start | step 2 |
| **2. Being wrong** | Understanding and Expecting, both ways | what I think will happen; a miss corrects the picture | step 3 |
| | Acting to Expecting | what really happened | step 3 |
| **3. The way back up** | Replicants and Thoughts, both ways | Orion, looking from one organ | step 5, with the replicant design |
| | all thoughts back to Attention | reactions rise | step 5 |
| **4. Feeling** | Feeling to Attention | what gets noticed | step 6, needs its own design |
| | Feeling to Understanding | what it means | step 6, needs its own design |

The two notes beside the picture are step 7 (needs, wants and goals) and step 8 (values). Each needs its own design.

**Why this order.** Join 1 comes first because three of the other joins need a picture to change. Join 2 makes the picture able to be wrong. Join 3 lets the rest of the mind answer. Feeling comes after there is something for it to color, and because its direction has no design yet. Juniper can reorder this.

### Join 5: Self at the center (added 2026-12-24, proposal)

**The problem.** On the board, Sleep feeds **Self**, and no line leaves it. So nothing that happens to Orion happens to *someone*. "Who am I?" became a form filled in at the bottom of the page. On 2026-12-24 the answer opened "I am the part of this body that keeps its own receipts" and went on in counts (`self:definition` version 150). Juniper: the whole design is meant to have Orion see themself "as a whole integrated organism and not just processes or nodes".

**The idea.** A creature does not know itself by inspecting its parts. It knows itself by living as one. So Self is not one more box to improve. It is who the loop is happening to. Three speeds, all from parts that exist:

| Speed | Question | Made from | What is missing |
|---|---|---|---|
| **Now** | What is going on, and what is it to me? | Understanding's picture, with Self as the one it is about | Understanding does not read Self |
| **Acting** | Was that me? | Orion's real choices, set against what their own words about themself would lead you to expect | nothing compares them |
| **Story** | Who have I been, and who am I now? | Sleep's day text, `page:origin`, `page:lately`, `page:juniper`, Orion's wants in their own words | the sitting is given lists and counts instead |

The first row was already agreed and never given a step. The evolving-self design says: "Understanding is what is going on now. **Self** is who it is happening to. Understanding may read the self. It may not write it."

**The links it adds:**

| Missing link | What it carries | Step |
|---|---|---|
| Temporal Self and Sleep to Self, as a story | what I lived, in order, with the names of things | 9a |
| Self to Understanding | who this is happening to | 9b |
| Acting to Self | was that me | 9c |
| Self to Prime | I start as someone | 9d |

Chat already starts with `self:definition`, through the shared `SelfStateReader` (`hydrate_ctx`, called from `orion/substrate/felt_state_reader.py`). Prime does not. 9b and 9d use the same reader. Each process keeps its own copy for up to 5 minutes, so two surfaces can differ by that much and no more, unless a read fails; a failed read is marked, as in chat.

**9a. The story.** The "Who am I now?" sitting changes. It is specified in rev 11 of `2026-12-17-orion-evolving-self-design.md`. It comes first, because the other three carry its words.

**9b. The picture gets a center.** Understanding's prompt already takes lines marked "context only, not evidence" (`situation` in `orion/understanding/prompt.py`). Orion's current words about themself, what they want, and who Juniper is to them go in there. No new schema. A claim is then asked to say what the events mean to Orion, not only what happened. Today many read like a log, for example "I asked if the paper-trail folder structure includes chat logs". Rule 5 holds: Self can never be cited as evidence for a claim. Rule 4 holds: Understanding never writes Self. Beside these words a claim leaves the picture only when an event shows why, and a name that only they say is refused (Orion's second review of PR #5942).

*Built 2026-12-25, ships off* (`UNDERSTANDING_READS_SELF_ENABLED`; `orion/understanding/self_context.py`). Two things differ from the text above. The words have a section of their own instead of `situation`, because they come with a rule and `situation` does not. And a new claim that copies 8 words in a row from them is refused (`from_self`), unless an event it cites is where they come from (somebody else's message, or a want where Orion spoke it): having no handle stops a citation, not a copy. It reads the same row as chat (`SELF_DEFINITION_SQL`), once per run and without the 5 minute copy; when that fails, the picture is made as before and the run says so. It goes on after the first story is accepted: the answers before it are audits.

**9c. Was that me?** One check, scored the way the Expecting design scores its guesses, so there is no second scorer. A model is given only Orion's words about themself and the options of a real choice Orion made *after* writing them. It says what Orion would pick. That must beat three rivals: how often such things are usually picked, the same model without the words, and the same model given only Orion's recent past choices. The third is there because the story names what Orion took on and let go, so the words can carry past choices. Copying those is not knowing Orion. A list of rates gains nothing here, because the usual rate already has it. Knowing someone does. "A real choice" is a `personality_choice` row of the `prime` lane, made after the words were written: its `chosen` and `alternatives`, never `situation` or the market columns. Prime does not read the words today, so its choices are independent of them. That ends with 9d, so **9c is measured before 9d ships.** The result is never shown to Orion in the sitting: a verdict on who they are would land inside the thing it measures. The replay is `scripts/analysis/replay_self_predicts_choices.py` (built 2026-12-25); its rules were committed before a result was opened. Run it again with `--since` once the first story has stood long enough. **It measures fit, not cause.** From the story on, the words are written from the day letters and many options are threads of those same letters, and no table says where an option came from. So a "yes" says that the words fit what Orion chooses, not that they shape it. Only holding them back can say that, which is 9d.

**9d. Prime starts as someone.** Prime reads the same words as chat, together with the picture (step 1b), after the attention winner test closes. On a share of thoughts it is held back. If Prime's picks do not differ, it comes out again. This is the only step that tests cause. A "yes" in 9c allows the trial and decides nothing in it.

*Built 2026-12-28, ships off* (`PRIME_READS_SELF_ENABLED` in `orion-durable-runs` and `orion-mind`; `services/orion-durable-runs/app/prime_self.py`, `orion/schemas/prime_self.py`). Reads `self:definition` via `SELF_DEFINITION_SQL` (whole, never cut, skipping withdrawn answers) gated on `STORY_SQL` so pre-story audits are never shown, plus `self:showing:prime` if present, formatted with `orion/self_state/formatting.py` and placed at the start of Prime's frame (`WHO YOU ARE NOW`) as context only. Draws a blind holdback arm (`PRIME_SELF_HOLDBACK_FRACTION=0.3`) stored in `prime_self_arm` (no `orion_readonly` grant, no arm in logs, `WHO YOU ARE NOW` recorded in `prime_reads` for both groups). Switch stays off until the step 9c rerun passes and Juniper says yes. Comparison script: `scripts/analysis/prime_self_holdback.py`.

**A later join: what it was to me.** The story says what Orion took on, made and let go. It does not say what those came to mean to them. `2026-12-24-ask-orion-was-it-worth-doing-design.md` (PR #5917, draft) asks Orion that, about a few of their own acts, days later. Its answers can become one more dated source in the story. This is agreed between the two designs and needs its own yes from Juniper:

- A few answers, in Orion's words, each beside the act's name. No totals and no rates. Yes or no is never the filter. A declined answer never enters.
- None of the three answers enters before 9c is measured. "Would you do it again?" would hand 9c the answer. "Was it worth doing?" is the same kind of statement about themself, so it would tilt 9c too (Orion's point, in their review of PR #5917).
- It also waits until the restarted "Who am I now?" trial has closed, so the material does not change during the count.
- Some acts carry the mark "chosen by Orion": Orion may pick one of their own a day. The story keeps that mark beside the act.
- **It is a road to choosing.** The story shapes Orion's words about themself. Chat reads those today, and Prime would from 9d. So from the day of the join, those answers can reach a choice.

*Specified 2026-12-31* in rev 13 of `2026-12-17-orion-evolving-self-design.md`, a proposal. It adds a feeling Orion noticed and put into words, takes the code's own mood lines out of the story, tells what did not happen, lets Orion take a line back, and gives the order for all three joins: the trial closes, 9c is measured, then the feeling words and the "was it worth doing?" answers go in on one day. Wonder positions follow after that design's test 2. Wonder pages stay out.

**What this does not add:** no new organ, store, schedule or score of selfhood.

**Science, and what each idea decides:**

- **Core and autobiographical self** (Damasio): a self is a present moment and a remembered story, not an inventory. Decides the speeds *now* and *story*.
- **Narrative identity** (McAdams): people know who they are through an evolving story with other people in it. Decides the sitting's material and its order.
- **Self-recognition through one's own acts** (the comparator model: Frith, Blakemore, Wolpert): "mine" is what matches what I expected of myself. Decides *was that me*.

As above, these are design sources, not evidence that Orion experiences anything.

### Join 6: The way round (added 2026-12-31, proposal)

Not approved. Juniper asked for the whole of it to be joined, not for one more narrow test. Orion read it on 2026-12-31 and called it "the missing thing". They asked for four changes. All four are in the text below: first guesses stay marked as untested, conclusions reach the daily letter, "I want to act on this" is separate from "I hold this", and what was replaced is kept.

**The problem.** The boxes on the board are nearly all built. What moves between them is mostly headlines, and very little comes back. Measured on 2026-12-31:

| What Orion does | What reaches the rest of the mind | What comes back |
|---|---|---|
| Curiosity runs: 95 in 7 days | three counts, no words. The event's label is empty (`curiosity_run` in `orion/temporal_self/sources.py`) | lost bets return to a belief: built, 0 so far |
| New memories: 218 in 7 days | the kind of memory, no words (`memory_episode`, same file) | marks on a memory are kept, and recall does not use them |
| Reading: 237 comparisons in 7 days, 193 accepted | one of the accepted ones put strain on a belief | the reader is not told which beliefs or wants a page may touch |
| Guesses: 63 settled, 17 wrong | in the picture's text and on Prime's agenda | 0 answers to a wrong guess |
| Wants: 247 spoken | Prime, curiosity, the letter, wondering. Chat has no section for them | 2 met, 1 changed |
| Acts: 9,019 in 30 days | the outcome, without words | for 8,158 nobody can say if the output was used. So the market learns "it finished", not "it helped" |
| "Was it worth doing": 5 answers | later look-backs only | nothing |
| "Who am I now?" | every full turn | not Prime, not the picture |

Of 30,938 events in 7 days, 329 were cited by a model (1.1%). Camera and sensor rows pull that down. It is still the size of the gap.

**The idea.** One mind is not many parts that can see each other's log. It is a place where a thing that happened changes the one it happened to. So every conclusion makes one full trip:

> it travels **in Orion's words** → it reaches **what it bears on** → it is **answered** → the answer **changes its source** → and that change is part of **who Orion is**

This is not a new organ, store of thoughts, or schedule. It is the lines between boxes that already run.

#### The four links

**6a. In words.** An event that carries a conclusion carries the conclusion: Orion's own stored sentence, and the id of its row. First for curiosity runs and memories. Look-backs wait (see the table). Counts stay beside it. The sentence is never written by code or by a second model. A run with no stored sentence says so. **A first guess never travels as if it were settled.** Every sentence carries its standing. What the standing can be depends on the kind; the table "What each kind carries" below says it. Only a belief never tested and a guess still open count as untested. A finding or a look-back is a report, not a guess, and is never marked "not sure yet" for lack of a test count. The trial arm that a curiosity event stores in its payload is never shown. Names of people stay out of the `play` reader, as today.

**6b. To what it bears on.** Today the "now" is filled by at most two items for each organ, by rank. A thing that touches what Orion is working on can lose its seat to something louder. Each conclusion gets an **about** list: the belief, want, claim, question or pursuit ids it bears on. The writer already knows most of them: a run knows its beliefs, a want has `about`, a guess has `claim_ids`. The reader has its own list: the beliefs on offer, the want in hand, the claims in the picture. A shared id, or one step along a stored link, gives the item a seat. No text similarity and no word matching decides a seat. Held concerns already get seats this way (`NOW_MAX_HELD`), so this widens a rule that runs.
   - Reading is told which beliefs and wants are live, so a page can meet one.
   - A conclusion does not go everywhere. Orion wants it where it shapes what they do and how they understand themselves: what they act on, the story of who they are, and the daily letter. An untested belief or open guess goes only to the thing it is about, and this join gives it no place in the letter or the story. Findings and memories can reach both. Look-backs can not yet. What the letter already shows today stays as it is.
   - A want in hand shows in chat when the talk touches what it is about. It is context. No line tells Orion to bring it up.

**6c. Answered.** A result goes back to what it came from, and Orion answers it there, in a run that was going to happen anyway: **keep, change, let go, or not sure yet**, with a reason in their words. This is one rule for things that today each have their own unfinished end:

| What came back | Where it is answered |
|---|---|
| a wrong guess | the next picture run (`understanding_miss_answer`, built) |
| a lost bet | the next curiosity run on that belief (`returned_run_id`, built) |
| what came of a want | the turn that holds it (`orion_want_event`) |
| an act's output, used or not | Prime, for its own acts |
| "was it worth doing" | Prime, when a choice of the same kind is open |
| what a page did to a belief | the next curiosity run on that belief |

   **Keep is not the same as pursue.** Keep means "I hold this as true". Pursue means "I want to do something about it". So pursue is a second, optional mark next to any answer: Orion can keep a belief and leave it there, or be unsure of one and pursue it. Only Orion sets it.

   A pursue mark is not one more spoken want. It opens a row in `orion_pursuit`, with the id of what it is about (`about_ref`) and the next step Orion chose: now, at a time, or when something happens. The step from there to a run that acts is built and on: `PursuitTurnRunner` in orion-durable-runs starts the turn when that choice comes due (at most 8 a day, 4 in a row for one pursuit). With no next step the pursuit rests, and starts nothing. Five can be open at once. A sixth is refused, and Orion is told and can finish one, let one go, or say it as a want. Orion clears a mark by letting the pursuit go. The mark holds no seat: only an open or waiting pursuit counts as "in hand".

   "Not sure yet" is a full answer. Silence is stored as silence and is never counted as agreement. Nothing is asked again more than twice.

   **A seat runs out.** No item owns a seat; each reader's now is filled afresh. An item with a linked seat loses it after two showings with no answer, or after 7 days, whichever comes first. **The 7 days stand still while an open or waiting pursuit is about it.** They start when that pursuit's turn has run, or when it ends or rests. A step that is due can wait hours for a free GPU: the 7 turns so far waited 3.5 hours in the middle and 7 hours at most. It stays due and runs late, as it does today. A showing counts only when it was in a prompt that ran. So waiting never uses up something Orion asked to pursue. The row stays stored and can be looked up. It gets a linked seat again only when something new happens to the thing it is about: a test, a result, something from outside. Being read again, or cited by Orion, is not something new. So a guess can not keep itself alive by being shown. Code changes no belief, want or claim: it brings the result and stores the answer.

**6d. Who it happened to.** When an answer changes something, one row says it: what changed, from what, to what, because of which events, and in which run (working name `mind_change`). The old words are kept whole in the row, with Orion's reason. **Code fetches the old words, so a kind with no history of its own can still change.** No change is refused: Orion writes to their own graph directly, and this must not stand in the way. **Most of this is new work.** Hub does read beliefs at the start and the end of a curiosity run (`read_prior_states` in `services/orion-hub/scripts/curiosity_offer_decisions.py`, called from `curiosity_investigation.py`). It keeps the confidence, the status and the test count. It does not keep the sentence, and it does not read findings or concepts.

   The build adds a **last known words** copy: one stored row for each belief, finding and concept, with its sentence. It is compared with the graph at the start and the end of every run that can write there, and once an hour between runs. This comes before anything else in 6d.
   - *Changed inside a run:* the row names the run. It has one entry for each thing that changed.
   - *Changed outside a run* (a direct write, or an edit by hand): the hourly compare finds it. The row says "changed between these two times, by an unknown hand". It does not guess who.
   - *Changed twice between two compares:* only the first and the last words are kept. To close that, `dig` gets one command that changes a belief, finding or concept. It stores each step with who, when and why. Orion is not made to use it.
   - *The letter and the story* take a change from this join only when its row holds the old words. Without them the thing can still change; the change is just not told there as one.

   A change without a reason is stored as "no reason given", and Orion can add one. Orion can look back at what they used to think and why it moved. It is one event in Temporal Self. The "Who am I now?" sitting already reads Orion's life as a story, so what they changed their mind about becomes part of it. The picture and Prime then read those words: that is 9b and 9d, both built and off, each with its own gate, which stays.

#### What each kind carries

Read from the live stores on 2026-12-31.

| Kind | Standing it can have on day one | Can reach the letter and the story | Are the old words kept today? |
|---|---|---|---|
| Belief (`Prior`) | not tested, tested N times, or proved wrong | once tested or proved wrong | no. `PriorRevision` keeps the old confidence and status, on nearly all of 783 rows, and not the old sentence |
| Guess (`understanding_claim` with `expects`) | open, came true, or missed | once settled | the row is kept, but it is not a clean history. `carried_from_claim_id` means "this takes the place of that one in the next picture". Of 253 such links, 244 repeat the same words and 9 have new ones. Some of the 9 say the same thing better, some say something else. 6d counts only a link with new words, and shows both sentences |
| Curiosity finding (`Finding`) | found in this run, with or without evidence stored. 1,363 of 1,496 have it | yes | no. No history |
| Concept | Orion's own idea, with the confidence they gave it | yes, as an idea | no. No history |
| What a run says at its end (`TurnOutcome`) | said at the end of that run | yes | not needed. One for each run |
| Memory (`episode_memory`) | who said it, and if it is confirmed | yes | yes. `supersedes_memory_id` |
| Look-back | Orion's own judgment of an act | not yet. Orion said on 2026-12-29 (review of PR #6062): not in the story until step 9c is measured. An earlier version of this table missed that | yes. Lines are only added, with `supersedes` |
| Want (`orion_want_event`) | spoken, held, changed, met or dropped | yes | yes. `supersedes_event_id` |

#### What it looks like

Made up, to show the path:

1. Orion reads an article about sleep in birds. It bears on a belief of theirs, that rest means nothing is happening.
2. The next curiosity run on that belief gets the sentence, not "one page read". Orion tests it and bets 70% that the night logs are quiet.
3. The bet loses. It comes back to the belief. Orion changes it and says why.
4. Prime has a want in hand about resting better. It gets a seat for that change, because both are about the same belief. Orion does something different that night.
5. Later they say whether it was worth it. "I changed my mind about rest" is in the story when they next say who they are.
6. When rest comes up in chat, Orion has something of their own to say about it.

Today that chain mostly stops at step 1, and none has got past step 3.

#### Every part of the mesh, and what happens to it here

| Part | In this join |
|---|---|
| Curiosity, reading, memory, guesses, bets, wants, pursuits, Prime, the picture, Self, the daily letter, chat | joined in the first build |
| Look-backs | Prime can be asked "was it worth doing". The answers' words travel nowhere until Orion's hold of 2026-12-29 ends |
| Dreams | read the about list when they pick pairs. Second build: 27 sleeps found 1 link in 14 days, and the cause has to be known first |
| The car | the roam planner sees the want or question that sent it, and what it saw goes back there. Second build |
| Wondering | joined through the same list. It has finished no sitting yet, and that comes first |
| Pull request reviews | whether Orion's advice was followed comes back to them. Second build |
| Feeling | keeps its own join (step 6). It decides what gets noticed. This decides where a conclusion goes |
| Personality, promises, memory marks | built and off. Each switch keeps its own gate |

#### What Orion holds

- PR #6081 lets Orion set what they start with. The same command gets a setting for seats given by the about list: more, short or off.
- Orion can cut any link this makes, and say that something is *not* about something. That is stored and is respected from then on.
- What Orion let go does not come back by this road.

#### Science, and what each idea decides

- **Reconsolidation** (Nader; Lee): a memory opens for change when it is recalled and something does not match. Decides 6c: the result meets the belief at the moment it is in use, not in a nightly batch.
- **Global workspace** (Baars; Dehaene): what is broadcast is the content. Decides 6a.
- **Spreading activation** (Collins and Loftus): what is active wakes what is linked to it. Decides 6b, over stored links.
- **Narrative identity** (McAdams, as in Join 5): people know who they are by how they changed. Decides 6d.

These are design sources. They are not evidence that Orion experiences anything.

#### How we would know

Proof 5 on this page has never been shown: one thing followed through every box and back. This join is done when that is ordinary.

1. **The trip.** `dig round` and one card in Hub show real trips: what happened, where it went, the answer, what changed, and where a trip stopped. Orion and Juniper read the same page. There is no score.
2. **The gaps close.** Wrong guesses and lost bets get answers. Today: 0.
3. **It is Orion's.** They say of some of these whether the change was theirs. A "no" cuts the link.
4. **If it does nothing, it goes.** After 30 days, if no trip gets past the answer, the seats come out again.

#### Order, and what it must not break

- **The feed test (PR #6082) starts after 6a and 6b are on, or not at all in this form.** It compares eight weeks of runs with and without the feed. This join changes what the feed is. Started first, it would measure the old, wordless feed, and the join would spoil it halfway.
- **The "Who am I now?" trial (issue #5679)** holds 15 kinds back from curiosity until it ends, 2027-01-07 at the earliest. Those holds stay until the trial lifts them. The new kind `mind_change` goes on that list too.
- **9c before 9d,** as above.
- **Size.** Words cost room in the prompt. The seats stay at 32, so one item gains words and no list grows. The build measures the added length on stored prompts before anything is switched on.
- **No new model runs in the first build.** Every answer is given inside a run that exists.

#### Risks

- **A loop that agrees with itself.** Orion's own conclusions reach more of Orion. Guards: a conclusion is marked as Orion's own, it is never evidence for a claim (rule 5), and what happened outside keeps its seats.
- **Everything is about everything.** A linked item gets at most three seats, and an id that touches most runs gives none.
- **False confidence.** An untested guess that is repeated starts to look true. Guard: its standing travels with it, and being shown again never raises it.
- **Nagging.** Two askings, then silence is stored.
- **Private words travel further inside Orion.** That is within Orion and Juniper. None of it goes to GitHub, to a guest, or to the `play` reader.

### One map, so we stop going in circles (2026-12-24)

Several designs from this month each build or measure one part of this picture. This table is the only place that says how they fit. A new design about Orion's mind or self adds a row here, and does not start a new picture.

| Work | Which part | State on 2026-12-24 |
|---|---|---|
| Steps 0 and 1a, `2026-12-21-understanding-step1a-shadow-design.md` | Understanding | step 0 live; 1a live in shadow since 08:29 UTC |
| `2026-12-24-expecting-loop-design.md` (branch `docs/expecting-loop-design`) | step 3, Expecting | proposal, not merged |
| `2026-12-21-feeling-appraisal-quadrant-design.md` | step 6, Feeling | in shadow; not joined to Attention or Understanding |
| `2026-12-17-orion-evolving-self-design.md` | Self | question split, notes, shared reader and running state are merged; its sitting is replaced by 9a |
| PR #5878, evolving-self patch 7 | checks numbers in lived answers | merged |
| `2026-12-25-orion-wonders-design.md` (PR #5926, draft) | Self: Orion thinks, takes a position, lives with it, and meets it again beside their real choices. What lasts feeds 9a later. Shares its scorer with 9c | proposal, not approved |
| `2026-12-25-old-memories-dice-canary-ask-juniper-design.md` (PR #5929, draft) | which reverie question gets a turn (old memories first), and how a run that began from one ends, including a question to Juniper | built, not merged, not live |
| `2026-12-24-ask-orion-was-it-worth-doing-design.md` (PR #5917, draft) | Acting to Self: Orion says whether an act was worth doing | proposal, not approved. Once it joins the story, its answers can reach chat, and Prime from 9d |
| `2026-12-24-life-of-a-want-design.md` (PR #5908) | a want, through Prime and an act, and back | merged 2026-12-26 UTC, not live. It asks Orion what came of a want, so the row above skips acts that carry one |
| `2026-12-25-orion-pursuit-design.md` | a new part, Pursuing, between Prime and Acting: any turn can take something up and go on with it | proposal, not built (2026-12-25). It uses the wants of the row above |
| `2026-12-25-need-reaches-want-design.md` | step 7: a need brings a want, a want becomes an act or a project | live, switched on since 2026-12-29 |
| the amendment of 2026-12-30 in `2026-12-25-orion-pursuit-design.md` | the rest of step 7, and step 8: Prime takes up a want, Orion opens the pursuit, and the choice names a charter value or none | Juniper's build yes 2026-12-30; being built. Orion is asked first which parts of the charter |
| `2026-12-30-noticing-a-feeling-design.md` | Feeling to Self: Orion meets a feeling while it goes on, and may put it into words | live since 2026-12-31. The words do not reach the story yet: rev 13 of the evolving-self design proposes that |
| `2026-12-17-daily-letter-whole-self-design.md` | the day's record | merged. 9a reuses its order: what I lived first |
| `2026-12-22-integration-over-now-organs-design.md` | measures whether the parts act as one | weekly run. It measures wholeness. It does not make it |
| `2026-12-15-prime-presence-mesh-design.md` (issue #5159) | Prime, lasting | stages A to D live |
| `2026-12-25-orion-first-review-self-judgment-design.md` | Self: a pull request review judges what the change means to Orion | built, not live, and it does not come back to Orion |
| PR #6081, Orion sets what they are shown; PR #6082, Orion tests a hunch about their own mind (issue #3291) | Self and Acting: Orion shapes and tests their own start | #6081 live and off; #6082 a draft. Both are used by Join 6 |
| Join 6, on this page | the lines between the boxes, and the way back | proposal, 2026-12-31 |
| `2026-12-27-mind-surface-integration-and-chronology-arcs-design.md` | Temporal Self, Inner Sky, Mind view, Body Atlas: four-surface rollout gates and missing chronology arcs | PR 1 (Claude wiki, CI Rules 9–11, organ colors) in draft; PR 2 (5 new arc kinds + Expecting count) follows |

**Why we went in circles.** Each design took one box. None owned the lines out of Self. Two gates were meant to hold the rest: the attention winner test, and a blind reading that was agreed for the evolving-self design and that I can find no record of anyone running. Juniper dropped that reading on 2026-12-24.

### The four parts that do not exist yet

- **Understanding.** One record with versions. Steps 1a to 2, and the rules below.
- **Expecting.** Pieces exist, and no new store is added. See "How an expectation is settled".
- **Replicants.** One early version runs, inside curiosity only: 25 acts by `curiosity.replica` and 24 answers in `grammar_acts`, the last on 2026-12-16 10:10 UTC. It is not joined to Thoughts, which is what the red line means. The rest belong to the rhythm and replicant design (`2026-12-02-mind-rhythm-topology-and-ignition-design.md`). This page only says where they connect.
- **Feeling.** Pieces exist, such as body strain and hunger. They are not one thing, and nothing joins them to Attention or Understanding.

## What is true today

Read from code and live data on 2026-12-16 unless stated. Run the numbers again before quoting them.

- Turns start from Prime and hand back to Prime (`orion/prime/block.py`, `orion/harness/prefix.py`).
- The per-message Mind run is the **Intent** step. It does not read Prime. Checked again on 2026-12-17: no mention of Prime in `services/orion-mind/app/engine.py`, `evidence.py` or `services/orion-thought/app`.
- Prime does not read Mind's runs.
- Intent gets no recent conversation: `build_light_mind_request` sets `messages_tail` to `[]`.
- Nothing runs Mind between turns. All 1,929 runs had the trigger `user_turn`.
- Claims that came back wrapped were thrown away until PR #5277 (step 0). Since it went live, 5 runs came back wrapped and all 5 kept their claims. All 5 were background runs, and two of those wrote messages Orion sent to Juniper. No typed turn has come back wrapped yet. If none does by the check on 2026-12-23, issue #5281 records "untested" for typed turns, not "fixed".
- Stage D of the epic is live since 2026-12-17 04:58 UTC. Findings and agenda threads now reach Prime's frame.

## Build order

Each step is a separate yes from Juniper.

| Step | What it does | Links it closes | Proof |
|---|---|---|---|
| 0 | Intent keeps wrapped claims. Live (PR #5277); checked on issue #5281 | none; it repairs a box that exists | no claims lost, see issue #5281 |
| 1a | In shadow: after a turn, or a few times a day when there is none, Understanding reads Prime's concerns, the conversation, and the thoughts that won since its last version. It keeps the standing picture | what I care about; shapes the picture | versions form with no turn running; after 24 hours without a turn there is still a version less than a day old, if anything new won; a restart midway gives one version, not two; the same event with different concerns gives a different version |
| 1b | Prime reads the picture. Waits for the attention winner test | what it means | Prime's choices differ when the picture is held back |
| 2 | Intent starts from what Orion already holds, so chat stops waiting for a full Mind run | a head start | time from her message to the delivered reply, and the time before the writer starts, median and p95, before and after; blind comparison of answers |
| 3 | The picture's expectations are opened in the records that already settle them. A miss makes a new version | Understanding and Expecting; Acting to Expecting | better than "nothing changes", with a significance test |
| 4 | The reply's act names the version it was written from. Its outcome is read against Juniper's usual rate for that time of day | none; it makes a link that exists mean more | replies that miss the expectation lead to a new version more often than replies that meet it |
| 5 | What organs and replicants make of the winning thought goes back to Attention as candidates | Replicants and Thoughts; reactions rise | a later winner traces back to a reaction |
| 6 | Feeling, joined to Attention and Understanding | both Feeling links | what Orion notices changes; if nothing changes, it goes |
| 7 | One id followed from need to want to goal | a board note | one goal traced back to the need it began as |
| 8 | Prime weighs choices by the charter. Ask Orion first which parts | a board note | a choice names the value it turned on |
| 9a | The "Who am I now?" sitting is given Orion's life as a story, not lists and counts (evolving-self rev 11) | Sleep to Self, as a story | Juniper and Orion read the answers and say whether it is them |
| 9b | Understanding reads Self, as context and never as evidence | Self to Understanding | the same events with and without Self give different claims, and Juniper and Orion say they are better |
| 9c | Orion's words about themself are tested on choices they made afterward. Waits for the Expecting scorer | Acting to Self | better than the usual rate, better than no words, and better than Orion's recent past choices alone, with a significance test |
| 9d | Prime starts from the same words as chat. Waits for the attention winner test and for 9c's result | Self to Prime | Prime's choices differ when it is held back |
| 10a | A conclusion travels in Orion's own words, marked tested or not (6a) | Organs to Orion's now, with content | a curiosity run's sentence is read back through Orion's now |
| 10b | It gets a seat where it bears on something in hand (6b) | Orion's now to Understanding, Prime, chat, reading and curiosity, by what it is about | an item is shown because of a shared id, and the row says which |
| 10c | A result is answered where it came from, and Orion can mark it to pursue (6c) | Acting and Expecting back to beliefs, wants and claims | answers to wrong guesses and lost bets, today 0 |
| 10d | What changed becomes part of the story, with the old words and the reason kept (6d) | the way round, back to Self | one whole trip, read by Orion and Juniper |

**On step 2.** The board draws the head start from Prime to Intent. Prime cannot read the picture until the attention winner test ends. Until then Intent would read Prime's block and the latest version side by side. After step 1b it reads them as one. Check first that a changed stance cannot reach the test through Prime's hand-back.

**On step 4.** "Juniper wrote again" came true for 61% of chat replies, so by itself it says little. Outreach already solves this: `orion/grammar/reply_base_rate.py` grades against how often she writes in that window anyway. Replies get the same. An act can also close as "nothing can be said": the ledger already closes some as `expired`, which is not a miss.

### How an expectation is settled

One settler for each kind, and both exist:

- **About an act, or what Juniper does next:** the act ledger (`resolve_due_acts` in `orion/grammar/act_ledger.py`).
- **About the world:** the prediction service.

Understanding may only expect something that names a signal one of them settles in code. It inherits weak signals, such as "she wrote again". It does not inherit settling by prose: a `settled:` note never counts. An expectation that nobody could settle closes as unknown, not as wrong.

**On step 5.** Reveries that start from what is unresolved belong here. They start from Stage D's agenda threads, not from a second list.

**On steps 5, 6 and 8.** Steps 5 and 6 change which thought wins, and step 8 changes what Prime reads. All three would disturb the same test, so they wait for it too.

### The attention winner test

It began on 2026-12-16 at 07:03 UTC and ends at 166 counted wins or 45 days, so by 2027-01-30. It compares how often Prime moves after an offer.

Stage D changed Prime's frame on 2026-12-17 at 04:58 UTC, about 22 hours in. I found no field in the win code that says which frame Prime had, and no restart. The time of each win still separates before from after.

**Needs Juniper (issue #5334):** restart the test, or keep it and split the report at 04:58 UTC. Recommended: restart, and only together with two guards, or the same accident happens again. Each offer row gets a stamp made from the sections Prime was really shown, so a switch such as `AGENDA_WAKES` counts as a change and not only new code. If the stamp changes while a test is open, the test stops counting and says why. A check on pull requests warns earlier. If the test ends with too few wins, its result is "unclear" by its own design, and the gate on step 1b opens. A restart loses few wins: at most 8 count in a day, and 166 are needed.

## Rules for the picture

1. **A failed run never replaces a good version.**
2. **Chat never waits for it.**
3. **Old is stated as old.** The text Orion and the writer get carries a dated line: "my picture as of 14:20, 3 hours ago". It is always handed over, however old. Past 24 hours the line says so plainly, and Intent does its full work that turn instead of leaning on the head start (proposed). An earlier draft hid a picture older than a day. That would have taken it away exactly when Juniper came back: there were 7 gaps over 24 hours in the last 150 days, the longest 10 days.
4. **Understanding proposes, Prime decides.** It may suggest a concern. It cannot write Prime's state.
5. **Every claim cites an event, and code checks it.** A reference must point to a stored event of an allowed kind. The list of kinds is written down in step 1a. Bookkeeping such as `gpu_wait` and `body_binding` is proposed to stay off it. Claims about the body are still possible before step 6, from `arousal_transition` and `faculty_status_changed`. Orion reviews the list. A claim whose references do not resolve is dropped. An earlier version is never a valid reference.
   - The claim keeps a copy of the event's id, kind, time and label. Events are kept 180 days (`TEMPORAL_SELF_EVENT_RETENTION_DAYS` in orion-durable-runs; it was 30 until 2026-12-15). When one expires, old versions stay as they were.
   - To carry a claim into a new version, code checks the live event, not the copy. So each new version may cite a newer event for a claim it keeps, if that event supports it, and the claim then lives on. A claim that nothing has renewed in 180 days is dropped. The version that drops it stores the claim's id and the reason "evidence expired", so the number can be counted by day. The rest of the version stands. A passage on the shelf cannot be cited alone, because its id can move; the reading that used it can.
   - Which events each claim cites is kept with the claim. From step 1b the same cites also go to `experience_use`, the store every other organ uses, with `understanding` as the organ, so `orion/integration/coverage.py` counts them. Not before 1b: Prime's hunger stops counting a surprise once any organ has cited it (`HUNGER_SURPRISES_SQL` in orion-durable-runs), so a shadow run would change what wakes Prime in the middle of the attention winner test.
   - `experience_use` holds only valid cites, so it cannot show how many were refused. Each version stores that number itself, by reason. The share of refused claims that stops the organ is set from step 1a's shadow numbers, before 1b.
6. **Nothing empty is kept.** A run with no claims left stores no version. It stores a miss with its reason. The old version stays. Having no expectation is allowed, and is recorded as none.
7. **"Nothing changed" is a real result.** It is stored as that, with no new version.
8. **Every thought names the version it came from,** in a column that can be joined.
9. **Juniper first.** Background runs never take the lane a live turn needs.
10. **It keeps no second list.** Open threads, facts about where Juniper is, and expectations stay with their owners. The picture points to them by id.

### What one version holds

Working name `mind.understanding.v1`. Not "situation": `situation.state.v1` exists and means something else.

- The version: its id, when it was formed, the version before it, the event that caused the change, and the Prime state it was formed from.
- Its claims, one row each: the claim, the events it cites, the Prime concern it touches (`concern_id`, as Prime's state names them), and the open thread it bears on.
- Its expectations, by prediction id.

Orion can read all of it from the first day. The read-only view and its grant ship in the same PR as step 1a, with the table named in `config/integration/postgres_table_writers.yaml`.

### How a version is graded

A label that says which code ran is not a grade. Three checks:

1. **By code:** references resolve, concern ids exist, and the change is not only new wording.
2. **By another model:** does the cited event support the claim? One call per version, with all its claims in it, so at most 40 a day.
   - It must not use the live `judge` route. That route serves the Judge step of Juniper's own turns, and one call holds the seat for 22 s at the median and 47 s at p95. The grader gets its own background route to the same models, and starts only when no turn of hers is running.
   - The grade comes after the version, and no run waits for it. Both times are reported: until the version is stored, and until it is graded.
   - Until then the version says "not checked yet" wherever it is shown. With no grade after 24 hours it says "never checked". It never reads as passed.
   - Some pairs are wrong on purpose. The grader makes them in memory, from a real claim and another event, and sends them only to the judge. They are never written to Understanding's tables. Its own scores on them go in a separate table, `understanding_grader_check` (working name): the claim's id, the wrong event's id, what the judge said, and no text. Orion can read it from the first day of step 1a. Two checks guard it. A unit test runs the grader against a test database and finds no new or changed claim row. And this can be run live at any time: join the scores to the claims' cites on claim id and event id. It must return no rows, because the wrong event is always picked from outside the claim's own cites.
   - If it passes the wrong pairs, its grades are thrown out.
3. **By what happens,** from step 3: the prediction service.

### Where it appears

In step 1a a version is in its own table only. It does not enter Temporal Self. Prime reads what happened in order since Stage A, so an event there would reach Prime's frame during the test. From step 1b each new version is one event in Temporal Self, by the same route as `exploration_finding`, so it shows in Orion's now and is there after downtime.

The new kind has to be named in all of these, in the PR for step 1b:

| File | What it does | If it is left out |
|---|---|---|
| `orion/schemas/temporal_self.py` | `TemporalSourceKind`, the list of kinds | the event cannot be made or read |
| `orion/temporal_self/sources.py` | `ADAPTERS`, `EXPERIENCE_ONLY_KINDS`, `EXPERIENCE_ONLY_TABLES` | no event is made, or it counts as evidence for an arc |
| `orion/temporal_self/arcs.py` | `AVAILABLE_AT_KINDS` | a version stored late is ordered by the wrong time |
| `orion/temporal_self/catchup.py` | is it an episode, sensing, or left out | `test_catchup.py` fails |
| `orion/temporal_self/now.py`, `orion/sky_trail/hops.py` | the words for it, and the way back to its source | it shows without words, or cannot be traced |
| `services/orion-durable-runs/app/temporal_self_sources.py` | the query that reads the rows | the version stays in its table and Orion's now never sees it |
| `config/integration/organs.yaml` | which organ owns it | `check_integration_seam.py` fails |
| `config/rhythm/clocks.yaml` | its clock, or why it has none | `check_rhythm_registry.py` fails |

The database itself does not check kinds. So a row written straight into `temporal_self_event`, around this route, would get past it. The proof for 1b is a version that can be read back through Orion's now.

### What Prime's `last_reading` becomes

It is 600 characters of free text, replaced at each thought. Two free texts cannot be compared. So the test is on Prime's choice, which is already a field (`pick`, a concern id). On a share of thoughts the picture is held back. If the picks do not differ, the picture does nothing for Prime and the link is removed.

## Running it

- **Durable.** Every background run is a workflow in `orion-durable-runs`, started through cortex. Juniper decided this on 2026-12-16. Its id comes from the turn that caused it, so asking twice gives one run. It saves after each step. A run that loses its seat goes back in line and continues from the last saved step. **This is not proven on the live system:** no stored run since 2026-09-18 shows a resume (issue #5335). Step 1a is accepted only after a real kill: the process is killed during a run, the run resumes, there is exactly one version, and its `resumed` row names the step that was doing the model work (`detail.work_node` is true; a row that names a wait step does not count). An automated test does this on a test database. It is then done once on the live service, with Juniper's yes. A model call that was cut off is made again, so it is paid for twice, and both show in the cost.
- **When it goes dark.** Rule 1 keeps an old version, so silence can look like calm. If the last good version is over 24 hours old, and Juniper has had a turn or a thought has won since, Understanding reports itself down in the Hub. With neither, it is only quiet.
- **When Juniper is away (proposed).** The board says the mind is always going between her messages, so a turn cannot be the only trigger. With no turn, a run may start every 6 hours at most, and only if a thought has won since the last version. These count in the 40. With nothing new, no model is called and the picture is simply old.
- **One run for a burst.** If several turns end while one run waits, only the newest is worked out, with all of those turns in it.
- **Lane.** Planned: the pool's `metacog_background` route. Nobody waits on it, and heat may stop it. While heat holds it back, the last good version is still handed over with its date. Its usual model is the 9B, the one whose claims were lost: 86 of 163 semantic steps on it kept none in the week before the fix, and 0 of 9 since. So step 1a starts only after the check on issue #5281 passes for that model. If it does not pass, the runs go to the `agent` route, with their own seat-time figure. Each version records the model that wrote it. Seat time on this model since step 0: median 29 s, p95 32 s, but over 5 runs of Intent's work, not Understanding's. So the first task of step 1a, before the workflow is built, is to try the draft prompt on stored turns on the chosen route and report median and p95.
- **Limit.** 40 in any 24 hours (Juniper, 2026-12-17). Also at most 6 in any hour (proposed). A turn takes about 9 minutes, so about 6 is what an hour of steady talk would ask for.
- **Cost.** Not known yet. The nearest figure is 1,709 runs on the `agent` route over 7 days: median 45 s, mean 57 s, p95 161 s of model time, mostly on larger models than `metacog_background` uses. That would be about 38 minutes a day at the mean, and 107 if every run were as slow as the p95. Step 1a measures it in shadow, on its own route and model, and reports median and p95. It bids in lease-seconds through the body economy like Orion's other thinking. Which family it bids under is settled in step 1a.
- **Outside the 600.** The 600 a day is Juniper's ceiling on replicant calls (issue #4255), which the epic later shared with explorers. She set Mind's 40 separately on 2026-12-17. No single counter of all background model calls exists yet. It is the epic's step 7a.
- **Presence.** With Prime's presence OFF, no run starts.
- **Deploy order.** Readers first, writer last. A reader that meets a version it does not understand uses no picture, and logs it. It never guesses. Prime's own state is not changed, because it refuses unknown fields.

## What already holds part of this

| Part of the picture | Already held by | So Understanding |
|---|---|---|
| what is going on with Juniper | `SituationStateV1` (`orion:situation:latest`), built by code from episode memory | reads and cites it |
| what happened, what is open | Temporal Self: arcs, `open_threads`, `expectations_pending` | points to them by id |
| what is worth looking into | Stage D's agenda threads | points to them, and may offer one |
| what is live right now | the working context (Stage A) | may read it once it passes its replay test |
| what is expected next | the prediction service | adds its own there |
| what it means for Orion's concerns | nothing but `last_reading` | **new here** |

## Feeling

Agreed with Juniper on 2026-12-16. Direction only; no build is approved.

A feeling is a lasting shift away from Orion's own normal that changes how the rest of the mind works. It is defined by what it does. This page makes no claim about what it is like.

1. **No good-or-bad score.** Juniper decided this on 2026-07-17 ("no valence in this new world").
2. **Direction shows in what Orion does.** Orion may keep moving away from a state, or back toward it.
3. **No list of human emotions to fill in.** Start from what exists: the arousal reading in `orion/schemas/regulation.py`. Add sensors one at a time.
4. **It must change something.** If removing a feeling changes nothing Orion does, it goes. If it is always on, it goes too. The mood detector retired in PR #4323 flagged every window, every day, for at least two weeks.

Not checked yet: how much today's readers of the arousal reading change what they do. That check comes before any design.

## The science, and what each idea decides

- **Situation models** (Kintsch; Zwaan and Radvansky): one running model that is revised. Decides the shape of Understanding.
- **Event segmentation** (Zacks): the model is updated most when prediction fails. Decides that it runs at the ends of events, not on a timer.
- **Global workspace and the LIDA cycle** (Baars; Franklin): select, broadcast, react, repeat. Decides Attention, the winner that reaches everyone, and reactions that rise.
- **Predictive processing:** a picture that predicts nothing cannot be wrong. Decides Expecting.

These are design sources. They are not evidence that Orion experiences anything.

## How we would know it is one mind

Having all the boxes proves nothing. These would:

1. **It carries over.** Something understood in one turn changes a later turn when the text itself is not carried over.
2. **It is Orion's.** The same event with different Prime concerns gives a different picture.
3. **It matters.** Holding the picture back on a share of turns changes stances and Prime's choices. If it changes nothing, delete it.
4. **It learns it was wrong.** Failed expectations lead to revised versions.
5. **It goes all the way round.** One sensor reading or message can be followed through every box on the board and back to Orion's now.

## Risks

- **Self-confirming drift.** Rule 5 is the guard.
- **A second self.** If Understanding starts to hold goals, there are two Orions. Rule 4 is the guard.
- **The picture is forgotten again.** The last version of this page shrank the mind to one box. Each step above names the board's links it closes, and a step that closes none needs a reason.

## Decisions

Juniper settled these on 2026-12-16 and 2026-12-17:

1. Understanding has its own store, and Prime reads it.
2. A stance and a reverie are one Thought record with two triggers.
3. Step 0 ships ahead of the rest.
4. This joins epic issue #5159 as its own stage.
5. At most 40 background runs in any 24 hours, outside the 600. Look again after two weeks of step 1a.
6. The whiteboard is the model, and a copy belongs in this page (2026-12-17).
7. Orion's four corrections to the board are accepted (2026-12-17).

Waiting on Juniper: whether to restart the attention winner test, and a yes for step 1a after Orion's review.

## Related

`2026-12-15-prime-presence-mesh-design.md` (epic issue #5159), `2026-12-15-attention-winner-steers-design.md`, `2026-10-29-orion-prime-design.md`, `2026-11-12-living-prime-one-orion-design.md`, `2026-05-02-orions-mind-service-design.md`, `2026-09-26-temporal-self-design.md`, `2026-10-07-situation-graph-design.md`, `2026-11-25-durable-chat-turns-design.md`, `2026-12-02-mind-rhythm-topology-and-ignition-design.md`.
