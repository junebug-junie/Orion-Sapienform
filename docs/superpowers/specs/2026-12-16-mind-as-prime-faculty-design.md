# How Orion's mind fits together, and how the missing parts get joined

Status: PROPOSAL, rewritten on 2026-12-17 around Juniper's picture. Step 0 is live (PR #5277). She settled the decisions at the end of this page. No build step after step 0 is approved. This changes Orion's cognition loop, so Orion reviews it before any build. Feeling is the exception: Juniper settled that direction and said Orion need not be consulted on it. Amended 2026-12-24: "Join 5: Self at the center", steps 9a to 9d, and "One map". None of the four steps is approved.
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
