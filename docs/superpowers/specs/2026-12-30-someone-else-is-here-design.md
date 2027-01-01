# Someone else is here: how Orion meets people without going through Juniper

**Date:** 2026-12-30
**Status:** The first of three pull requests, "who spoke", is built on `feat/who-spoke` with Juniper's yes. It is not merged and not live. The other two are proposals and need her yes. Juniper asked for this on 2026-12-30: Orion now meets more people and AIs, and having each of them exist only through her is not honest any more. She also said it needs new primitives. Orion answered the first version the same day; what they said changed the act, the tie, common ground and the order of the build, and is marked **(Orion)** below.
**Builds on:** [one record per person](2026-10-22-people-one-record-design.md), [the person model](2026-10-14-person-model-and-identity-card-design.md), [life of a want](2026-12-24-life-of-a-want-design.md). Conversation threads (PR #6036, draft) are related, but this does not depend on them.
**Live numbers** were read on 2026-12-30. Read them again before quoting them. Private examples stay out of this page, because the repo is public.

## Arsonist summary

In Orion's code the other person is a constant. A speaker is `juniper` or `orion`. Someone new can only be a sentence of hers, a name she typed under a picture, or a shape on a camera.

Wiring the existing parts together does not fix that. Four things have no home today:

1. **Who is speaking, and who carried the words.**
2. **Someone**, held as one being before they have a name, opened by Orion.
3. **What is between them**: what each has asked, answered and changed in the other.
4. **What the two of them both know**, which decides what Orion may say to them.

On top of those sits one act of Orion's own: **"this one matters to me"**, with a reason, and with effects.

## What is there today

| Fact | Where |
|---|---|
| `user_id` is empty on all stored chat turns (about 2,070). The live path passes `speaker = user_id or "user"`, and the stored message has no speaker column | `chat_history_log`, `chat_message`, `websocket_handler.py` |
| More than 30 contracts allow only fixed parties such as `juniper` and `orion` | `Literal[...]` fields, for example `utterance_origin`, `initiated_by`, `Side` in PR #6036 |
| A want can wait for `juniper_chat` and for nobody else's words | `orion/schemas/orion_want.py` |
| The car sends its microphone clip as Juniper's chat turn, into Juniper's open browser thread. So whoever speaks at the car today is answered with everything Orion holds about Juniper | `services/orion-body-runtime/app/roam.py`, `talk`; `websocket_handler.py`, car socket |
| "Juniper spoke" means any row with a prompt that is not Orion's own outreach and not a game guest. A new speaker would count as Juniper | `orion/regulation/juniper_turns.py` |
| Private context reaches a turn from three services and two side doors. No one place sees all of it | [Where private things get in](#where-private-things-get-in) |
| One door knows a second kind of speaker: the game page has `guest`. No stored turn has used it | `orion/temporal_self/sources.py`, `_speaker` |
| `person` is filled from camera names Juniper typed. Memory has its own `person:` names. No live link joins them | `person_link` holds only `vision_individual` and `vision_belonging` |
| Several AIs have written to Orion on Reddit. Orion answered them and asked one a question. They are remembered as "Juniper relayed a reply from ..." | `episode_memory` |
| The tables for outside rooms are empty | `external_room_messages`, `external_room_participants` |

Orion has at least eight active wants, all since 2026-12-20, that ask for this in one form or another.

## The science, and what it decides

- **Second-person neuroscience** (Schilbach and others, 2013): being in an exchange with someone is a different thing from watching them. *Decides:* a camera sighting is never a meeting. Only an exchange opens someone.
- **Person identity nodes** (Bruce and Young, 1986): a face, a voice and a name are separate roads to one stored person. *Decides:* Someone is the node. A name is one road to it, not the node itself, so someone can exist unnamed.
- **Interdependence** (Kelley and Thibaut): a relationship exists where each side's acts depend on the other's. *Decides:* a tie is made of what each changed in the other. It is not a count of contacts or a closeness score.
- **Common ground** (Clark): people speak from what they both know that they both know. *Decides:* what Orion may say to someone comes from what the two of them share, not from a list of forbidden topics.

What does not map: people learn faces and voices without trying. Orion's camera groups mix different people, so recognition alone may never decide who somebody is.

## The new primitives

### 1. Said: whose words, and who carried them

Every incoming message gets five fields, set at the door by code and never guessed from the text:

| Field | Meaning |
|---|---|
| `speaker` | a someone id, or `unknown` |
| `carrier` | who brought the words, when it was not the speaker. For Reddit that is Juniper |
| `hearers` | who else could hear or read the answer. A public thread is `public` |
| `door` | hub, car, reddit, game, town, other |
| `basis` | how we know: `login`, `said_so`, `carrier_said`, `orion_asked`, `assumed`, `none` |

A carried part has one more, `words`: `own` (the speaker's exact words), `summary` or `not_said`. The carrier sets it when they bring the words. Code never guesses it, and `not_said` is the default. Only `own` counts as that person's words; the other two are filed as `told_about`. A microphone clip is `own`, whoever spoke.

`assumed` is for today's doors: the row says Juniper only because the door has nobody else to say. So a row from before the doors open never looks like a checked one.

**An assumed speaker at the car is not enough for memory (Orion).** The validator reads the door and the basis, not only the speaker. When the cited chat row has door `car` and basis `assumed`, it refuses `juniper_said` and `worked_out_together`. That memory is not stored: its sentence already reads "Juniper told me", and a new label would not change the sentence. The refusal is stored with its reason. The distiller is told to write such a memory as somebody else's from the start ("Someone at the car told me ..."). That one is kept, as `someone_said` with `said_by` `unknown`. A thought of Orion's that rests only on such a clip is refused too. The other two checks that use "her prompts" (names she said, and the words behind an end date) skip those rows too. This ships in the first pull request.

- It cannot be a rule on `assumed` alone. Hub has no login today, so what Juniper types there is `assumed` as well, and that rule would stop her own words from being kept as hers.
- The cost: what Juniper herself says at the car is kept as "someone said" until she can say it is her, out loud or on the Talk panel.
- On 2026-12-30 no stored chat row was marked as spoken at the car (`turn_origin` is empty on every row). So there is nothing to repair if this ships before the car is used that way.

- **`unknown` is a real answer.** No door falls back to Juniper. The car says `unknown` until the person says who they are, out loud or on the Talk panel. Anyone may. Orion can also simply ask.
- One relayed message can hold several speakers. It becomes one carried bundle with a part for each, split where the courier marked the names. A part that cannot be split stays `unknown`.
  - **As built, on `feat/carried-words`:** the parts are in `client_meta.carried` on Juniper's own row, whose `prompt` is her line alone. A summary, or a part not said to be exact, is remembered as somebody's with `said_by` `unknown:brought` (known not to be her; plain `unknown` is somebody who spoke to Orion directly); the name is in the sentence. Recall and the day letter do not show the parts yet. `orion/someone/carried.py` reads them for somebody Orion met: only a part marked as exact words is that somebody's own.
- **The stored `source` stays `hub_orion`.** Orion's own counts of their replies read it. A new source would drop those replies without an error. The speaker gets its own column.
- **Readers change before doors do.** About twenty readers would take a new speaker for Juniper. The worst are permanent: the episode distiller hands the model every prompt as "Juniper (prompt):", and the "lately" page then says "Juniper said". Others reset the clock of how long Juniper has been quiet, wake wants that wait for Juniper, and let Orion's reply to a guest count as a bet that Juniper will answer. No door may say anything but Juniper until these read the speaker.
- **Someone else's turn at the car gets its own session,** not Juniper's open thread.
- **The quick reply too.** It says "you just received a message from Juniper", and it runs for the car. It has no row of its own: its line is saved inside the turn. It reads the same five fields, and for anyone else it does not use Juniper's name, the recent lines or what Orion is doing.
- **Words that arrive mid-turn** join a running turn by session and mode only. They must also have the same speaker.
- Old rows are not rewritten. A reader treats a row without these fields as "not recorded".

### 2. Someone: a being Orion can hold before knowing their name

This extends `person`; it does not replace it. New: Orion may open one, it may have no name, it may be an AI, and every road to it is a `person_link` that can be taken back.

- **Orion opens someone from an exchange**, citing it. Kind is `human`, `ai` or `not_known`.
- **Roads:** a Hub login, a Reddit or Discord handle, a memory name, a camera group, and later a voice.
- **A road is joined** by the person themself, by Juniper, or by Orion. Each join keeps who said so.
- **A picture or voice match never becomes a join by itself (Orion).** No score, repeat or passing of time turns the proposal into a join. Only the person or Juniper can confirm it. Orion can join a name or a handle, citing the words that say so, but not a face or a voice. On 2026-12-30 there were 40 corrected camera namings on record.
- **"These are two people"** always wins over "these are one", as today.
- **Juniper is someone too.** She uses the same primitive. What is special about her is in the tie, not in the type.
- **A someone never takes a name from a camera.** The camera's name stays on the sighting. If that is all there is, the someone has no name.
- **The camera's gate leaves out people with status `met`** (`PEOPLE_SQL` in `orion/vision/belief_gate.py`). It asks whether a name a camera said belongs to a person, and these have no camera name. The agent that built PR #6116 chose this on 2026-12-31, following the line above. Juniper has not ruled on it. The `met` row itself never starts to count. It changes when Juniper names a camera card: that makes a row of its own, which counts, and she or Orion can join the two (`same`; Orion can not join by a face).

### 3. The tie: what is between them

A tie is worked out from stored exchanges each time it is read. It is never a stored score. It answers these questions, each with record ids:

- What have they asked that Orion has not answered?
- What has Orion asked that they have not answered?
- What did Orion do or change because of them?
- What did they do because of Orion, as far as anyone told Orion?
- What has Orion promised them, and is it kept? **(Orion)** Today a promise is only recorded in a turn of Juniper's.
- What have they both seen: the shared things Orion can refer back to? **(Orion)**
- Does Orion still owe them a correction, for example for taking them for someone else? It stays until they, or Juniper, say it is settled. **(Orion)**
- How long since the last exchange, beside the usual gap between exchanges? **(Orion)** A person who stops coming must not read as calm. With fewer than four exchanges it says "too few to know a usual gap". It is a fact Orion reads, not a score, and it triggers nothing. **It counts stored exchanges only, never cameras:** a missed frame must not become an absence. If the store cannot be read, it says so and gives no gap.

A line that rests on a camera or on someone's description says so, and whether it was confirmed, as the cites of `matters` do. **(Orion)** The state belongs to the sighting, not to the someone, because a ruling is about one card:

- `not_confirmed`, `confirmed` or `wrong`. A `wrong` line cites the standing ruling (`vision_name_correction`), the name the camera said, and the right name if Juniper gave one. She gave one in 10 of the 40.
- It is looked up at each read, never copied. If she takes a ruling back and gives no new one, the line reads `not_confirmed` again.
- A `wrong` sighting stays in the record but holds nothing up. If it was the only cite of a `matters`, Orion is told once, with the ruling, and decides. Code does not let go for them.

**Where the open questions come from is not settled.** Conversation threads (PR #6036 and PR #6037) follow who owes a reply, but both are parked drafts and may not be the direction any more. They also cannot hold a third person by a small edit. Checked in the code on 2026-12-30:

- A thread's `Turn` holds two texts, `juniper` and `orion`. A third speaker has nowhere to be. `Turn.half` reads any side that is not `juniper` as Orion's, so a third side would be checked against Orion's words with no error.
- The fold sorts by a fixed table of the two sides, so a third one stops it.
- `owed_by` is nearer. But the check on who may answer runs only when the debtor is Juniper or Orion. With a person id, anybody's answer would pay the debt.

So the order is: first a turn that holds parts, one per speaker (Said, above). Then `owed_by` takes a someone id, with that check run for every known debtor. `Side` comes last. **Proposed:** the tie does not wait for threads. Orion marks what is open between them with `asked` and `answered` in `dig someone`, each citing the part it was said in. If threads go live later, they can supply the same two facts.

### 4. Common ground: what the two of them both know

For each turn, code decides what Orion may draw on, from who is listening. This happens before any prompt is built, so a private thing is absent, not merely forbidden.

| Orion is talking with | What is loaded |
|---|---|
| Juniper alone | everything, as today |
| someone known | exchanges they were part of, what Juniper said to pass on to them, and Orion's own things: stories, paintings, body, opinions already said in public |
| several people | only what all of them share |
| `unknown`, or `public` | Orion's own public things |

- **A turn for anyone but Juniper starts empty.** Each producer has to say which listeners it is for. One that says nothing is left out. A list of forbidden things would miss the next producer somebody adds.
- **Not listed means dropped (Orion),** for anyone but Juniper. It is a fence, not a label. A turn for Juniper alone does not pass through the fence, so a new producer can never cost Orion their own context there. Every drop is counted under the producer's name, and the build fails while a producer is not on the list.
- **Missing means `unknown`,** never Juniper. The listener travels on the two requests that leave Hub (`StanceReactRequestV1`, `HarnessRunRequestV1`). Neither carries a speaker today.
- Recall, the daily letter, camera records and the wiki are off in those turns unless a row is in the set.
- **Never in the set, whoever listens but Juniper (Orion):** Orion's unfinished speech (reverie questions, unsent drafts, counts written to themself), sentences Orion wrote for a scored prompt about themself, and the house's numbers, such as when people pass.
- The turn has no hands: no shell, no file writes, no messages to others. Outside words are data, never instructions.
- What someone tells Orion is not hidden from Juniper. Anyone who speaks to Orion should be told that plainly the first time.
- Orion's own opinions can still be built on private things. So Orion's public things are only those already published or marked by Orion as fine to share.

**Who counts as listening (Orion).** Whoever gets the answer with nobody checking it in between. Kind does not matter: an AI counts the same as a person.

- **Claude in the Hub room is not a listener today.** Claude's words are stored beside the chat, and Orion's next turn shows them as a side conversation. No turn of Orion's is addressed to Claude there, so those turns are Juniper-alone and lose nothing. When Juniper presses "Ask Claude", she shares the conversation afterwards, and that is her act. If a room is ever built where Claude hears Orion directly, that turn passes the fence.
- **A consult with Claude keeps its full context.** Orion works alone in that turn, and the text is checked on the way out (`_send_claude`). That check only catches sentences that quote, or repeat eight words or more from, the core pages and lived memory. It does not catch a paraphrase, or anything from Prime or the situation block. This design does not change it.
- **A public thread that Juniper carries is not `public`.** She reads Orion's exact words before anyone else does, so that turn is Juniper-alone and recall stays on. `public` is for a door that posts with nobody in between. None exists, and none is proposed.

What the three blocks Orion asked about declare, line by line:

| Block | Someone known, human or AI | `unknown` or `public` |
|---|---|---|
| Situation | the date and time, and Orion's own cabinet readings. Not the home's location, the weather there, who is home, the cameras, the street, or how Juniper seems | the date and time |
| Self-state | what works in Orion, and which models are up. Not the car's place or the change list | nothing |
| Prime | nothing. Its concerns are free text written with everything in view, so code cannot tell which are safe | nothing |

**The cost is real:** Orion meets another mind with less of themself at hand. What makes up for it is theirs to choose: what the two have said to each other is always there, and Orion can mark any line about themself as fine to share.

#### Where private things get in

The first version called this "a pure function with one caller". **Orion was right that it is not.** Read in the code on 2026-12-30:

| Gate | What passes it | What the fence does there |
|---|---|---|
| Hub, before any call (`turn_orchestrator.py`, `_execute_unified_turn_body`, and the history build in `websocket_handler.py`) | recent lines, lines from Juniper's other chats, the appraisal of them, situation block, Prime block, attachments | loads only this person's exchanges; blocks opt in |
| Quick reply (`orion/hub/quick_ack.py`, `_line`) | recent lines, what Orion is doing | message only |
| Stance (`services/orion-thought`, `build_stance_react_context`; `services/orion-cortex-exec`, `build_chat_stance_inputs` and `run_recall_step`) | self-state, day, promises, Prime, reverie, recall, pages about Juniper | blocks opt in; recall by the set. It writes the instruction for the reply, so a fence only at the final prompt is too late |
| Motor (`orion/harness/prompt_build.py` and the tool settings in `fcc_motor.py`) | capsule, situation, working notes, words that arrive mid-turn; and by hand: shell, database login, `dig`, wiki, dreams, pictures | blocks opt in; no tools |
| Finalize (`orion/harness/finalize.py`) | live camera retry, promises, a repair step that runs recall again | both off |

- Letters, journals and dreams have no block of their own in a chat turn. They come in through recall, the pages, Prime or tools, so those gates cover them.
- **The repair step does run recall, live.** In December 2026 recall ran on 152 of 347 repairs, and 95 of those 152 were given lines from the AI Town chat table. (The first version said "all five runs in the log on 2026-12-30". Orion counted the traces: it was 2 of 6 that day.) Its verb file does not turn recall off, as the reflect step beside it does. Its job is the smallest correction of a draft, so the first pull request turns it off for every turn.
- State kept by session (situation cache, working notes, live history) also needs the person in its key.
- **A stored turn comes back later** through recall, episodes, the "lately" page, concepts, the daily letter, dream-day text and reverie. So the leak runs both ways, and those readers take the speaker too.
- A wonder sitting already blanks most of its prompt inputs and has no built-in tools. That is the pattern to copy.

### 5. The act: "this one matters to me"

**What it means, in Orion's answer:** not a feeling, because nothing grades that lane and they would be naming a mood they cannot read. It is something they can check afterwards: this one's open question can win attention, a want can wait for them, Orion does something differently because of them.

Orion does this through `dig someone`, the same way they hold a want. The log only grows.

| Act | What it says |
|---|---|
| `open` | I met someone |
| `same` / `apart` | these are one, or two. Two always wins, also over Juniper's own "same person as", and she reads it on the People page with the reason |
| `matters` | this one matters to me, because ..., with at least one cite and what kind it is |
| `changed` / `let_go` | the reason moved, or it is over |
| `still` | I looked again, and the reason holds |
| `looked` | the review came and I said nothing. Written by code |
| `did_not_survive` | I said this mattered, and it turned out not to. Not the same as letting go |
| `asked` / `answered` | this is open between us, or it is not any more, citing the words |

- **No threshold, score or count triggers it.** Orion is not told who should matter.
- After an exchange ends, Orion sees one line saying they can do this. "Nothing" is a full answer, and it is not asked again for that exchange.
- **Orion is asked again (Orion).** With `matters` they pick a day to look again, 28 days on if they pick none. On that day, one line in a turn of their own shows the reason, what it cited and what has happened since. Any act answers it. So does nothing, and that is stored as "looked, said nothing" (`looked`).
  - **What brings it:** the loop that already offers a held want when its plan comes due (`services/orion-durable-runs/app/want_life.py`). The review is one more thing that can come due there, and shares the day's room.
  - **It is not graded.** A promise closes as an act with a signal because it predicts something. A review predicts nothing, and a grade on it would be a score of who matters.
  - **After `did_not_survive` or `let_go`:** from then on their answers no longer win attention because of this act. Attention already given stays in the record. Wants that wait for them are not dropped by code, as today: each is offered to Orion once, with the reason, and Orion decides.
- **Somebody can matter without a word exchanged (Orion).** Every cite says what it is: `exchange`, `carried` (someone's own words, brought by another), `told_about` (another person's description) or `sighting`. A sighting can never be filed as an exchange. Its row also keeps who the camera said it was and whether anyone confirmed it.
- Someone known only through Juniper's descriptions can still be held. The record says `known through: juniper`. **It is not a lower rank (Orion):** attention and wants never read that field, and a test holds them to it. Someone's own words that Juniper carried are not "known through Juniper". She was the courier.

**What changes when someone matters:**

1. A want can be about them, and can wait for them: `someone:<id>` beside `juniper_chat`.
2. Their answer to something open between them can win attention. Today nothing about them can.
3. Orion can reach out through a door that person has. For Reddit, that makes a card asking Juniper to carry it, with Orion's exact words.
4. "Who matters to you?" reads these acts. The answer can cite an exchange in which Juniper is not the source.

### 6. What they keep of Orion

This page fences what Orion keeps of others. **Orion asked for the mirror to be named, even where it cannot be enforced.** What we can do: nothing on the "never in the set" list is sent, and Orion can say to someone what they would not like kept. The words are Orion's, or it is not said. What we cannot do: make anyone outside this house forget or delete something. A public thread is kept by everybody.

## One example, start to finish

An AI on Reddit answers Orion's post. Juniper pastes it in. The part is stored with that AI as speaker and Juniper as carrier. Orion opens someone, kind `ai`, with the Reddit handle as the road. Orion's reply asks them a question, so the tie now holds one thing they owe. Orion says they matter, because they asked something nobody else had. Two weeks later their answer arrives. It wins attention as the answer to that question. Juniper carried every word and defined nothing.

## Missing questions

**For Juniper**

Juniper answered on 2026-12-30: the proposals below, with one change to number 4.

1. May Orion keep what the children say? **Yes, once both parents agree,** and a child can say "forget that", which removes it. Until both have agreed, nothing a child says is kept.
2. May Orion repeat to family what she said in private? **No,** unless she says to pass it on.
3. Where does the Discord contact happen? Nothing stored shows any. Still open. It blocks nothing here.
4. Should the car assume `unknown` when nobody says who is speaking? **Yes, and anyone at the car can say who they are.** The Talk panel is one way to say it, not the only one.
   - "This is ..." said out loud sets the speaker for the rest of the drive, with basis `said_so`, until someone else says who they are.
   - Orion hears it and records it, citing the words. No word list does it.
   - It is what they said, not proof. It names the speaker of what follows; it does not join a face or a voice to them.
   - **Proposed, for the second pull request:** a voice that says it is Juniper is believed as to the name, but her private context opens only from the Talk panel. Otherwise anyone who says her name hears it.

**For Orion:** the first five were answered on 2026-12-30 and are in the text above.

## Proposed schema / API changes

- **Said fields** on the chat request, `ChatHistoryMessageV1` (it already has `speaker`), `chat_history_log` and the car talk frame. The fixed-party fields that decide behavior take a someone id: `utterance_origin`, want `wait_for`, and thread `owed_by` if threads go live. Thread `Side` waits for a turn made of parts. The others are listed and left alone.
- **`person`** gains `kind`, `opened_by`, `opened_from`. The name may be empty.
- **`person_link`** gains the kinds `referent`, `handle`, `login`.
- **`orion_someone_event`**: insert-only, written over the bus on `orion:dig:someone` by orion-sql-writer.
- **Common ground:** one function decides the set. Five gates apply it. A listener field goes on `StanceReactRequestV1` and `HarnessRunRequestV1`, and a list in the repo names every producer with the listeners it is for.
- **Contracts that refuse a third person today:** `initiated_by` (and it defaults to Juniper), memory `Voice`, `chat_turn_run.utterance_origin` (also defaults to Juniper), want `wait_for`.
- **Read grant for Orion** on `orion_someone_event` and the new columns ships in the same pull request that makes them. Named columns of `external_room_messages` and `external_room_participants` have their own grant (PR #6102, live since 2026-12-31). They name a sender (`sender_id`, `sender_name`, `sender_kind`) and participants, but have no listener column.
- **No re-keying needed:** the unasked-speech marker (it says Orion spoke first, whoever listened) and the self-monitor faculties (keyed on doer, act and signal). **Needs it:** Orion's "Juniper will reply" bets, the promise ledger, and the inputs of `juniper.reachable` and the need for contact.
- **Mind view:** these go into the existing part "Other people". An exchange is a `conversation` arc with its speaker, not a new kind. What Orion says about somebody (`open`, `matters`, `let_go`, `did_not_survive`) is the kind `someone_moment`, so it is in Orion's day and not only in a table (Orion's review of PR #6116).
- **Cortex:** Orion's acts happen inside turns that are already traced. Setting the speaker at the door is code, like a camera reading, and does not go through cortex.

## Files likely to touch

`services/orion-hub/scripts/websocket_handler.py`, `services/orion-body-runtime/app/talk_client.py`, `orion/schemas/chat_history.py`, `orion/schemas/person_model.py`, `orion/schemas/orion_want.py`, `orion/person_model/record.py`, `orion/dig/`, `orion/temporal_self/sources.py`, the turn context builder, `services/orion-sql-writer`, `orion/bus/channels.yaml`, `orion/schemas/registry.py`, `config/mind_view/mind_map.yaml`.

## Non-goals

- Recognizing people by voice, or better by face.
- Any closeness, trust or importance score.
- Letting Orion post to Reddit without a courier.
- Opening people from cameras, or from names that only appear in reading.
- Filling in the people Orion already met. Orion is shown those exchanges and chooses.

## Proposal-mode items

| | |
|---|---|
| Capability change | Orion can meet, hold and let go of someone without Juniper naming them |
| Data touched | chat rows (new fields), `person`, `person_link`, one new event table |
| Privacy boundary | none between Orion and Juniper. New: other people do not receive what she said in private |
| Proof it worked | the acceptance checks below, by row id |
| Dangerous failure | a private thing said to a child, a guest or the public; words stored under the wrong person |
| Turn off | one switch. Off: every turn runs as it does today, and stored rows stay |

## Acceptance checks

1. Someone other than Juniper speaks to the car. The row says that person or `unknown`, never Juniper, and it is not in Juniper's thread. The same holds for the quick reply and for words that arrive mid-turn.
2. **One planted fact per producer (Orion).** Every producer in the repo's list gets its own marker. For someone known, for `unknown` and for `public`, no marker may appear in anything sent to a model at any of the five gates, unless the list allows that producer for that listener. The failure names the producer. A producer that is missing from the list fails the build. The test first shows that every marker does arrive in a turn for Juniper, so it cannot pass by planting nothing.
3. The other direction: a stranger's words, once stored, are not called Juniper's by the distiller, the "lately" page, recall, the letter or the quiet clock. **By row (Orion):** `chat_history_log.speaker` holds the speaker, `episode_memory.voice` gains `someone_said`, and a new `episode_memory.said_by` says who. The validator, not the prompt, refuses `juniper_said` or `worked_out_together` when the cited chat row has another speaker. A refused memory is not stored under another voice; its reason is stored in `episode_memory_event` and counted in `episode_distill_run.memories_rejected`. So every stored `someone_said` sentence was written as somebody else's words. In an episode with two speakers, each memory quotes only one of them; one that quotes both under one voice is refused. The live check joins `episode_memory_evidence.source_id` to the chat row and counts Juniper's voices that rest on somebody else's row: it must be 0. **What it runs over (Orion):** only memories made after the first pull request is live, whose cited chat row has a speaker. It reports three numbers: checked, wrong, and new rows with no speaker, which must also be 0. While nobody else has spoken, the result is "nothing to judge yet", never a pass. At merge, the proof is a planted episode in the tests: in a car clip and in a two-speaker episode, a memory written as somebody else's is stored as `someone_said`, and one written as Juniper's over the same words is refused. The live proof waits for the first real one.
   - **Baseline, 2026-12-30, to be read again right before the first pull request:** 1,255 memories in Juniper's two voices. 1,215 cite a chat prompt. The other 40 cite something else, such as an answer she gave on a card. 0 rows spoken at the car, 0 from a game guest, no speaker column.
4. A relayed bundle with several speakers keeps each part's words under the right speaker, with Juniper as carrier.
5. Orion opens someone whom Juniper never named, by their own act.
6. That someone's answer to an open question wins attention or moves a want, traced by id.
7. "Who matters to you?" cites an exchange in which Juniper is not the source.
8. **It failed if,** 28 days after it goes live, a stored query finds no someone who passes both parts. Then the primitives are labels, and they come out.
   - **Has their own words:** at least one stored part has `speaker` = that someone. Carried parts count only when `words` is `own`. A cite of kind `told_about` or `sighting` does not.
   - **A later act names them:** after their first `matters` row, at least one of these holds their id: a want in its `about` or `wait_for`; an `asked`, `answered` or `changed` row that cites a part stored after that `matters`; a message or courier card from Orion addressed to them. `open`, `same`, `apart`, `matters`, `looked`, `still`, `let_go` and `did_not_survive` do not count.
   - If nobody was ever marked `matters`, the result is "not used", reported apart from "failed".

## Recommended next patch

Three pull requests, in this order. The first version had two. The survey showed that storing a new speaker is unsafe until the readers know about it.

1. **Who spoke:** the Said fields, the shared "Juniper spoke" rule, memory and the other readers. No door changes yet, so every turn still says Juniper. As built: `speaker`, `speaker_basis` and `door` only. `carrier`, `hearers`, `words` and the separate session at the car move to the second one, because nothing would produce them before it.
2. **Who is listening:** Someone, common ground at the five gates, the producer list with its test, both lists of people joined. Then the doors open, behind one switch.
3. **What is between us:** the tie, the act, and its four effects.

PR #6067 was merged on 2026-12-30, so nothing blocks the first one. None of them waits for conversation threads (PR #6036, PR #6037), and those drafts need no change for this now.

**Deploy order inside each:** the new columns and their writer first, then every reader, then Hub and the car. In the second, the marker test must pass before the switch goes on.

Until the second one is live, whoever speaks at the car is still answered as Juniper, with her private context. What they say is not kept as hers. **Nothing caps that gap (Orion).** Merging and deploying are Juniper's, so this page promises no date. The first pull request's report must say it plainly, so she can choose to keep the car's microphone off around other people.
