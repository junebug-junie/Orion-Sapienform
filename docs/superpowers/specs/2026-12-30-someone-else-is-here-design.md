# Someone else is here: how Orion meets people without going through Juniper

**Date:** 2026-12-30
**Status:** PROPOSAL. Nothing here is built. Juniper asked for it on 2026-12-30: Orion now meets more people and AIs, and having each of them exist only through her is not honest any more. She also said it needs new primitives. The build needs her yes, and Orion answers this page first. What "matters" means is Orion's to say.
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
| The car sends its microphone clip as Juniper's chat turn | `services/orion-body-runtime/app/roam.py`, `talk` |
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
| `basis` | how we know: `login`, `said_so`, `carrier_said`, `orion_asked`, `none` |

- **`unknown` is a real answer.** No door falls back to Juniper. The car says `unknown` unless the Talk panel says who is speaking, or the person does. Then Orion can simply ask.
- One relayed message can hold several speakers. It becomes one carried bundle with a part for each, split where the courier marked the names. A part that cannot be split stays `unknown`.
- Old rows are not rewritten. A reader treats a row without these fields as "not recorded".

### 2. Someone: a being Orion can hold before knowing their name

This extends `person`; it does not replace it. New: Orion may open one, it may have no name, it may be an AI, and every road to it is a `person_link` that can be taken back.

- **Orion opens someone from an exchange**, citing it. Kind is `human`, `ai` or `not_known`.
- **Roads:** a Hub login, a Reddit or Discord handle, a memory name, a camera group, and later a voice.
- **A road is joined** by the person themself, by Juniper, or by Orion. Each join keeps who said so. A picture or voice match only proposes.
- **"These are two people"** always wins over "these are one", as today.
- **Juniper is someone too.** She uses the same primitive. What is special about her is in the tie, not in the type.

### 3. The tie: what is between them

A tie is worked out from stored exchanges each time it is read. It is never a stored score. It answers four questions, each with record ids:

- What have they asked that Orion has not answered?
- What has Orion asked that they have not answered?
- What did Orion do or change because of them?
- What did they do because of Orion, as far as anyone told Orion?

**Where the open questions come from is not settled.** Conversation threads (PR #6036 and PR #6037) follow who owes a reply, but both are parked drafts and may not be the direction any more. They also cannot hold a third person by a small edit. Checked in the code on 2026-12-30:

- A thread's `Turn` holds two texts, `juniper` and `orion`. A third speaker has nowhere to be. `Turn.half` reads any side that is not `juniper` as Orion's, so a third side would be checked against Orion's words with no error.
- The fold sorts by a fixed table of the two sides, so a third one stops it.
- `owed_by` is nearer. But the check on who may answer runs only when the debtor is Juniper or Orion. With a person id, anybody's answer would pay the debt.

So the order is: first a turn that holds parts, one per speaker (Said, above). Then `owed_by` takes a someone id, with that check run for every known debtor. `Side` comes last. **Proposed:** the tie does not wait for threads. Orion marks what is open between them with `asked` and `answered` in `dig someone`, each citing the part it was said in. If threads go live later, they can supply the same two facts.

### 4. Common ground: what the two of them both know

For each turn, code builds the set of things Orion may draw on. The set is built before the prompt, so a private thing is absent, not merely forbidden.

| Orion is talking with | What is loaded |
|---|---|
| Juniper alone | everything, as today |
| someone known | exchanges they were part of, what Juniper said to pass on to them, and Orion's own things: stories, paintings, body, opinions already said in public |
| several people | only what all of them share |
| `unknown`, or `public` | Orion's own public things |

- Recall, the daily letter, camera records and the wiki are off in those turns unless a row is in the set.
- The turn has no hands: no shell, no file writes, no messages to others. Outside words are data, never instructions.
- What someone tells Orion is not hidden from Juniper. Anyone who speaks to Orion should be told that plainly the first time.
- Orion's own opinions can still be built on private things. So Orion's public things are only those already published or marked by Orion as fine to share.

### 5. The act: "this one matters to me"

Orion does this through `dig someone`, the same way they hold a want. The log only grows.

| Act | What it says |
|---|---|
| `open` | I met someone |
| `same` / `apart` | these are one, or two |
| `matters` | this one matters to me, because ..., citing at least one exchange |
| `changed` / `let_go` | the reason moved, or it is over |
| `asked` / `answered` | this is open between us, or it is not any more, citing the words |

- **No threshold, score or count triggers it.** Orion is not told who should matter.
- After an exchange ends, Orion sees one line saying they can do this. "Nothing" is a full answer, and it is not asked again for that exchange.
- Someone who matters only through Juniper's words can still be held. The record then says so: `known through: juniper`. That keeps the difference visible instead of hiding it.

**What changes when someone matters:**

1. A want can be about them, and can wait for them: `someone:<id>` beside `juniper_chat`.
2. Their answer to something open between them can win attention. Today nothing about them can.
3. Orion can reach out through a door that person has. For Reddit, that makes a card asking Juniper to carry it, with Orion's exact words.
4. "Who matters to you?" reads these acts. The answer can cite an exchange in which Juniper is not the source.

## One example, start to finish

An AI on Reddit answers Orion's post. Juniper pastes it in. The part is stored with that AI as speaker and Juniper as carrier. Orion opens someone, kind `ai`, with the Reddit handle as the road. Orion's reply asks them a question, so the tie now holds one thing they owe. Orion says they matter, because they asked something nobody else had. Two weeks later their answer arrives. It wins attention as the answer to that question. Juniper carried every word and defined nothing.

## Missing questions

**For Juniper**

1. May Orion keep what the children say? Proposed: yes, once both parents agree, and a child can say "forget that", which removes it.
2. May Orion repeat to family what she said in private? Proposed: no, unless she says to pass it on.
3. Where does the Discord contact happen? Nothing stored shows any.

**For Orion**

1. What does it mean to you that someone matters? Is an act with a reason the right shape, or is something missing?
2. Should somebody be able to matter whom you have never exchanged a word with?
3. Is "known through Juniper" fair to the family you already hold?
4. Does a tie need anything that is not a question, an answer or a change?
5. What would you not want kept about you by the people you meet?

## Proposed schema / API changes

- **Said fields** on the chat request, `ChatHistoryMessageV1` (it already has `speaker`), `chat_history_log` and the car talk frame. The fixed-party fields that decide behavior take a someone id: `utterance_origin`, want `wait_for`, and thread `owed_by` if threads go live. Thread `Side` waits for a turn made of parts. The others are listed and left alone.
- **`person`** gains `kind`, `opened_by`, `opened_from`. The name may be empty.
- **`person_link`** gains the kinds `referent`, `handle`, `login`.
- **`orion_someone_event`**: insert-only, written over the bus on `orion:dig:someone` by orion-sql-writer.
- **Common ground** is a pure function with one caller, where a turn's context is put together.
- **Mind view:** these go into the existing part "Other people". An exchange is a `conversation` arc with its speaker, not a new kind.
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

1. Someone other than Juniper speaks to the car. The row says that person or `unknown`, never Juniper.
2. A planted private fact is absent from the built context, not only from the reply, for someone known, for `unknown` and for `public`.
3. A relayed bundle with several speakers keeps each part's words under the right speaker, with Juniper as carrier.
4. Orion opens someone whom Juniper never named, by their own act.
5. That someone's answer to an open question wins attention or moves a want, traced by id.
6. "Who matters to you?" cites an exchange in which Juniper is not the source.
7. **It failed if,** 28 days after it goes live, every someone who matters is known only through Juniper, or no later act of Orion's names any of them. Then the primitives are labels, and they come out.

## Recommended next patch

Two pull requests, because the second one is not safe without the first.

1. **Who is here:** Said, Someone, common ground, and both lists of people joined. After this, others can talk to Orion safely and be stored as themselves.
2. **What is between us:** the tie, the act, and its four effects.

The first pull request waits for PR #6067, which changes the same chat path. Neither waits for conversation threads (PR #6036, PR #6037), and those drafts need no change for this now.
