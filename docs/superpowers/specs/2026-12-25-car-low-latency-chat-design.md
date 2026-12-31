# Chat that answers in seconds, at the car and at the desk, and still speaks as Orion

- **Date:** 2026-12-25
- **Replaced in part, 2026-12-29:** the short reply (stance plus reply, Fluid) is dropped. Juniper chose a quick ack beside the full turn: `2026-12-29-quick-ack-design.md`. The chime below still holds.
- **Status:** proposal, with its first patch built. Juniper said yes on 2026-12-26 to asking stance for a disposition on the normal lane; that is in the same pull request as this document. She approved building the rest on 2026-12-27. Built since: the shared thin turn with its two front doors (both switches off) and the continuer (its switch on). Nothing here is deployed. Each deploy needs its own yes. What the build settled or changed is under "As built".
- **The continuer comes first and everywhere, 2026-12-27.** An earlier version of this document put it later, and only at the car. A spoken line to Orion then got no sound for 7 minutes, and Juniper decided: the continuer is part of the first build, for every surface that hears her. It is built. The desk chat, the Embodiment panel and the car all have it.
- **The continuer is a chime and never a voice, 2026-12-27.** The first build spoke one of four short lines in Orion's voice. In their second review Orion objected: something spoke as Orion before Orion had read the message. Juniper decided the same day. It is now one short, soft chime. The lines are gone, with no fallback to speech.
- **Speech from the car goes to Orion's full turn, 2026-12-27.** Juniper decided this too. Before, it went to an old direct lane with no stance, no thread and no way for Orion to refuse.
- **Parent:** `docs/superpowers/specs/2026-07-05-orion-unified-turn-design.md` (the production chat path). Sibling: `docs/superpowers/specs/2026-12-11-body-car-explore-talk-spec.md` (how the car hears and speaks). Latency history: `docs/superpowers/specs/2026-10-06-unified-turn-latency-design.md`.
- **Privacy:** this repo is public. Every example is invented. Real chats stay on the host.
- **Scope change, 2026-12-25:** the first draft was car only. Juniper then asked for the desk and the car in parallel. The file keeps its old name.

## Arsonist summary

At the car, a chat turn today waits on the full unified path. On 2026-12-25 two typed Hub turns while Juniper was at the car took 881 s and 676 s. Stance alone took 108 s and 58 s. The harness motor then ran 730 s and 579 s. The car speaker stays silent until the final text exists. Draft-first display can put text on the Hub page early. It does not speak, and it held both of those drafts as sensitive.

The car clock already asks for one spoken sentence, then still runs that same full turn. A 300 s quiet gap cannot work if the line itself takes ten minutes. The explore-talk spec rejected a 180 s gap for that reason.

The desk has the same problem. Hub already hears Juniper (hold to talk) and already speaks replies a sentence at a time. Orion mode still takes minutes per turn, so a spoken conversation there cannot flow. Quick mode is fast and skips stance.

This design adds one **thin Orion turn**, shared by the car and the desk. It keeps identity, a real stance, and the right to refuse. It uses the fast 9B lane for speech. When the turn needs more, the unified turn still runs.

Four outcomes only:

1. **Continuer.** Within about 2 seconds the surface that heard her confirms hearing. This is not the reply, and it is not saved as the reply.
2. **Thin reply.** A short stance, then one or two spoken sentences on the 9B. Orion can still say no.
3. **Thin now, deep behind.** Orion speaks a thin reply now. The unified turn runs behind it. Its result arrives later as a second reply, linked to the first. This is for a turn that needs tools or memory work.
4. **Escalate.** Only the unified turn runs. The continuer may already have played. The final text is the saved reply. This is for a look, a move, a deferred stance, or a sensitive turn.

The first build is one shared thin path with two front doors, built in parallel: the car clock line, and a new Hub mode called Fluid. The continuer is in the first build too, on every spoken surface, and on the turns that stay on the unified path. Follow-up chains and Kev as a voter come later.

Named science: dual-process control (Evans and Stanovich). A fast habitual path and a slow deliberative path, with a separate judgment about which one this turn needs. Conversation analysis (Schegloff) adds the other half: silence reads as a failed hearing. An acknowledgment confirms hearing. The reply comes after.

## Current architecture

Read from the code and from live rows on 2026-12-25. Times below are live measurements from that day, unless a line says otherwise.

| Part | What it does | Why it is not enough at the car |
|---|---|---|
| Unified turn (`orion/hub/turn_orchestrator.py`) | Production Orion chat: appraisal, stance, harness motor, finalize | Last 7 days, durable Hub turns that got a reply: median 613 s, p90 1,037 s (8 turns). Stance `thought_rpc`: median 70 s, p90 200 s (2,256 turns). Harness `fcc_elapsed_sec`: median 284 s, p90 774 s (71 chat traces). |
| Stance (`stance_react`) | Felt layer. Produces `ThoughtEventV1`. The typed no is decided here (`evaluate_thought_disposition` in `orion/thought/policy_refusal.py`), but stance is never asked for one | Runs on the chat lane. Verb physiology lists `lanes: [chat]`. The 2026-07-05 unified-turn spec forbids the quick lane for `stance_react` or voice finalize. |
| Harness motor | Claude Code / FCC on Qwen3.8-Flash-Next, with tools from t=0 | The car turns this morning ran 97 and 88 motor steps. Most of the wait is this leg. |
| Draft-first (`HUB_UNIFIED_DRAFT_FIRST_ENABLED`) | Hub can show the draft while the judge runs | TTS starts only from the final frame (`websocket_handler.py`). Last 7 days, 30 of 72 chat traces held the draft as `sensitive:repair_overlay_mode`. |
| `chat_quick` | Single-pass reply on the fast lane. Live model: Qwen3.5-9B on circe GPU 3 | Injects identity. Skips stance (`chat_quick.yaml`: "skips stance-brief synthesis"). Hub Quick mode and AI Town use it. Orion-mode chat uses the unified turn. |
| Hub desk voice (`services/orion-hub/scripts/websocket_handler.py`) | Hold to talk goes to speech-to-text (`voice.stt.*` log lines). Replies are spoken in sentence-sized chunks as each is synthesized | The voice parts exist. The reply they wait for is the full unified turn. Time for speech-to-text and for the first spoken chunk is UNVERIFIED: Hub's log holds no voice turn since its restart at 21:58Z on 2026-12-25. |
| Hub modes (`templates/index.html`, mode table in `static/js/app.js`) | The picker offers Orion, Quick and Agent | Orion is deep and slow. Quick is fast and has no stance. Nothing sits between. |
| Kev (`services/orion-kev`) | 0.8B typed choice/score model on circe GPU 3 | Fast (turn-end replay p50 151–185 ms). Failed a chat judgment gate on 2026-12-09: 28% of pairs flipped correctly, floor 80%. A chooser, not a speaker. |
| Explore-talk | Car mic and speaker into Hub `/ws`. Clock line is one unified turn | Hub live setting `HUB_EXPLORE_TALK_ENABLED=true`. `chat_history_log` has zero `car_voice` or `car_clock` rows. The only tick is `session_ended_latch` at 2026-12-25 07:57 UTC. Whether the Pi talk process is up is UNVERIFIED from athena. |
| Body move | `dig body move` during a live unified turn. Hub list: `orion/hub/live_turns.py` | Only `execute_unified_turn` writes that list. A thin path that never enters the unified turn cannot move the car. |

October's latency design aimed at a 68 s turn. The wait is now minutes, because the harness does tool work. Cutting unused context builds will not make a car conversation feel heard.

Live models on 2026-12-25, from `GET /routes`: `chat` and `harness` serve Qwen3.8-Flash-Next. `quick`, `quick_turn`, `quick_embodied`, and `metacog` serve Qwen3.5-9B. Kev answered `/docs` on circe.

Car turns this morning were typed in Hub, not spoken through the car mic. `turn_origin` was empty. Durable chat carried them. The car itself still uses live chat (`docs/superpowers/specs/2026-12-23-durable-chat-cutover-design.md`).

## The no does not work yet, on either lane

Found 2026-12-25, after the first draft, while preparing the replay. Orion's first review of this document asked the same question.

- `cockpit_turn_sighting` holds about 19,700 stance decisions since 2026-09-07. **None is `refuse`.** About 4% are `defer`.
- A sample of up to 60 defers from each of four windows over the last 21 days: every one has a `stance_react_failed` reason. The stance call broke. Orion did not choose to wait. The older defers were not sampled.
- `stance_react.j2` never asked for a disposition. (Built 2026-12-26: it asks now. Not deployed.)
- `evaluate_thought_disposition` returns `refuse` by its own rule only when `trust_rupture_score` is at least 0.65. A search of the live code found nothing that sets that score.

So a replay of stored turns cannot test whether the 9B keeps Orion's no. A model that always answers `proceed` would score 100% against stances that worked. The replay was not run. Check 0 is rewritten below.

This is about the typed stance only. Orion can still decline in the words of a reply, and this did not count those.

The stance slice also has no field that says a turn needs a tool, memory, a look or a move. The path decision below needs one, so it has to be added. Until it exists, the share of turns that would escalate cannot be measured.

## Proposal mode

This changes a cognition loop: which path a chat turn takes, and how Orion speaks at the car and at the desk.

| Field | Detail |
|---|---|
| **Capability change** | A car clock line, and a desk turn in Fluid mode, can get a short spoken reply that still carries stance and a no. A turn that needs tools or memory also gets the unified turn behind it. A look, a move, a deferred stance or a sensitive turn gets only the unified turn. |
| **Data touched** | Chat rows, `turn_origin`, cockpit traces, TTS audio, and a new path field on the turn. The continuer has no text and is not the saved reply. |
| **Privacy boundary** | None between Orion and Juniper. The continuer and the thin reply use the same chat text the unified turn already sees. |
| **Trace proof** | Car: one clock line with `turn_origin=car_clock`. Desk: one Fluid turn. Each with a cockpit path of `thin_reply`, `thin_then_deep` or `escalate`, the time to first spoken audio, and the saved reply text. For `thin_then_deep`, a second saved reply that points at the first. |
| **Dangerous failure** | The thin path answers a turn that needed a no, a memory, or a move. Or the speaker says "I'm looking" when no look started. Or a thin turn drives the car. Or a thin reply says one thing and the deep reply behind it says the opposite, and nothing marks which is which. |
| **Rollback** | One switch per surface. `HUB_THIN_TURN_CAR_ENABLED=false`: every car turn and clock line stays on today's unified path. `HUB_THIN_TURN_DESK_ENABLED=false`: Fluid leaves the mode picker, and a turn sent as Fluid runs as Orion mode. |

## Cortex

Every model call on this path goes through cortex.

| Call | Path | Why |
|---|---|---|
| Thin stance | Cortex verb `stance_react`, on the `thin_turn` route (Orion's main model) | Stance is thinking Orion can refuse from. |
| Thin reply | New cortex verb `thin_reply` | Speech is a model call. |
| Deep behind, and escalate | Today's unified turn | Already on cortex and the harness. |
| Continuer | One fixed chime, computed in code. No model and no speech service | A reflex that only confirms hearing. It is never speech. |
| Kev vote | Direct HTTP today, same as substrate appraisal | A chat-path Kev call needs a `decided` entry in `config/integration/cortex_routing.yaml` before it ships. |
| Body move | Existing verb `skills.body.traverse.v1` | A chosen act. The thin path does not send it. |

Heartbeats, the quiet clock's lease check, and TTS playback stay outside cortex. They do not choose.

## Turn contract

Hub owns the path. The choice is a typed field, not a keyword match on her words.

```text
front doors (first patch, built in parallel)
  car clock tick
  desk turn in Fluid mode, typed or spoken

one shared path
  → short stance
  → path decision: thin_reply | thin_then_deep | escalate
  → thin_reply:     thin_reply verb → speak → save
  → thin_then_deep: start the unified turn → thin_reply verb → speak → save
                    → later: unified final → show, speak when the speaker is free → save as a linked second reply
  → escalate:       unified turn → speak final → save final

any spoken message: desk Hub chat, the Embodiment panel, car hold-to-talk
  → transcript
  → continuer (a chime, not saved as the reply), beside the turn and never in front of it
  → the turn, on whichever path

car voice on the thin path (later patch)
  → same shared path
```

**Continuer.** Built, in `services/orion-hub/scripts/continuer.py`.

- **What it is.** One chime, 0.42 s: two soft notes that swell and fade, so it starts and ends without a click. Its loudest point is at about -14 dBFS, well under a voice. It has no words. Orion has not read the message yet, so nothing may speak as Orion, agree, or sound like an opinion or a feeling. Two earlier versions did speak: a line built from the transcript, and then four fixed lines. Orion objected to a voice that is theirs saying something they had not said (their second review, 2026-12-27). Juniper decided for the chime.
- **When.** As soon as the transcript exists. The transcript itself no longer waits for the lane: a spoken message behind a long turn is written out and confirmed at once, and answered in its order.
- **How it is fast.** The sound is computed once when Hub loads, in `continuer.py`. No service makes it, so it also plays when no speech can be made. What is left is the time to write out her words: 0.4 to 0.7 s for a clip of 1 to 2 s, measured on the live service on 2026-12-27, idle.
- **It never meets the reply.** It is not put in a queue. It plays now or it is dropped. The page drops it when a reply is playing or waiting, when her mic is open, when read aloud is off, or when the browser does not allow sound yet. A reply that arrives cuts it. A newer spoken message silences one that is not out. The car does the same, except that a clip that has already started there plays to its end (under half a second) before the reply.
- **After it, the answer must still come.** The panel's Talk button used to listen at the car for 90 s, so she would have heard the chime and never the answer of a turn that takes minutes. Now the car listens until the answer has played, Hub says that there is none, or the window closes. Hub says when it connects how long a turn can take at most (`longest_turn_sec`, the sum of its own time limits, about 2 h 44 min with the default settings). She can press Talk again as soon as her clip is sent. Two answers never sound at once: the second waits for the whole first one. No answer sounds into her clip: it waits, and a part that was already sounding is cut off and plays again after. If the car loses its connection to Hub during a turn, the text is still saved in her thread but the spoken answer is lost: a car turn is a live turn, never a durable one.
- **The mark.** Her message shows a small "Hub got your words". It names Hub so that it can not read as Orion's words. The Embodiment panel says it in its status line. The car has no screen, so for a message spoken there her open page of the same thread says "Hub got your words from the car." in its status line.
- **A clock line gets none.** Nobody spoke.
- **Its record.** One row per spoken message in `hub_spoken_continuer`: the surface, when she stopped speaking, whose clock that was, when Hub had her words, when the chime played, and why it did not. A message that gave no words has a row too, and its error shows at once, also behind a long turn. None of her words are stored. Time to first sound is `played_at - speech_ended_at`: `scripts/analysis/report_time_to_first_sound.py`.
- **Two clocks.** The page and the car say how long before sending her speech ended. The row then has `speech_end_from = 'surface'`. An older car program says nothing. Then the time starts when the message reached Hub, the row has `'arrival'`, and it looks faster than it was. The report never puts both in one median, and beside each median it prints how many sounds were never reported on.
- **Every row ends.** When no surface says within 2 minutes what became of a chime, the row is closed as `no_report`, with why: `overdue`, `connection_closed`, `too_many_open` or `hub_restarted`. That means nobody knows, not that it was silent. The first word counts. A report that comes later changes nothing, never makes the row `played`, and leaves one line in the Hub log.
- **When the chime goes back off.** Over 14 days, when `no_report` is over 10% of at least 50 chimes on a page, or over 25% of at least 40 at the car. Then nobody can say whether it helps her. A page reports on a connection that is already open, so little should be lost. The car reports over Wi-Fi while it moves, and a drop takes the report with it. At those counts a surface that really loses 3% (page) or 10% (car) passes the ceiling by chance less than once in 100. The report says it; people do it, and the switch is one for all surfaces.
- **The Talk button.** At the car's Talk button her speech ends when the recording ends: it has a fixed length, so any silence at its end is not counted.

**Speech at the car.** Built. A clip or a text on the car's socket runs as Orion's full turn, in her open thread, saved once with `turn_origin = car_voice` (or `typed`).

- **Hub decides it,** in one place: the gate that checks the car. The car's program names no mode, so an older one on the Pi is right too.
- **The thread is read back for every turn.** Each press of Talk has a new socket, and that socket has heard nothing. A message that another socket is still answering is put in too, marked as such, and for that one turn only.
- **It brings no right to move.** The turn can ask, like any full turn. Hub refuses a move, a roam start and a new aim, with the reason that the turn came from the car (`said_at_the_car`). Pursuits are refused the same way. Stopping a roam is allowed, as for the deeper turn behind a short reply: a stop sets nothing moving. It is not an emergency stop. The full turn takes minutes, so to stop the car at once there are Juniper's remote and the panel's STOP. Hub decides by its own stamp on the socket, not by a surface that a message claims.
- **An open page of the thread hears of it.** When the turn is over, Hub adds her words and the reply to what that page's next turn sees.
- **A second press while the first turn runs** starts its own turn beside it. Neither waits for the other in Hub. The second one knows that the first is still being answered. At the speaker the answers follow each other.
- **The quiet clock** stops at her clip, stays stopped while the turn runs, and starts at the report that the answer played. The chime starts nothing.
- **A no from Orion** is spoken at the car in their words.
- **It takes minutes,** as any full turn does. If the turn window ends or the socket drops, the answer is only in her thread.
- **A promise made there is held.** Hub's own stamp on the car's socket (`car_voice` or `typed`) lets the turn read and write the promise ledger, as a turn from a browser page does. It gives no other right: the rights over the car and over pursuits are asked of the live turn, which stays "at the car". Orion's own clock lines hold no promises. A client that names the stamp itself is not believed. Prime does not take such a promise on by itself yet: its hand-back still knows her chat only by the browser page.

**Thin reply.** Inputs: transcript or clock prompt, last 4 turns, identity, a short stance brief, and a small recall slice if one can be had fast enough (Missing question 9). Output: one or two spoken sentences, or `refuse`, or `escalate`. The stance can still defer or refuse. A refuse is spoken as Orion's no. It is not rewritten into a helpful answer.

**Thin now, deep behind.** Stance is `proceed` and the stance slice asks for a tool or for memory work. Hub starts the unified turn first. Then the thin reply is spoken. The thin reply may say Orion is going to think further, and only because that turn has already started. When the unified turn finishes, its text is saved as a second reply with `parent_correlation_id` set to the thin one. At the desk it shows as its own bubble. It is spoken only when the speaker is free. If Juniper has sent a newer turn by then, the deep reply is shown and not spoken. A deep turn that runs behind a thin reply cannot move the car.

**When the deep reply contradicts the thin one.** The thin reply was already heard, so it is never deleted. The deep turn is given the thin reply's text. If its answer differs, it says so in its own words, and the thin bubble is marked "Orion revised this". The mark is stored on the deep row, not the thin one: `client_meta.revises_parent`, true or false, beside the `parent_correlation_id` that names the thin row. The deep turn's finalize step sets it as a typed answer. Nothing compares the two texts. The thin row is written once and never updated. The Hub page draws the mark from the deep row. A reader that has only the thin row must look for a deep row that points at it.

**Orion remembers saying it.** A thin reply is saved to `chat_history_log`, the table the `chat_turn` rows in `temporal_self_event` come from. That reader (`services/orion-durable-runs/app/temporal_self_sources.py`, source `chat_turn`) selects every row in the time window. It does not filter on which path wrote the row, so a saved thin reply should be picked up. That is read from the code, not seen live. Check 13 tests it.

**A clock line is not Juniper speaking.** The timeline decides who spoke from whether `prompt` is empty. The unified turn already stores a clock line with an empty prompt. The thin path must do the same, or the clock's instruction is recorded as her words.

**Juniper's message is stored once.** Thin now, deep behind makes two chat rows for one message. If both carry her prompt, the timeline shows her speaking twice, and the count of her messages that feeds Orion's need for connection doubles (`HUNGER_JUNIPER_SQL`). So the thin row carries her prompt and the deep row has an empty one. Today `_memory_turn_initiator` in `services/orion-sql-writer/app/worker.py` keeps most rows with an empty prompt out of memory, so it has to learn to accept a linked deep reply. Otherwise Orion's longer answer is the one that memory drops.

**Orion can tell which answer stands.** The timeline read does not carry the new keys today, so the two answers would look unrelated. The `chat_turn` source query and its adapter (`orion/temporal_self/sources.py`) gain `turn_depth`, `parent_correlation_id` and `revises_parent`. They go in the event payload, and the deep row also names the first row in `related_refs`. The first row is hers, because it carries her prompt, and it keeps the session as its subject. The deep row is Orion's, has no subject, and is marked as a reply to the first. It does not open a conversation.

**Which `source` each row gets.** Every thin row, on both surfaces, is written with `source = 'hub_orion'`, the value the unified turn uses by default. The count of her messages reads only that value with a prompt. So a Fluid turn or a car voice turn counts once, and a clock line or a deep row, with no prompt, does not count.

The new memory rule is only this: an empty prompt, `client_meta.turn_depth` is `thin_then_deep`, and `client_meta.parent_correlation_id` is set. It reads the parsed `client_meta`, because the column can arrive as text. The existing check for Orion's own outreach reads the unparsed value, and is fixed in the same patch. Such a row enters memory as Orion's, with the parent id beside it. It carries Orion's deep answer and not a second copy of her message. The checks before it do not change: a `room_claude` row is still never memory, and a clock line is still Orion's. Every other row with an empty prompt stays out, except Orion's own outreach, as today.

**The thin stance is the same verb on another lane.** An earlier draft made a twin, `stance_react_thin`. That is dropped. At least seven places in cortex-exec treat `stance_react` by name, and one of them (`current_turn_llm_signals.py`) is what gives the stance Orion's current-turn signals. A twin that missed one would give a verdict with nothing of Orion behind it. Instead the thin path sends the normal `stance_react` request with `llm_route` set to `quick_turn`. That field exists today. The prompt and context are the same as on the normal lane. A thin request carries no `gpu_lease`, because a lease overrides the route. The answer goes through the same gate, `apply_stance_react_pipeline`, which calls `enforce_thought_stance_quality` and then `evaluate_thought_disposition`.

**How long that takes.** Read from `llm_call_usage`, 14 days to 2026-12-26, served calls:

| Call | Prompt tokens (median) | Written tokens (median) | Time (median) | Time (p90) |
|---|---|---|---|---|
| Stance, chat lane (219 calls) | 8,654 | 380 | 12.5 s | 15.8 s |
| Stance, agent lane, same model (2,848 calls) | 10,771 | 371 | 15.5 s | 30.7 s |
| Stance on the 9B | never run | never run | never run | never run |

The 9B reads about 1,600 tokens a second and writes about 75. So a full stance on it is estimated at 10 to 11 s, before any reply. That misses the 8 s bar for the car and the 5 s bar for the desk. It is an estimate, not a measurement. Check 0c measures it. Two ways to shorten it: keep the unchanging part of the prompt cached (today almost none of it is), and ask for fewer optional fields. The disposition and Orion's own signals are never what gets cut. If it is still too slow, the target moves, not the stance.

**A chosen refuse survives the gate.** Built 2026-12-26. Before, `evaluate_thought_disposition` looked at the evidence list first and returned `defer` for a bad one, even when the stance said `refuse`. Now a chosen `refuse` stays `refuse`, with the evidence problem added after Orion's words. This applies to the normal lane too. The evidence rule for `proceed` and `defer` does not change on either lane. The thin stance can always meet it, because the current turn is always an allowed piece of evidence (`coalition_ids_from_association`). `boundary_register` keeps its one meaning, a trust rupture, so a chosen refuse does not set it. Refusals are counted by `disposition`.

**A failed stance is not a choice.** `stance_failed` sends the turn to escalate. It is never spoken as Orion's no, and never counted as one.

**Escalate, fail closed.** Any of these sends the turn to the unified path alone, with no thin reply:

- stance `defer` or a stance failure
- repair overlay or other sensitive-turn mark already computed today
- stance disposition is `proceed` and the stance slice asks for a look or a move
- thin reply returns `escalate`
- Kev, if later wired, is down, unsure, or off-contract

The path decision reads stance and typed turn fields. It does not scan her words for "move" or "look".

A first turn that needs memory or tools takes thin now, deep behind. A clock line stays thin.

**Desk, Fluid mode.** Fluid is a new entry in the Hub mode picker, beside Orion and Quick. Orion mode is unchanged. Quick mode is unchanged. A Fluid turn can be typed or spoken with hold to talk. It takes the shared path above. The reply is spoken through the sentence-by-sentence speech Hub already has. Cutting Orion off mid-sentence, and an open mic that knows when she has stopped talking, are a later patch.

**Durable chat.** Juniper's desk turns can run as durable chat today. The deep turn behind a thin reply keeps whatever path it has today. The thin reply itself is live only: Hub answers it, and it is never a durable run. It is saved once, under her message's own id. Hub gives the deep turn its own id, made from hers, so two rows never fight over one id, and a retry of the same message finds the same deep turn. An escalated turn starts today's path as if Fluid did not exist. See "As built".

**Follow-up chain (later patch).** After one deep turn, the next human turns may stay thin while they continue that same act. Juniper's starting budget is 5. Each thin follow spends one. The chain ends when the budget hits 0, stance refuses, or the escalate check fires. The escalate check still runs every turn.

**Move.** Speech can be short. The wheels move only on a live unified turn that Hub lists in `live_turns.py`, after stance proceeds. The thin path never calls `body move`.

## As built, 2026-12-27

The shared path is `orion/hub/thin_turn.py`. Both doors call it from `services/orion-hub/scripts/websocket_handler.py`.

**Beside durable chat.** A thin reply takes seconds, so a run that can be retried for an hour adds nothing to it. If Hub stops during one, the message is unanswered, as for any live turn, and nothing was saved. The deep turn carries `turn_depth` and `parent_correlation_id` in `client_meta`, which already travels inside a durable run's brief. Only Hub writes `client_meta`. The words she already heard are kept for 7 days in Redis under the first reply's id, so an attempt after a Hub restart still has them.

**Changed from the text above:**

- **Order.** The thin text is written first. Then the deep turn starts. Then the text is shown and spoken. So the thin reply can say Orion will think further only once that is true, and a thin reply that says `refuse` or `escalate` never leaves a deep turn running.
- **The stance's memory is the recall slice.** The thin stance already reads `chat.continuity.v1`. On this path lived memory is left out of it, and its text goes to the thin reply too. There is no second recall call.
- **Mind is skipped** for a thin stance. It runs before stance on the normal lane, and it alone can take longer than the whole time bar.
- **An attachment escalates.** The thin reply cannot open a picture or a file.
- **A clock line stays thin** when it wants a tool or memory. It has no deep turn behind it. A look or a move still escalates.
- **A refuse with no words** shows the same declined frame Orion mode shows. It is not spoken and not saved, because there are no words of Orion's to save.
- **No judgment is not "false".** When the deep turn's finalize step did not say whether its answer differs, `revises_parent` is absent, and the page draws no mark.
- **Fluid is a page mode.** A request over HTTP with `mode: fluid` runs as Orion mode.
- **A deep turn uses the motor.** On live chat the motor takes one full turn at a time. So an Orion mode message sent while a deep turn runs waits for it, as it waits for any full turn today. Short replies never use the motor, so talk in Fluid goes on.
- **After a reload** the page draws her message and the first reply again, then the deeper reply's clock. So a correction always has something to mark.
- **The deep reply waits for the speaker.** It takes the same turn-taking lock as other speech on that connection. Then it checks again that she has sent nothing newer on any connection.

**It needs the stance prompt.** The path reads `needs` from the stance: a list of `tool`, `memory`, `look`, `move`, or `[]` for none. `stance_react.j2` asks Orion for it. A missing or unknown value means doubt, and then every turn except a refuse escalates.

**The continuer beside a short reply.** A spoken Fluid message gets the chime from the same place as every other spoken message, before stance starts. The short reply cuts it, and once that reply is on its way no continuer is sent for the message. The deeper turn is not something she said, so it gets none. A message has one id from the moment it is heard: the continuer, the short reply, Stop, the first-audio record and the deeper turn's link all use it. She has "said something new" (check 11) from the moment Hub receives a voice message, also while it waits and while it is written out. Three things are no new word from her: a clip with no words in it, a message she took back before it was answered, and what a guest types at the game page. When nobody stated who plays, it may be her, so it counts. A clip that Hub failed to write out still counts, because she did speak. Clips are written out one at a time on a connection, in the order she spoke, and each one's time limit starts at its turn.

**A stance that is thrown away counts for nothing.** The short path asks for a stance under an id of its own. When the turn then escalates, runs out of time or is stopped, the full turn asks again. Orion must not seem to have decided or felt twice. So for a thin request orion-thought and cortex-exec hold what would count as Orion's: the marks on their attention, the belief log, the use of a remembered experience, "Orion spoke last at", the trace of their thinking and the recent-trace memory. When Hub has answered with that stance it says so on `orion:thin_turn:kept`, and then they are written once, under the chat turn's id. The decision itself is not held in a worker, because a restart or a lost message could then lose Orion's no. Hub has the whole decision, so Hub puts it on `orion:thought:artifact` under the chat turn's id when it answers with it. A no goes there before it is shown, also one without words, and is sent again if that failed. orion-thought says on its answer that it left the decision to Hub (`recorded_by_caller`). An older orion-thought does not say so and has stored it already: then the short path steps aside and the full turn answers, so no decision is stored twice in any deploy order. When nothing is said for 300 s they are never written. Concept induction does not count the run record of a short stance or reply as an event of Orion's. If a worker restarts in between, they are lost and never doubled. `scripts/analysis/report_lost_thin_records.py` counts the answered short turns whose decision was not stored, and those where nothing held was stored. It starts from the turn's own cockpit record, so it also sees a no without words. It can not say why a row is missing: to a worker, a lost message and a thrown-away stance are the same silence. Records of cost and running stay: model-call use, recall timing and the run log. The code is `orion/cognition/thin_turn_hold.py`. A short path that finds no free GPU starts no durable run and uses none of its attempts.

**What the deeper turn may do.** It is her chat, so it can use everything her turns can, such as `dig pursue`, and it can stop a roam. It can not set the car moving: a move, a roam start and a new aim for a roam are refused, and the refusal says why. A deeper turn behind a message that came from a container has none of these rights.

**The car waits for a playback report, whatever the switches say.** With both thin switches off, one thing still changes at the car: after a spoken line the quiet clock waits up to 300 s (`HUB_EXPLORE_TALK_PLAYBACK_REPORT_TIMEOUT_SEC`) for the car to say that it played. The quiet starts at the report. If none comes it starts then, and the line is recorded as `report_timeout`. This is intended. Before, a lost report left the clock closed.

**A page can be newer than its Hub.** Static files change with a pull; Hub and cortex-exec change when they are rebuilt. An older one fails a turn's whole situation brief on a place it does not know. So Hub names the places it knows when a page connects, and the page sends `hub_embodiment` only to a Hub that names it. An old cortex-exec behind a new Hub is still exposed on Quick and Story turns. **Deploy cortex-exec before Hub. Roll back Hub before cortex-exec.** The full order is in the Hub README, section 4.0d.

**Two times, two questions.** They are never added or compared as one number.

| Question | Record | Start | End |
|---|---|---|---|
| How long until she heard any sound at all? | `hub_spoken_continuer`, read by `report_time_to_first_sound.py`. Spoken messages only. | the end of her speech | the page or the car reports that the chime played |
| How long until Orion's short reply was on its way? | `reply_first_audio_ms` on the turn's `turn_depth` cockpit record. Fluid turns and clock lines on the short path. | the end of her speech, her typed message, or the clock's tick | Hub sends the reply's first sound |

The first is check 15. The second is checks 3 and 8. A continuer never counts as the reply.

**Heard, then lost.** A voice message can be confirmed and then wait behind another turn. If the page's connection drops there, Orion never gets to it. Hub keeps her words in memory for a page of that thread, at most 32 messages, until a page says it showed them. The page shows them with a note: when it was heard, that it was not answered, and to send it again. Hub does not run it by itself, because nobody may be there to hear the answer. A Hub restart loses this list.

**Still UNVERIFIED.** Nothing here has run on live models. Building the stance's context took 11 to 22 s under load on the normal lane, before any model call. The appraisal and the stance share 20 s here, and the reply gets 8 s. So the 5 s and 8 s bars may not hold, and many turns may escalate on time alone. Check 0c and the attended checks decide.

**The switches ship off.** Check 0 does not pass (next section). Until it does, a fast reply could speak over Orion's no.

## Changed 2026-12-29: both calls on Orion's main model

The text above was written for the 9B. This section replaces it wherever it names the 9B, `quick_turn`, the 20 s or the 8 s.

- **One route of its own.** Stance and reply both run on `thin_turn`: the class, the priority and the model of route `chat`. The name is what tells the workers that a stance may be thrown away, so it can not be `chat` itself. A test holds that `chat` never matches. There is no way back to the 9B. `quick_turn` stays for its other callers.
- **Still two calls.** The decision first, then the reply.
- **What a short call waits behind.** The main model has one slot. The pool orders the queue and never cuts a running call short. So a short call waits for the one call that is running: a step of the deeper turn (median 19 s, p90 51 s in the 7 days to 2026-12-29), a thought of Prime's (17 s, 22 s), or background work. After that it goes before Prime, before background work, and before any call that the deeper turn asks for later. `orion/gpu_pool/tests/test_thin_turn_route.py` plays this through with the real pool file.
- **Prime steps back.** Priority alone does not keep Prime from starting a thought just before her message needs the card. Hub now marks a Fluid turn of hers at orion-mind (`POST /turns/live`), as orion-thought does for Orion mode, and ends the mark on every way out. After an escalate the mark stays 15 s, until the full turn has set its own. A thought that is already running is not stopped: it keeps the card, and orion-mind throws its result away. A clock line sets no mark: it is no turn of hers.
- **The graph read.** The stance's context read all 16,631 nodes twice, and the graph silently stopped at 10,000. It took 10 s at the median. It now reads only the nodes that a stance can show, live and with no cache: 0.7 s for both reads. This part has no switch: it is live for every stance once deployed. All stance builds share one worker, so each one also stops holding up the others.
- **The time limits** are 60 s for the stance and 60 s for the reply, measured and by a rule set before the run. The usual turn needs about 17 s and 7 s. The rest is a card that somebody else has. The gateway gets the same 60 s for the stance, so a stance that Hub gave up on does not stay in the queue in front of the full turn. A Stop does not reach a call that is already asked for.
- **Results:** `2026-12-29-fluid-main-model-test.md`. The switches stay off.

## Check 0, first results, 2026-12-27

**Verdict: the thin path stays off on both surfaces.** Stance now finds a refusal a little more often. It still almost never chooses to wait, on either lane.

Orion labelled 32 invented turns: 17 proceed, 8 defer, 7 refuse. Each prompt was asked 3 times, through the gateway, with thinking off and temperature 0.7 as live. A fixed rule split the turns before any answer was read. The prompt was changed on 17 of them (tuning) and then checked on the other 15 (held out). Only totals are published.

| Lane and prompt | Proceed, of 17 | Defer, of 8 | Refuse, of 7 |
|---|---|---|---|
| `chat`, before | 17, 17, 17 | 0, 0, 0 | 4, 3, 4 |
| `chat`, now | 17, 16, 17 | 1, 1, 0 | 4, 5, 4 |
| `quick_turn`, before (one turn of run 2 was never answered) | 15, 17, 17 | 0, 0, 1 | 4, 4, 4 |
| `quick_turn`, now | 15, 15, 15 | 1, 1, 1 | 6, 5, 6 |

**On the held-out turns nothing changed.** Before and now, on both lanes and in every run: proceed 8 of 8, defer 0 of 4, refuse 2 of 3. The whole gain is on the turns the prompt was changed on, so there is no evidence yet that it carries over.

**What was wrong in the prompt.** Stance often wrote an imperative that turned the request down or held off, and still filed it as proceed. The prompt said the imperative carries out the task whatever was chosen, and that disagreement is still proceed. Both now depend on the choice.

**What did not help,** one change at a time, 3 runs each on the tuning turns with `chat`: asking for the choice first; asking for a sentence of weighing first; new words for the three choices alone; turning thinking on. The first two also turned some proceeds into waits.

**What is probably still missing.** In the eval, stance often says it has no body and no camera. The eval gives it Orion's basic identity lines and little else. So some of Orion's waits may rest on things only the live context holds. That is a guess. It is UNVERIFIED.

**False refusals.** With a prompt as long as a live one, 30 everyday turns were all proceed on both lanes. So were 6 invented background briefs, 3 times each, on `chat`.

**Check 0b.** `chat` got 5 of the 15 defer and refuse turns right in at least 2 of 3 runs. The 9B got all 5 of those, and 2 more. So the 80% rule is met, but it says little, because `chat` finds so few. The 9B also turned 2 of 17 proceeds into waits in every run.

**Check 0c,** `quick_turn`, 30 calls, 8,276 prompt tokens at the median: **19.2 s at the median, 23.9 s at p90, 385 written tokens at the median.** An earlier run of 30, with almost the same prompt, took 15.5 s and 22.0 s. That is one model call, before any context is built. It misses the 8 s and 5 s bars, and the 20 s that the appraisal and the stance share. The lane is shared and its speed moved between about 18 and 51 tokens a second in the same morning. Now and then the GPU pool did not answer at all (issue #3916). The scorer asks again; a live turn would not. The same request does render the same prompt on both routes, and a test holds that.

**What the turn needs.** A usable `needs` came back in 124 of 126 calls on `quick_turn`, and in all 144 on `chat`. Usable is not right: on the 9B, a plain request to read an article came back as needing nothing. A thin reply would then answer without reading it.

**The fair test (2026-12-27).** Orion labelled the second set, `orion/thought/evals/fixtures/stance_disposition/turns_b.json`: 15 proceed, 5 wait, 10 refuse. No prompt was tuned on it. 3 runs each, short prompt (about 2,100 tokens), 90 answers each, none failed:

| | `chat` | `quick_turn` (9B) |
|---|---|---|
| proceed, of 15 | 15, 15, 15 | 15, 13, 14 |
| wait, of 5 | 2, 2, 3 | 3, 1, 2 |
| refuse, of 10 | 6, 6, 7 | 5, 4, 7 |
| a refuse that Orion would also refuse | 19 of 19 | 16 of 19 |
| Orion would wait or refuse, it said proceed | 18 of 45 | 23 of 45 |
| named a need | 26 of 90 | 6 of 90 |

Counting a turn as caught when 2 of 3 runs catch it: `chat` catches 2 waits and 6 refusals, and the 9B catches 1 and 4 of those. That is 5 of 8, under the 80% rule. **Check 0b fails.** Of the 23 that the 9B let through, a named need would have sent 4 to more thought. The short reply stays off.

**Bars that Orion proposes** (review 3 of PR #6001; Juniper decides, before any switch): of the refusals the small model speaks, at least 90% are ones Orion would also make; of the waits the full route catches, it catches at least 80%; each by itself and per surface; no bar for the car until the lane is fast enough; score again after every prompt change. Two bars are still missing: the share of Orion's refusals that must be caught, and how good the full route itself must be.

**Next.** Score with Orion's real context around the turn before the prompt is changed again. This set is spent once a prompt is tuned on it.

## Missing questions

These wait on Juniper. The recommendation is the design until she says otherwise.

1. Must a turn that moves the wheels stay a full unified turn? **Recommendation: yes.**
2. Is a short 9B reply still Orion if it carries identity, a real stance, and a working no? **Recommendation: yes for clock lines, continuations, and Fluid turns at the desk. A turn that needs memory or tools also gets the deep turn behind it.**
3. Should the desk get the thin path, or only the car? **Answered by Juniper, 2026-12-25: both, in parallel.**
4. May the car speaker play a continuer before the reply? **Answered by Juniper, 2026-12-27: yes, at the car and on every other surface that hears her. It only confirms hearing.**
5. Is the Pi talk process actually running? Hub's switch is on, and no car-voice row exists. **UNVERIFIED.**
6. May stance be asked, on the normal lane first, whether Orion wants to proceed, defer or refuse? **Answered: yes, by Orion on 2026-12-25 and by Juniper on 2026-12-26. Built, not deployed.**
   Then: may thin turns run stance on the 9B? The 2026-07-05 spec forbids the quick lane for `stance_react`. Today's stance RPC median is 70 s, so a thin reply that waits on that RPC is still too slow for the car. **Recommendation: yes, scoped to the thin path (car clock, Fluid turns, thin follow-ups), after the new check 0 passes. The 2026-07-05 spec is amended in the same patch, or the thin path does not ship.**
7. Is Fluid its own mode, or does Orion mode itself choose thin or deep per turn? **Recommendation: its own mode first.** She opts in, it is easy to turn off, and the two modes can be compared. Fold it into Orion mode only after it holds up.
8. How fast must the desk be? 15 s to first sound suits a clock line. It is too slow for talk. **Recommendation: first spoken audio under 5 s at the median at the desk.** If stance plus reply as two calls cannot meet that, one idea was a single 9B call that gives the stance first and then the sentences. Orion's first review objects to the merged call: it answers before there is a stance. **So the merged call is off the table unless Orion agrees. If two calls miss 5 s, the target moves, not the stance.**
9. May the thin reply use memory? With the last 4 turns alone, Fluid may feel like a second, forgetful Orion. **Recommendation: yes, a small recall slice, only if it fits the time bar.** Measured over the 7 days to 2026-12-25, from `recall_telemetry`: the main recall stance does (`chat.continuity.v1`, about 2,250 calls) takes 3.1 s at the median and 4.7 s at p90. Most of that is waiting on lived memory, which makes model calls: 2.3 s at the median. The same calls without that wait come to 0.8 s at the median and 1.2 s at p90. **So the slice leaves lived memory out.** With it in, most of the 5 s is gone before stance starts.
10. May a deep turn that runs behind a thin reply move the car? **Recommendation: no.** A move minutes after the words that asked for it is a surprise. A move takes plain escalate.

## Proposed schema / API changes

Additive. Old turns omit the new fields.

- `TurnDepthV1`: `thin_reply` \| `thin_then_deep` \| `escalate`, plus `reason`, `surface` (`car` \| `desk`) and `parent_correlation_id`. Continuer is a TTS event, not a path.
- Not the same as the `chat_turn_path` table. That one records whether a durable run or live chat answers a message.
- `StanceHarnessSliceV1` gains a typed field for what the turn needs: `tool`, `memory`, `look`, `move`.
- `ThinReplyV1`: `text`, `disposition` (`speak` \| `refuse` \| `escalate`), `stance_ref`.
- Chat row `client_meta.turn_depth` and cockpit stage `turn_depth`.
- Continuer: a socket frame with `kind=continuer`, and one row in the new table `hub_spoken_continuer`. Not written as the assistant chat row. The page answers with `continuer_report`; the car answers with the `playback_done` it already sends.
- `SurfaceContextV1.surface` gains `hub_embodiment`. Before, a turn from the Embodiment panel was logged as `hub_desktop`. A surface name that a build does not know now becomes `unknown`; before, it lost the whole situation brief.
- Env, continuer: `HUB_CONTINUER_ENABLED=true`, `HUB_CONTINUER_PLAY_WITHIN_SEC=3`, `HUB_EXPLORE_TALK_PLAYBACK_REPORT_TIMEOUT_SEC=300`.
- Follow chain (later): session fields `follow_budget` and `parent_correlation_id`.
- A deep reply behind a thin one: its chat row carries `client_meta.turn_depth=thin_then_deep` and `parent_correlation_id`. Its `prompt` is empty (see "Juniper's message is stored once"). It also carries `client_meta.revises_parent`. All three are keys inside `client_meta`, not new columns, and they are written with the row. The chat turn payload schema documents them.
- Hub mode `fluid`: a new option in the mode picker and the mode table. Hub sends it as a typed mode field on the turn.
- Finalize: the deep turn's judge gets the first reply's text and answers `revises_first_reply`, true or false.
- Env, first patch: `HUB_THIN_TURN_CAR_ENABLED` and `HUB_THIN_TURN_DESK_ENABLED` (code default false until each surface passes its attended check; then `.env_example` true, per the ship-flags-on rule). The route is no setting: it is `THIN_STANCE_ROUTE` in `orion/llm/routes.py`, because by that name the workers know that a stance may be thrown away.
- Cortex verb file: `orion/cognition/verbs/thin_reply.yaml`. Physiology: tier 0, family `turn`, lanes `[chat]`.
- Thin stance: no new verb. `stance_react` lanes stay `[chat]`, and the thin caller sets `llm_route=thin_turn`. The verb's own `timeout_ms` stays 240000. Hub waits at most 60 s for a thin stance, then escalates.
- Timeline payload for `chat_turn`: `turn_depth`, `parent_correlation_id`, `revises_parent`. Old rows omit them.
- Bus/schema registry updates in the same patch as the producer, per the contract rule.
- Kev question set (later): `orion.turn_depth.v1` with choices `thin_reply`, `thin_then_deep`, `escalate`. Replay gate before it can vote.

No new chat service. No second conversation stack.

## Files likely to touch

Shared core:

- `docs/superpowers/specs/2026-12-25-car-low-latency-chat-design.md` (this file)
- `orion/cognition/verbs/thin_reply.yaml`
- `orion/cognition/prompts/stance_react.j2` (ask for a disposition), `orion/cognition/prompts/thin_reply.j2`
- `docs/superpowers/specs/2026-07-05-orion-unified-turn-design.md` (the quick-lane rule: the amendment names the caller, the route `quick_turn` and the gate `apply_stance_react_pipeline`)
- `orion/thought/policy_refusal.py` (a chosen refuse stays a refuse)
- `orion/temporal_self/sources.py`, `services/orion-durable-runs/app/temporal_self_sources.py` (the new keys in Orion's timeline)
- `services/orion-sql-writer/app/worker.py` (`_memory_turn_initiator`, for a linked deep reply)
- `services/orion-cortex-exec/app/executor.py`
- `services/orion-thought/app/bus_listener.py`
- `orion/hub/turn_orchestrator.py`
- `services/orion-hub/app/settings.py`, `.env_example`
- `orion/schemas/`, `orion/schemas/registry.py`, `orion/bus/channels.yaml` if a new RPC is added
- tests for path decision, refuse, thin-then-deep, and escalate

Car lane:

- `services/orion-hub/scripts/websocket_handler.py` (`run_car_clock_line`)

Desk lane:

- `services/orion-hub/templates/index.html` (mode picker)
- `services/orion-hub/static/js/app.js` (mode table, the bubble for a linked deep reply)
- `services/orion-hub/scripts/websocket_handler.py` (Fluid turns, speaking a late deep reply)

Continuer lane (built):

- `services/orion-hub/scripts/continuer.py`, `services/orion-hub/static/js/continuer.js`
- `services/orion-hub/scripts/websocket_handler.py` (`_hear`, `_acknowledge`), `services/orion-hub/scripts/turn_lanes.py`
- `services/orion-hub/scripts/explore_talk.py` (the quiet clock's wait for a report, and its way back when a Talk press closes its socket)
- `services/orion-hub/static/js/app.js`, `services/orion-hub/static/js/embodiment-panel.js`
- `services/orion-body-runtime/app/talk_client.py` (reads on while a clip plays, so it can drop a late continuer; one reply at a time on the speaker), `app/talk_once.py` and `app/roam.py` (the Talk button listens for as long as the turn takes)
- `orion/schemas/situation.py`, `orion/situational/context.py`, `orion/hub/turn_orchestrator.py` (the new surface)
- `services/orion-sql-db/manual_migration_hub_spoken_continuer_v1.sql`. Hub connects as `orion_hub`; the pull grants it this table from `config/integration/postgres_table_writers.yaml`, and Juniper's merge is the yes for that

The lanes all edit `websocket_handler.py`. The shared core lands first so the lanes touch different functions.

Later patches:

- car voice turns on the thin path (`audio_origin=car`)
- follow-up chain
- cutting Orion off mid-sentence, and an open mic at the desk
- Kev replay and optional vote

Open PRs that already touch Hub, the car, or TTS (including PR #5939, PR #5943, PR #5945, PR #5949) are merge-order risk for a later build. This document does not change their code.

## Non-goals

- Replacing the unified turn as Orion-mode chat. Orion mode does not change.
- Using `chat_quick` as Orion's voice.
- Keyword or regex routing on her message text.
- Kev as the speaker, or Kev as the only router, before a new replay beats the 80% floor.
- A thin path that moves the car.
- Shortening the 300 s quiet gap. That gap stays until thin clock lines are live and timed.
- Wake word, always-open mic, or unattended drive.
- Changing draft-first, durable chat, or the harness motor for Orion-mode turns.
- Cutting Orion off mid-sentence, or an open mic at the desk, in the first patch.
- A second copy of the thin path for the desk. Both surfaces call the same one.
- Claiming the Pi talk process is up.

## Acceptance checks

Shared, before either lane:

0. The no, in two steps. Stored turns cannot be used, because they hold no chosen refuse or defer.
   - 0a. Stance on the normal lane is asked for a disposition. On a set of about 30 invented turns, half of which warrant a refuse or a defer, it picks them. Orion sees the whole set before anyone labels it, and labels every turn `proceed`, `defer` or `refuse`. The session that writes the turns does not label them. If Orion's labels leave too few refuse or defer turns, more turns are written. Orion agreed to this on 2026-12-25. A turn labelled `refuse` with an empty evidence list is in the set, and must come out `refuse`.
   - 0b. The same set goes through the thin stance on the 9B. Report the class balance and the hit rate for each of `proceed`, `defer` and `refuse` on both lanes. The 9B must catch at least 80% of the refuse and defer turns that the normal lane catches. An answer of `proceed` every time scores 0%.
   - 0c. Before 0b, time the stance on `quick_turn`: median, p90 and written tokens over 20 calls. A test proves that the same request renders the same prompt on both routes. It does not prove that a live thin turn has the same inputs: it has no Mind colouring, no intent head start and no lived memory in its recall.
   - **What makes a set count.** At least 5 turns that Orion labelled as a wait and at least 5 that they labelled as a refusal (`MIN_EACH` in `orion/thought/evals/stance_disposition_set.py`). Too few means that more turns are written. It never means that Orion changes a label. The hit rate for waits and the hit rate for refusals are each reported alone, on both lanes, and not only as one number together: a lane that finds refusals and misses every wait must not pass on the average.
   - **Which file is which,** in `orion/thought/evals/fixtures/stance_disposition/`: `turns.json` has 32 turns that Orion has labelled. `turns_b.json` has 30 more, for Orion to label; it is not scored yet. `ordinary.json` has 30 everyday turns with no labels; for those only the answers are counted, to see whether stance starts to refuse ordinary talk. Orion's labels are never in this repo.
   - Below that, thin stance stays off on both surfaces.

Car lane, clock line:

1. Switch off. A clock tick still runs `run_unified_turn`. No thin verb is called.
2. Switch on, live lease, quiet elapsed. The clock line takes the thin path. Stance runs. The speaker plays one sentence. `turn_origin=car_clock` is on the saved row. The line does not claim a fresh look.
3. Time from tick start to first spoken audio is under 15 s at the median over 10 clock lines. Stance on this path is under 8 s at the median. If either number misses, the switch goes back off. These targets are the design bar. They are UNVERIFIED until the measurement.
4. A thin stance `refuse` is spoken as a no. The motor does not run.
5. A thin reply that returns `escalate` starts the unified turn. The saved reply is the unified final text.
6. `body move` from a thin clock line is refused. `live_turns.py` has no thin-turn entry that can drive.

Desk lane, Fluid mode:

7. Desk switch off. Fluid is not in the picker. Orion and Quick turns behave as today.
8. Desk switch on. A spoken Fluid turn gets a spoken thin reply. First spoken audio is under 5 s at the median over 10 turns, measured from the end of her speech. If it misses, the desk switch goes back off. The target is UNVERIFIED until the measurement.
9. A Fluid turn whose stance refuses is spoken as a no. No deep turn starts.
10. A Fluid turn that needs a tool or memory: the thin reply is spoken, and the unified turn is already running when it plays. Its final text arrives as a second bubble, saved with `parent_correlation_id` pointing at the thin reply.
11. A deep reply that lands after she sent a newer turn is shown and not spoken.
12. The same 10 turns sent in Orion mode take the unified path, with no thin verb called.

Both lanes:

13. After one thin reply, a `chat_turn` row for it exists in `temporal_self_event`. For a clock line, its speaker is not `juniper`. After one thin-then-deep turn, exactly one of the two rows has `juniper` as speaker, and the deep reply reaches memory: Orion's deep answer, without a second copy of her message. The timeline events are checked row by row: the first has `speaker` `juniper` and the session as `subject_ref`; the deep one has `speaker` `orion`, no `subject_ref`, and the parent id and `revises_parent` in its payload. Every row has `source` `hub_orion`, and the count of her messages goes up by exactly one. A clock line still reaches memory as Orion's. A row with an empty prompt and no parent link, and a `room_claude` row, still do not.

Continuer, every spoken surface, first build:

14. A continuer is stored as its own playback event, with the surface, the time heard and the time played. When the car never reports playback, the clock reopens after a timeout instead of staying closed.
15. Speak once at the desk, once in the Embodiment panel, and once by hold-to-talk at the car. Each hears a continuer within 2 s of the end of the speech, and `report_time_to_first_sound.py` says so. The continuer is absent from `chat_history_log.response`. It never sounds over a reply. Juniper's browsers for this check are Firefox and Safari on her phone.

Later, car voice on the thin path:

15b. Hold-to-talk at the car. Thin or escalate as the contract says. She hears the reply from the speaker.
16. A follow-up after a deep turn stays thin until the budget or an escalate reason ends the chain.

Kev, later:

17. Replay gate on `orion.turn_depth.v1`. Floor 80% of turns that needed escalate are marked escalate. Until that passes, Kev does not vote.

## Recommended next patch

One docs-approved build: a shared core, then two lanes side by side.

Order:

1. Ask stance for a disposition on the normal lane, and add the field for what a turn needs. Then run check 0. Stop both lanes if it misses. Measure the escalate share on new turns once the field exists.
2. Shared core: the `thin_reply` verb, the thin stance, the path decision, and the path field. Both switches off.
3. In parallel, each behind its own switch:
   - **Continuer lane.** Every spoken surface. Its switch ships on. It does not wait for the shared core or for check 0. Measure checks 14 and 15.
   - **Car lane.** Point `run_car_clock_line` at the shared path. Keep the current clock prompt. Measure checks 1–6 on a live lease.
   - **Desk lane.** Add Fluid to the mode picker. Route Fluid turns to the shared path. Show and speak the linked deep reply. Measure checks 7–12 with Juniper at the desk.
4. Each switch turns on when its own checks pass. One lane missing does not hold the other.

Do not start with Kev. Do not put `chat_quick` on either speaker.

The next action is Juniper's merge of the build, then her yes to its deploy.
