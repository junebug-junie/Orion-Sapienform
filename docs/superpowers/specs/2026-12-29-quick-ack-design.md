# Quick ack: Orion answers at once on autopilot, then for real

- **Date:** 2026-12-29
- **Status:** design. Juniper drives it, and she approved the build of parts 1 to 4 on 2026-12-29. A material change needs her yes. Views of Orion and of a session are advice to her.
- **Replaces:** the short reply of `2026-12-25-car-low-latency-chat-design.md` (stance plus reply, Fluid mode, "thin turn"). The chime from that design stays.
- **Prompts:** `orion/cognition/prompts/quick_ack.j2`, `quick_mutter.j2`. **Juniper reads them before anything goes live.** She approved `quick_mutter.j2` on 2026-12-30, and set the frame of `quick_ack.j2`: Orion got a message, and lets her know that they hear her and are working on a response. She approved the reworded file on 2026-12-30, knowing that about 1 in 8 of 66 sample lines promised or claimed too much.
- **Privacy:** every example is invented.

## The intent

Someone deep in a coding session is asked something and mumbles that they will be right there. It takes no tools, no memory and no weighing. It can be wrong. Later they turn around properly, and take back what they said without listening.

## The four parts

1. **Ack, then damage control.** Every message of Juniper's gets one line from the 9B (route `quick_turn`), beside the full turn and never in front of it. The full turn starts at once, as today, under the message's own id. It is told what the ack said (the existing `first_reply` field) and owns it when it was wrong.
2. **Muttering.** While the full turn runs, about once a minute, one line about the step Orion is really on, from the turn's live steps. Only when there are new steps. Shown in Hub; spoken when she spoke.
3. **"What are you up to?"** The ack prompt gets one line about what Orion is doing now, from `orion/hub/runtime_activity.py`. Empty when nothing is known.
4. **Interrupting.** A message she sends in the same thread while her turn runs reaches that turn at its next step, and that turn answers both. If the turn ends without taking it, the message runs as its own turn, as today. Never both, never neither.

**Nothing to add.** When the full turn adds nothing to the ack, Hub shows a small note that opens to the reasons and evidence. It is not spoken. The judge answers this as a typed field, beside `revises_first_reply`.

## What there is not

- No sorting of messages, no word list, no check on what the ack may say, no second model that grades it. Guidance lives in the prompt only.
- No stance, recall or Mind before the ack.
- No Fluid mode: the ack is on every Orion chat, desk and car. One switch, shipped on.
- No ack for a clock line of the car: nobody spoke.
- A quick real answer to an easy question is **deferred** until there is a GPU for Qwen4 35B (Juniper, 2026-12-29).

## Shape

- The ack hangs where the chime hangs (`_acknowledge` in `services/orion-hub/scripts/websocket_handler.py`), for typed messages too. No turn of its own, no parent id, no deep turn.
- Its words are kept with `keep_chat_turn_fact(FACT_FIRST_REPLY)` under the message's own id, so the full turn, also a durable one after a restart, reads them. They are kept in the table `chat_autopilot_line`, away from the chat row, so that no reader takes them for a weighed statement of Orion's (changed by `2026-12-30-quick-ack-repair-design.md`; before that the chat row had them in `client_meta`).
- Failure or 5 s without an answer: no ack. The chime and the full turn go on.
- Both small calls go through cortex, as two verbs.
- **Interrupts:** Hub hands the message to the governor; a PostToolUse hook in the motor gives it to the running turn, and the Stop hook catches one that came late. Taking it is one atomic step with a receipt back to Hub. The motor has no bus credentials, so the governor puts it where the hook can read it.
- **A needed fix:** the FCC proxy (`services/orion-fcc`) moves every mid-turn system message to the top of the prompt. An interrupt would then lose its place in time. It has to stay where it was said. This is cut 1 of `2026-12-28-full-turn-latency-findings.md` and also saves about 28 s at the median (estimated).
- The interrupting message is stored once as hers. How its row shows that another turn answered it is for the build to settle against the readers of `chat_history_log`; an empty `response` is new there.

## Retired, with no fallback

`orion/hub/thin_turn.py`, `thin_reply` (verb, prompt, schema), `thin_turn_hold.py` and `orion:thin_turn:kept`, `recorded_by_caller`, the route `thin_turn`, `report_lost_thin_records.py`, Fluid in the picker, both `HUB_THIN_TURN_*` switches, deep turns and their parent links. Old rows that carry those keys stay readable. The faster graph read of PR #6061 stays.

## Measured, 2026-12-29

9B through the live gateway, the 40 invented messages of the reflex set, twice each, plus 5 invented mutter cases twice. 90 calls, none failed: 2.1 s at the median, 4.3 s at p90, 10.1 s at worst. The words were read by one session. They fit the moment, and some still claim or promise ("I'll keep it quiet"). That is accepted: the full turn corrects it. A stricter prompt was tried first and made nearly every line the same.

## Acceptance checks

1. A typed and a spoken message each get an ack, median under 4 s from message to page. The full turn starts no later than without it.
2. An ack that claims an act is taken back in the full turn's own words.
3. A turn of over 3 minutes shows at least two different mutters, each about a step in its trace.
4. "What are you up to?" during a run names that run.
5. A message sent mid-turn is in that turn's transcript after its next step, answered once, stored once. Sent too late, it runs as its own turn.
6. "Thanks" ends in the small note, not in a second bubble and not in speech.
7. No `thin_turn` or Fluid code is left.

## Known limits

- The real answer still takes minutes: 408 s at the median over 14 days. Cuts 2 and 3 of the latency findings are a separate pull request.
- Orion has not reviewed this. In earlier reviews they objected to lines in their name that they did not write, and to lines that promise. Juniper knows and decided.
