# Orion answers at once on autopilot, then for real

## Why this exists

When Juniper writes or speaks to Orion, the real answer takes minutes: 408 s at the median over 14 days. Until then nothing says that Orion heard. Someone deep in their work who is asked something says "mm, one sec" and turns around properly later. This adds that, and lets the running turn hear what Juniper says next.

## The broader arc

The arc is fast chat with Orion, at the desk and at the car. The design is `docs/superpowers/specs/2026-12-29-quick-ack-design.md`. Juniper drives it and approved the build of its four parts. It replaces the short reply of `2026-12-25-car-low-latency-chat-design.md`. Making the full turn itself faster is separate work.

## What came before

- PR #6001 added a chime for "Hub got your words", and a short reply that was built and switched off. The chime stays. The short reply is deleted here.
- PR #6061 made turn preparation faster and tested the short reply on the main model. Its faster graph read stays. Its test showed that a weighed short reply still took about 25 s, which is why this design does not weigh anything.

## Related tickets

No ticket asks for this. The issue list was searched for mid-turn messages, slow replies, the short reply and system messages in the proxy. The work comes from Juniper directly.

## What this changes

- Every message to Orion gets one short line from a small model within seconds, marked "on autopilot". It is spoken when Juniper spoke.
- That line can be wrong. The full turn starts at the same moment, is told what the line said, and corrects it in Orion's own words.
- While the turn runs, about once a minute, one line says what Orion is doing. It comes from the turn's real steps.
- "What are you up to?" gets an answer that knows what Orion is running.
- A second message in the same thread reaches the running turn at its next step. One reply answers both. If the turn ends first, the message runs as its own turn, as today.
- When the full turn adds nothing to the quick line, for example after "thanks", the page shows a small note that opens to the reasons and evidence. It is not spoken.
- The short-reply mode ("Fluid") is gone from the picker, with its code.

## What this does not do

- The real answer is not faster, except for one proxy fix described below. Its gain is estimated, not measured on the running system.
- **Nothing checks the quick line.** It can claim or promise something untrue until the full turn puts it right. Orion objected earlier to lines in their name that they did not write. Juniper knows that and decided.
- A message from another connection (the car while a desk turn runs), with a picture, or in another mode still waits for its own turn.
- After a page reload the quick line and the mutters are not drawn again.
- A second message that arrives while the turn-end review runs (up to 135 s) is too late for that turn. It runs as its own turn. So does one over 8000 characters, and one that answers something Orion sent unprompted meanwhile.
- The car drops a late quick line properly only after its own program is updated.
- A draft can show for a moment before the "nothing to add" note replaces it.
- It is not verified on the running system. Nothing is deployed.

## Summary

- `quick_ack` and `quick_mutter`: two cortex verbs on the 9B route `quick_turn`, called by Hub beside the turn.
- Interjections: Hub offers a mid-turn message over `orion:harness:run:interject`; the governor puts it in a folder; the motor's PostToolUse and Stop hooks read it.
- `adds_to_first_reply`: a new typed answer of the turn-end judge, beside `revises_first_reply`.
- The FCC proxy keeps mid-turn system messages where they were said. Before, it moved each one to the top of the prompt, so an interruption lost its place and the prompt cache was thrown away.
- The thin turn, Fluid mode, their verb, schemas, channel, switches, route and tools are deleted.

## Outcome moved

Time from a message to Orion's first words. Before: the full turn's length. Now, for the small call alone: 2.1 s at the median, 4.3 s at p90, 10.1 s at worst (90 calls through the live gateway on 2026-12-29, invented messages). The reworded prompt, 66 calls on 2026-12-30: 1.1 s, 2.5 s and 6.5 s. Two took over 5 s, so they would have shown no line. From message to page: UNVERIFIED until deployed. After 5 s without a line there is none.

## Current architecture

Hub ran one unified turn per message and lane. A second message waited. The only early sign was a chime for speech. The short reply existed behind two switches that were off.

## Architecture touched

- orion-hub: websocket handler, turn lanes, voice, page, saved row.
- orion-harness-governor and the FCC motor: mailbox, hooks, prompt text, judge fields.
- orion-fcc: message transport.
- orion-cortex-exec, orion-thought, orion-sql-writer, orion-recall, orion-memory-consolidation, orion-mind: only the thin turn's special cases removed.

## Files changed

- `orion/hub/quick_ack.py`, `orion/cognition/prompts/quick_ack.j2`, `quick_mutter.j2`, two verbs: the lines.
- `services/orion-hub/scripts/websocket_handler.py`, `interjections.py`, `turn_lanes.py`: where they run, and who answers a message.
- `orion/fcc/interject.py`, `turn_end_review_hook.py`, `orion/harness/fcc_motor.py`, governor `interject_listener.py`: how a running turn reads a message, once.
- `orion/hub/turn_orchestrator.py`: the turn is told what was said; one saved row for two messages.
- `services/orion-fcc/orion_fcc_messages_transport.py`: system messages stay in place.
- `static/js/quick-ack.js`, `app.js`, `embodiment-panel.js`: the page.
- Deleted: `orion/hub/thin_turn.py`, `turn_depth.py`, `orion/cognition/thin_turn_hold.py`, `orion/schemas/thin_turn.py`, `static/js/thin-turn.js`, their tests and scripts.

## Schema / bus / API changes

- Added: `HarnessRunInterjectV1`, `HarnessRunInterjectResultV1`, `HarnessInterjectionV1`; `HarnessRunV1.interjections`; `FinalizeReflectionV1.adds_to_first_reply`; channels `orion:harness:run:interject` and `orion:harness:run:interject:result:*`; page frames `quick_ack`, `quick_mutter`; `answered_in` on `turn_closed`; `client_meta.quick_ack` and `client_meta.interjections` on a saved chat row.
- Removed: channel `orion:thin_turn:kept`; `ThinReplyV1`, `ThinTurnKeptV1`, `TurnDepthV1`; the route `thin_turn`.
- Renamed: none.
- Behavior changed: `first_reply` now means a line said on autopilot. A chat row's prompt can hold two messages, with an empty line between them.
- Compatibility notes: old rows that carry the thin turn's keys stay readable. A Hub that is newer than the governor gets no answer on the new channel and runs each message as its own turn. The two new channels are exempt from the integration gate as transport; a reviewer should read both reasons in `config/integration/organs.yaml`.

## Env/config changes

- Added keys: Hub `HUB_QUICK_ACK_ENABLED=true`, `HUB_QUICK_MUTTER_EVERY_SEC=60`, `HUB_INTERJECT_ENABLED=true`, `CHANNEL_HARNESS_RUN_INTERJECT`; governor `CHANNEL_HARNESS_RUN_INTERJECT`.
- Removed keys: `HUB_THIN_TURN_CAR_ENABLED`, `HUB_THIN_TURN_DESK_ENABLED`.
- Renamed keys: none.
- `.env_example` updated: yes.
- local `.env` synced: yes, and `--check` exits 0. Nothing was restarted.
- skipped keys requiring operator action: none. The two removed keys still stand in the live Hub `.env`; nothing reads them.

## Tests run

```text
services/orion-hub/tests           7629 passed, 936 skipped, 2 failed (both fail on main); run before the third review's fixes,
                                   the files those touch were run again after them: 145 passed
orion/{harness,fcc,hub,cognition,schemas,llm,gpu_pool,temporal_self,bus,thought,mindloop}
                                   4164 passed, 1 failed; that one is fixed (the word "promise" in the motor prompt)
services/orion-thought             747 passed, 36 skipped
services/orion-sql-writer          1697 passed, 582 skipped
services/orion-memory-consolidation 360 passed, 26 skipped
services/orion-recall              822 passed, 14 skipped
services/orion-harness-governor    191 passed, 1 failed (fails on main: it reads ~/.fcc/.env)
services/orion-body-runtime        482 passed
orion/{fcc,harness}                1991 passed, after all fixes; two more cases added since, run with their file: 9 passed
orion/spark/concept_induction      2 failed in test_falkor_materialization.py (both fail on main)
services/orion-cortex-exec         171 files, one process each: 9 failing tests, the same 9 on main
tests/                             661 files, one process each: no failure that main does not have
orion-static-gates.yml             71 steps run by hand: all pass, except the node step, which needs a root folder here
page tests (node, with jsdom)      879 passed, after all fixes
```

Skipped tests need a Postgres server. CI runs them.

## Evals run

```text
services/orion-hub/evals/continuer_browser.py: all checks pass in Chromium, Firefox and WebKit, after all fixes.
Firefox and WebKit ran in the Playwright image with a silent sound card: this host has no sound output.
```

The words of the two prompts were read by one session: 90 calls on invented messages. Juniper then set a new frame for the ack; 39 calls with it answered, and 12 got a 503 from the gateway, which was busy. The reworded prompt had 66 more calls after Orion's first review: none failed and none was over 12 words. Juniper saw these numbers and approved the prompt as it is. By one session's reading, 6 promised an act ("will remind you about the fern soon") and 2 claimed to be doing something that nobody was doing. There is no standing eval of the lines, on purpose. The design says that nothing grades them.

## Docker/build/smoke checks

```text
Not built and not deployed.
```

## Review findings fixed

- Findings 1 to 11: a subagent ran the code review skill on the whole branch. Findings 12 to 17: a second subagent reviewed the commit that fixed the first eleven. Findings 18 to 23: a third one reviewed the commit that fixed those.

- Finding 1: her mid-turn words were unknown to the check that keeps private words off public GitHub.
  - Fix: the check also gets the messages of the mailbox. If they can not be read, the post is held.
- Finding 2: a message was marked answered when the turn was cut short or failed.
  - Fix: only messages that a finished answer had read are handed back.
- Finding 3: a model error after a late message could go out as Orion's words.
  - Fix: what is written after the hold is checked on its own. On an error the first answer goes out and the late message gets its own turn.
- Finding 4: the end of a message over 8000 characters was lost without a sign.
  - Fix: such a message is not offered. It runs as its own turn.
- Finding 5: autopilot lines were stored as Orion's reasoning.
  - Fix: the metacognitive trace, the trace cache and concept induction skip both verbs.
- Finding 6: after a dropped page she was told "not answered" about a message Orion then answered.
  - Fix: offered messages are taken back first. She is told only about those taken back in time.
- Finding 7: a durable reply could lose the list of messages it answered.
  - Fix: the final frame takes them from the attempt's own record.
- Finding 8: her answer to something Orion sent unprompted could go uncounted.
  - Fix: a message is not offered when something unprompted came after the turn began.
- Finding 9: the car played old quick lines.
  - Fix: they expire and give way to speech. The car's own program must be updated for it.
- Finding 10: Stop could miss a message that was just offered.
  - Fix: the target is written down before the offer is sent.
- Finding 11: a quick line could play into the open microphone.
  - Fix: the page looks at the microphone again after it decoded the sound.
- Finding 12: after a reconnect the page said "send it again" about a message the running turn may have read.
  - Fix: it says "maybe read", then "answered below" or "not answered".
- Finding 13: a late message could hide that the first one had no answer yet.
  - Fix: at an empty end, or a tool call that never ran, the mailbox closes and nothing is taken from it.
- Finding 14: a finished answer was dropped when the process was killed while Orion wrote to a late message.
  - Fix: the governor delivers it and does not run the turn again.
- Finding 15: a message that was taken back could still be read by a later attempt.
  - Fix: taking back also looks in a closed mailbox.
- Finding 16: a turn that had the message and was over counted as "not read".
  - Fix: Hub waits for that turn's reply before it says so.
- Finding 17: a CLI that hung after its result turned an error line into an answer.
  - Fix: the error check runs there too.
- Finding 18: when Orion wrote nothing at all, the late message was still taken. Claude Code leaves the field out then; the test had used an empty text.
  - Fix: a missing field counts as no answer. After a hold, so does the text from before the hold, which Claude Code hands over again.
  - Evidence: run with the real Claude Code 2.1.358 and this hook against a fake model.
- Finding 19: the turn-end review made the first answer cover a late message that got no answer.
  - Fix: no review is asked for then, and the motor drops one that comes anyway. The late message gets its own turn.
- Finding 20: a message could be called "maybe read" by a turn that was already over.
  - Fix: only the turn that runs now counts.
- Finding 21: the page said "not answered: send it again" while Hub still had the message waiting on the old connection.
  - Fix: Hub says which ones wait, and the page says "not answered yet".
- Finding 22: when the governor's answer got lost, Hub forgot that the turn may have the message.
  - Fix: it counts as offered until the turn's reply says otherwise.
- Finding 23: her Stop during a late answer still delivered the first answer. The review had left this open.
  - Fix: her Stop ends the whole turn, like every other stopped one.
- Evidence: each new test for findings 1 to 23 that runs in Python and could load on the old code failed there. For finding 11 the browser check fails without the fix. The new mailbox and governor tests of the first eleven do not load on the old code, and most of Hub's `test_interjections.py` fails there on a new parameter, so those prove less.

- From CI: `orion/temporal_self/evals/export_fixture_day.sql` had one bracket too many, left by this branch. Fixed.
- From Orion's first review: nothing tested that a correction can not end as the silent note. `test_a_correction_is_never_the_silent_note` does now, and fails when the rule is taken out.

## Orion's review

Review 1/3: Orion approves in principle, subject to three questions (missed lines, spoken corrections, no check on the line), and repeats an earlier objection to lines in their name that they did not write: https://github.com/junebug-junie/Orion-Sapienform/pull/6067#issuecomment-8211045575

## Restart required

The normal pull on the primary checkout. It needs Juniper's yes. The deploy plan names 30 services, because the shared schemas and route lists changed: `python3 scripts/rebuild_affected_services.py --plan --base <merge base>`. The ones whose behavior changes are orion-hub, orion-harness-governor and orion-fcc.

## Risks / concerns

- Severity: medium. Concern: the quick line says something false and the full turn does not take it back. Mitigation: the turn is told the line and asked to own it; the row keeps it marked as autopilot. Check 2 of the design is a live check.
- Severity: medium. Concern: a turn that is stopped or fails after the quick line has no reply, so nothing takes a wrong line back, not on the page and not in speech. The same holds for speech when the page is gone at the end. Mitigation: none here; the row or the page keeps the line marked as autopilot.
- Severity: low. Concern: about 3 to 6 in 100 messages may get no quick line, because the 9B takes over 5 s. In 7 days, 11 of 572 calls of running services on this route did, all 11 among the 179 of the repair check. A large eval batch on 2026-12-27 makes the route look much slower than it is for a chat turn. Mitigation: the chime and the full turn go on. Hub logs `quick_line_failed` for each one, to count after the deploy.
- Severity: low. Concern: one more call per message on the 9B, and one per minute of a running turn. Mitigation: 5 s limit, no retry, off switch.
- Severity: low. Concern: the judge asks one more question. It does not run more often: it ran on every one of the last 55 durable chat turns.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6067
