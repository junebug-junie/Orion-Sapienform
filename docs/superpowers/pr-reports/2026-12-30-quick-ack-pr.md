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

Time from a message to Orion's first words. Before: the full turn's length. Now, for the small call alone: 2.1 s at the median, 4.3 s at p90, 10.1 s at worst (90 calls through the live gateway on 2026-12-29, invented messages). From message to page: UNVERIFIED until deployed. After 5 s without a line there is none.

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
services/orion-hub/tests           7626 passed, 936 skipped, 2 failed (both fail on main); run before the second review's fixes,
                                   the files those touch were run again after them: 153 passed
orion/{harness,fcc,hub,cognition,schemas,llm,gpu_pool,temporal_self,bus,thought,mindloop}
                                   4164 passed, 1 failed; that one is fixed (the word "promise" in the motor prompt)
services/orion-thought             747 passed, 36 skipped
services/orion-sql-writer          1697 passed, 582 skipped
services/orion-memory-consolidation 360 passed, 26 skipped
services/orion-recall              822 passed, 14 skipped
services/orion-harness-governor    191 passed, 1 failed (fails on main: it reads ~/.fcc/.env)
services/orion-body-runtime        482 passed
orion/{fcc,harness,cognition,hub}  2105 passed, after all fixes
orion/spark/concept_induction      2 failed in test_falkor_materialization.py (both fail on main)
services/orion-cortex-exec         171 files, one process each: 9 failing tests, the same 9 on main
tests/                             661 files, one process each: no failure that main does not have
orion-static-gates.yml             71 steps run by hand: all pass, except the node step, which needs a root folder here
page tests (node, with jsdom)      879 passed, before the last edit of app.js
```

Skipped tests need a Postgres server. CI runs them.

## Evals run

```text
services/orion-hub/evals/continuer_browser.py: all checks pass in Chromium and WebKit. Firefox passed before the last page
fix (messages that may have been read after a dropped connection) and was not run again.
Firefox and WebKit ran in the Playwright image with a silent sound card: this host has no sound output.
```

The words of the two prompts were read by one session: 90 calls on invented messages. Juniper then set a new frame for the ack; 39 calls with it answered, and 12 got a 503 from the gateway, which was busy. There is no standing eval of the lines, on purpose. The design says that nothing grades them.

## Docker/build/smoke checks

```text
Not built and not deployed.
```

## Review findings fixed

REVIEW_PLACEHOLDER

## Restart required

The normal pull on the primary checkout. It needs Juniper's yes. The deploy plan names 30 services, because the shared schemas and route lists changed: `python3 scripts/rebuild_affected_services.py --plan --base <merge base>`. The ones whose behavior changes are orion-hub, orion-harness-governor and orion-fcc.

## Risks / concerns

- Severity: medium. Concern: the quick line says something false and the full turn does not take it back. Mitigation: the turn is told the line and asked to own it; the row keeps it marked as autopilot. Check 2 of the design is a live check.
- Severity: low. Concern: one more call per message on the 9B, and one per minute of a running turn. Mitigation: 5 s limit, no retry, off switch.
- Severity: low. Concern: the judge asks one more question. It does not run more often: it ran on every one of the last 55 durable chat turns.

## PR link

PR_LINK
