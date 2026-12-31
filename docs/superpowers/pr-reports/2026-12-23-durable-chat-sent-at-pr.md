# A retried durable chat message keeps the time Juniper sent it

## Why this exists

A chat message that is retried after a restart would be saved at the time of the retry, not the time Juniper sent it. That can be minutes or hours late, and the forecast of when she is reachable learns from those times. Nothing sends chat down the retrying path yet, so no saved row is wrong from this today.

## The broader arc

Durable chat turns: a reply should survive a Hub or governor restart instead of dying with it. Design: `docs/superpowers/specs/2026-11-25-durable-chat-turns-design.md`. This clears one of the things that must be right before live chat moves over.

## What came before

- PR #5657 built the retrying path for a chat turn. Nothing uses it yet; this fills a gap in what it carries.
- PR #5806 made live chat save her message at its send time. This does the same for the retrying path.
- PR #5763 recorded which attempt a saved reply came from. This leaves that alone.

## Related tickets

- A retried durable message is saved at the retry's start. This does all of it except filling in the time where Hub submits the message, which is code that does not exist yet: issue #5805 stays open for that
- A turn sent again after its reply was saved runs the model twice. Still open: issue #5656
- What the browser, the deadline and the saved record must do before the switch. Still open: issue #5664
- A retried message is counted twice by some readers. Still open: issue #5669

## What this changes

Nothing she can see yet. When durable chat is switched on, a retried message is saved in `chat_message` at the time she sent it.

## What this does not do

It does not switch durable chat on. No Hub code submits a chat turn to durable-runs. `chat_history_log.created_at` is still the time the row was saved, as it is for live chat.

## Summary

- `ChatOrionTurnBriefV1` has a required `sent_at` with a time zone.
- durable-runs sends it on every attempt as `chat_sent_at` (`CuriosityTurnRequestV1`). A `persist_as="chat"` request without it is refused.
- Hub passes it to the turn as `user_sent_at`, which PR #5806 already saves as the user row's time.

**Required, though the ticket said optional.** Optional protects old requests, and there are none: no caller submits this workflow. Required means the cutover can not forget it.

## Tests

- `services/orion-hub`: test_durable_chat_turn_patch1.py, test_chat_send_time.py, test_mind_tier_by_caller.py: pass, with one new case for a degraded reply.
- `services/orion-durable-runs`: test_chat_turn_graph.py, test_harness_smoke_graph.py: 43 passed.
- `services/orion-cortex-orch`: test_durable_run_dispatch.py: 19 passed.
- Broken on purpose: Hub not passing the time fails `test_persist_as_chat_wires_chat_metadata_continuity_and_persist_id`; durable-runs sending the attempt's clock fails `test_cut_short_chat_turn_retries_and_preserves_original_user_message`.
- On a throwaway Postgres 16: test_chat_turn_path_pg.py and test_unanswered_chat_pg.py 37 passed, test_unanswered_chat_contract_postgres.py 2 passed.
- Broken on purpose: a degraded reply saved without the send time fails the new case in test_chat_send_time.py.

- Broken on purpose: a run registry that ignores `sent_at` fails `test_the_same_message_submitted_with_another_send_time_still_gets_one_reply`.

## Evals

None apply: this carries one field and changes no model call.

## Deploy

Not urgent. orion-hub, orion-cortex-orch and orion-durable-runs, before anything submits a durable chat turn. The new field is only sent for `chat.orion_turn`, which nothing submits, so the order does not matter now. NOT DEPLOYED.

## Risks

- `orion/grammar/reply_base_rate.py` reads `chat_history_log.created_at`, the save time, and an outreach act is graded against it. A retried message would be saved later still. Not changed here.
- Nothing in a saved row marks a send time that fell back to the turn's start; only the log warning `unified_turn_send_time_missing` does. A durable turn can not fall back: it is refused without the time.
- The send time is when the message reached Hub, not when she pressed send. The page waits up to 15 s for its connection (5 s for voice) and never re-sends an old message, so the gap is about that wait plus the upload.
- For the switch: a message whose brief is refused goes to live chat with only the log warning `durable_chat_not_a_brief`. After the switch, compare durable and live replies with `chat_history_log.reply_run_id` (empty means live).
- For the switch: Orion can not read the run's stored `sent_at` or `chat_message.id`, so the exact proof below is closed to them. The switch should store `sent_at` on `chat_turn_path` and grant that column and `chat_message.id`.
- The goal verdict's 0.1 cut reads the same save times. At the 30-minute horizon 1 of 24 hours sits within 0.02 of it (2026-12-24), so one late save can move that hour across.
- UNVERIFIED live until the switch is deployed. The proof is a message answered on attempt 2 or later whose `chat_message` time equals the run's stored `sent_at`.

## Review findings fixed

- Finding: the degraded save had no send-time test (from PR #5806).
  - Fix: a degraded case in `test_a_slow_turn_saves_her_message_at_its_send_time_and_the_reply_at_its_end`.
  - Evidence: it fails when that call drops the time.
- Finding: a message submitted again with another `sent_at` is refused as a conflict, and nothing said so.
  - Fix: the submit helper's docstring says which time to use and why.
  - Evidence: `orion/hub/durable_chat_submit.py`.
- Finding (Orion): nothing tested what she gets when a message is submitted twice with two send times.
  - Fix: `test_the_same_message_submitted_with_another_send_time_still_gets_one_reply`, on the real run registry. Before a turn began, live chat answers and the run is refused. After, only the run answers. The first send time stays.
  - Evidence: it runs in CI, in the step that fails on a skip.
- Finding (Orion): a reader of `chat_history_log.created_at` feeds something that is graded.
  - Not fixed here: `orion/grammar/reply_base_rate.py`, Orion's stated chance that Juniper answers an outreach message. It reads the save time today too; a retried message would be later still. In the 14 days to 2026-12-23, 0 of 136 messages were saved more than 30 minutes after she sent them.
  - Evidence: that module's docstring names the gap.
- Finding: merging would have closed issue #5805 before Hub fills in the time.
  - Fix: it stays open for the cutover.
  - Evidence: Related tickets above.
- Finding: the report did not say `chat_history_log` keeps its save time.
  - Fix: named under "What this does not do".
  - Evidence: that section.
