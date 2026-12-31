# Durable chat turns, switched on

## Why this exists

When Hub or the governor restarts while Orion is answering, Juniper's message dies and she has to send it again. With this change the message is kept and answered after the restart.

## The broader arc

Durable chat turns: a reply survives a restart of any service it needs. Parent design: `docs/superpowers/specs/2026-11-25-durable-chat-turns-design.md`. This is its second patch, the one that moves real chat over: `docs/superpowers/specs/2026-12-23-durable-chat-cutover-design.md`.

## What came before

- PR #5657 built the path that can retry a chat turn. Nothing used it; this sends her messages down it.
- PR #5839 makes a retried message keep the time she sent it. It is merged.
- PR #5806 did the same for live chat, and this keeps that.

## Related tickets

- Hub did not fill in the send time of a durable message, because nothing submitted one. Now it does. Fixes #5805
- A turn sent again after its reply was saved asked the model a second time. Now it hands back the saved reply. Fixes #5656
- A retried message was counted twice, and the governor read Orion's own cut-off text as Juniper's words. Fixes #5669
- Five things to settle before the switch. The two that touch her replies are settled here: a cut-short reply that was held back is saved and shown, and a saved reply says which attempt wrote it. Still open: Orion can not count runs by priority or workflow, and nothing reserves room for background runs. So issue #5664 stays open.

## What this changes

- Juniper's own messages in Orion and Agent mode are durable runs. A failed attempt shows as "Trying again: attempt 2 of 3", and she still gets one reply.
- A page that reconnects, also after a Hub restart, gets its running messages and the replies she has not seen.
- Stop ends the run, not only the attempt. Pressed while the page reconnects, it goes to the old connection at once, and to the new one if Hub did not take it.
- **For every turn, not only chat:** a model call that failed ("API Error: ...") is a failed turn. On 2026-12-15 such a line was saved as Orion's words (turn 50674926).
- A reply that was made but never reached the chat table is saved by a once-a-minute check.
- If orion-durable-runs is away for 30 seconds, the page says so.

## What this does not do

- Guests, the car, the game page and `no_write` turns stay on live chat.
- No reserved share for background runs.
- When no GPU is free until a message's deadline and no stance ever ran, the message leaves no `hub.chat` trace. She sees the error, and the run keeps its record. Just before it, her page can still say that the message waits.
- A deferral that code makes from a malformed stance still closes the message as Orion's no, as in live chat.
- Agent mode keeps the pool priority it has in live chat, so heat can refuse it while other work is shed.
- A page refreshed while a Stop waits for the connection forgets that Stop.
- A page refreshed so fast that Hub has not seen the old connection close does not get its running message until the next refresh.

## Summary

- **A chat run holds no GPU.** This differs from the approved first design. A hold for the whole run would make her message wait for another run on the same card, up to 10 minutes. With `lease_scope: "call"` each model call asks for its own lease, as live chat does.
- Hub's proof that a turn request is real is the run's own row in `durable_admission_runs`, not a GPU hold.
- A model call the pool refused before any model answered costs no attempt: the run waits and tries again. Refused after work was done, it costs one of the 3 attempts. The test is whether a model answered, not a step count: on live rows a turn refused at its first call has about 17 steps.
- `chat_turn_path` records which attempt's reply she was shown, and whether she stopped the message or Orion declined it (migration v3, additive).
- Deadline: send time + 1 hour + one attempt's limit.
- `HUB_CHAT_DURABLE_ENABLED` is already true, so **deploying Hub from this branch is the switch**. Setting it to false puts every turn back on live chat.

## Tests

The full suites ran on 2026-12-24 before the last merges of main. After the first of them the chat path (with Postgres), Hub delivery, page and database role tests passed again; after the second, which touched none of the chat files, the Hub delivery and database role tests did. CI runs everything on the final commit.

- orion-durable-runs, full suite with Postgres: 1969 passed, 3 skipped.
- orion-hub, full suite without Postgres: 6876 passed, 3 failed. One was a test-count pin of this branch, fixed since. The other two are this machine: a missing PDF package, and a gate that must run from the repo root. CI must show both green.
- orion-hub on fresh Postgres databases (chat path, unanswered messages, other chats, pictures, office reach-out): 82 passed.
- orion/harness, orion/fcc, orion/hub: 1902 passed. orion-harness-governor: 170 passed, 1 failed (`test_start_passes_settings_into_pool_config`: this shell can not read the fcc env file).
- orion-sql-writer, full suite: 1706 passed, 285 skipped, 1 failed (`test_a_timed_out_mind_call_reaches_the_view` must run from the repo root; not touched here).
- Real browser, `services/orion-hub/evals/turn_lanes_browser.py`: 0 failed.

## Evals

No model call or prompt changes for a first attempt, so no reply-quality eval applies. The speed limit is measured live after the deploy (below).

## Deploy

NOT DEPLOYED. Needs Juniper's yes.

1. `services/orion-sql-db/manual_migration_chat_turn_path_v3.sql`, then read access to `chat_turn_path` for four services. The pull applies both by itself. By hand if it did not: `scripts/sql/2026-12-23_grant_services_chat_turn_path_shown.sql`.
2. orion-thought must be new before Hub, because it marks a failed stance (`stance_failed`). orion-sql-writer, orion-thought, orion-mind, orion-harness-governor, orion-cortex-orch, orion-durable-runs.
3. orion-hub last. Until orion-cortex-orch and orion-durable-runs are new, a refused submit falls back to live chat.
4. orion-vector-host and orion-spark-concept-induction, in any order: they only learn to skip a repeated reply.

**Proposed: code first, switch second.** Set `HUB_CHAT_DURABLE_ENABLED=false` in the live `services/orion-hub/.env` before the pull, so the new code comes up with chat still on live chat. Then apply Orion's read grant (`scripts/sql/2026-12-23_grant_orion_readonly_chat_turn_path_shown.sql`) and check it. Then set it to true and recreate Hub, at a moment Juniper picks. That costs one more Hub restart. Without it, the pull itself is the switch.

Then, live, in this order. A coding session runs it.

1. Juniper's next ordinary message is the first one. The session follows it from the `chat_turn_path` row to the saved reply. If it does not end in one saved reply, roll back.
2. Then restart the governor in mid-turn, and Hub in mid-turn. Each needs her yes.
3. Over 20 turns: the wait the durable path adds, from `chat_turn_path.claimed_at` (her message leaves its lane) to `chat_turn_path.first_turn_at` (Hub starts the turn). Live chat has no such step, so 2 seconds is an absolute limit. Over 2 seconds at the median means roll back. The time to the first step is read too, but alone it can not show 2 seconds: on live chat, before the switch, it was 34 to 127 seconds, median 66 (14 messages, 2026-12-23 18:28Z to 2026-12-24 05:27Z).

**Roll back:** set `HUB_CHAT_DURABLE_ENABLED=false` in `services/orion-hub/.env` on the primary checkout, then recreate Hub: `scripts/safe_docker_build.sh orion-hub up -d --no-deps hub-app`. The value stays: git ignores that file, and the default in compose counts only when the key is missing. That is a Hub restart, so it needs her yes (`ORION_DEPLOY_ASK`) and cuts a turn that is running.

## Risks

- UNVERIFIED live. Nothing here has answered a real message yet.
- `HUB_CHAT_DURABLE_ENABLED=false` while a message is running: Hub refuses its next attempt (`chat_durable_disabled`), the run ends there and is not moved to live chat. An open page says to send it again; without one, the notice comes after about 10 minutes. If an earlier attempt left an unfinished reply, she gets that instead.
- Messages in one lane keep their order, so one that waits for a GPU holds the next one until its deadline (1 hour plus one attempt), or until she presses Stop. The page says that it waits. Live chat fails at once instead.
- `sent` to the page means the socket took the reply. There is no receipt from the page that it was drawn.
- `orion/grammar/reply_base_rate.py` reads the time a reply was saved, not the time she wrote. A retried message makes that later. Told to Orion on PR #5839.
- A lost reply is sent to the table 6 times in 31 minutes, then once an hour for a day. Each send also reaches the other listeners on the chat channel. orion-vector-host (the tissue stimulus) skips a text it already took for that message, until it restarts. Concept induction skips it while the first copy is in its 6-hour window, so in a day of failed saves it can take it a few times.

## Review findings fixed

Three reviews by a subagent before this, and one of the last fix commit.

- Finding: a refused model call was saved as Orion's reply.
  - Fix: it is a failed turn with no draft.
  - Evidence: `orion/harness/tests/test_fcc_motor_api_error.py`.
- Finding: a failed stance call closed her message as Orion's no.
  - Fix: `stance_failed` marks it, and the message is tried again.
  - Evidence: `test_a_stance_call_the_pool_refused_is_not_orions_no_and_spends_no_attempt`.
- Finding: a GPU refused late in a turn repeated the whole turn up to 30 times for free, also after a resumed tool call.
  - Fix: it costs an attempt once a model answered.
  - Evidence: `test_a_card_refused_after_a_model_answered_spends_an_attempt`, `test_a_resume_the_gpu_pool_refused_still_says_a_model_answered_the_first_run`.
- Finding: a Stop could be lost while the page reconnects, and Stop all marked turns that Hub had not stopped.
  - Fix: the old connection is asked at once, and only what Hub names is marked.
  - Evidence: `turn-tracker.test.js`, browser check.
- Finding: a reply saved after she was told there is none opened a `say` act.
  - Fix: it opens none.
  - Evidence: `test_a_save_that_never_lands_is_told_and_then_tried_once_an_hour`.
- Finding (CI): orion-mind and orion-durable-runs read `chat_turn_path` when Prime takes a promise on, but had no right to.
  - Fix: the grant is in the registry, both role files and the grant file.
  - Evidence: `tests/test_sql_grant_scan.py`.
- Finding (Orion): switching durable chat off left a running message to spend its attempts on refusals.
  - Fix: the refusal is final, so the run ends at its next attempt and the page says so in plain words.
  - Evidence: `test_a_turn_that_never_reached_hub_raises_the_not_run_class`.
- Finding (Orion): one ingress hop with an unreadable `sent_at` stopped every due act from closing.
  - Fix: such a hop counts from its own start.
  - Evidence: `test_one_hop_with_an_unreadable_send_time_does_not_stop_the_due_acts`.
- Finding (Orion): a reply of Orion's own that opens with a quoted API error was taken for a failed model call.
  - Fix: only a line that Claude Code itself wrote (`<synthetic>`) counts.
  - Evidence: `test_what_orion_writes_about_an_error_is_kept`.
- Finding (Orion): a lost reply sent again reached the tissue and concept induction again.
  - Fix: both skip a text they already took for that message.
  - Evidence: `test_a_chat_row_sent_again_feeds_the_tissue_once`, `test_chat_turn_cooldown_suppression_records_decision`.
- Finding (merge with PR #5851): a letter correction and a queued curiosity focus stored the attempt's id as the chat they came from, so a retried message would store each one twice, under an id no saved message has.
  - Fix: the running turn knows its message id, and both tools store that one.
  - Evidence: `test_a_retried_durable_message_records_one_correction_under_the_message_id`, `test_a_retried_durable_message_queues_its_focus_once_under_the_message_id`.
- Not fixed, low: the trace and the page line named under "What this does not do".

🤖 Generated with [Claude Code](https://claude.com/claude-code)
