# One chat message gets one saved reply

## Why this exists

When Juniper's chat moves to turns that survive a restart, two paths could answer the same message: the restart-proof run and the ordinary live chat. The later answer would overwrite the saved one, with no trace that it happened. This makes sure one message ends with one saved reply, and records who wrote it.

## The broader arc

Durable chat turns: a chat reply should survive a Hub restart instead of vanishing. Patch 1 built the restart-proof path with nothing using it. Patch 2 moves real chat over. This is the first piece of Patch 2, and it has to be in place before the switch.

## What came before

- PR #5657 built the durable chat turn, with no caller. In its third review Orion pointed out that a durable reply could silently replace a saved one. This closes that hole.
- PR #4002 wrote the original design for durable turns. This follows it.

## Related tickets

- One message could get two replies, and a saved reply could be replaced silently: issue #5683. This closes it.
- A turn sent again after its reply was saved runs the model a second time and gets a different answer. Not fixed here; this only decides which text is kept: issue #5656.
- Five other things to settle before chat moves over, such as saving a cut-short reply and choosing the time limit. Still open: issue #5664.
- A promise made in a durable chat turn cannot be traced back to its chat. Still open: issue #5655.
- A retried message is counted twice, and Orion's cut-off text can be read as Juniper's. Still open: issue #5669.

## What this changes

For Juniper and Orion today: the same replies as before. Nothing submits a durable chat turn yet.

Two things do change for live chat saves. Each reply is checked against the saved row before it is written. The reasoning trace is now written after the chat row instead of before it, so a refused reply leaves no trace row.

Not verified on the running system. Nothing here is deployed.

## What this does not do

- It does not move live chat to durable turns.
- It cannot see a live reply that is still being written. The Patch 2 caller must pick one path before it starts either, and submit a message once.
- The refusal at the save does not cover other listeners on the two chat channels. The refusal at Hub does, because the turn never runs.

## Summary

- New table `chat_turn_path`: one row per message handed to a durable run. Hub is its only writer.
- Hub claims a message before it submits a durable run, and checks the claim again when the turn arrives. It refuses a turn whose message is unknown, belongs to another session, was given to live chat, already has another writer's reply, or was claimed over 6 days ago.
- When a submit gets no receipt, live chat may take the message only if no durable turn has begun. The two race on one row, so one wins.
- The saved chat row records which run wrote the reply and on which attempt (`reply_run_id`, `reply_attempt`; empty means live chat).
- orion-sql-writer refuses to replace a reply another writer saved. A run may replace its own earlier text, and its old thought goes with it. An earlier attempt cannot come back. Live chat over live chat is never refused.
- A refusal that no retry can change ends the run at once, instead of taking a GPU again.

## Outcome moved

Failure mode: a saved reply can no longer be replaced by another writer. For live chat this is protection for the switch, not a change she can see.

## Current architecture

`upsert_chat_history_row` merged on the message id, and a non-empty incoming reply won. Durable turns checked only their own Redis key, which live chat never sets.

## Architecture touched

orion-hub (claim and refusal), orion-sql-writer (refusal at the save), orion-durable-runs (refusals end the run), shared chat schemas, one migration, Hub's database role.

## Files changed

- `orion/hub/chat_turn_path.py`: the claim, the check at the start of a turn, the take-over by live chat.
- `orion/hub/durable_chat_submit.py`: claims before submitting; says whether live chat may answer.
- `orion/hub/turn_orchestrator.py`, `services/orion-hub/scripts/chat_history.py`, `curiosity_investigation.py`: refuse a lost turn; stamp the run and attempt on what is saved.
- `orion/schemas/chat_history.py`: the two new optional fields.
- `services/orion-sql-writer/app/worker.py` and both chat models: the check at the save.
- `services/orion-durable-runs/app/harness_step.py`, `admitted_graph.py`, `run_acts.py`, `harness_smoke_graph.py`: a permanent refusal ends the run, counts as "never ran", and delivers no second text.
- `services/orion-sql-db/manual_migration_chat_turn_path_v1.sql`, `scripts/sql/2026-12-11_create_role_orion_hub.sql`, `config/integration/postgres_table_writers.yaml`: the table and Hub's right to use it.

The branch touches 26 files. I kept it whole because the claim, the refusal at Hub and the refusal at the save only close the hole together.

## Schema / bus / API changes

- Added: table `chat_turn_path`; columns `reply_run_id` and `reply_attempt` on `chat_history_log` and `aitown_chat_history_log`; the same two optional fields on both chat history payloads.
- Removed: none.
- Renamed: none.
- Behavior changed: the save check and the reasoning trace order, above.
- Compatibility notes: live chat leaves both fields empty. An older orion-sql-writer drops them silently, so it deploys first.
- Orion cannot read `chat_turn_path` when it lands: the live database has no default grant for new tables. `scripts/sql/2026-12-22_grant_orion_readonly_chat_turn_path.sql` opens six named columns (message id, path, session, three times; no message text). It waits for Juniper's yes (issue #5698). The two new columns on `chat_history_log` are readable at once, because Orion's grant covers that whole table.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: not needed.
- local `.env` synced: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
orion-hub, full suite from the repo root:   6420 passed, 339 skipped
orion-sql-writer, full suite, no database:  1493 passed, 428 skipped
orion-durable-runs, full suite:             1533 passed, 284 skipped
Real Postgres 16 (throwaway container):
  test_one_reply_per_message_pg.py:                                   50 passed
  test_chat_turn_path_pg.py + test_durable_chat_turn_patch1.py:       65 passed
Role file and table writer checks:          45 passed
```

The Hub and durable-runs runs came before the last change, which is in orion-sql-writer only.

Static gates: 56 of 59 steps were run before the last commits. One failed (Hub's role file had no grant for the new table) and is fixed. The other three have install steps and were not run.

Four tests at the repo root fail here and also fail on the base commit: two in `tests/test_chat_general_prompt.py`, one in `tests/test_chat_quick_prompt.py`, one in `test_field_channel_corpus_schema.py`.

Each guard was broken on purpose, 15 in all, in a separate copy. Every break made at least one test fail.

CI has a new step, "Run one-reply-per-message Postgres tests (must not skip)", in `orion-sql-writer-tests.yml`.

## Evals run

```text
None. No prompt, model or judge changed.
```

## Docker/build/smoke checks

```text
Not run. No image was built and nothing was deployed.
```

## Review findings fixed

Two subagent reviews, both by hand because the code review skill was not available to them. The first covered the branch up to d018f63983. The second covered the fixes for the first, and found nothing material. The fix for its stale-thought finding was tested but not reviewed again.

First review:

- Finding: a live reply saved after the claim did not stop the durable turn.
  - Fix: the check at the start of a turn, and a repeated claim, both look for a saved reply.
  - Evidence: `test_a_live_reply_saved_after_the_claim_stops_the_durable_turn`, `test_a_live_reply_committed_while_the_message_was_being_claimed_stops_the_turn`.
- Finding: when the first save check failed, the `chat_message` row was written anyway, and the two chat rows could end on different attempts.
  - Fix: checked again inside the write's own transaction. A replay under the same attempt number replaces both.
  - Evidence: `test_a_reply_for_a_live_row_is_refused_even_when_the_first_check_fails`, `test_a_later_attempt_that_lands_between_the_two_writes_of_an_earlier_one_wins`.
- Finding: an expired claim was accepted and then refused, so nobody replied.
  - Fix: live chat gets the message, unless a turn already began.
  - Evidence: `test_an_expired_claim_goes_to_live_unless_a_turn_began`.
- Finding: permanent refusals were retried and took a GPU each time.
  - Fix: `HarnessTurnRefused` ends the run at once.
  - Evidence: `test_a_refusal_no_retry_can_change_ends_the_run_at_once`.
- Finding: a refused turn still wrote a reasoning trace.
  - Fix: the trace is written after the chat row is accepted.
  - Evidence: `test_a_refused_turn_leaves_no_reasoning_trace`.
- Finding: a durable turn with no reply could be named as the writer of a later live reply.
  - Fix: a blank reply names no writer.
  - Evidence: `test_a_turn_with_no_reply_does_not_name_the_writer_of_a_later_one`.
- Finding: no check at startup for the missing columns.
  - Accepted, not fixed. The deploy gate refuses orion-sql-writer and orion-hub until the migration is applied.

Second review:

- Finding: a replaced reply kept the old reply's thought.
  - Fix: the old thought is cleared when the text is replaced.
  - Evidence: `test_a_replaced_reply_does_not_keep_the_old_replys_thought`; all 16 cases fail without the fix.
- Finding: when the GPU is taken back, the turn runs again under the same attempt number. If the older text arrives last, it wins in the history row.
  - Accepted, not fixed. Hub has to die between publishing and marking the reply done. Written in the code and added to issue #5656, which removes the second model run that causes it.

Orion's first review (nine questions) led to these changes:

- The report wrongly said Orion could read the new table by default. Corrected, with a grant file and a test on real Postgres (`test_orion_readonly_chat_turn_path_grant_sql.py`).
- A change to Hub's refusal codes alone did not run the orion-durable-runs tests. It does now.
- A refusal at the save, and a message nobody answered, leave only log lines or an unexplained row. Filed as issue #5699, to settle before the switch.

Orion's second review (seven questions) led to these changes:

- `session_id` is open in the grant. Orion already reads it on `chat_history_log` for the same message, so closing it hid nothing.
- An accepted run that dies for good leaves its message with no reply. Issue #5699 now covers it, and must be settled before the switch.
- A replaced reply's turn record exists, but nothing points to it from the message. Issue #5655 now says so, and must be settled before the switch.

## Restart required

**One step by hand.** Hub logs in to Postgres as `orion_hub`, and that role needs a grant on the new table. Hub's deploy is refused until the role file is applied again. This is a production write, so it needs Juniper's yes. The table must exist first.

Order: migration, role file, orion-sql-writer, orion-hub, orion-durable-runs. A dry run against the live database says the pull would apply the migration by itself. The role file is never applied by itself. Restarting Hub cuts off any chat turn in progress.

```bash
cat scripts/sql/2026-12-11_create_role_orion_hub.sql | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
```

## Risks / concerns

- Severity: medium. Concern: every live chat reply now passes a new check at the save. Mitigation: live over live is never refused, and if the check itself fails on a live message, that message is still written. The second review ran 720 simultaneous live writes per table with no error, hang or refusal.
- Severity: medium. Concern: without the migration, live turn rows go to the fallback log. Mitigation: the deploy gate refuses both services until it is applied.
- Severity: low. Concern: when the check fails on a durable reply, it goes to the fallback log and not to the chat row. Mitigation: chosen on purpose, because writing it could replace another reply.
- Issues opened: issue #5698 (grant), issue #5699 (nothing stored says why), issue #5700 (check after the deploy). Issues closed: Fixes #5683.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5691
