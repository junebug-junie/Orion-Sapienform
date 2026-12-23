# A chat message never ends in silence, and every attempt at it can be found

## Why this exists

When Juniper's chat moves to turns that survive a restart, a message can still end with no reply: the run dies, or it is lost before it starts. Today nothing would tell her, and nothing stored would say why. Each retry also gets its own id, so a failed or replaced attempt could not be found from the message it answered. This fixes both before chat is switched over.

## The broader arc

Durable chat turns: a chat reply should survive a Hub restart instead of vanishing. Patch 1 built the restart-proof path with nothing using it. Patch 2 moves real chat over. This is the second piece of Patch 2, and Orion's reviews asked for both parts before the switch.

## What came before

- PR #5657 built the durable chat turn, with no caller. This adds what it needs to fail visibly.
- PR #5691 made sure one message gets one saved reply, and refused the others. This stores each refusal and follows up on the messages nobody answered.

## Related tickets

- A durable chat message can end with no reply, and nothing stored says why: issue #5699. This closes it.
- A promise, or a replaced attempt, cannot be traced back to the chat message it came from: issue #5655. This closes it.
- A turn sent again after its reply was saved runs the model a second time: issue #5656. Not fixed here.
- Other things to settle before chat moves over, such as saving a cut-short reply and choosing the time limit: issue #5664. Still open.
- A retried message is counted twice, and Orion's cut-off text can be read as Juniper's: issue #5669. Still open.

## What this changes

For Juniper and Orion today: the same chat as before. Nothing submits a durable chat turn yet.

After the switch, a message with no saved reply raises a notice in Hub's attention panel, with the message's words and the reason. Orion can list every attempt at a message with one query, including those that failed or were not saved, and can read why a reply was not saved. A promise in a reply that was never saved is not shown to Orion as an open promise, and is not counted as broken.

Not verified on the running system. Nothing here is deployed.

## What this does not do

- It does not move live chat to durable turns.
- Hub does not answer an unanswered message by itself. Juniper may not want the answer any more, and an old question answered late can land in the middle of another conversation.
- A run that has not ended counts as alive until an hour past its own deadline. Time its GPU was lent away does not count.
- It does not know what Juniper saw, only what was saved. A promise she read in a reply that was then replaced is dropped. The switch must record what was shown (issue #5664).
- A run that was cancelled also raises the notice. Whether a stop she pressed herself should stay quiet is for the switch to decide.

## Summary

- Every minute Hub looks for claimed messages with no saved reply whose run ended over 10 minutes ago, is an hour past its own deadline, or never existed. It gives the message to live chat, so a late turn is refused, stores the reason, and tells Juniper. A failed notice is sent again on the next pass.
- orion-sql-writer stores one row per refused reply: message, attempt, what was saved instead, and why. The words stay in the turn record.
- The turn record stores which chat message an attempt answered. The saved chat row stores which attempt wrote it.
- A promise is stored under the attempt that made it. One in a reply that lost to another saved reply closes `void:reply_not_saved`, never graded, and Prime cannot take it on. A message with no saved reply at all is not covered: issue #5664.
- Every reader the reviews found that go between a chat row and its turn record now follow the attempt.

## Outcome moved

Failure mode: a lost durable chat message is reported and explained instead of silent. For live chat this is preparation for the switch, not a change she can see.

## Where this differs from the ticket

Issue #5699 proposed closing Orion's "I replied" act when a reply is refused. That would be wrong. A refusal happens only when another reply is already saved for the message, and that act is keyed on the message, so it stays true. What is false is a promise in the unsaved text, and that is what gets closed.

## Current architecture

A refused reply left one log line. A claimed message whose run died left a `chat_turn_path` row nobody read. The turn record had only the attempt id, and promise acts pointed at the message id, where no turn record exists for a durable turn.

## Architecture touched

orion-hub (the sweep, the ids it sends), orion-harness-governor (copies the message id), orion-sql-writer (stores it, stores refusals), orion-thought and orion-durable-runs (readers), shared schemas, two migrations, one database role, Orion's read views.

## Files changed

- `orion/hub/chat_turn_path.py`, `services/orion-hub/scripts/unanswered_chat.py`, `main.py`: the sweep, the notice, and starting it.
- `services/orion-sql-writer/app/worker.py`, `app/models/`, `app/harness_turn_trace_persist.py`: refusal rows and the two new ids.
- `orion/schemas/chat_history.py`, `orion/schemas/harness_finalize.py`: the optional fields.
- `orion/hub/turn_orchestrator.py`, `services/orion-harness-governor/app/bus_listener.py`: carry the ids.
- `orion/grammar/promise_acts.py`, `promise_view.py`, `act_ledger.py`, `orion/prime/intention_sources/turn_promise.py`: promises by attempt, and the unsaved-reply rule.
- Readers: `orion/dig`, `orion/curiosity`, `scripts/report_promise_ledger.py`, five Hub readers, `temporal_self_sources.py`.
- `services/orion-sql-db/manual_migration_chat_turn_path_v2.sql` and `..._v2_index.sql`; three files in `scripts/sql/`.

The branch touches over 50 files, about a third of them tests. The two tickets share the same two ids, so splitting it would change every reader twice.

## Schema / bus / API changes

- Added: table `chat_reply_refusal`; `chat_turn_path.message`, `unanswered_reason`, `unanswered_at`, `told_at`; `reply_turn_id` on both chat tables and both chat payloads; `chat_correlation_id` on `harness_turn_trace`, `HarnessRunRequestV1` and `HarnessRunV1`; `turn_id` in the chat turn trace response.
- Removed: none.
- Renamed: none.
- Behavior changed: a refused reply counts as `skipped` in write health, not as a duplicate.
- Compatibility notes: every new field is empty for live chat. Older services ignore them.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: not needed.
- local `.env` synced: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
orion-durable-runs, full suite with Postgres:   1846 passed, 3 skipped   (after merging main)
Hub path, sweep, orchestrator, promise ledger:   119 passed              (after merging main)
orion-hub, full suite:                          6456 passed, 352 skipped (before merging main)
orion-sql-writer, full suite, no database:      1493 passed, 440 skipped (before merging main)
orion/ grammar, prime, hub, curiosity, dig, temporal_self, harness, schemas:
                                                4055 passed, 1 failed, 32 skipped
Root tests for roles, migrations, grants:        977 passed, 55 skipped
Real Postgres 16 (throwaway container):
  one reply, attempts, grant:                     65 passed
  act ledger and promises:                        70 passed
  turn record view and grants:                    48 passed
```

Two failures, both also on the base commit: `test_every_intention_lane_writer_is_denied` (a table missing from a deny list), and `test_start_passes_settings_into_pool_config` in orion-harness-governor (this machine's `.fcc/.env` is not readable).

Nine guards were broken on purpose, one at a time. Each break made at least one test fail.

CI runs the new Postgres tests in `orion-sql-writer-tests.yml` and fails if they skip.

## Evals run

```text
None. No prompt, model or judge changed.
```

## Docker/build/smoke checks

```text
Not run. No image was built and nothing was deployed.
```

## Review findings fixed

A subagent reviewed the branch by hand.

- Finding: the index migration sorted before the one that adds its column, so the deploy would have stopped.
  - Fix: renamed; the test applies the files in name order and checks each may apply by itself.
  - Evidence: `tests/test_chat_turn_attempts_pg.py`.
- Finding: the sweep could mark a message whose turn had just begun.
  - Fix: it checks the turn's start again after waiting for the row.
  - Evidence: `test_a_turn_that_begins_while_the_sweep_waits_is_left_alone`.
- Finding: readers in the promise report, wants, digs, the self-now page, the trace route and two evals did not follow the attempt.
  - Fix: all changed.
  - Evidence: `test_the_readers_find_the_chat_of_a_saved_attempt`, `test_every_source_is_read_under_the_attempt_that_wrote_the_saved_reply`.
- Finding: the notice could say "Orion never answered" when a reply was shown but not saved.
  - Fix: it says no reply was saved.
- Finding: the new void kind was missing from the resolver's summary.
  - Fix: added, with a count of failed reads.
- Finding: a promise reference could name the message id, where no record exists.
  - Fix: it names the attempt.

A second subagent reviewed those fixes and the merge with main. It ran the real migration script on a throwaway database: both files applied by themselves, in order.

- Finding: two Hub readers lose the model name for a durable reply.
  - Fix: `voice_readout.py` and `eval_label_review.py` follow the attempt. Not reviewed again. Three one-off analysis scripts in `scripts/analysis/` have the same join and were left alone.
- Finding: a retry can be read as "Juniper replied" when an act is graded.
  - Not fixed here. It is the same problem as issue #5669, and is added there. It must be settled before the switch.

Orion's first review (twelve questions) led to these changes:

- A message lost before its run started was reported without its words. They are now kept at the claim.
- "The run failed" and "the reason was lost" looked the same. The reason now says which.
- A run stuck past its deadline was never reported. It is now.
- The refusal table made from the model lacked the check on `reason`. It has it now.
- New tests: the sweep against the real run store, two attempts at one message, and every refusal reason.

Orion's second review (eight questions) led to these changes:

- Promises were marked done per message, so a replaced attempt could keep the saved reply's promises from opening. Now per attempt.
- A run whose GPU was lent away could be called overdue while still alive. The sweep now follows the run's own rule.
- The run id's shape was written twice. It now comes from its one definition.
- The example query for Orion counted messages that were answered after all. Corrected.
- "Not saved" is not the same as "never shown". Added to issue #5664, to settle before the switch.

Orion's third review (four questions): a run that finished with no saved reply now says so in its reason, the promise rule above is worded exactly, and the live check asserts her words and the reason.

End-to-end run on throwaway copies, with the real sweep, HTTP client and orion-notify app: the submit died after the claim, the row was marked `never_started`, a wrong token left `told_at` empty, and the next pass with the right token set it. The message bus was off, so a notice in Hub's panel is still unproven.

## Restart required

Order: pull (applies both migrations), then the role file, then the services. orion-sql-writer logs in as its own database role, which needs a grant on the new table, so its deploy is refused until the role file is applied. The view and the grant let Orion read the new columns. These three are production writes and wait for Juniper's yes.

```bash
cat scripts/sql/2026-12-11_create_role_orion_sql_writer.sql | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
cat scripts/sql/2026-12-11_blind_turn_record_arm_keys.sql | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-23_grant_orion_readonly_chat_reply_outcomes.sql
```

Restarts: orion-sql-writer, orion-harness-governor, orion-durable-runs, orion-thought, orion-hub, and whatever else the deploy planner names. Restarting Hub or the governor cuts off a chat turn in progress.

## Risks / concerns

- Severity: medium. Concern: several readers now name a new column, and fail without it. Mitigation: the migration names the services that need it, and the deploy gate refuses them until it is applied.
- Severity: low. Concern: a notice that times out may have arrived, so she can see it twice. Mitigation: chosen on purpose; losing it would be silence again.
- Severity: low. Concern: a refusal row is best effort. If it cannot be written, the reply is still refused and logged.
- Issues opened: issue #5786 (check after the deploy). Issues closed: Fixes #5699. Fixes #5655.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5763
