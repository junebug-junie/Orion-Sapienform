# A durable chat message never ends in silence, and every attempt can be found

Issues #5699 and #5655. One PR. Nothing submits a durable chat turn yet; both must be settled before the switch.

## What changes

**Every attempt is findable (issue #5655)**
- `harness_turn_trace.chat_correlation_id` (new, nullable, partial index in its own file): the message an attempt answered. Hub puts it on
  `HarnessRunRequestV1`, the governor copies it to `HarnessRunV1`, orion-sql-writer stores it. Live chat leaves it NULL:
  there the turn id is the message id.
- `chat_history_log.reply_turn_id` (new, nullable; also on the AI Town table): the attempt whose text is saved.
- Readers that go from a chat row to its turn record use `coalesce(reply_turn_id, correlation_id)`.
- A promise ref names the attempt (`harness_turn_trace:<turn id>#promises_made[i]`), so it points at a record that exists.

**A message never ends in silence (issue #5699)**
- Hub sweeps `chat_turn_path` every minute. A claimed message is unanswered when no reply is saved and either its run ended
  over 10 minutes ago or no run was ever registered 10 minutes after the claim. A run that has not ended counts as alive.
- One atomic UPDATE gives the message to live (`path = 'live'`), so a late turn is refused, and stores `unanswered_reason`.
- Then Hub tells Juniper in the Hub attention panel, with her words and the reason, and stores `told_at`. A failed notice is
  retried on the next pass. A crash between the two steps loses nothing.
- Hub does not write the reply by itself. She may no longer want an answer, and an old question answered late can land in the
  middle of another conversation.

**A refused reply is stored (issue #5699)**
- New table `chat_reply_refusal`: message, turn id, run, attempt, what was saved instead. No copy of the text: the turn
  record keeps it.
- A refusal is no longer counted as a duplicate write. It counts as `skipped` ("the writer chose not to write").

## Where this differs from the notes on issue #5699

The notes said to void the `hub.chat_reply` act on a refusal. That would be wrong. A refusal happens only when another reply
is already saved for the message, and that act is keyed on the message, so it is the saved reply's act too. It stays true.
What is false is a promise made in the unsaved text. Such a promise is not shown as open, Prime cannot take it on, and it
closes `void:reply_not_saved`, never graded.

## Not in this PR

The switch itself, issues #5656, #5664 and #5669.

## Deploy

Migrations first (automatic on pull), then by hand with Juniper's yes: the orion_sql_writer role file, and two read grants for
Orion (the turn record view and the new columns). Restarts: orion-sql-writer, orion-harness-governor, orion-durable-runs,
orion-hub, and whatever else the planner names.
