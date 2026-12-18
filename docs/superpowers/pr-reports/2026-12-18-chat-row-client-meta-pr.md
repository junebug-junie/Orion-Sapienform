## Why this exists

A Hub chat row is supposed to carry the id that ties it to its message. On a rest note, that id is what links the chat row to the timeline entry. The writer saved "there is no id" as the JSON value null. The merge treats that null as a real value, so the message's id never lands. Both rest rows from the 2026-12-18 02:22 UTC press are empty that way, and so are all 17 typed Hub chat rows from the last 3 days. Orion's record of which message was being answered is missing on those rows.

## The broader arc

Rest mode: a machine can be turned off on purpose, the button goes through cortex, and Orion is told. Design: `docs/superpowers/specs/2026-12-15-orion-rest-mode-design.md`. The spec says the chat row carries `client_meta.rest_transition_id`, and the timeline event id is `rest_transition:` plus that id. Issue #5233 is the live proof of one press. This is the piece of that proof the writer was dropping. Real power off and on is still not built.

## What came before

- PR #5231 (merged) sent the Rest button through cortex and stored Orion's answer on the rest note. The live proof of that press is issue #5233. Check 6 failed because this link was empty.
- PR #1651 (merged) made one chat row out of three events, and a later event fills only what is still empty. A JSON null counts as filled, which is the hole this closes.

## Related tickets

- One live rest press is still unproved on the running system. Check 6 failed on the rows already written, and check 5 failed because hecate was marked resting and never shut down: issue #5233.

## What this changes

After this writer is deployed, a new Hub chat row can keep the id the message carried. A new rest note can carry the timeline id. A new typed chat row can carry which message Orion was answering.

## What this does not do

- It does not rewrite rows already stored as JSON null. The two rest rows and the 17 typed Hub rows stay empty.
- It does not deploy or restart the writer. The running writer still has the bug.
- It does not make check 5 pass, and it does not close issue #5233.
- It is not verified on the running system.

## Summary

- `chat_history_log.client_meta` and `aitown_chat_history_log.client_meta` bind Python None as SQL NULL.
- The merge uses `coalesce`. SQL NULL is empty, so the message's object lands whether the turn is written first or last.
- A real object still stores as JSON.
- A throwaway-Postgres test covers both orders, and the case of a turn alone.

## Outcome moved

The writer can tell "no link yet" from "here is the link." New rows after a deploy can carry `rest_transition_id` and `in_reply_to`.

## Current architecture

One `chat_history_log` row is built from three events. The turn write wins. The message write only fills columns that are still empty. `client_meta` is JSONB. SQLAlchemy's default binding stored Python None as the JSON value null, and `coalesce` keeps that.

## Architecture touched

orion-sql-writer, the two chat-row models, and one test. No bus channel, schema registry, or env key changes. The database column is already JSONB. Only the binding of a missing value changes.

## Files changed

- `services/orion-sql-writer/app/models/chat_history_log.py`: missing `client_meta` binds as SQL NULL
- `services/orion-sql-writer/app/models/aitown_chat_history_log.py`: the mirror column uses the same binding
- `services/orion-sql-writer/tests/test_chat_history_client_meta_pg.py`: both merge orders against a real Postgres

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: a missing `client_meta` is stored as SQL NULL instead of JSON null, on `chat_history_log` and `aitown_chat_history_log`.
- Compatibility notes: a reader that treated both empties as empty still works. A reader that looked for `jsonb_typeof(client_meta) = 'null'` will see SQL NULL on new rows. Rows already stored as JSON null stay that way. `coalesce` still treats a stored JSON null as a value, so a later message does not replace one.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
docker run --rm --name pg-chat-meta-5233 -e POSTGRES_PASSWORD=t -p 127.0.0.1:55521:5432 postgres:16-alpine
ORION_TEST_PG_URI=postgresql://postgres:t@127.0.0.1:55521/postgres \
  /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  tests/test_chat_history_client_meta_pg.py -q
3 passed in 3.06s
container removed

/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  tests/test_chat_history_turn_coalesce.py tests/test_aitown_chat_history_dual_write.py -q
34 passed in 2.83s
```

The earlier session on this branch reported the rest of the writer suite: 1,470 passed. This session did not re-run that suite.

## Evals run

```text
No eval covers this binding. The Postgres test is the check.
```

## Docker/build/smoke checks

```text
Throwaway postgres:16-alpine, removed after the test. The writer image was not rebuilt.
```

## Review findings fixed

- Finding: none material. The review checked the turn write, the message fill, both column flags, the test that CI skips without a throwaway database, the drop-table fixture, and that a stored JSON null is still a value to `coalesce`.
  - Fix: none
  - Evidence: review approved commit d29403efec. The three Postgres tests were re-run after that and passed.

## Restart required

```text
Not run. After merge, a pull on the primary checkout rebuilds orion-athena-sql-writer. That is a deploy. Chat-row writes stop while that container is down. This session did not measure how long.
```

## Risks / concerns

- Severity: the rows already written stay wrong.
- Concern: check 6 on the 02:22 UTC rest rows stays failed until those rows are written again, or until a new rest press after the writer is deployed. A backfill is a production write and is not in this change.
- Mitigation: issue #5233 stays open.

- Severity: low.
- Concern: the AI Town mirror gets the same binding and has no separate Postgres test.
- Mitigation: the Hub bug is the primary table, which the test covers. The mirror test still checks that both columns are JSONB.

## PR link

Filled in after the pull request opens.
