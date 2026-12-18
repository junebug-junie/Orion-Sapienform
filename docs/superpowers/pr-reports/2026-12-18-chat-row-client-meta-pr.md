## Why this exists

A Hub chat row is supposed to carry the id that ties it to its message. On a rest note, that id links the chat row to the timeline entry. The writer saved "there is no id" as the JSON value null. The merge treats that null as a real value, so the message's id never lands. Since 2026-07-24 that is 715 rows: 712 from Hub Orion (2026-08-13 through 2026-12-17), both rest notes from the 2026-12-18 press, and one older Hub HTTP row. The reply id itself has landed once, ever. The rest-note id has never landed.

## The broader arc

Rest mode: a machine can be turned off on purpose, the button goes through cortex, and Orion is told. Design: `docs/superpowers/specs/2026-12-15-orion-rest-mode-design.md`. The spec says the chat row carries `client_meta.rest_transition_id`, and the timeline event id is `rest_transition:` plus that id. Issue #5233 is the live proof of one press. This is the piece of that proof the writer was dropping. Real power off and on is still not built.

## What came before

- PR #5231 (merged) sent the Rest button through cortex and stored Orion's answer on the rest note. The live proof of that press is issue #5233. Check 6 failed because this link was empty.
- PR #1651 (merged) made one chat row out of three events, and a later event fills only what is still empty. A JSON null counts as filled, which is the hole this closes.

## Related tickets

- One live rest press is still unproved on the running system. Check 6 failed on the rows already written, and check 5 failed because hecate was marked resting and never shut down: issue #5233.
- The 715 rows already stored as JSON null stay wrong until someone repairs them. That repair is a production write, and the message table's metadata is not readable with the read-only role, so it waits: issue #5388.

## What this changes

After this writer is deployed, a new Hub chat row can keep the id the message carried. A new rest note can carry the timeline id. A new typed chat row can carry which message Orion was answering. An empty spark note on the same row is stored as a real empty field too, so it cannot block a later note the way the missing id did.

## What this does not do

- It does not rewrite the 715 rows already stored as JSON null. Those links stay missing. Repair is issue #5388.
- It does not deploy or restart the writer. The running writer still has the bug.
- It does not make check 5 pass, and it does not close issue #5233.
- It is not verified on the running system.
- The Postgres test builds the table from the writer model. It does not check live triggers, database defaults, or a difference between the model and the deployed table.
- It does not read the AI Town mirror or `chat_message.metadata`. The read-only role cannot.

## Summary

- `chat_history_log` and `aitown_chat_history_log` bind Python None as SQL NULL for `client_meta` and `spark_meta`.
- The merge uses `coalesce`. SQL NULL is empty, so the message's object lands whether the turn is written first or last.
- A real object still stores as JSON.
- A throwaway-Postgres test covers both orders, a turn alone, a later empty turn that must not erase an object, and both tables.
- CI job `sql-writer-integration` runs that file on its own database and fails if the test is skipped.

## Outcome moved

The writer can tell "no link yet" from "here is the link." New rows after a deploy can carry `rest_transition_id` and `in_reply_to`.

## Current architecture

One `chat_history_log` row is built from three events. The turn write wins. The message write only fills columns that are still empty. Both JSON columns are JSONB. SQLAlchemy's default binding stored Python None as the JSON value null, and `coalesce` keeps that. The live Hub turn always sends a spark note with keys in it, which is why that column has no JSON null in the last 120 days. An empty spark note becomes Python None before it is published.

## Architecture touched

orion-sql-writer, the two chat-row models, the writer test workflow, and two tests. No bus channel, schema registry, or env key changes. The database columns are already JSONB. Only the binding of a missing value changes.

## Files changed

- `services/orion-sql-writer/app/models/chat_history_log.py`: missing `client_meta` and `spark_meta` bind as SQL NULL
- `services/orion-sql-writer/app/models/aitown_chat_history_log.py`: the mirror columns use the same binding
- `services/orion-sql-writer/tests/test_chat_history_client_meta_pg.py`: both tables, both merge orders, against a real Postgres
- `services/orion-sql-writer/tests/test_chat_history_json_null_sql_shape.py`: the mapper flag, with no database
- `.github/workflows/orion-sql-writer-tests.yml`: the Postgres test runs in CI and must not skip

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: a missing `client_meta` or `spark_meta` is stored as SQL NULL instead of JSON null, on `chat_history_log` and `aitown_chat_history_log`.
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
8 passed in 3.16s
container removed

/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  tests/test_chat_history_json_null_sql_shape.py \
  tests/test_chat_history_turn_coalesce.py \
  tests/test_aitown_chat_history_dual_write.py -q
35 passed in 2.82s
```

The earlier session on this branch reported the rest of the writer suite: 1,470 passed. This session did not re-run that suite. No eval covers this binding.

## Evals run

```text
No eval covers this binding. The Postgres test is the check.
```

## Docker/build/smoke checks

```text
Throwaway postgres:16-alpine, removed after the test. The writer image was not rebuilt. CI's job uses the workflow's Postgres 15 service and a database named chat_history_client_meta_test. That job has not run yet.
```

## Review findings fixed

- Finding: the report said 17 typed Hub rows over 3 days. The live count since 2026-07-24 is 1,824 rows, 715 JSON null, 81 SQL NULL, 1,028 objects.
  - Fix: the report and this description use the live census. No backfill in this change. Repair is issue #5388.
  - Evidence: `scripts/orion_sql_read.py` on 2026-12-18. JSON null by source: hub_orion 712, hub_rest_note 2, hub_http 1. Lifetime `in_reply_to` 1, `rest_transition_id` 0.

- Finding: no CI job ran `test_chat_history_client_meta_pg.py`, so a skip would not fail the build.
  - Fix: `sql-writer-integration` creates `chat_history_client_meta_test` and fails the step if the output contains SKIPPED.
  - Evidence: the step is in `.github/workflows/orion-sql-writer-tests.yml`. Local run with the URI set: 8 passed, no skip line.

- Finding: the Postgres test drove only `chat_history_log`, and nothing asserted `spark_meta` refuses JSON null.
  - Fix: the same test runs against `aitown_chat_history_log` via `model_cls`. Both JSON columns on both models use `none_as_null`, checked without a database and against Postgres (a later empty turn does not erase an object).
  - Evidence: 8 passed on throwaway Postgres; 35 passed including the mapper check and the existing AI Town routing tests.

- Finding: the Postgres test does not prove the deployed table.
  - Fix: none. The report says so. The test builds the table from the model.
  - Evidence: the fixture is `DROP TABLE` then `model.__table__.create`.

- Finding: none material on the follow-up itself. A second review checked `spark_meta` under the turn-wins merge, and the new CI step.
  - Fix: none
  - Evidence: approved. A dict still replaces the stored object. Python None stays SQL NULL, so `coalesce` keeps what was already there. The CI step fails on a real test failure or on `CREATE DATABASE`, and a passing run does not contain SKIPPED.

## Restart required

```text
Not run. After merge, a pull on the primary checkout rebuilds orion-athena-sql-writer. That is a deploy. Chat-row writes stop while that container is down. This session did not measure how long.
```

## Risks / concerns

- Severity: the rows already written stay wrong.
- Concern: check 6 on the 02:22 UTC rest rows stays failed until a new rest press after the writer is deployed. Repair of the 715 rows waits on Juniper.
- Mitigation: issue #5233 stays open. issue #5388 is the repair.

- Severity: low.
- Concern: `spark_meta` has no JSON null in the last 120 days (964 SQL NULL, 685 object, 0 JSON null, 1,649 rows). The flag changes a path the live Hub turn does not hit today.
- Mitigation: the Postgres test checks that an empty value does not erase an object already stored.

Named acceptance check, after `orion-athena-sql-writer` is rebuilt from this change. Not run. A new rest press should write a `hub_rest_note` row whose `client_meta->>'rest_transition_id'`, with `rest_transition:` in front, equals the matching `temporal_self_event.event_id` (issue #5233 check 6). New rows after that deploy should not have `jsonb_typeof(client_meta) = 'null'` when a message carried an object. SQL NULL remains right when nobody sent one. Historical rows stay JSON null.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5385
