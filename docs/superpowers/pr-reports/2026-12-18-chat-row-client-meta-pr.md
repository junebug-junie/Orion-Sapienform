## Why this exists

A Hub chat row is supposed to carry the id that ties it to its message. On a rest note, that id is what links the chat row to the timeline. The writer saved "there is no id" as the JSON value null. The merge treats that null as a real value, so the message's id never lands. Orion's census on this pull request, which this session did not re-read on the live table: since 2026-07-24, 715 rows carry JSON null in `client_meta` and 81 are SQL NULL. By source, that JSON null is 712 `hub_orion` rows from 2026-08-13 to 2026-12-17, 2 `hub_rest_note` rows, and 1 `hub_http` row. The earlier "17 rows in 3 days" was only the window that was checked first. The hole is every Hub row the unified lane has written.

## The broader arc

Rest mode: a machine can be turned off on purpose, the button goes through cortex, and Orion is told. Design: `docs/superpowers/specs/2026-12-15-orion-rest-mode-design.md`. The spec says the chat row carries `client_meta.rest_transition_id`, and the timeline event id is `rest_transition:` plus that id. Issue #5233 is the live proof of one press. This is the piece of that proof the writer was dropping. Real power off and on is still not built.

## What came before

- PR #5231 (merged) sent the Rest button through cortex and stored Orion's answer on the rest note. The live proof of that press is issue #5233. Check 6 failed because this link was empty.
- PR #1651 (merged) made one chat row out of three events, and a later event fills only what is still empty. A JSON null counts as filled, which is the hole this closes.

## Related tickets

- One live rest press is still unproved on the running system. Check 6 failed on the rows already written, and check 5 failed because hecate was marked resting and never shut down: issue #5233. After the writer is rebuilt, Juniper presses Rest. The check is a count of at least one new row whose `client_meta` contains `rest_transition_id`.
- The 715 rows already stored stay wrong. The timeline has the rest ids, and it does not say which chat row they belong to. The reply ids need `chat_message.metadata`, which the read-only role cannot see: issue #5388.
- Chat envelopes published while the writer is down are not kept. That loss is already tracked, and this change does not move those channels: issue #3935.

## What this changes

After this writer is deployed, a new Hub chat row can keep the id the message carried. A new rest note can carry the timeline id. A new typed chat row can carry which message Orion was answering. A turn that omits `spark_meta` stores the same kind of empty, so that column cannot grow the same hole.

## What this does not do

- It does not rewrite rows already stored as JSON null. Orion counted 715 of those. Turning them into SQL NULL would not put the link back: the link was dropped when the row was written. Lifetime, Orion counted one row with `in_reply_to` and none with `rest_transition_id`.
- It does not read `chat_message.metadata`, which is where a later recovery would look. The read-only role cannot see that column. A repair is a production write: issue #5388.
- It does not deploy or restart the writer. The running writer still has the bug.
- It does not make check 5 pass, and it does not close issue #5233.
- It is not verified on the running system. This session did not read `aitown_chat_history_log` live.

## Summary

- `chat_history_log` and `aitown_chat_history_log` bind a missing `client_meta` and a missing `spark_meta` as SQL NULL.
- The merge uses `coalesce`. SQL NULL is empty, so the message's object lands whether the turn is written first or last.
- A real object still stores as JSON.
- A JSON null already stored is still a value. A later message does not replace it.
- A throwaway-Postgres test covers both merge orders, a turn alone, the already-stored JSON null, and both tables.
- A unit test checks the binding flag on every JSONB column of both models. It runs with no database.
- CI runs the Postgres test in `sql-writer-integration`, and fails the job if that test is skipped.

## Outcome moved

The writer can tell "no link yet" from "here is the link." New rows after a deploy can carry `rest_transition_id` and `in_reply_to`.

## Current architecture

One chat row is built from three events. The turn write wins. The message write only fills columns that are still empty. The turn envelope does not carry `client_meta`. The two message envelopes do. The writer validates the turn with `model_dump()`, which emits None for an omitted field. `client_meta` and `spark_meta` are JSONB. SQLAlchemy's default binding stored that None as the JSON value null, and `coalesce` keeps that. Hub's turn builders send a `spark_meta` dict, which is why that column has no JSON null in the live census. Nothing in the writer kept it that way.

## Architecture touched

orion-sql-writer, the two chat-row models, the Postgres test, the column-parity test, and the sql-writer CI workflow. No bus channel, schema registry, or env key changes. The database columns are already JSONB. Only the binding of a missing value changes.

## Files changed

- `services/orion-sql-writer/app/models/chat_history_log.py`: missing `client_meta` and `spark_meta` bind as SQL NULL
- `services/orion-sql-writer/app/models/aitown_chat_history_log.py`: the mirror columns use the same binding
- `services/orion-sql-writer/tests/test_chat_history_client_meta_pg.py`: both merge orders, both tables, against a real Postgres
- `services/orion-sql-writer/tests/test_aitown_chat_history_dual_write.py`: the binding flag on every JSONB column of both models
- `.github/workflows/orion-sql-writer-tests.yml`: the Postgres test runs in the integration job and must not skip

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: a missing `client_meta` or `spark_meta` is stored as SQL NULL instead of JSON null, on `chat_history_log` and `aitown_chat_history_log`.
- Compatibility notes: a reader that treated both empties as empty still works. A reader that looked for `jsonb_typeof(client_meta) = 'null'` or the same on `spark_meta` will see SQL NULL on new rows. Rows already stored as JSON null stay that way. `coalesce` still treats a stored JSON null as a value, so a later message does not replace one.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
Throwaway Postgres 16.6 on 127.0.0.1:55521, data dir /tmp/pgdata, trust auth, not the live database.
PYTHONPATH=/tmp/pydeps:.:services/orion-sql-writer \
  ORION_TEST_PG_URI=postgresql://postgres@127.0.0.1:55521/postgres \
  python3 -m pytest -q -p no:cacheprovider \
  services/orion-sql-writer/tests/test_chat_history_client_meta_pg.py
8 passed in 2.44s

PYTHONPATH=/tmp/pydeps:.:services/orion-sql-writer python3 -m pytest -q -p no:cacheprovider \
  services/orion-sql-writer/tests/test_aitown_chat_history_dual_write.py \
  services/orion-sql-writer/tests/test_chat_history_turn_coalesce.py
35 passed in 2.40s
```

Removing `none_as_null` from `chat_history_log.client_meta` made the flag test fail (`chat_history_log.client_meta binds None as JSON null`) and made `test_turn_first_then_message_keeps_the_message_client_meta[chat_history_log]` fail (`assert None == {rest_transition_id: ...}`). The flag was put back. The Postgres test was re-run and passed.

The earlier session on this branch reported the rest of the writer suite: 1,470 passed. This session did not re-run that suite.

Keep-up run, 2026-12-18 04:53 UTC. A second copy of this fix had been committed in this worktree and never pushed. It was merged in, not rewritten. The pushed version was kept. One test only that copy had was added: a later turn with an empty value does not erase a stored object (`test_a_later_turn_with_empty_json_does_not_erase_the_objects`). origin/main was merged in.

```text
Throwaway Postgres 16 on 127.0.0.1:55533 (initdb in /tmp, removed after), not the live database.
ORION_TEST_PG_URI=postgresql://postgres@127.0.0.1:55533/postgres PYTHONPATH=.:services/orion-sql-writer \
  python -m pytest -q -p no:cacheprovider services/orion-sql-writer/tests/test_chat_history_client_meta_pg.py \
  services/orion-sql-writer/tests/test_aitown_chat_history_dual_write.py services/orion-sql-writer/tests/test_chat_history_turn_coalesce.py
45 passed

With none_as_null taken off chat_history_log.client_meta: 5 failed, including the new later-turn test. Flag restored.
```

## Evals run

```text
No eval covers this binding. The Postgres test is the check.
```

## Docker/build/smoke checks

```text
No Docker on this machine. Postgres 16.6 was the embedded binary, started with initdb, stopped only when this session ends. The writer image was not rebuilt.
```

## Review findings fixed

- Finding: the report said 17 Hub rows in 3 days. Orion's census is 715 JSON-null rows since 2026-07-24, almost all `hub_orion`.
  - Fix: the report now uses that census, and says this session did not re-read the live table.
  - Evidence: Orion's review on PR #5385. The code path that emits None has been in `ChatHistoryTurnV1.model_dump()` since the unified lane started passing `client_meta` only on the message envelopes (`orion/hub/turn_orchestrator.py`, the publish function).

- Finding: no named check for after the deploy.
  - Fix: named below, under Risks. It is not run here. The writer is not deployed.
  - Evidence: the Postgres test is the pre-deploy check. The live check waits on a new row.

- Finding: `spark_meta` uses the same merge and had no `none_as_null`. Live it is clean because callers send a dict. Nothing stopped the hole from coming back.
  - Fix: the same binding, and a unit test that every JSONB column on both models has the flag. The Postgres test writes `spark_meta: None` and reads SQL NULL.
  - Evidence: with the flag removed, the unit test and the turn-then-message Postgres test both failed. With the flag restored, 8 Postgres tests passed.

- Finding: no CI job ran `test_chat_history_client_meta_pg.py`. The unit job collects it and skips it, because `ORION_TEST_PG_URI` is unset there. The integration job lists other Postgres files and did not list this one.
  - Fix: a step in `sql-writer-integration`, on its own database `chat_meta_test`, that fails if the test is skipped.
  - Evidence: the workflow file. This session cannot run GitHub Actions.

- Finding: the Postgres test built the table from the model. It did not prove a live trigger, default, or generated column, and it did not write the mirror table.
  - Fix: the test now writes both tables, and says in its header that it does not apply deployed DDL. The report says the same. The repo's SQL for these tables adds columns and creates no trigger on `client_meta`.
  - Evidence: `services/orion-sql-db/manual_migration_aitown_chat_history_log_v1.sql` and the later ALTER files. No model-to-deployed-table check exists. The live table is UNVERIFIED.

- Finding: the three tests called `upsert_chat_history_row` on the Hub table only. They did not call `_resolve_chat_history_model_cls`.
  - Fix: the Postgres test now passes each model class into that same upsert. Routing only picks the class. The merge and the binding are what this bug is, and both classes are written.
  - Evidence: the parametrized test. This session did not census the mirror live.

## Restart required

```text
Not run. After merge, a pull on the primary checkout rebuilds orion-athena-sql-writer. That is a deploy. Chat history is pub/sub (orion:chat:history:log and orion:chat:history:turn). A message published while that container is down is not stored and is not replayed. The only stream this service reclaims on boot is the gpu-pool stream, which is not the chat row. How long this rebuild takes is UNVERIFIED. An older rebuild's time is on issue #3935 and is not this one.
```

## Risks / concerns

- Severity: the rows already written stay wrong.
- Concern: check 6 on the 02:22 UTC rest rows stays failed until a new rest press after the writer is deployed. A backfill is a production write and is not in this change. At 715 rows, flipping JSON null to SQL NULL still would not restore the ids.
- Mitigation: issue #5233 stays open.

- Severity: the post-deploy check is not run by this change.
- Concern: the running writer still drops the link until it is rebuilt.
- Mitigation: after Juniper rebuilds the writer and presses Rest once, the check is `count(*) WHERE client_meta ? 'rest_transition_id'` at least 1, and that id with `rest_transition:` in front equals the new timeline event. The two rows already stored cannot pass it. If nobody presses Rest, check 6 stays open. This session does not press it. The same check is on issue #5233.

- Severity: low.
- Concern: the Postgres test builds the table from the model. A live trigger, default, or generated column would not show up here.
- Mitigation: the repo SQL for these tables has none of those on `client_meta`. The live definition was not compared. UNVERIFIED.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5385
