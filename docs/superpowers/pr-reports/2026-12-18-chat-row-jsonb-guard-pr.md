## Why this exists

The chat-row merge walks every column. A later JSON column that forgets to store a missing value as a real empty field would block the message's id again. The test that was merged only names the two columns that exist today, so that later column would pass. The merged report also still says the writer is not deployed. The writer was rebuilt at 2026-12-18 05:17:30 UTC.

## The broader arc

Rest mode: a machine can be turned off on purpose, the button goes through cortex, and Orion is told. Design: `docs/superpowers/specs/2026-12-15-orion-rest-mode-design.md`. Issue #5233 is the live proof of one press. PR #5385 made a missing link store as empty so the real one can land. This is the guard that stops the same hole opening on the next JSON column. Real power off and on is still not built.

## What came before

- PR #5385 (merged, commit ec74cdcde) made a missing `client_meta` and `spark_meta` store as SQL NULL. The test that enumerates every JSON column was committed after that merge and is not on main.
- PR #1651 (merged) made one chat row out of three events, and a later event fills only what is still empty. A JSON null counts as filled.

## Related tickets

- One live rest press is still unproved. A Hub reply stamp did land after the rebuild, on row `a4f11ae1-3de5-485e-a985-d4f5fb33365c`. `rest_transition_id` is still absent. Juniper presses Rest for that check: issue #5233.
- The 715 older rows stay wrong. The timeline does not say which chat row gets which rest id, and the reply ids need a column the read-only role cannot see: issue #5388.
- Chat envelopes published while the writer is down are still not kept: issue #3935.

## What this changes

The test fails if any JSON or JSONB column on either chat table stores a missing value as JSON null. The old report no longer says the running writer still has the bug.

## What this does not do

- It does not deploy or restart anything. The running writer already has the binding from PR #5385. It does not have this test.
- It does not write a new chat row, press Rest, or reply to an outreach message.
- It does not repair the 715 older rows, and it does not close issue #5233.
- It does not prove the empty-field path. The one Hub row since the rebuild carries objects, not an empty `client_meta`. `rest_transition_id` has still never landed.

## Summary

- `test_jsonb_columns_bind_a_missing_value_as_sql_null` walks every JSON and JSONB column on both chat models and requires `none_as_null`.
- It still requires `client_meta` and `spark_meta` to be among those columns, and the two tables to carry the same set.
- The merged report's deploy sentence now names 2026-12-18 05:17:30 UTC.

## Outcome moved

A new JSON column on the chat row cannot ship without the empty-field binding.

## Current architecture

`_chat_history_conflict_updates` applies `coalesce` to every column of the row. Only string columns get `nullif`. JSON columns need `none_as_null` or Python None becomes the JSON value null, which `coalesce` keeps.

## Architecture touched

One writer test and one sentence in the merged report. No schema, bus, or env change.

## Files changed

- `services/orion-sql-writer/tests/test_aitown_chat_history_dual_write.py`: every JSON and JSONB column, not a fixed pair
- `docs/superpowers/pr-reports/2026-12-18-chat-row-client-meta-pr.md`: the deploy sentence
- `docs/superpowers/pr-reports/2026-12-18-chat-row-jsonb-guard-pr.md`: this report

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none in the writer. The running binding is unchanged.
- Compatibility notes: none

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
Negative proof. none_as_null was taken off chat_history_log.spark_meta only.
client_meta and the mirror table stayed flagged. The line was put back.
That removal is not in this commit.

/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest -q \
  tests/test_aitown_chat_history_dual_write.py::TestMirrorTableSchemaParity

FAILED tests/test_aitown_chat_history_dual_write.py::TestMirrorTableSchemaParity::test_jsonb_columns_bind_a_missing_value_as_sql_null
tests/test_aitown_chat_history_dual_write.py:377: AssertionError: chat_history_log.spark_meta binds None as JSON null
1 failed, 3 passed, 1 warning in 2.79s

After the flag was restored, the same command:

4 passed, 1 warning in 3.11s
```

## Evals run

```text
No eval covers this flag. The unit test is the check.
```

## Docker/build/smoke checks

```text
None. The running writer was not rebuilt for this change.
```

## Review findings fixed

- Finding: the merged test names only `client_meta` and `spark_meta`, so a later JSON column would not be checked. A pass only shows the filter found the columns that already exist.
  - Fix: the test enumerates every JSON and JSONB column on both models.
  - Evidence: with `none_as_null` removed from `chat_history_log.spark_meta` only, `TestMirrorTableSchemaParity` failed at `tests/test_aitown_chat_history_dual_write.py:377` with `AssertionError: chat_history_log.spark_meta binds None as JSON null`. 1 failed, 3 passed, in 2.79s. The flag was restored. The same class then passed, 4 tests, in 3.11s.

## Restart required

```text
Not run. This change is a test and a report sentence.
```

## Risks / concerns

- Severity: low.
- Concern: the running image was built from main before this test. The binding is in that image. The enumeration is not.
- Mitigation: this pull request. Issue #5233 stays open until a new row carries the link.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5390
