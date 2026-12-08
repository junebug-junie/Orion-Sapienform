# Issue #4506: one source_fetches row per dig / self-model invocation

## Summary

- A Bash call that runs two digs, or a dig and a self-model `psql`, now records two internal `source_fetches` rows instead of one.
- Each command on the line is classified on its own, in line order. A dig no longer hides a `psql` on the same line.
- Internal rows gain two optional fields: `tool_use_id` (which tool call) and `invocation_index` (0-based position on the line). Together they identify a row even when two invocations have the same text.
- Web-fetch rows are unchanged, byte for byte (a test pins this).
- The `HARNESS_INTERNAL_SOURCE_FETCHES_ENABLED` gate is unchanged. Off means no internal rows.
- New read-only replay eval runs stored turn steps through the tracker, so the before/after count can be checked on real turns.

## Outcome moved

Epic 1 can now read dig / self-model receipt counts as "how many invocations", not "how many Bash calls with at least one". Replay over the last 7 days of turns that have stored motor steps: 4 turns; 3 unchanged; corr `809d4803-f964-464a-811e-9fd564f765d5` goes from 8 stored rows to 17 (5 Bash calls held several `psql` doors each).

## Current architecture

`ReadingReceiptTracker` (`orion/harness/reading_receipts.py`) kept one pending entry per `tool_use`. For Bash it took the first dig (`dig_invocation`), else the first self-model `psql`, and emitted one row on a good `tool_result`.

## Architecture touched

Harness tool-trace parsing only (runs in harness-governor). Shared schema `SourceFetchEvidenceV1` (nested in `HarnessRunV1`, persisted by sql-writer into `harness_turn_trace.run_artifact`).

## Files changed

- `orion/dig/invocation.py`: `dig_invocations()` lists every dig with its token index. `dig_invocation()` is now the first of these (same result as before).
- `orion/harness/reading_receipts.py`: `_self_model_bash_queries()` lists every self-model `psql`; `internal_bash_reads()` merges digs and psqls in line order; the tracker emits one row per invocation.
- `orion/schemas/reading.py`: optional `tool_use_id`, `invocation_index` on `SourceFetchEvidenceV1`; omitted when unset.
- `orion/harness/tests/test_reading_receipts.py`: the old "one dig row only" test now asserts two rows; new cases for two digs, psql-then-dig order, same dig twice, pipes, loop, `bash -c`, quoted dig words, failed call, gate off, web-row serialization, introspect row.
- `orion/dig/tests/test_dig_invocations.py`: first entry equals `dig_invocation` over fixture lines; `bash -c` index; dig and psql share one token list.
- `orion/harness/evals/internal_source_fetches_replay.py` + test: replay eval.
- `orion/dig/evals/run_digs_live_eval.py`: docstring.
- `docs/superpowers/specs/2026-12-04-cognition-walls-from-embodiment-chat-design.md`: volume unit is now per invocation; note on the count jump at deploy.

## Schema / bus / API changes

- Added: `SourceFetchEvidenceV1.tool_use_id`, `SourceFetchEvidenceV1.invocation_index` (optional, internal rows only).
- Removed: none.
- Renamed: none.
- Behavior changed: internal rows are one per invocation. Every row from one Bash call carries the same `content_chars` (the length of the one shared tool_result). Do not sum `content_chars` across rows that share a `tool_use_id`; no current consumer does.
- Compatibility notes: `SourceFetchEvidenceV1` keeps default `extra` (ignore), so an older Hub or sql-writer drops the new fields without failing. Consumers checked: prediction `turn_self_bets` (`any(is_outside_source_fetch)`, filters on kind), Hub `read_evidence` / world_pulse_read pipeline / stage2 (match web rows by site), Hub reading evals, `run_digs_live_eval`, Epic 1 `self_report_tool_scope` stamp (a run-level boolean, not a count). None assumes one row per tool_use. A loop body counts once: this is a static count of command sites, not executions. A `psql` inside `bash -c` still does not count (unchanged).

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
.venv/bin/python -m pytest -q orion/dig/tests orion/harness/tests orion/harness/evals/test_internal_source_fetches_replay.py orion/world_pulse_read/tests
  1798 passed
services/orion-prediction: tests/test_turn_self_bets.py  51 passed
services/orion-hub: test_reading_turn_listener, reading handoff/dead-url evals, world_pulse_read stage2/pipeline  148 passed
services/orion-sql-writer: tests/test_harness_turn_trace_sql_shape.py  15 passed
services/orion-harness-governor: tests  123 passed, 1 failed (test_fcc_warm_pool_wiring::test_start_passes_settings_into_pool_config, fails the same on main)
orion/fcc/tests: 1 failed (test_claude_spawn::test_fcc_agents_json_is_orions_sandbox_variant_not_the_operator_file, fails the same on main)
scripts/check_integration_seam.py  OK
```

## Evals run

```text
Replay of live corr 47abac6f-b702-4d1f-8b26-3c39f4954da0 (cockpit_turn_sighting motor_hop steps):
  rows_by_kind {self_model: 8}, tool_uses 8, multi_invocation_tool_uses 0  -> equals the 8 stored rows (each Bash had one psql)
Batch replay, 7 days, turns with stored motor steps and internal rows: 4 turns, 3 same, 1 more
  809d4803-f964-464a-811e-9fd564f765d5: stored 8 -> replay 17, 5 multi-invocation tool_uses
```

Before-count on the live corr (read-only, today):

```text
SELECT e->>'kind' AS kind, count(*) AS rows, count(DISTINCT e->>'tool_use_id') AS tool_uses, count(*) FILTER (WHERE (e->>'invocation_index')::int > 0) AS extra_invocations FROM harness_turn_trace h, jsonb_array_elements(h.run_artifact->'source_fetches') e WHERE h.correlation_id = '47abac6f-b702-4d1f-8b26-3c39f4954da0' AND e->>'kind' IN ('dig','self_model') GROUP BY 1 ORDER BY 1
-> self_model|8|0|0   (8 rows, no tool_use_id yet: written before this change)
```

## Docker/build/smoke checks

```text
No Docker build run. Pure Python change in the shared orion package; no dependency, port, or compose change.
```

## Review findings fixed

- Finding: `dig_invocations()` had no direct unit test.
  - Fix: `orion/dig/tests/test_dig_invocations.py`.
  - Evidence: first entry equals `dig_invocation` on 9 fixture lines; index tests pass.
- Finding: per-turn counts jump at the deploy with no marker in the docs.
  - Fix: spec note: compare only rows that carry `invocation_index`, or only rows after the deploy.
  - Evidence: spec diff.
- Finding: `run_digs_live_eval` docstring named the old function.
  - Fix: docstring updated.
  - Evidence: diff.
- Finding: duplicated input checks; `bash -c` branch did full work when only the first dig was needed.
  - Fix: shared `_dig_invocations` helper; `first_only` passed through the nested call.
  - Evidence: dig tests pass.
- Finding: `_PendingCall.url` / `fetch_kind` are only mirrors for internal reads.
  - Fix: comment.
  - Evidence: diff.

## Restart required

Not run by this PR. After merge, from the clean primary `main` checkout:

```bash
scripts/safe_docker_build.sh orion-sql-writer up -d --build
scripts/safe_docker_build.sh orion-harness-governor up -d --build
```

sql-writer first, so the new fields are kept when the governor starts sending them. Internal rows only appear while `HARNESS_INTERNAL_SOURCE_FETCHES_ENABLED=true` on the governor.

Live proof after deploy (UNVERIFIED until then): run a chat turn whose Bash line holds two invocations, then

```sql
SELECT e->>'kind' AS kind, count(*) AS rows, count(DISTINCT e->>'tool_use_id') AS tool_uses, count(*) FILTER (WHERE (e->>'invocation_index')::int > 0) AS extra_invocations FROM harness_turn_trace h, jsonb_array_elements(h.run_artifact->'source_fetches') e WHERE h.correlation_id = '<corr>' AND e->>'kind' IN ('dig','self_model') GROUP BY 1 ORDER BY 1
```

Pass: `extra_invocations > 0` and `tool_uses < rows` for that turn.

## Risks / concerns

- Severity: low. Concern: a per-turn dig / self_model count rises at the deploy line. Mitigation: spec note; new-style rows carry `invocation_index`.
- Severity: low. Concern: `content_chars` repeats across rows of one Bash call. Mitigation: documented on the schema; no consumer sums it.
- Issues opened: issue #4663 (`shell_tokens` puts `;` after newlines inside quotes, so the self-report hook refuses multi-line SQL and query identities are altered). Not fixed here: it widens a fail-closed hook and needs its own review.
- Issues closed: Fixes #4506 (live proof still to run after deploy).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4665
