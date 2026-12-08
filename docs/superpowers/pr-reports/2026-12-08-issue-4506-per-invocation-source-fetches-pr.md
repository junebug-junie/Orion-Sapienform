# Issue #4506: one source_fetches row per dig / self-model invocation

## Summary

- A Bash call that runs two digs, or a dig and a self-model `psql`, now records two internal `source_fetches` rows instead of one.
- Each command on the line is classified on its own, in line order. A dig no longer hides a `psql` on the same line.
- Internal rows gain two optional fields: `tool_use_id` (which tool call) and `invocation_index` (0-based position on the line). Together they identify a row even when two invocations have the same text.
- Web-fetch rows are unchanged, byte for byte (a test pins this).
- The `HARNESS_INTERNAL_SOURCE_FETCHES_ENABLED` default is now on (was off) in all four places: governor `settings.py`, `docker-compose.yml`, `.env_example`, and the runtime reader in `reading_receipts.py`. `false` still turns internal rows off. Prediction's `fetches_outside` bets are protected by the consumer's kind filter (`is_outside_source_fetch` keeps only `web_fetch`), not by this default.
- Internal rows carry `result_error_lines`: how many lines of the Bash output read as an error by the repo's one error-text check (`looks_like_error_text`). Coarse: shared by every row of the call, and an argparse `usage: … error:` line is not matched.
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

- Added: `SourceFetchEvidenceV1.tool_use_id`, `SourceFetchEvidenceV1.invocation_index`, `SourceFetchEvidenceV1.result_error_lines` (optional, internal rows only).
- Removed: none.
- Renamed: none.
- Behavior changed: internal rows are one per static command site. Internal rows carry `content_chars=0`: one Bash output cannot be split by command (not `None`, because an older Hub validates it as a required int inside `HarnessRunV1`). The reading lane (`source_page_candidates`) now skips internal rows by kind. A quoted newline no longer ends a command in `shell_tokens` (issue #4663), so multi-line `-c` SQL keeps its text and passes the self-report hook when it is one SELECT.
- Compatibility notes: `SourceFetchEvidenceV1` keeps default `extra` (ignore), so an older Hub or sql-writer drops the new fields without failing. Consumers checked: prediction `turn_self_bets` (`any(is_outside_source_fetch)`, filters on kind), Hub `read_evidence` / world_pulse_read pipeline / stage2 (match web rows by site), Hub reading evals, `run_digs_live_eval`, Epic 1 `self_report_tool_scope` stamp (a run-level boolean, not a count). None assumes one row per tool_use. A loop body counts once: this is a static count of command sites, not executions. A `psql` inside `bash -c` still does not count (unchanged).

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- Changed default: `HARNESS_INTERNAL_SOURCE_FETCHES_ENABLED` false → true (settings, compose, `.env_example`, runtime reader).
- `.env_example` updated: yes (that default and its comment).
- local `.env` synced: not needed. The live governor `.env` already sets the key (line 192), so the live value does not change.
- Governors that run without the key: none found. Only `services/orion-harness-governor` builds a `ReadingReceiptTracker` (`orion/harness/runner.py:745`); no standby or second-host governor is in the repo's compose files or `config/integration/host_reach.yaml`. CI tests pass `record_internal_reads` explicitly.
- skipped keys requiring operator action: none

## Tests run

```text
.venv/bin/python -m pytest -q orion/dig/tests orion/harness/tests orion/harness/evals/test_internal_source_fetches_replay.py orion/world_pulse_read/tests
Current at the Orion round-3 head (after merging origin/main):
.venv/bin/python -m pytest -q orion/harness/tests orion/dig/tests orion/schemas orion/world_pulse_read/tests
  1955 passed
services/orion-prediction: tests/test_turn_self_bets.py  51 passed
services/orion-hub: tests/test_reading_turn_listener.py  8 passed
services/orion-sql-writer: tests/test_harness_turn_trace_sql_shape.py  15 passed
services/orion-harness-governor: tests  126 passed, 1 failed (test_fcc_warm_pool_wiring::test_start_passes_settings_into_pool_config, fails the same on main)
(Earlier rounds reported 1798 on a narrower set, and 65 / 873 on single files; those numbers are superseded.)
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

Orion round 1:

- Finding: the proof query passed on old rows.
  - Fix: require `tool_uses > 0` and `keyed = n`; name the corr first.
  - Evidence: same query asserted in the new Postgres round-trip test.
- Finding: inflation estimate rested on 4 turns.
  - Fix: static replay of 30 days of Hub chat turns (54 turns, 291 calls, 399 sites); post-deploy measure in issue #4687.
  - Evidence: spec note.
- Finding: shared `content_chars` misattributes bytes; reading lane had no kind filter.
  - Fix: internal rows carry 0; `source_page_candidates` skips internal kinds.
  - Evidence: `test_internal_rows_are_never_source_read_evidence`.
- Finding: a failed first site still mints a row.
  - Fix: documented as "invoked, not succeeded"; real-turn test; issue #4686.
  - Evidence: `test_real_failed_site_still_mints_when_the_bash_call_exits_zero`.
- Finding: restart list named sql-writer, missed Hub.
  - Fix: governor + Hub; sql-writer dropped.
  - Evidence: Restart section.
- Finding: synthetic bodies only; no Postgres round-trip.
  - Fix: real stored-step fixtures + `services/orion-sql-writer/tests/test_harness_turn_trace_source_fetches_integration.py` (in CI's must-not-skip list).
  - Evidence: passed against a throwaway postgres:16 container.
- Finding: unit asymmetries unnamed; issue #4663.
  - Fix: schema + spec name them, "command sites"; #4663 fixed in the shared lexer.
  - Evidence: `orion/dig/tests/test_shell_tokens_quoted_newlines.py`.

Code-review subagent:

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

Not run by this PR. After merge, from the clean primary `main` checkout, in one window:

```bash
scripts/safe_docker_build.sh orion-harness-governor up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
```

sql-writer does not need a rebuild: it stores `run_artifact` as pass-through jsonb (round-trip test added). The governor makes the rows. Hub re-serializes `source_fetches` into the reading frame (`orion/hub/turn_orchestrator.py:603`) with its own copy of the schema, so an old Hub drops the two new fields from that frame, and only Hub carries the new reading-lane kind filter. Internal rows only appear while `HARNESS_INTERNAL_SOURCE_FETCHES_ENABLED=true` on the governor.

Live proof after deploy (UNVERIFIED until then). Name the corr first: a chat turn whose Bash line holds two sites. Then:

```sql
SELECT count(*) AS n, count(DISTINCT e->>'tool_use_id') AS tool_uses, count(*) FILTER (WHERE e ? 'invocation_index') AS keyed, count(*) FILTER (WHERE (e->>'invocation_index')::int > 0) AS extra FROM harness_turn_trace h, jsonb_array_elements(h.run_artifact->'source_fetches') e WHERE h.correlation_id = '<corr>' AND e->>'kind' IN ('dig','self_model')
```

Pass: `tool_uses > 0`, `keyed = n`, and `extra > 0`. Old rows fail `keyed = n` and `tool_uses > 0` (corr 47abac6f gives n=8, tool_uses=0, keyed=0). Tracked in issue #4687.

## Risks / concerns

- Severity: low. Concern: a per-turn dig / self_model count rises at the deploy line. Static replay of 30 days of Hub chat turns: 291 Bash calls hold 399 sites (about 1.37x). Durable and curiosity runs cannot be replayed (no stored steps). Mitigation: spec note; new-style rows carry `invocation_index`; issue #4687 measures it at deploy+7d.
- Severity: low. Concern: a row means "site invoked in a non-error Bash call", not "command succeeded". Mitigation: documented in schema, Epic 0b and Epic 1 specs; real-turn fixture test; issue #4686 for per-site outcome.
- Severity: low. Concern: the issue #4663 fix changes the shared shell lexer, which also feeds the fail-closed self-report hook. Mitigation: a quoted newline now stays inside its word; an unquoted newline still ends a command; tests prove a second statement across lines, and a non-psql command on the next line, are still refused.
- Issues opened: issue #4663 (fixed here), issue #4686, issue #4687.
- Issues closed: Fixes #4506, Fixes #4663 (live proof for #4506 in issue #4687).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4665

## Orion round 2 (keep-up run, 2026-12-08)

- **Live size census.** Read as `orion_readonly` over 7 days: 1,079 internal rows (897 `self_model`, 182 `dig`), every one with `content_chars > 0`. So the size problem covers the whole live internal population, not an edge case. After deploy, new internal rows carry `content_chars=0`.
- **Reading lane.** The kind filter in `source_page_candidates` changes no reading verdict today. An internal row's `url` is a command string with no host, so `same_site` already refused it, and the document path only accepts Hub's snapshot tool. It is defence in depth.
- **Inflation outside chat.** Chat holds only 19 of the 1,079 internal rows. Curiosity and durable runs store no motor steps, so their inflation cannot be estimated before deploy. Issue #4687's deploy+7d query counts sites per Bash call from `tool_use_id`, which needs no replay, and now splits by `workflow`.
- **Query text changes shape.** Old psql identities carry a ` ;` where a newline sat inside quoted SQL (498 of 850 psql identities in 7 days). New identities keep the newline. No measure in this PR or issue #4687 keys on identity text; they count by `tool_use_id` and `invocation_index`. Do not compare identity text across the deploy.
- **Switch default.** Live runs with `HARNESS_INTERNAL_SOURCE_FETCHES_ENABLED=true` from the primary checkout's `services/orion-harness-governor/.env`. The `.env_example`, compose default, settings default and the runtime reader default were all false, so a recreate without the key would have closed the Epic 1 lane. All four now default to true.
- **Fixture provenance.** `multi_psql_809d4803` and `dig_plus_quoted_dig_d464da09` are captured live steps. `derived_mixed_fail_ok` is built from the d464da09 shape. The real multi-site case is the four-psql turn; a captured turn with several real digs on one line does not exist in replayable history yet, so issue #4687's post-deploy check is where that is proven.
