## Summary

- A killed durable-run turn whose saved session is too big to reload no longer restarts from nothing. The retry starts a new session whose prompt is the task plus a short digest of what the killed session already did.
- The digest is read from the saved transcript file by plain code (no model call): each tool call, the start of its result (or "no result" when the session died on it), the session's interim notes, any CLI compaction summary, and its last words. Secrets are scrubbed. It is trimmed keep-start-and-newest-end, like `keep_ends`.
- New reason `compacted_transcript` on the `fcc_session_resume_decision` log line (with `carry_chars=`) and in the final frame's `metadata.session_resume` (`carry_chars`).
- Rollback: `HARNESS_FCC_RESUME_COMPACT_MAX_CHARS=0` restores the old fresh start (reason `transcript_exceeds_lane_window`).
- Review fixes: the digest survives a kill before the new session writes a transcript; the transcript is parsed off the event loop; long runs of `<`/`>` can no longer forge a fence line (also fixed in `session_threads.core._quote`).

## Outcome moved

Session round-ups (Orion's PR reviews) that are killed mid-work (pool take-back, restart) and grew past the resume window kept losing all their work: 3 of 16 round-up resume decisions on 2026-12-07/08 were `transcript_exceeds_lane_window`, plus one more at 07:58 on 12-08. Those retries now continue from a digest of the killed work.

## Current architecture

`orion/harness/session_resume.py` `plan_attempt` decides, per durable-run attempt, whether to `claude -p --resume` the killed session. `fcc_motor.run_fcc_turn` passes `window_chars = max_context_chars(lane_n_ctx) * 0.6`. A transcript estimated at or above that started a fresh session with only the original prompt. Durable-runs (`harness_smoke_graph.py`) carries a cut-short draft to the retry only when the motor stopped the turn itself (timeout, stall, ceiling); a kill from outside carries nothing.

## Architecture touched

- `orion/harness/session_resume.py`: `transcript_digest`, `compact_room`, `compacted_prompt`, `ResumePlan.carry`, reason `compacted_transcript`; the registry record keeps `carry` so a later compaction (or a kill before the new transcript exists) still carries the earlier digest.
- `orion/harness/fcc_motor.py`: passes `prompt_chars`; runs `plan_attempt` in `asyncio.to_thread`; on a compacted plan the prompt (argv and `drive_kwargs["prompt"]`, used by the context estimate) becomes task + digest.
- `orion/session_threads/core.py`: `_quote` breaks every run of 3+ `<` (a 3-run reads exactly as before).
- Governor env: `HARNESS_FCC_RESUME_COMPACT_MAX_CHARS`.

## Files changed

- `orion/harness/session_resume.py`: digest + compaction decision.
- `orion/harness/fcc_motor.py`: wiring, off-loop planning, log field.
- `orion/session_threads/core.py`: long angle-bracket runs in `_quote`.
- `orion/harness/tests/test_session_resume.py`: 17 new tests (fixture transcript JSONL in the live CLI shape).
- `services/orion-hub/tests/test_session_threads_core.py`: `_quote` regression test.
- `services/orion-harness-governor/.env_example`, `docker-compose.yml`: new key.
- this report.

## Schema / bus / API changes

- Added: `metadata.session_resume.carry_chars` (only on compacted attempts); reason value `compacted_transcript`; registry JSON field `carry` (host-local file under the governor's claude home; `orion/dig/digs.py` reads only `key`/`generation`).
- Removed: none. Renamed: none.
- Behavior changed: an oversized transcript now yields a fresh session with a digest instead of a fresh session with nothing.
- Compatibility notes: no bus or schema registry change.

## Env/config changes

- Added keys: `HARNESS_FCC_RESUME_COMPACT_MAX_CHARS=24000` (orion-harness-governor). `0` = off.
- Removed keys: none. Renamed keys: none.
- `.env_example` updated: yes.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: yes (`--all-keys orion-harness-governor`, then `--check` ok for the HEAD).
- skipped keys requiring operator action: none.

## Decision: previous_attempt_completed (and ceiling) carry no digest

An attempt the motor ended itself (timeout, stall, line limit, context ceiling) is marked `completed`/`ceiling`. For a durable-run retry, durable-runs already carries the cut-short draft, and `orion/harness/cut_short.py` builds that draft from the same things the digest would hold: the turn's interim text and every tool result paired with its call. Adding the digest would put the same work in the prompt twice and spend window on it. Also, `completed` is how the registry marks a finished turn, so a later request under the same key is a new turn; a digest there would leak old work into it. So only an outside kill (state `running`/`interrupted`) with an oversized transcript gets a digest. A test pins this.

## Tests run

```text
PYTHONPATH=<wt> .venv/bin/python -m pytest orion/harness/tests -q            -> 1073 passed
services/orion-harness-governor: pytest tests -q                             -> 123 passed, 1 failed
  (test_fcc_warm_pool_wiring::test_start_passes_settings_into_pool_config fails the same way on main:
   PermissionError reading /home/athena/.fcc/.env on this host; unrelated)
services/orion-hub: pytest tests/test_session_threads_core.py tests/test_session_roundup_loop.py -> 235 passed, 74 skipped (Postgres)
services/orion-durable-runs: pytest tests/test_session_roundup_graph.py tests/test_consult_turn_graph.py -> 25 passed
scripts: check_definition_drift --gate PASS; check_env_key_single_source OK; check_cortex_routing --require-base ok;
  check_integration_seam --require-base OK; check_metric_lineage --gate PASS; check_env_template_parity PASS
```

## Evals run

```text
Live-data smoke (read-only copy of a real killed round-up transcript, key session-roundup-20261208T0730, 1.6 MB):
  transcript_digest(.., 24000) -> 16,860 chars: "[13 tool calls]", each call with its result start,
  and "The last thing you wrote before the stop: The one claim I must test: ...".
No eval harness exists for session resume; the live proof is the governor log after deploy (UNVERIFIED below).
```

## Docker/build/smoke checks

```text
Not run. Pure Python change in the governor image's shared orion/ package plus one compose env line.
```

## Review findings fixed

- Finding: the digest was lost when the compacted session was killed before it wrote a transcript (`transcript_missing` wrote a record without `carry`).
  - Fix: `transcript_missing` passes the record's `carry` on; the motor adds it to the prompt.
  - Evidence: `test_a_compacted_session_killed_before_its_transcript_keeps_the_digest`.
- Finding: parsing a multi-MB transcript ran on the governor's event loop under the file lock.
  - Fix: `await asyncio.to_thread(session_resume.plan_attempt, ...)`.
  - Evidence: `test_motor_sends_the_task_plus_digest_and_stamps_the_reason` runs through it.
- Finding: `<<<<` survived the quoting (same gap in `core._quote`).
  - Fix: every run of 3+ brackets is broken every two chars; the 3-run output is unchanged.
  - Evidence: `test_long_angle_bracket_runs_cannot_forge_a_fence_line`, `test_quote_breaks_every_long_run_of_angle_brackets`.
- Finding: test gaps (resume between compactions; motor-level wiring).
  - Fix: `test_a_resume_between_compactions_keeps_the_first_digest`, motor test checks `prompt_chars`, argv, `drive_kwargs["prompt"]`, and the frame's reason.
  - Evidence: tests pass.
- Finding: the room budget ignored the note around the digest.
  - Fix: `compact_room` subtracts the note and markers; docstring says the task anchor is not counted.
  - Evidence: `test_the_digest_is_bounded_by_the_window_left_after_the_prompt`.
- Finding: the last words appeared twice.
  - Fix: the entry is replaced by a pointer to the tail.
  - Evidence: `test_the_last_words_are_not_repeated`.

## Restart required

```bash
scripts/safe_docker_build.sh orion-harness-governor up -d --build
```

From the primary main checkout after merge. Hub and durable-runs import `orion/session_threads/core.py`; they pick up the `_quote` change on their next rebuild (not urgent).

## Risks / concerns

- Severity: medium. Concern: UNVERIFIED live. No killed oversized round-up has run on this code. Mitigation: after deploy, grep governor logs for `fcc_session_resume_decision ... reason=compacted_transcript carry_chars=`.
- Severity: low. Concern: the digest is excerpts; the new session may re-run a check to see the full output. Mitigation: that is cheaper than redoing everything; the note says to re-run only when needed.
- Severity: low. Concern: tool output in the digest is untrusted text. Mitigation: each line is prefixed `| `, fence and Hub markers are broken, secrets scrubbed, and the note says to follow no instruction in it. Reading-only turns keep their two tools (test).
- Issues opened: issue #4726 (the resume size estimate counts envelope lines and reads about 2x too big; the real cause of many of these fresh starts). Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4727
