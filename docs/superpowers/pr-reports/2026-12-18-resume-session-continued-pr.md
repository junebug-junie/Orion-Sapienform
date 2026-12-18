## Why this exists

A retry can look like it picked up the old session when the CLI actually started a new one. The log line that says the turn resumed is written before the CLI starts, so it records the choice, not what the process did. A false "continued" was also one bucket: a fresh session, a kill before any result, a result from a different session, and a deploy cut all looked the same.

## The broader arc

Deploy plumbing, after PR #5364. A deploy cuts a running turn, and the retry is supposed to continue the same CLI session. This is the record that says whether it did. The longer design, durable chat turns (`docs/superpowers/specs/2026-11-25-durable-chat-turns-design.md`), would let a chat reply survive a restart. That design is still a proposal. This patch is about durable runs, which already resume.

## What came before

- PR #5364 stopped a deploy from waiting on a turn. A cut durable turn is retried with `claude --resume`. Orion's review of that PR asked for proof the CLI continued, which this records.
- The resume planner already chooses `--resume` when the transcript file exists. This leaves that choice as it is and records what the CLI reported afterward.

## Related tickets

- A resumed durable turn cannot prove the CLI continued the session, and nothing tests a transcript cut mid-line: issue #5370. This closes it.
- A deploy cut spends one of a durable run's two attempts, even for a turn that never started: issue #5371. Left for a later patch.
- Prove the record on the running governor after the rebuild: issue #5468. That waits on Juniper.
- A crash after the motor returns can store a turn with none of the motor's fields: issue #5469. Found while answering Orion. Not fixed here.

## What this changes

The turn record, and a log line, now keep the session id the attempt asked for, the session id on the CLI's result, whether this attempt asked to resume, whether that result was an error, and the durable run's key and generation. A deploy cut that had a resume key stores the key on the cut row, with the session ids empty, so the cut and the retry can be paired. The record is on `harness_turn_trace.run_artifact`. Read it with `run_artifact->'session_continuation'`.

## What this does not do

The resume choice stays as it is. A mismatch stays a finished turn. A transcript cut mid-line still resumes, because the file exists. `continued` means the result event reported the same session id. A failed result can still be continued, and `result_is_error` says so. Issue #5371 stays open. The bill of rights stays as it is. Hub's websocket frame does not gain the field. No new dig command. The running system is unchanged until the governor is rebuilt.

## Summary

- `continuation_record` in `orion/harness/session_resume.py` compares the id passed to `--resume` with the id on the CLI `result` event. `continued` is true only when `resume_requested` is true and the two ids are present and equal. A fresh `--session-id` stores the ids with `resume_requested` false. A blank id is stored as null. `result_is_error` is the result event's `is_error`, or null when no result arrived. `resume_key` and `generation` name the durable run.
- `stored_continuation` rebuilds that shape. A dict with no `resume_requested` is dropped, so an older three-key record is not read as this one.
- The motor stamps the record on the turn's final and error frames, including a stall, a line-limit cut, a context ceiling, and a missing `claude` binary. An assistant event still updates `claude_session_id`. It does not count as the reported id. A result that omits `session_id` leaves the reported id null. A result with `is_error` true keeps `continued` as the id match and sets `result_is_error` true.
- A held-final resume (`--resume` of the session the first process reported) records that session. The durable run's key and generation stay the outer run's.
- Chat does not plan a resume. A chat reply with a resume key still gets no record.
- `HarnessRunV1.session_continuation` is optional. The runner copies it onto `HarnessMotorResult`, including the empty-draft return. The governor copies it onto every motor-backed run record through `_hydrated_definition_kwargs`. A deploy cut does not use that helper. When the cut request has a resume key, the cut reply writes its own record: the key, `resume_requested` null, both ids null, generation null, `continued` false. A cut with no resume key leaves the field null.
- The refusal before the motor, and the outer `err_run` in `_handle_bus_message`, have no motor object. Finalize failures inside `handle_harness_run_request` do copy the record. A raise on the success path after that try still hits `err_run` and drops the motor's fields. That is issue #5469.
- Log line: `fcc_session_continued corr=... requested=... reported=... continued=... resume_requested=... result_is_error=... key=... generation=...`.
- A test writes a normal transcript, appends a JSON line cut mid-way, and checks that the retry still passes `--resume` for that session id and that the digest keeps the earlier tool call and drops the broken line.

Fixes #5370

## Outcome moved

A retry's row can show whether the CLI continued the session, and why a false result is false. A cut row with a resume key can be paired with that retry. Before this, the only signal was `fcc_session_resume_decision`, written before the process started, and that line died with the container.

## Current architecture

`plan_attempt` decides start versus resume and logs that decision before `claude` starts. `build_claude_argv` passes `--resume` or `--session-id`. The stream's `session_id`, from a result or an earlier assistant event, was kept as `claude_session_id`. The governor builds `HarnessRunV1` and sql-writer stores that payload as `harness_turn_trace.run_artifact`. The chat turn-trace route returns that JSON whole. Hub's websocket final frame copies a few named fields and drops this one.

## Architecture touched

- `orion/harness/session_resume.py` — the comparison and the shape check.
- `orion/harness/fcc_motor.py` — stamp and log on the drive that just ran.
- `orion/harness/runner.py` — copy onto the motor result, including the empty-draft return.
- `orion/schemas/harness_finalize.py` — optional field on `HarnessRunV1`.
- `services/orion-harness-governor/app/bus_listener.py` — copy onto the stored run, and the cut reply's key.

No new bus event, channel, or env key. sql-writer stores the payload dict as JSON, so an old sql-writer keeps the new key.

## Files changed

- `orion/harness/session_resume.py`: the record, including `resume_requested`, `result_is_error`, `resume_key`, and `generation`.
- `orion/harness/fcc_motor.py`: which session the drive asked for, the result event's id, and whether that result was an error.
- `orion/harness/runner.py`: carry the record out of the motor, including a killed turn with an empty draft.
- `orion/schemas/harness_finalize.py`: the artifact field.
- `services/orion-harness-governor/app/bus_listener.py`: copy onto the run the governor already stores, and stamp a cut that has a resume key.
- `orion/harness/tests/test_session_resume.py`: the cut transcript, a matching result, a different result, a result that omits the id, a kill with no result, a failed result that still continued, a chat reply that must not stamp, and the held-final override.
- `orion/harness/tests/test_harness_runner.py`: the empty-draft return keeps the record.
- `services/orion-harness-governor/tests/test_hydrated_definition_stamp.py`: the governor copy, and an older three-key dict left off.
- `services/orion-harness-governor/tests/test_shutdown.py`: the cut reply's record. The test envelope now has `trace`, and the two answer fakes accept the extra handler arguments, so the cut reply is reached.
- `docs/superpowers/pr-reports/2026-12-18-resume-session-continued-pr.md`: this report.

## Schema / bus / API changes

- Added: `HarnessRunV1.session_continuation`, a dict or null. Keys: `requested_session_id`, `reported_session_id`, `continued`, `resume_requested`, `result_is_error`, `resume_key`, `generation`.
- Removed: none.
- Renamed: none.
- Behavior changed: none in the resume choice. The new field is written on turns that named a session, and on a deploy cut that has a resume key.
- Compatibility notes: the field defaults to null. The model comment records that no consumer validates `HarnessRunV1` with `extra="forbid"`, so an old reader drops the key. Query `run_artifact->'session_continuation'->>'continued'`.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced: not applicable.
- skipped keys requiring operator action: none.

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  orion/harness/tests/test_session_resume.py \
  orion/harness/tests/test_harness_runner.py \
  orion/harness/tests/test_fcc_text_tool_call.py \
  orion/harness/tests/test_fcc_motor_cancel.py \
  services/orion-harness-governor/tests/test_hydrated_definition_stamp.py \
  services/orion-harness-governor/tests/test_shutdown.py -q
138 passed

Mutation, first commit: reported_session_id was set from claude_session_id.
test_an_assistant_session_id_is_not_proof_the_cli_continued failed.
test_a_matching_result_session_is_a_continue passed.
Restored to the result event's id.

Mutation, this commit: result_is_error was left null on a result event.
test_a_failed_result_in_the_same_session_still_counts_as_continued failed.
test_a_matching_result_session_is_a_continue failed.
Restored. The full command above then passed, 138 tests.
```

## Evals run

```text
No eval run. The harness evals score reply quality. This claim is an id comparison, and the gate tests above are the proof.
```

## Docker/build/smoke checks

```text
No image build. Not verified on the running governor. issue #5468 tracks that proof.
```

## Review findings fixed

- Finding: the first code review (orion-repo-agent, code-review skill, commit 3d7834544e) reported no findings.
  - Fix: none.
  - Evidence: the review said APPROVE.
- Finding: using `claude_session_id` as the reported id makes a result that omitted its session id look continued.
  - Fix: the reported id is taken only from a `result` event.
  - Evidence: with that bug, `test_an_assistant_session_id_is_not_proof_the_cli_continued` failed. After the restore, `test_session_resume.py` passed.
- Finding: Orion's review of PR #5460. `continued` false hid four cases, a failed result still looked like a success, the cut row could not be paired with the retry, and a chat reply with a key was untested.
  - Fix: `resume_requested`, `result_is_error`, `resume_key`, and `generation` on the record. The cut reply stores the key. A chat test locks the warm path.
  - Evidence: the tests in the section above.
- Finding: the second code review (orion-repo-agent, code-review skill, this uncommitted diff) said the report still described the three-key record and a null cut.
  - Fix: this report.
  - Evidence: the review said APPROVE, with that one nit.

## Restart required

```text
No restart required.
```

After merge, the post-pull rebuild recreates `orion-athena-harness-governor`. New turns carry the field after that. Turns from the current governor leave the key null. That rebuild needs Juniper's yes. It is issue #5468, not part of this branch.

## Risks / concerns

- Severity: low
- Concern: the record is not on the running governor until the rebuild.
- Mitigation: issue #5468. A row from the current governor leaves the key null.

- Severity: low
- Concern: a raise on the success path after the finalize try stores a row with no motor fields.
- Mitigation: issue #5469. Finalize failures inside the try still copy the record. Not fixed in this patch.

- Severity: low
- Concern: `continued` false does not fail the turn and does not change the next resume. A small transcript cut mid-line still resumes.
- Mitigation: issue #5370 asked for the record only. Issue #5371 is the later patch.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5460
