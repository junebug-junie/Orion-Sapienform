## Why this exists

A retry can look like it picked up the old session when the CLI actually started a new one. The log line that says the turn resumed is written before the CLI starts, so it records the choice, not what the process did.

## The broader arc

Deploy plumbing, after PR #5364. A deploy cuts a running turn, and the retry is supposed to continue the same CLI session. This is the record that says whether it did. The longer design, durable chat turns (`docs/superpowers/specs/2026-11-25-durable-chat-turns-design.md`), would let a chat reply survive a restart. That design is still a proposal. This patch is about durable runs, which already resume.

## What came before

- PR #5364 stopped a deploy from waiting on a turn. A cut durable turn is retried with `claude --resume`. Orion's review of that PR asked for proof the CLI continued, which this records.
- The resume planner already chooses `--resume` when the transcript file exists. This leaves that choice as it is and records what the CLI reported afterward.

## Related tickets

- A resumed durable turn cannot prove the CLI continued the session, and nothing tests a transcript cut mid-line: issue #5370. This closes it.
- A deploy cut spends one of a durable run's two attempts, even for a turn that never started: issue #5371. Left for a later patch.

## What this changes

The turn record, and a log line, now keep the session id the attempt asked for, the session id on the CLI's result, and whether this attempt asked to resume and those two ids match. That record is on `harness_turn_trace.run_artifact`, so it survives the governor container being replaced. Read it with `run_artifact->'session_continuation'->>'continued'`.

## What this does not do

The resume choice stays as it is. A mismatch stays a finished turn. A transcript cut mid-line still resumes, because the file exists. Issue #5371 stays open. The bill of rights stays as it is. The running system is unchanged until the governor is rebuilt.

## Summary

- `continuation_record` in `orion/harness/session_resume.py` compares the id passed to `--resume` with the id on the CLI `result` event. `continued` is true only when this attempt asked to resume and the two ids are present and equal. A fresh `--session-id` stores the ids with `continued` false. A blank id is stored as null.
- The motor stamps that record on the turn's final and error frames, including a stall, a line-limit cut, a context ceiling, and a missing `claude` binary. An assistant event still updates `claude_session_id`. It does not count as the reported id. A result that omits `session_id` leaves the reported id null.
- A held-final resume (`--resume` of the session the first process reported) records that session, not the outer plan's id.
- `HarnessRunV1.session_continuation` is optional. The runner copies it onto `HarnessMotorResult`. The governor copies it onto every motor-backed run record through the same helper that already copies the definition stamp. The deploy cut reply does not use that helper, so a cut that never got a CLI result leaves the field null.
- Log line: `fcc_session_continued corr=... requested=... reported=... continued=...`.
- A test writes a normal transcript, appends a JSON line cut mid-way, and checks that the retry still passes `--resume` for that session id and that the digest keeps the earlier tool call and drops the broken line.

Fixes #5370

## Outcome moved

A retry's row can show whether the CLI continued the session. Before this, the only signal was `fcc_session_resume_decision`, written before the process started, and that line died with the container.

## Current architecture

`plan_attempt` decides start versus resume and logs that decision before `claude` starts. `build_claude_argv` passes `--resume` or `--session-id`. The stream's `session_id`, from a result or an earlier assistant event, was kept as `claude_session_id`. The governor builds `HarnessRunV1` and sql-writer stores that payload as `harness_turn_trace.run_artifact`.

## Architecture touched

- `orion/harness/session_resume.py` — the comparison.
- `orion/harness/fcc_motor.py` — stamp and log on the drive that just ran.
- `orion/harness/runner.py` — copy onto the motor result, including the empty-draft return.
- `orion/schemas/harness_finalize.py` — optional field on `HarnessRunV1`.
- `services/orion-harness-governor/app/bus_listener.py` — copy onto the stored run.

No new bus event, channel, or env key. sql-writer stores the payload dict as JSON, so an old sql-writer keeps the new key.

## Files changed

- `orion/harness/session_resume.py`: the record.
- `orion/harness/fcc_motor.py`: which session the drive asked for, and the result event's id.
- `orion/harness/runner.py`: carry the record out of the motor, including a killed turn with an empty draft.
- `orion/schemas/harness_finalize.py`: the artifact field.
- `services/orion-harness-governor/app/bus_listener.py`: copy onto the run the governor already stores.
- `orion/harness/tests/test_session_resume.py`: the cut transcript, a matching result, a different result, a result that omits the id, a kill with no result, and the held-final override.
- `orion/harness/tests/test_harness_runner.py`: the empty-draft return keeps the record.
- `services/orion-harness-governor/tests/test_hydrated_definition_stamp.py`: the governor copy.
- `docs/superpowers/pr-reports/2026-12-18-resume-session-continued-pr.md`: this report.

## Schema / bus / API changes

- Added: `HarnessRunV1.session_continuation`, a dict or null. Keys: `requested_session_id`, `reported_session_id`, `continued`.
- Removed: none.
- Renamed: none.
- Behavior changed: none in the resume choice. The new field is written on turns that named a session.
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
  services/orion-harness-governor/tests/test_hydrated_definition_stamp.py -q
124 passed

Mutation: reported_session_id was set from claude_session_id, so an assistant event's id counted as the result.
test_an_assistant_session_id_is_not_proof_the_cli_continued failed.
test_a_matching_result_session_is_a_continue passed.
Restored to the result event's id. Then:
orion/harness/tests/test_session_resume.py -q
48 passed
```

## Evals run

```text
No eval run. The harness evals score reply quality. This claim is an id comparison, and the gate tests above are the proof.
```

## Docker/build/smoke checks

```text
No image build. Not verified on the running governor.
```

## Review findings fixed

- Finding: the code review (orion-repo-agent, code-review skill, this branch's diff) reported no findings.
  - Fix: none.
  - Evidence: the review said APPROVE.
- Finding: using `claude_session_id` as the reported id makes a result that omitted its session id look continued, because an earlier assistant event carried the asked id.
  - Fix: the reported id is taken only from a `result` event.
  - Evidence: with that bug, `test_an_assistant_session_id_is_not_proof_the_cli_continued` failed. After the restore, `test_session_resume.py` passed, 48 tests.

## Restart required

```text
No restart required.
```

After merge, the post-pull rebuild recreates `orion-athena-harness-governor`. New turns carry the field after that. Turns from the current governor leave the key null. That rebuild needs Juniper's yes. It is not part of this branch.

## Risks / concerns

- Severity: low
- Concern: a deploy cut cancels the motor generator, so that cut's own reply has no CLI result and the field stays null. The retry's row is the one that says whether the CLI continued.
- Mitigation: that is the same cut reply as PR #5364. The log `fcc_session_continued` is on the retry's process.

- Severity: low
- Concern: `continued` false does not fail the turn and does not change the next resume.
- Mitigation: issue #5370 asked for the record only.

## PR link

Filled after the pull request is opened.
