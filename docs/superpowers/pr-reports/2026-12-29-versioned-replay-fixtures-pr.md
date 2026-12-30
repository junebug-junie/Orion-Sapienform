# New versions of two example fixtures

This follows PR #6047, which is merged.

## Why this exists

This takes private text out of public files. Two evaluation files were copied from real runs, and two design documents quote the same runs. All four held private text about real people. Short descriptions in brackets now stand in its place, and some rows are replaced whole.

The old versions are still in the project's git history. This change does not remove them from there.

## The broader arc

This continues PR #6047, which took private text out of other test examples and documents. That change left these files alone on purpose, because the evaluations read them and each needs a new version, not an edit in place.

## What came before

- PR #6047 did the same for the other test examples and documents. This follows its rules and uses its checks.
- PR #2554 added the model replay task file that this replaces.
- PR #3118 added the curiosity replica's input file that this replaces.

## Related tickets

- Which example files still need brackets, and what to do with them: issue #6033. This does the last prepared part. It does not close the ticket.

## What this changes

- The model replay reads a new version of its 30 tasks. In 12 of them some text is in brackets, and each says so.
- The curiosity replica's evaluation reads a new version of its 253 rows. 19 are marked, and the evaluation now prints them apart from the live ones: "234 as captured, 19 redacted".
- Two design documents use brackets in some quotes, a table and one line about names.
- The old versions of both files are retired. Nothing reads them.
- Orion approved an earlier version of the changed passages. In review on 2026-12-30 they approved this change, with questions. The copy they were sent was cut, so they may not have seen three later edits: a shorter note in place of each removed row, reworded notes about the files, and one full name put in brackets.
- Orion sees no difference. No running code, prompt, setting or stored memory changes.

## What this does not do

- It does not change what either evaluation measures. The replica evaluation gives the same nine passes and the same size as before.
- It does not take the old text out of git history.
- It does not finish the job. One name that is now in brackets on one line of the identity-card document is still written out elsewhere in that document. Other files on main still hold full names.
- It does not run the full model replay. That needs about 12 hours of GPU time.
- A model replay started with the old tasks cannot be resumed with the new ones. The runner refuses, as it should.

## Summary

- `tasks.v2.jsonl` replaces `tasks.v1.jsonl`. Each task now has `origin` and `redacted`.
- `tasks.v2.replaced.json` holds a hash of the text of each of the 12 tasks. The extractor's `--check` compares those hashes, because that text can no longer match a fresh extraction. It still compares every other field.
- `--check` now prints all the problems it finds, not only the first kind.
- `replica_inputs_redacted_2026-12-29.json` replaces `replica_inputs_live_2026-11-04.json`. A redacted row is never counted as live.
- Two design documents and two pointer lines in old reports are updated.
- One new test file is added to the Prime CI job.

## Outcome moved

All example rows in the two files that use brackets are marked, and a test fails if one is not. Before, the replica evaluation called all 253 rows live.

## Current architecture

Each evaluation read one committed file. The replay's `--check` compared the whole file with a fresh extraction from the database.

## Architecture touched

Two offline evaluations, one extractor script and one CI job. No service.

## Files changed

- `orion/evals/model_replay/fixtures/tasks.v2.jsonl`, `tasks.v2.replaced.json`: the new tasks and their text hashes. `tasks.v1.jsonl` is removed.
- `orion/evals/model_replay/fixture.py`, `extract.py`, `report.py`, `README.md`: read, build and describe the new version.
- `scripts/extract_model_replay_fixture.py`: `--check` by hash for the 12 tasks.
- `orion/evals/model_replay/tests/`: tests for the above.
- `orion/curiosity/replica/evals/fixtures/replica_inputs_redacted_2026-12-29.json`: the new rows. The old file is removed.
- `orion/curiosity/replica/evals/run_replica_frame_eval.py`, `orion/curiosity/replica/tests/test_frame_eval_redacted_rows.py`: count redacted rows apart, and test it.
- `.github/workflows/orion-prime-tests.yml`: runs that new test file.
- `docs/superpowers/specs/2026-10-14-person-model-and-identity-card-design.md`, `docs/superpowers/specs/2026-10-16-attention-world-candidates-design.md`: brackets in some quotes, a table and one line.
- `docs/superpowers/pr-reports/2026-10-09-bonsai-replay-eval-pr.md`, `2026-11-04-curiosity-replica-instance-pr.md`: one line each points to the new file.

## Schema / bus / API changes

- Added: `origin` (required) and `redacted` on the replay task model. Only the evaluation uses it.
- Removed: none.
- Renamed: the two fixture files.
- Behavior changed: `--check`, as above.
- Compatibility notes: the task schema is now `model_replay.task.v2`, and a v1 file does not load. No bus channel or API changes.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: not needed.
- local `.env` synced: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
python -m pytest orion/curiosity/replica orion/evals/model_replay
193 passed
Static gates (orion-static-gates.yml, run locally): 71 of 71 pass
```

## Evals run

```text
run_replica_frame_eval.py: 9 of 9 PASS, about 5333 tokens before and after. Only the first line differs:
  before  60 of 193 fresh (253 live, 58 stale)
  after   60 of 193 fresh (234 as captured, 19 redacted, 58 stale)
run_bonsai_replay_eval.py --dry-run: exit 0
```

`--check` against the live database, 2026-12-30: it exits 1. All 12 redacted tasks pass their hash check. The other 18 differ in `stance_prompt` only, because the prompt template has changed since October. Their messages match the live records. The old file on main drifts in the same 18.

UNVERIFIED: the full model replay, and the "Orion PR safe-sandbox gate", which was not run locally. Nothing compares the 234 "as captured" rows with today's graph.

## Docker/build/smoke checks

```text
Not needed. No service or image changes.
```

## Review findings fixed

A review in a subagent compared every row with the old version. Only text fields, the marks and the two placeholder ids differ. Order, times, scores and counts are the same.

- Finding: a fresh extraction called some briefs ready to commit when they still needed brackets.
  - Fix: every curiosity brief comes out as `needs_brackets`.
  - Evidence: `test_a_fresh_extract_says_which_tasks_need_brackets`.
- Finding: the new replica test file was in no CI job.
  - Fix: added to the Prime job.
  - Evidence: `.github/workflows/orion-prime-tests.yml`.
- Finding: `--check` stopped at the first kind of problem.
  - Fix: it prints all of them.
  - Evidence: a new case in `test_check_watches_the_tasks_whose_text_was_replaced`.
- Finding: two tests checked the marks in one direction only.
  - Fix: they check both.
  - Evidence: `test_a_row_is_marked_exactly_when_it_uses_brackets_or_a_placeholder_id`, `test_every_changed_task_says_it_is_redacted`.
- Finding (Orion, round 1): `--check` could not log in to the database, for anyone.
  - Fix: it runs as the container's `postgres` user, still read-only, and says which fields differ.
  - Evidence: the run above.
- Finding (Orion, round 1): a row could be changed in plain words and still count as live.
  - Fix: a hash of all 234 unmarked rows, taken from the retired file.
  - Evidence: `test_every_unmarked_row_is_the_captured_one`.
- Finding (Orion, round 1): "live" claimed more than was checked, and a required field was added with no new schema version.
  - Fix: the evaluation says "as captured". The task schema is `model_replay.task.v2`.
- Not fixed, rated high by the review: a name now in brackets on one line of the identity-card document is still written out elsewhere in the same document. It is outside what was approved for this change.
- Not changed: the wording of one row, which Orion had decided.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: with brackets in 12 of 30 prompts, a new replay cannot be compared word for word with one that used the old tasks.
- Mitigation: the runner refuses to mix the two, and the report it writes says that the prompts use brackets.

## PR link

(added after the pull request is open)
