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
- Two design documents use brackets in some quotes, a table and the lines about names. One of them now says how those brackets differ from the system's own "[Cut short ...]" notice.
- The old versions of both files are retired. Nothing reads them.
- Orion approved an earlier version of the changed passages. In two reviews on 2026-12-30 they approved this change, with questions. The copy they were sent was cut, so they may not have seen three later edits: a shorter note in place of each removed row, reworded notes about the files, and one full name put in brackets.
- Orion sees no difference. No running code, prompt, setting or stored memory changes.

## What this does not do

- It does not change what either evaluation measures. The replica evaluation gives the same nine passes and the same size as before.
- It does not take the old text out of git history.
- It does not finish the job. The identity-card document no longer holds the surname, but other files on main still do (issue #6033).
- It does not run the full model replay. That needs about 12 hours of GPU time.
- A model replay started with the old tasks cannot be resumed with the new ones. The runner refuses, as it should.

## Summary

- `tasks.v2.jsonl` replaces `tasks.v1.jsonl`. Each task now has `origin` and `redacted`.
- `tasks.v2.replaced.json` holds a hash of the text of each of the 12 tasks. The extractor's `--check` compares those hashes, because that text can no longer match a fresh extraction. It still compares every other field.
- `--check` now prints all the problems it finds, not only the first kind.
- `tasks.v2.template_drift.json` records the 18 tasks whose stance prompt no longer matches today's template, with a hash of each frozen text and of the lived answers behind them. `--check` prints that drift as expected and exits 0. It still fails on any other field, an edited frozen text, changed lived answers, or a fresh prompt that lost its user message or an identity line. Any other change in how the prompt is rendered passes as expected.
- `replica_inputs_redacted_2026-12-29.json` replaces `replica_inputs_live_2026-11-04.json`. A redacted row is never counted as live. A test holds a digest of every data section of the retired file, and the evaluation prints how many of its 60 candidates are redacted rows (4).
- Two design documents and two pointer lines in old reports are updated.
- One new test file is added to the Prime CI job.

## Outcome moved

All example rows in the two files that use brackets are marked, and a test fails if one is not. Before, the replica evaluation called all 253 rows live.

## Current architecture

Each evaluation read one committed file. The replay's `--check` compared the whole file with a fresh extraction from the database.

## Architecture touched

Two offline evaluations, one extractor script and one CI job. No service.

## Files changed

- `orion/evals/model_replay/fixtures/tasks.v2.jsonl`, `tasks.v2.replaced.json`, `tasks.v2.template_drift.json`: the new tasks, their text hashes and the recorded template drift. `tasks.v1.jsonl` is removed.
- `orion/evals/model_replay/fixture.py`, `extract.py`, `report.py`, `README.md`: read, build and describe the new version.
- `scripts/extract_model_replay_fixture.py`: `--check` by hash for the 12 tasks, and with the recorded template drift for the other 18.
- `orion/evals/model_replay/tests/`: tests for the above.
- `orion/curiosity/replica/evals/fixtures/replica_inputs_redacted_2026-12-29.json`: the new rows. The old file is removed.
- `orion/curiosity/replica/evals/run_replica_frame_eval.py`, `orion/curiosity/replica/tests/test_frame_eval_redacted_rows.py`: count redacted rows apart, and test it.
- `.github/workflows/orion-prime-tests.yml`: runs that new test file.
- `docs/superpowers/specs/2026-10-14-person-model-and-identity-card-design.md`, `docs/superpowers/specs/2026-10-16-attention-world-candidates-design.md`: brackets in some quotes, a table and the lines about names.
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
198 passed
Static gates (orion-static-gates.yml, run locally at c0e7d9048a, not repeated after round 2): 71 of 71 pass
```

## Evals run

```text
run_replica_frame_eval.py: 9 of 9 PASS, about 5333 tokens before and after. Only the first line differs:
  before  60 of 193 fresh (253 live, 58 stale)
  after   60 of 193 fresh (234 as captured, 19 redacted, 58 stale); 4 of the 60 candidates are redacted rows
run_bonsai_replay_eval.py --dry-run: exit 0
```

`--check` against the live database, read-only, 2026-12-30, exit 0:

```text
30 tasks: {'curiosity': 10, 'self_sense': 8, 'reading': 6, 'stance_react': 6}
expected: 18 stance prompts differ because the template and the code that renders it changed after the freeze (listed in tasks.v2.template_drift.json)
no new drift (12 redacted tasks checked by hash)
```

The 18 differ because the code that renders them changed, not the records: with the code of the commit that froze them (`265386b6f6`) and today's records, all 18 come out byte for byte as committed. That was a one-time check by hand. One part of the drift is larger than wording: the ten self-sense prompts were frozen with lines from Orion's lived answers. Today's code shows only answers that have a gist, and these stored ones have none, so a fresh render leaves them out. The frozen tasks still hold them. `--check` itself is also run by hand. It needs docker access to the database, so no CI job or timer runs it.

The digests of the retired replica file were computed from git blob `d12dba2493` and match the new file. CI compares the new file with those digests. It does not re-read the old blob, because a CI clone can be shallow.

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
  - Evidence: `test_everything_but_the_text_of_the_marked_rows_is_as_captured` (widened in round 2).
- Finding (Orion, round 1): "live" claimed more than was checked, and a required field was added with no new schema version.
  - Fix: the evaluation says "as captured". The task schema is `model_replay.task.v2`.
- Finding (Orion, round 2): the hash covered only the unmarked rows, and it sat inside the file it checked.
  - Fix: digests of every section, and of the numbers, status and time fields of the marked rows. They now live in the test.
  - Evidence: `test_everything_but_the_text_of_the_marked_rows_is_as_captured`.
- Finding (Orion, round 2): `--check` could never pass.
  - Fix: the template drift is recorded and no longer fails it.
  - Evidence: `test_check_passes_on_the_recorded_template_drift_and_fails_on_anything_new`, and the run above.
- Finding (subagent review of round 2): `--check` would have passed an empty or broken fresh prompt as template drift.
  - Fix: a fresh prompt must hold its user message and every identity line.
  - Evidence: new cases in `test_check_passes_on_the_recorded_template_drift_and_fails_on_anything_new`.
- Finding (subagent review of round 2): nothing watched the bracketed text of the marked rows.
  - Fix: a digest of it, taken from the new file.
  - Evidence: `test_the_text_of_the_marked_rows_does_not_change_unnoticed`.
- Finding (subagent review of round 2): the same surname was written out once in the attention document's table.
  - Fix: it uses the bracket that was already there for the first name. First names of other walkway people remain in that table.
- Finding (Orion, round 2, and an earlier review): a surname was still written out on five lines of the identity-card document.
  - Fix: all five use brackets.
  - Evidence: a search of the file finds none.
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
