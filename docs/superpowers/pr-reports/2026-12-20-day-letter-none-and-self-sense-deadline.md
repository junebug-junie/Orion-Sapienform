## Why this exists

Orion's Day letter can include blank, zero-scored self-sense placeholder rows (`answer_source = 'none'`) when a self-sense run ends early, and Hub's self-sense durable run dispatch still sends no `admission.deadline_at` because adding a deadline had to wait for both `run_story` and the day letter to ignore `none` rows and for the deadline to be sized to the run's five question shares rather than the raw four-question brief budget (`orion/orion_day/gather.py`, `orion/schemas/self_sense.py`, `services/orion-hub/scripts/curiosity_investigation.py`).

## The broader arc

This finishes the self-sense evaluation reliability and authored self-claims follow-up arc (`docs/superpowers/specs/2026-11-05-authored-self-claims-design.md` and the PR #5521 review follow-ups), ensuring partial self-sense runs neither pollute downstream readers with `answer_source = 'none'` placeholders nor silently cut the fifth question (`who_chose_pronouns`) by sizing the admission deadline to a four-question budget.

## What came before

- PR #5521 made admitted self-sense runs publish partial results on `WorkflowDeadline` with `answer_source = 'none'` placeholders and added the Hub guard test requiring issue #5532, issue #5533, and share-sized deadline math before turning on `admission.deadline_at`.
- PR #5538 fixed `run_story` to ignore `answer_source = 'none'` rows (issue #5532), fixed the `who_chose_pronouns` scorer (issue #5536), and aligned Orion's pronouns date to `2026-11-05` in `America/Denver` (issue #5265). This pull request completes the remaining preconditions (issue #5533) and enables the share-sized `admission.deadline_at` (issue #5534, issue #5535).

## Related tickets

- Orion's Day letter SQL query (`SELF_SENSE_SQL`) did not filter `answer_source <> 'none'`, letting blank zero-scored placeholder rows into the day letter — Fixes #5533 (issue #5533).
- Hub's self-sense durable dispatch had no `admission.deadline_at` and needed it sized to `len(questions) * question_share_sec` plus slack once issue #5532 and issue #5533 were fixed — Fixes #5534 (issue #5534).
- Sibling ticket specifying the shared home (`orion/schemas/self_sense.py`) for `question_share_sec` so Hub and `orion-durable-runs` use the same five-question share math instead of the raw 8,840 s brief budget — Fixes #5535 (issue #5535).
- Precondition already fixed in PR #5538: `run_story` excludes `answer_source = 'none'` rows from answered counts and scores — issue #5532.

## What this changes

- Orion's Day letter self-sense gather (`orion/orion_day/gather.py`) excludes `answer_source = 'none'` rows in SQL (`AND answer_source <> 'none'`) and in Python (`gather_self_sense`).
- `orion/schemas/self_sense.py` defines `SELF_SENSE_QUESTION_SHARE_BASE = 4`, `SELF_SENSE_DEADLINE_SLACK_SEC = 300.0`, `self_sense_question_share_sec`, and `self_sense_run_budget_sec`, shared by both `orion-durable-runs` (`services/orion-durable-runs/app/self_sense_graph.py`) and `orion-hub` (`services/orion-hub/scripts/curiosity_investigation.py`).
- Hub's `_dispatch_self_sense_eval_durable_run` now sets `admission.deadline_at` to `now + self_sense_run_budget_sec(timeout_sec, len(SELF_SENSE_QUESTIONS))` (`11,350 s` for 5 questions at `8,840 s` base + `300 s` slack).

## What this does not do

- Does not backfill or delete existing `answer_source = 'none'` rows in `self_sense_eval_log` (they remain as audit rows; readers now ignore them).
- Does not change `self_sense_graph`'s per-question turn timeout math or the 8,840 s `timeout_sec` configuration.
- Not yet verified on the running system (`orion-hub` and `orion-durable-runs` have not been rebuilt with this branch).

## Summary

- **Day letter filter (issue #5533):** Added `AND answer_source <> 'none'` to `SELF_SENSE_SQL` and a matching guard in `gather_self_sense` (`orion/orion_day/gather.py`), plus regression test `test_self_sense_gather_excludes_answer_source_none_rows` in `orion/orion_day/tests/test_gather.py`.
- **Shared question-share and run-budget math (issues #5534, #5535):** Moved the share calculation into `orion/schemas/self_sense.py` (`self_sense_question_share_sec`, `self_sense_run_budget_sec`) and delegated `services/orion-durable-runs/app/self_sense_graph.py:question_share_sec` to it.
- **Hub self-sense admission deadline (issues #5534, #5535):** Set `admission.deadline_at` in `services/orion-hub/scripts/curiosity_investigation.py:_dispatch_self_sense_eval_durable_run` and replaced the no-deadline guard test in `services/orion-hub/tests/test_curiosity_self_sense_eval.py` with `test_self_sense_durable_dispatch_sizes_deadline_to_question_shares` (including concrete hand-computed checks for 5 questions = `11,350 s`, 1–4 questions, 0 questions, and negative slack).

## Verification

- `PYTHONPATH=. .venv/bin/pytest orion/orion_day/tests/test_gather.py orion/orion_day/tests/test_budget.py -q` — 32 passed.
- `PYTHONPATH=services/orion-hub:. .venv/bin/pytest services/orion-hub/tests/test_curiosity_self_sense_eval.py -q` — 15 passed.
- `PYTHONPATH=services/orion-durable-runs:. .venv/bin/pytest services/orion-durable-runs/tests/test_self_sense_graph.py services/orion-durable-runs/tests/test_admitted_self_sense_graph.py -q` — 24 passed.
- Read-only code review subagent (`orion-repo-agent`) checked the diff; both low-severity findings (top-level import in `self_sense_graph.py` and concrete hand-computed budget assertions) were addressed and re-tested.
