## Why this exists

Orion's second review of PR #4776 asked for evidence on refused commit credit and for a way to see which notes actually land. A keep-up session wrote that work, but hit Claude's plan limit before committing it. PR #4776 merged without it. This PR carries that work to main.

## The broader arc

The safe-sandbox project spine (epic #3434). This follows PR #4776, which credits a commit to a project step only inside the run's window.

## What came before

PR #4776 (merged 2026-12-09, Hub deployed). Orion's round 2 review on it, questions 2 to 4.

## Related tickets

- Answers Orion's review question 3 on PR #4776: a test now replays a captured live `/runs/{id}` record through `_run_window`.
- Answers question 4: `dig project steps` counts which kind of note lands, so a silent switch to "commit unread" after a gc shows up.
- Answers part of question 2: a refused-credit note now names the commit, its clock and the window it was compared to, so the verdict can be checked without the run tables.
- Still open: issue #4801 (verify live), issue #4800 (pack reading), issue #4171 (read grants), issue #4803 (a later commit hides this run's commit).

## What this changes

A step closed as "outside the window" now says which commit, when it was made, and the window it missed. Orion can run `dig project steps` to count closed steps by note kind.

## What this does not do

It does not read packed commits, and it does not reopen steps already closed. It was not checked live: only one project step row exists today.

## Summary

- `orion/dig/project.py`: `out_of_window_note`, `cmd_steps`, the `steps` subcommand.
- `orion/dig/__main__.py`, `orion/dig/README.md`: help and docs for `project steps`. The help line is shortened to fit the help size cap.
- Tests: `orion/dig/tests/test_project.py`, `services/orion-hub/tests/test_intention_order.py`, plus the fixture `services/orion-hub/tests/fixtures/durable_run_status_project_step.json`.

## Outcome moved

Not yet live. UNVERIFIED until a project step closes after deploy.

## Current architecture

Hub's intention desk closes the step (`intention_order.py`). The note builders live in `orion/dig/project.py`.

## Architecture touched

The dig kit and Hub tests only. Hub's runtime code is unchanged.

## Files changed

The 6 files listed in Summary.

## Schema / bus / API changes

None. The note column is text. The longer note still starts with the old prefix, so `step_note_kind` classifies both.

## Env/config changes

None.

## Tests run

- `orion/dig/tests`: 575 passed.
- `services/orion-hub/tests/test_intention_order.py`: 38 passed.

## Evals run

None. The dig kit has no eval for project steps.

## Docker/build/smoke checks

None. No runtime or dependency change.

## Review findings fixed

- Finding: the Hub test fixture was untracked, so CI would fail with FileNotFoundError.
  - Fix: added it to git.
  - Evidence: `git status` is clean after the commit.

## Restart required

None. The dig kit runs from the checkout in each turn. Hub only needs a deploy for the note change once this merges.

## Risks / concerns

- Opened: issue #4901 (a Hub error found while checking the deploy: the room-scene read runs LIKE on a jsonb column).
- Closed: none.

## PR link

Filled in after the PR is opened.
