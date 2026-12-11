## Why this exists

Orion's second review of PR #4776 asked for evidence on refused commit credit and for a way to see which notes actually land. A keep-up session wrote that work, but hit Claude's plan limit before committing it. PR #4776 merged without it. This PR carries that work to main.

## The broader arc

The safe-sandbox project spine (epic #3434). This follows PR #4776, which credits a commit to a project step only inside the run's window.

## What came before

PR #4776 (merged 2026-12-09, Hub deployed). Orion's round 2 review on it. This pull request answers questions 2 to 5. Questions 6 and 7 stay open.

## Related tickets

- Answers Orion's review question 3 on PR #4776: a test now replays a captured live `/runs/{id}` record through `_run_window`.
- Answers question 4: `dig project steps` counts which kind of note lands, so a silent switch to "commit unread" after a gc shows up.
- Answers part of question 2: a refused-credit note now names the commit, its clock and the window it was compared to, so the verdict can be checked without the run tables.
- Answers question 5 for the day-apart case: a refused commit stays refused when the next step's before-head capture failed, and a next step that made its own commit is credited only with that commit.
- Pins the known-wrong case in issue #4840: a refused commit that falls inside the next run's 15 minute start slack is still credited through the last-artifact fallback. The test expects that wrong credit until the fix lands.
- Still open: issue #4801 (a quoted subject has now landed live; an out-of-window close has not), issue #4800 (credit still uses only the newest commit; packed commits stay unread), issue #4171 (Orion's read role cannot see the run tables), issue #4803 (a later turn's commit before delivery hides this run's commit), issue #4840 (the start-slack fallback above).

## What this changes

A step closed as "outside the window" now says which commit, when it was made, and the window it missed. Orion can run `dig project steps` to count closed steps by note kind. A kind with no row prints as 0, and the newest row of a kind names its step id and project id.

## What this does not do

It does not read packed commits, and it does not reopen a step already closed. A refused commit can still be credited to the next step when it falls inside that run's 15 minute start slack (issue #4840). That case is pinned by a test, not fixed. The longer out-of-window note is not on the running Hub yet. No step has closed as produced 0, so that sentence has no live row.

## Summary

- `orion/dig/project.py`: `out_of_window_note`, `cmd_steps`, the `steps` subcommand.
- `orion/dig/__main__.py`, `orion/dig/README.md`: help and docs for `project steps`. The help line is shortened to fit the help size cap.
- Tests: `orion/dig/tests/test_project.py`, `services/orion-hub/tests/test_intention_order.py`, plus the fixture `services/orion-hub/tests/fixtures/durable_run_status_project_step.json`.

## Outcome moved

The quoted-subject note from PR #4776 is live. `step_28e23b7080276dd8` closed 2026-12-11 04:12Z with `commit: "The census lane: which eye wrote a label, and how rare it was for that eye"`, and that string is the subject of `e5d6bc6a` in `/mnt/orion-fcc/projects/proj_cd9565849021`. `orion_readonly` can SELECT `orion_project_step` and cannot INSERT (checked 2026-12-11). This pull request's longer out-of-window note is UNVERIFIED. No produced-0 row exists.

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

- `orion/dig/tests/test_project.py`: 52 passed on 2026-12-11, after the census named each newest row and printed missing kinds as 0.
- `services/orion-hub/tests/test_intention_order.py`: 38 passed the same day, after that census change.
- Before that merge, the whole `orion/dig/tests` suite was 575 passed.

## Evals run

None. The dig kit has no eval for project steps.

## Docker/build/smoke checks

None. No runtime or dependency change.

## Review findings fixed

- Finding: the Hub test fixture was untracked, so CI would fail with FileNotFoundError.
  - Fix: added it to git.
  - Evidence: `git status` is clean after the commit.
- Finding: Orion's review of PR #4971. The `project steps` README named `window unchecked` as its own kind and left out `before head unread`, the empty note, and `other`.
  - Fix: the row now names every kind `step_note_kind` returns, and says the suffix is not its own kind.
  - Evidence: `test_project_steps_readme_names_every_census_kind`.
- Finding: Orion's second review of PR #4971. The census named a count and a time, and a missing kind was silence.
  - Fix: a kind with no row prints as 0. The newest row of a kind names its step id and project id. An empty commit id prints `commit id unread`. A missing close time prints `close time missing`.
  - Evidence: `test_project_steps_counts_notes_by_kind`.
- Finding: Orion's third review of PR #4971. The empty kind claimed a commit was unread, and the refused note spent its first words before the sha.
  - Fix: a blank note is `empty note`. The refused note is `outside: <sha> clocked <when>; window <start> to <end>`, so the sha and the clock lead and the window stays last.
  - Evidence: `orion/dig/tests/test_project.py` 52 passed; `services/orion-hub/tests/test_intention_order.py` 38 passed.

## Restart required

None. The dig kit runs from the checkout in each turn. Hub only needs a deploy for the note change once this merges.

## Risks / concerns

- Opened: issue #4901 (a Hub error found while checking the deploy: the room-scene read runs LIKE on a jsonb column).
- Closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4971
