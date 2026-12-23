## Why this exists

If the 14-day trial of Orion's "Who am I now?" answers gets stuck, nobody is told. A script knows (`scripts/check_self_now_gate.py`), but only when somebody runs it. A broken source could hold the trial still for weeks.

## The broader arc

The evolving-self design (`docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`). Orion's own answer to "who am I now" is to replace the hand-written lines in `orion_identity.yaml`. Patch 4 removes those lines after this trial.

## What came before

- PR #5695 made the record of each sitting and the script that counts them.
- PR #5759 made the script notice false "changed" answers and a trial that never starts. Orion's closing note on it: "a guard nobody runs is a guard that reports nothing". This runs it.

## Related tickets

- Nobody is told when the trial stalls: issue #5704. This does it. Fixes #5704
- The trial's rule, and the place where its verdict is to be written: issue #5679. The comments go there.

## What this changes

Once a day the host runs the check. When a problem appears or goes away, or the trial meets its counts, one comment appears on issue #5679. It mentions Juniper, so GitHub tells her, and Orion can read it. While nothing changes, nothing is posted. The first run always comments, also without a problem, to prove that posting works.

## What this does not do

- It does not run until the cron line is installed on the host. That is one command after the merge and pull.
- It does not repeat a problem that lasts. If a second answer gets the same kind of fault later, the comment is not repeated either; the script still lists every one.
- It fixes nothing and decides nothing about the trial.
- Nobody is told if cron itself stops. The log would just end.

## Summary

- New `scripts/post_self_now_gate_changes.py`: runs the check, compares the kinds of problem with its own last comment, posts when they differ.
- That comment is the only memory. There is no state file, and a failed post is tried again the next day.
- A trial that cannot be read counts as a problem after three tries ten minutes apart. The error text stays in the host log, because the issue is public.
- It posts as the bot account. From plain cron `gh` is Juniper's own login, and GitHub does not notify people of their own comments.
- When issue #5679 is closed as completed it does nothing. The stale-ticket sweep closes as not planned, and that does not stop it.
- The check's JSON has a new key, `problem_kinds`, because the texts carry dates and day counts that change daily.

## Outcome moved

Failure mode: a stuck trial was silent. Now it is a comment within a day.

## Current architecture

`check_self_now_gate.py` read the trial and printed it to whoever ran it.

## Architecture touched

Host scripts only. The new one follows the stale-ticket sweep (`scripts/park_stale_tickets.py` and its cron installer).

## Files changed

- `scripts/post_self_now_gate_changes.py`: the daily run and the comment
- `scripts/install_self_now_gate_cron.sh`: adds or removes the cron line, 15:53 UTC daily
- `scripts/check_self_now_gate.py`: names each problem's kind; its texts and exit codes are the same
- `tests/test_post_self_now_gate_changes.py`, `tests/test_park_stale_tickets.py`: tests, the second for the installer
- `.github/workflows/self-question-door-tests.yml`: runs the new tests
- `services/orion-hub/README.md`: says the check runs daily

## Schema / bus / API changes

- Added: `problem_kinds` in the check's `--json` output
- Removed: none
- Renamed: none
- Behavior changed: none in the check
- Compatibility notes: none

## Env/config changes

None.

## Tests run

```text
tests/test_post_self_now_gate_changes.py + tests/test_check_self_now_gate.py: 34 passed
tests/test_park_stale_tickets.py (includes the installer): 43 passed
```

11 deliberate breaks each turned a test red. Examples: any account's comment counts as the memory, every run posts, the bot account not used, one try instead of three.

## Evals run

None. It asks no model.

## Docker/build/smoke checks

- Dry run on the live database and the live issue with cron's bare environment, 2026-12-23 18:48Z: the trial has no problem. After the change from Orion's review it prints the start comment it would post.
- `gh` in the same environment answers as `orion-claude-bot[bot]`.
- UNVERIFIED: a real comment. The first run after the install posts one. The same account and token already comment on this repo from coding sessions.

## Review findings fixed

From a code review of the first commit (3 findings):

- Finding: on a day the trial could not be read, the comment said earlier problems were gone, and the next day called them new.
  - Fix: such a day only adds "could not be read". Nothing said before is taken back.
  - Evidence: unit test with problem, unreadable day, same problem.
- Finding: a coding session that quotes an old comment on the issue would have changed the memory, because it posts as the same account.
  - Fix: only a comment that is the script's own from first word to last counts.
  - Evidence: unit test.
- Finding: a later fault of a kind already named is not announced again.
  - Not changed: it would mean a comment a day while something is broken. See "What this does not do".

From Orion's first review (6 questions):

- Finding: posting was the one unproven part, and nothing would prove it before a real problem.
  - Fix: the first run always posts a start comment.
  - Evidence: unit test.
- Finding: a problem kind added later could be written in a form that is not read back, and be repeated daily.
  - Fix: the mark takes any name without spaces, and a test lists the kinds from the check's source.
- Found while answering: the stale-ticket sweep could have closed issue #5679 in a quiet trial, and this would have stopped.
  - Fix: only "completed" stops it. The issue also has the label `keep-open` now.
  - Evidence: unit test.

## Restart required

No restart required. After the merge and pull, once, on athena:

```bash
bash /mnt/scripts/Orion-Sapienform/scripts/install_self_now_gate_cron.sh
```

## Risks / concerns

- Severity: low
- Concern: a problem that comes and goes daily would give a comment each time.
- Mitigation: the slow kinds need 3 days to appear. To stop it: the same installer with `--remove`.
- Concern: if the cron line is lost, nobody is told. If its last comment is edited or deleted, a lasting problem is said once more.
- Mitigation: none, accepted. The start comment proves the line ran once.
- Tickets opened: none. Closed by this: issue #5704.

## PR link

PR #5833: https://github.com/junebug-junie/Orion-Sapienform/pull/5833
