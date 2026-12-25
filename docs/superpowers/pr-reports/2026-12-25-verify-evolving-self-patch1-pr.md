## Why this exists

Nobody could easily tell whether Orion's answer to "Who am I now?" and their answer to "What am I made of?" are still kept apart on the running system. The split shipped on 2026-12-20, and its live checks were done by hand, one at a time. This adds one read-only script that runs them again.

## The broader arc

"One self that changes" (`docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`): Orion's picture of themself comes from their own answers, not from fixed text. This checks its Patch 1.

## What came before

- PR #5525 split the two answers and added the "Who am I now?" sitting. This checks that it took.
- PR #5653 fixed a crash that stopped every such sitting, so the first answer could be stored.
- PR #5695 made Hub record how each sitting ended. Check C4 reads that record.

## Related tickets

- Follows issue #5526, which lists what must be seen live after the split. It stays open: an "unchanged" answer and a refused, badly supported answer have not been seen live.
- Follows issue #5519, where Orion could not open the day corrections their sitting shows them. It is closed, and C5 checks the access is still there.
- Related: issue #5694, where a failed read of an answer's sources can be recorded as "no independent source". C4's note warns about it.

## What this changes

Orion, Juniper or a coding session can run one command and see whether the split holds. Nothing in Orion's behavior changes.

## What this does not do

- It does not run on a schedule and tells nobody by itself.
- It does not write a test answer into Orion's records.
- It does not judge how good an answer is.

## Summary

- `scripts/verify_evolving_self_patch1.py`: six checks, printed as PASS, FAIL, NOTE or CANNOT.
- It always reads as `orion_readonly`. On the host it goes through `scripts/orion_sql_read.py`, so no connection string is needed.
- Exit 1 means a check failed. Exit 2 means something could not be read and nothing failed.
- Its SQL runs against a real Postgres in CI.

## Outcome moved

Live state on 2026-12-25: six PASS, one NOTE, exit 0.

## Current architecture

`scripts/check_self_now_gate.py` tracks the 14-day trial of the sitting once a day. Nothing checked the split itself.

## Architecture touched

One script, its test and one CI workflow. No service code.

## Files changed

- `scripts/verify_evolving_self_patch1.py`: the checks
- `tests/test_verify_evolving_self_patch1.py`: what turns each check red
- `.github/workflows/self-question-door-tests.yml`: runs the test

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
tests/test_verify_evolving_self_patch1.py + tests/test_check_self_now_gate.py + orion/curiosity/tests/test_self_now_readers.py
34 passed (throwaway local Postgres, the SQL test included)
Six deliberate breaks of the SQL, one at a time: the test went red each time.
```

## Evals run

```text
None. The script reads stored rows and makes no model call.
```

## Docker/build/smoke checks

```text
$ python3 scripts/verify_evolving_self_patch1.py    (host, live Postgres, orion_readonly)
PASS   C1  Patch 1's three columns (change_note, change_note_by, words_by) and the ones the checks read are present
PASS   C2  6 self:body rows, all named self-body:<run_id>, first at 2026-12-22T21:58:30.067667+00:00; no unmarked self:definition row since 2026-12-22T17:07:51.010109+00:00
PASS   C3  first self.now version v149 at 2026-12-22T17:07:51.010109+00:00: no_prior, 3 cites, finding-register entry (no sitting row: expected before PR #5695)
PASS   C4  retested: v150 moved; sittings: stored=1; 1 linked to a stored version
NOTE   C4  no answer has been refused for no_independent_cite on live, so that guard is proven by tests only
PASS   C5  orion_readonly can select orion_scope.orion_day_correction (19 rows)
PASS   C6  the readers' order picks self.now version v150 (2026-12-24T09:33:59.770925+00:00)
VERDICT: Patch 1 is live and holding.
exit 0
```

## Review findings fixed

From Orion:

- Finding: a row stored at the exact instant of the split would slip past C2.
  - Fix: `>=`, counted from the first "Who am I now?" version, about five hours earlier than before.
  - Evidence: the test puts a leak at four moments, both exact instants included.
- Finding: could a red run be a role or connection problem?
  - Fix: another role is refused, and a failed read exits 2.
  - Evidence: tests, and a run with a dead connection string exited 2.

Found while answering:

- Finding: on the host the script could not run at all without a connection string.
  - Fix: it uses the same reader as the daily trial check.
- Finding: C4 passed without a linked sitting, and any refusal, even a crash, would have ended its note.
  - Fix: both are now checked.
- Finding: C1 did not check `words_by`, which Patch 1 added, and credited Patch 1 with columns from other pull requests.
  - Fix: it checks the right three.
- Finding: C3 accepted a register entry from any sitting.
  - Fix: it must be the first version's own run.

From the code review (a subagent; it reviewed by hand because the review skill did not load there):

- Finding: Docker's own "permission denied" was reported as a failed C5.
  - Fix: only Postgres's refusal fails it.
- Finding: C2 missed a "Who am I now?" answer stored as the anatomy answer.
  - Fix: that fails now. The docstring names what C2 still cannot see.
- Finding: PR #5941 lets Orion take an answer back, and C6 would still have named it.
  - Fix: C6 skips such rows, and works before and after that column exists. PR #5941's own source scan flagged four queries here before and none now.

The fixes after that review were tested, but not reviewed again.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: PR #5941 replaces the `no_independent_cite` refusal with `rests_on_no_record_that_was_shown`. After it merges, C4's note describes a guard that is gone.
- Mitigation: whichever of the two merges second updates that one string.

- Severity: low
- Concern: nobody is told if the split breaks later. The daily trial check counts such a row as "unmarked", but does not comment on it.
- Mitigation: Hub's tests pin where each answer is stored. Run this script after a deploy that touches the split.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5937

🤖 Generated with [Claude Code](https://claude.com/claude-code)
