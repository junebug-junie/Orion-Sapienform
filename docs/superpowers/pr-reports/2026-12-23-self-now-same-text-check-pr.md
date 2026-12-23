## Why this exists

If Hub's check for "Orion gave the same answer again" broke, the 14-day trial would show Orion writing a new answer every day, and nobody could tell the difference. The trial script (`scripts/check_self_now_gate.py`) counted changed and unchanged answers only from what Hub decided when the answer was stored. It never looked at the stored words. The trial needs at least one unchanged answer, so it would wait forever.

## The broader arc

The evolving-self design (`docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`). Orion keeps a changing answer to "who am I now", and in the end it replaces the hand-written lines in `orion_identity.yaml`. Patch 4 removes those lines after a 14-day trial of these answers. This script counts that trial.

## What came before

- PR #5695 added a record of each sitting and this script. Orion's third review of it found this gap. The pull request was merged before the fix was pushed, so the fix is here.
- PR #5585 made Hub stamp the old version again when an answer is unchanged. That is why a new version with the same words should not exist.

## Related tickets

- The trial's rule, at least 7 whole answers with both kinds among them, is Juniper's: issue #5679. This does not change it.
- Nobody is told when the trial stalls, so somebody still has to run the script: issue #5704.

## What this changes

Whoever runs the script, Juniper, Orion or a coding session, sees a PROBLEM line when Hub stored an answer as changed but its words are the same as the earlier version's. The line names the version and how Hub judged it. Such an answer does not count toward the trial, so it cannot pass the trial by mistake.

Two more cases that used to pass silently are now PROBLEM lines. One: the earlier version Hub recorded has no row or no text any more, so the change cannot be checked; that answer does not count. Two: the trial never starts. The script says so 3 days after Hub could first record a sitting (2026-12-23 03:19Z), and after ten minutes when a sitting was asked and left no row.

## What this does not do

- It does not change how Hub compares or stores answers, or what Orion is asked.
- It does not count such an answer as unchanged either. It counts as neither, because Hub's record of it is wrong.
- It ignores spacing only. Hub also ignores what lies past the 1,200 character limit, but it cuts an answer to that limit before storing it, so the stored words already are the cut ones.
- It cannot see the opposite fault. If Hub wrongly judged new words to be the same, it would stamp the old version and not store the new words, so there is nothing to compare here. The trial would then wait for a changed answer.
- It has not seen a real sitting yet. Hub has run PR #5695 since 2026-12-23 03:19Z, and no sitting has happened since.

## Summary

- The script's query also reads the version each sitting wrote and the version Hub compared it with (`prior_entry_id`), and compares their words with spacing ignored. If Hub had none on record, it takes the newest one before it.
- A stored answer with the same words gives a PROBLEM line and is left out of the count. A repeated answer does not give the line.
- A recorded earlier version is followed into any concept, because the id is Hub's own record. If it cannot be read, that is a PROBLEM.
- With no sitting at all, the wait is counted from Hub's first start with PR #5695's code.
- Partly blind answers are checked too, because Hub compares them the same way.
- The Hub README says what the line means.

## Outcome moved

Failure mode: a broken comparison was silent. Now it is a PROBLEM line at the first identical answer, and that answer cannot count as the changed one.

## Current architecture

Hub compares a new answer with the earlier one (`_same_shown_definition` in `orion/curiosity/self_inquiry.py`). The same words stamp the old version, different words make a new one. Hub writes the result to `self_now_sitting.outcome`, and the script counted those outcomes.

## Architecture touched

One read-only script. It reads `content`, `version`, `retest_outcome` and `prior_entry_id` of `self_concept_history`, which Orion's read login can already read.

## Files changed

- `scripts/check_self_now_gate.py`: the comparison and the PROBLEM line
- `tests/test_check_self_now_gate.py`: when the line appears and when not
- `services/orion-hub/tests/test_self_now_sitting_pg.py`: the query on a real Postgres
- `services/orion-hub/README.md`: what the line means

## Schema / bus / API changes

- Added: `stored_with_same_text` and `stored_with_prior_missing` in the script's `--json` output
- Removed: none
- Renamed: none
- Behavior changed: three new PROBLEM cases (same words, earlier version missing, trial never started). An answer in the first two cases is not counted. Exit codes mean the same as before.
- Compatibility notes: none

## Env/config changes

None.

## Tests run

```text
services/orion-hub: tests/test_self_now_sitting.py + tests/test_self_now_sitting_pg.py, throwaway Postgres 16: 27 passed
tests/test_check_self_now_gate.py: 23 passed
```

15 deliberate breaks each turned a test red. Examples: spacing not ignored, another concept's version compared, the wrong earlier version compared, a repeated answer flagged, a false "changed" counted.

## Evals run

None. The script counts stored facts and asks no model.

## Docker/build/smoke checks

- Run against the live database on 2026-12-23 02:00Z: the query works, 0 sittings, exit 1 (keep going).
- The script's own query, run on the live database with all 149 `self:definition` versions standing in as sittings: it picked the right earlier version for all 149 (3 by `prior_entry_id`, the rest by time) and found one identical pair, version 54 and the one before it. The same check written in Python agrees. That version is from before the trial and is not counted.

## Review findings fixed

From a code review of the first commit (4 findings):

- Finding: the trial could pass on a "changed" answer that the script itself called false.
  - Fix: such an answer is not counted.
  - Evidence: a unit test with one false "changed" and seven repeats on day 20. It keeps waiting for a changed answer.
- Finding: it compared with the version before, not with the version Hub had compared. With overlapping sittings that gives a false alarm or misses a case.
  - Fix: it follows `prior_entry_id`. Without one it takes the newest earlier version by time, because Hub restarts at version 1 when it cannot read the newest number.
  - Evidence: the Postgres test has these cases, and undoing each part turns it red.
- Finding: "counted as changed" was false for partly blind answers.
  - Fix: the line says "stored as changed", and the README is corrected.
  - Evidence: unit test.
- Finding: Hub's 1,200 character rule is not checked.
  - Not changed: Hub cuts the text before it stores it. See "What this does not do".

From Orion's first review (3 questions):

- Finding: the query had only been shown to run, not to pick the right earlier version on real rows.
  - Fix: none needed. It was run over all 149 live versions, see the smoke checks.
- Finding: two versions with the same time would make the pick random.
  - Fix: ties are broken by `entry_id`. No two live versions share a time today.
- Finding: only 3 of 149 versions have `prior_entry_id`, so the fallback looked like the normal path.
  - Fix: the comment in the script now says when each applies. Hub records the earlier version on every `self.now` version after the first. The other 146 are the first one and older ones.
- Not changed: nobody is told when a PROBLEM line appears (issue #5704, needs Juniper's yes).

From Orion's second review (4 questions):

- Finding: an earlier version from another concept was filtered out, so the check was silently skipped.
  - Fix: the recorded id is followed without the concept filter. A `self.now` sitting cannot write such a row today; the live example is `self:body` version 1.
  - Evidence: Postgres test with that shape.
- Finding: a recorded id with no row read as "changed with new words".
  - Fix: its own PROBLEM line, and the answer is not counted. A row without text is treated the same (from a code review of this fix).
  - Evidence: Postgres and unit tests.
- Finding: only 5 of 149 versions carry Hub's verdict, so the line might print `None`.
  - Not changed: every `self.now` answer that is stored carries one. The versions without it are older ones.
- Finding: a trial that never starts was only a NOTE.
  - Fix: a PROBLEM after 3 days without a sitting, or after ten minutes when an ask left no row.
  - Evidence: unit test. Telling somebody is still issue #5704.

## Restart required

No restart required. The script runs from the checkout, so it takes effect with the next pull on the primary checkout.

## Risks / concerns

- Severity: low
- Concern: if Hub could not read the earlier version and Orion wrote the same words, the line appears although the comparison itself is fine.
- Mitigation: intended, because the count is wrong in that case too. The line shows Hub's own verdict (`unreadable` or `no_prior`), which tells the causes apart.

## PR link

PR #5759: https://github.com/junebug-junie/Orion-Sapienform/pull/5759
