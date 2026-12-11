# Turn-end review: enforce the 120 second ceiling

## Why this exists

A review at the end of a chat turn was allowed to run for many minutes. The hook only asked the model to finish inside 120 seconds. Nothing stopped the review when it did not. On the live log, the three reviews that called the helper ran 155 seconds, 425 seconds, and 1034 seconds. After this patch the motor stops a review that is still going at 135 seconds and sends the answer written before the review.

## The broader arc

The turn-end review canary, designed in `docs/superpowers/specs/2026-12-09-turn-end-review-stop-hook-canary-design.md`. The arc is one forced check when Orion tries to end a chat Juniper started, so a turn does not stop on "Now I'll do X". This patch is the clock on that check.

## What came before

- PR #4781 merged the design.
- PR #4823 measured Kev. Kev failed the replay gate, so the hook ships in agent mode.
- PR #4828 merged the Stop hook. The 120 second line in that hook is what this patch enforces.

## Related tickets

- The 120 second ceiling is only a sentence, and reviews that called the helper ran 155, 425, and 1034 seconds. This patch makes the motor stop those reviews. Fixes #4968.
- A chat can still end on "Now I'll do X" with the last step never run. This patch does not grade that. issue #4769.
- The hook on a warm chat turn still needs a live check of answer lengths and the record. issue #4860.
- Grading whether the review agent catches "Now I'll do X" is a separate replay task. issue #4866.

## What this changes

When a review is still running 120 seconds plus 15 seconds of grace after the push, the motor kills it. Juniper gets the answer from before the review. The error code is `fcc_turn_end_review_ceiling`. That code is not a cut-short code, so the harness does not replace the answer with a dump of tool notes. The answer line in the decisions file says `answer_rule` `ceiling`, and the turn record's `stop_reason` is that same error code. A Stop during a review still says `cut`.

## What this does not do

- Not live until this merges and the governor image that copies `orion/` is rebuilt. UNVERIFIED on the running system.
- Does not grade "Now I'll do X" (issue #4866).
- Does not compare the five answers the review rewrote.
- Does not add the store atlas entry for `/mnt/orion-fcc/state` (issue #4861).
- Does not change the sentence in the hook. The clock is in the motor.

## Summary

- `REVIEW_CEILING_GRACE_SEC` is 15 seconds. `REVIEW_CEILING_ERROR_CODE` is `fcc_turn_end_review_ceiling`.
- The motor arms a deadline when it sees the review push. A review still running at that clock is killed. The reply is `keep_answer(..., completed=False)`, the answer from before the push.
- A quiet review is cut at that clock. It does not wait for the 420 second stall timer.
- A review that finishes inside the ceiling is unchanged. A finished review (`saw_result`) is not cut while the process exits.
- The new error code is left out of `CUT_SHORT_CODES` on purpose.
- The answer line for this cut stores `answer_rule` `ceiling`. A Stop or a timeout still stores `cut`.

## Outcome moved

A review that calls the helper can no longer hold the turn for 155 to 1034 seconds. The answer written before the review is what gets sent. After deploy, a ceiling cut is countable as `run_artifact->>'stop_reason' = 'fcc_turn_end_review_ceiling'` and as an answer line with `answer_rule` `ceiling`.

## Current architecture

The Stop hook pushes once (`Turn-end review:`). The motor stores the text from before that push. `keep_answer` decides whether to keep it, replace it, or treat the turn as cut. The hook text says "Keep the review under N seconds." That sentence did not start a timer. A cut-short error (`fcc_timeout`, `fcc_stream_stalled`, the context ceiling) makes the runner build a draft from tool findings and throw away the earlier answer.

## Architecture touched

- `orion/harness/fcc_motor.py`: the deadline and the cut. The governor image copies `orion/`, so this runs in the governor process.
- `orion/fcc/turn_end_review_hook.py`: the grace and the error code. The hook prompt is unchanged.
- `orion/harness/cut_short.py`: a comment. The set of cut-short codes is unchanged, and the new code is not in it.
- No bus channel, schema, or env key.

## Files changed

- `orion/fcc/turn_end_review_hook.py`: grace constant, error code, and the `keep_answer` docstring.
- `orion/harness/fcc_motor.py`: deadline, readline cap, and the ceiling cut.
- `orion/harness/cut_short.py`: comment that the new code stays out of the cut-short set.
- `orion/harness/tests/test_fcc_motor_turn_end_review.py`: an active stream past the ceiling, and a quiet review that must not wait for the stall timer.
- `orion/harness/tests/test_fcc_context_ceiling_compaction.py`: the runner keeps the earlier answer when the review used tools.
- `docs/superpowers/pr-reports/2026-12-11-turn-end-review-ceiling.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: a review still running at 135 seconds ends as `fcc_turn_end_review_ceiling` with the pre-review answer.
- Compatibility notes: the code is new. Nothing already branches on it. It is not a cut-short code.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not run; no key changed
- skipped keys requiring operator action: none

## Tests run

```text
cd /mnt/scripts/Orion-Sapienform-turn-end-review-ceiling
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  orion/harness/tests/test_fcc_motor_turn_end_review.py \
  orion/harness/tests/test_fcc_context_ceiling_compaction.py::test_review_ceiling_keeps_the_earlier_answer_even_when_the_review_used_tools \
  orion/fcc/tests/test_turn_end_review_hook.py -q --tb=short
# 58 passed in 2.46s
```

## Evals run

```text
Not run. The Kev replay eval (PR #4823) grades whether the review catches a bad ending. This patch is the clock, not that grade.
```

## Docker/build/smoke checks

```text
No image build. The governor image copies orion/, so the cut is live only after that image is rebuilt. Not run from this worktree.
```

## Review findings fixed

- Finding: none in the first code review. No material bug in the clock, the deadline arming, a double write, or the runner path.
- Fix: none
- Evidence: 58 passed tests. One residual risk is in Risks.

- Finding: Orion's review of PR #4975, question 2. A ceiling cut would be stored as `answer_rule` `cut`, the same label as a Stop, so the decisions file could not count them apart.
- Fix: the ceiling cut stores `answer_rule` `ceiling`.
- Evidence: `test_a_review_still_writing_past_the_ceiling_keeps_the_earlier_answer` asserts that label. 58 passed in 2.46s.

## Restart required

Merging is the deploy when the post-merge rebuild attributes this `orion/` change to the governor. The governor image copies `orion/`, and the motor runs there. If that rebuild does not start, run this from the clean primary `main` checkout after it matches `origin/main`. Do not run it from a worktree.

```bash
scripts/safe_docker_build.sh orion-harness-governor up -d --build
```

## Risks / concerns

- Severity: low
- Concern: the 15 second grace is a judgment. The live overruns were all longer than 155 seconds, so 135 seconds still catches them. A review that truly needs 136 seconds is cut.
- Mitigation: the constant is `REVIEW_CEILING_GRACE_SEC`. Raising it is a one-line change.

- Severity: medium
- Concern: a review that hits the context ceiling or the whole-turn clock before 135 seconds still leaves as `fcc_context_ceiling_exceeded` or `fcc_timeout`. Both are cut-short codes, so the runner can still replace the earlier answer with a findings dump. The new ceiling code does not do that.
- Mitigation: not changed in this patch. The live failures were past 155 seconds, which this clock catches first. A follow-up would keep the earlier answer for those two codes too when a review push was already seen.

- Severity: low
- Concern: how Hub shows this cut is UNVERIFIED, same as the two turns where Juniper pressed Stop during a review.
- Mitigation: the frame matches that Stop path (`completed=False`, compliance partial, earlier answer kept). Check it on the first live cut. issue #4860.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4975
