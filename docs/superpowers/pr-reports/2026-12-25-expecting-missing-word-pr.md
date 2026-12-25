## Why this exists

On its first live run, Orion's guesses had nothing to be compared with. The small model is asked the same questions a second time without Orion's picture. That time it gave eight reasons and left out all eight answer words, so the whole reply was thrown away. Without that comparison we cannot see whether the picture helps.

## The broader arc

Epic issue #5159, the mind design. This repairs its step 3, "being wrong": Orion guesses what comes next, code checks, and a miss goes back to the picture. The design is `docs/superpowers/specs/2026-12-24-expecting-loop-design.md`.

## What came before

- PR #5885 built the guessing loop. It went live on 2026-12-25, and this fixes the two faults its first run showed.

## Related tickets

- Issue #5159 is the epic for Prime and the rest of the mind. This does not close it.

## What this changes

- When the model leaves its answer word out, the guess is read from the end of its reason, which the prompt asks to finish with "so more likely", "so less likely" or "so as likely as usual". The comparison is kept.
- The health page stops blaming the picture prompt for claims that were made before claims were asked to look ahead.

## What this does not do

- It does not change what the model is asked, or make it write the word. The health page now counts how often the word was missing.
- It does not guess at a reason that ends any other way. That stays unread.
- It does not bring back the comparison lost on the first run.
- It is not verified on the running system.

## Summary

- `read_guesses` reads a missing word from the reason's ending, and only from the exact endings the prompt asks for. "So much more likely" is read as "much more".
- A word the model did write always wins over one read from a reason.
- New count `word_from_reason` in the run's last event and in `GET /understanding/health`, for each of the two replies, with the ids of the stored guesses it applies to (`word_from_reason_ids`).
- A reply nobody can read now counts all its things as unread. The first live run said `unread: 0` there. "As usual" no longer counts things the model left out.
- The share of claims that say what they expect starts at the first claim that did. If none ever did, all claims count, so a prompt that never works still shows.
- The end-to-end test waited for one result where two are written one by one. It now waits for both.

## Outcome moved

- Comparison on the first live run: 0 of 8 answers readable before, 8 of 8 with this change (the stored live reply, read again offline).
- Claims that say what they expect: 5 of 94 before, 5 of 8 with the new count (read-only query on live rows, 19:35Z).

## Current architecture

orion-durable-runs asks the model twice after each new picture, then orion-prediction stores and settles the guesses.

## Architecture touched

The reply reader (`orion/expecting/prompt.py`) and two counters in orion-durable-runs.

## Files changed

- `orion/expecting/prompt.py`: reads a missing word from its reason
- `services/orion-durable-runs/app/expecting_step.py`: the new count in the run's last event
- `services/orion-durable-runs/app/expecting_health.py`: the new count, and which claims are counted
- `orion/expecting/tests/test_prompt.py`, `services/orion-durable-runs/tests/test_expecting_postgres.py`, `services/orion-durable-runs/tests/test_expecting_end_to_end_postgres.py`: tests
- `.github/workflows/orion-durable-runs-tests.yml`: the durable-runs test job may take 25 minutes, up from 15

## Schema / bus / API changes

- Added to `detail.expecting` of the run's last event: `word_from_reason`, `word_from_reason_ids`, and for the reply without the picture `plain_asked`, `plain_unread`, `plain_word_from_reason`
- Added to the health page's `expecting`: `word_left_out` (for each reply, with its total), `word_against_its_reason.could_not_be_checked`, `score.one_word_from_a_reason`, `claims_that_expect.older_not_counted`
- Behavior changed: a thing the comparison did not answer gives no stored row (it was stored as "as usual"); a pair where only one side's word came from its reason is shown apart and is out of `score.against_no_picture`; `unread` is about the reply with the picture only; `as_usual` leaves out things the model did not answer
- Compatibility notes: runs from before this read as 0

## Env/config changes

None.

## Tests run

```text
pytest -q orion/expecting orion/understanding: 423 passed
On a throwaway Postgres 16, services/orion-durable-runs:
  tests/test_expecting_postgres.py test_expecting_health.py test_expecting_threads_postgres.py test_expecting_end_to_end_postgres.py: 36 passed
```

The whole orion-durable-runs folder was not run here. CI ran it on `649edf8017`: 2396 passed, 1 skipped.
That CI job passed every step, then was cut off at its 15 minute limit while closing down, so GitHub shows it as cancelled. Recent full runs take 9.5 to 14.4 minutes. The limit is now 25.

## Evals run

No new model calls. The live reply that failed was read again with the new code: 8 of 8 answers read.

The stored answer-order replay (real 9B, the same endings asked for, 148 replies, one of them empty) was used as a check: hide the word the model wrote, read it from the reason, compare.

```text
answers 800: same word 789, different word 1, unread 10
answers with the word missing: 0
```

So the reading is reliable when the model writes both. A missing word is rare there. Whether the reading is as good when the model skips the word cannot be seen from this.

## Docker/build/smoke checks

None. Nothing was built or deployed.

## Review findings fixed

- Finding: "so no more or less likely" would have been stored as "less", because the direction was taken from anywhere in the reason.
  - Fix: only the endings the prompt asks for are read.
  - Evidence: `test_a_reason_that_does_not_end_as_asked_is_not_made_into_a_guess`
- Finding: the health page would have gone quiet if no claim ever said what it expects.
  - Fix: then all claims count, and the warning shows.
  - Evidence: `test_a_miss_comes_back_with_its_record_and_the_new_claim_answers_it`
- Finding: an answer read from a reason could win over a later one with a word.
  - Fix: a word that was said wins.
  - Evidence: `test_a_reply_that_left_every_word_out_is_read_from_its_reasons`
- Finding: the count was wrong after a second ask.
  - Fix: each guess carries its own mark, and the count is their sum.
  - Evidence: the same test

Orion's first review, fixed here:

- Finding: a word read from its reason can never contradict that reason, so the health page would read calm.
  - Fix: those are shown beside the contradictions as `could_not_be_checked`.
- Finding: a stored guess did not show that its word came from the reason.
  - Fix: the run's last event lists their ids.
- Finding: the share of claims that look ahead changed its start without saying so.
  - Fix: `older_not_counted` stands beside it (86 on live rows at 21:17Z).
- Finding: an unreadable reply showed `unread: 0`.
  - Fix: all its things count as unread, under `plain_unread`.
  - Evidence: `test_a_comparison_without_its_words_is_read_from_its_reasons_or_counted_as_unread`

Orion's second review, fixed here:

- Finding: "so much more likely" was read as "more", which halves the odds.
  - Fix: it is read as "much more".
  - Evidence: 14 of the 789 matches above are "much" words
- Finding: a pair with a chosen word on one side and a word from a reason on the other was scored as picture against no picture.
  - Fix: such pairs are shown apart and decide nothing.
  - Evidence: `test_a_pair_with_one_word_from_a_reason_is_shown_apart_and_decides_nothing`
- Finding: the counts mixed two replies and had no total.
  - Fix: each reply has its own count and total, and the health page warns when over half of the words are missing, from 40 answers.
- Finding: a slow settler would show up in the end-to-end test as a wrong list.
  - Fix: the test says so.

Orion's third review, fixed here:

- Finding: a thing the comparison left out was stored as "as usual" and scored against the picture.
  - Fix: it gives no row, so no pair.
  - Evidence: `test_what_is_placed_and_its_comparison`
- Finding: a comparison thrown away because another model answered counted as 8 asked and none missing. Unread answers also made the missing-word share look calm.
  - Fix: the first is not counted as asked. Unread answers count in that share.
  - Evidence: `test_a_comparison_by_another_model_is_not_counted_as_asked`, `test_a_pair_with_one_word_from_a_reason_is_shown_apart_and_decides_nothing`

## Restart required

orion-durable-runs only, after the merge and with Juniper's yes. Its last restart took about 17 minutes.

## Risks / concerns

- Severity: low
- Concern: the prompt asks for plain endings, so a reason may end "so more likely" where the word would have been "much more".
- Mitigation: none was read too weak in the 800 answers above. The health page warns when words are often missing.

- Severity: low
- Concern: a reason that argues one way and still ends on the other stock ending is not caught when its word is missing. Nothing else checks it.
- Mitigation: the placed ones can be picked out by id. The full replies are in `cognition_traces`.

- Severity: medium
- Concern: Orion cannot read their own guesses yet. The two grant files from PR #5885 are merged but not applied.
- Mitigation: applying them waits on Juniper. The counts are already readable in `substrate_durable_run_state.detail`.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5954
