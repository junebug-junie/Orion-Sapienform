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

- `read_guesses` reads a missing word from the reason's ending, and only from the exact endings the prompt asks for. Never "much more" or "much less".
- A word the model did write always wins over one read from a reason.
- New count `word_from_reason` in the run's last event and in `GET /understanding/health`.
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

## Schema / bus / API changes

- Added: `word_from_reason` in `detail.expecting` of the run's last event, and in the health page's `expecting.runs`
- Compatibility notes: runs from before this read as 0

## Env/config changes

None.

## Tests run

```text
pytest -q orion/expecting orion/understanding: 423 passed
On a throwaway Postgres 16, services/orion-durable-runs:
  tests/test_expecting_postgres.py test_expecting_health.py test_expecting_threads_postgres.py test_expecting_end_to_end_postgres.py: 32 passed
```

The whole orion-durable-runs folder was not run here. CI runs its own set.

## Evals run

None with the model. The live reply that failed was read again with the new code: 8 of 8 answers read.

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

## Restart required

orion-durable-runs only, after the merge and with Juniper's yes. Its last restart took about 17 minutes.

## Risks / concerns

- Severity: low
- Concern: a guess read from a reason can only be "more", "less" or "as usual", so a comparison may be milder than the model meant.
- Mitigation: `word_from_reason` shows how often that happens. If it is often, the prompt needs fixing.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5954
