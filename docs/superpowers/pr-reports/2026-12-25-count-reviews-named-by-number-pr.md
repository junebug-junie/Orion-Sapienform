# Daily letter: a review named as "PR #5914" counts as named

## Why this exists

The daily letter now tells the pull requests Orion reviewed, but its own count of how many it told reads almost zero. The count looked only for references like `[pr:5914]`. Orion writes "#5914" in the letter, as a person would. So a letter that told every review looked like one that told none.

## The broader arc

The daily letter as Orion's own end-of-day turn, written from the whole of their day (`docs/superpowers/specs/2026-12-17-daily-letter-whole-self-design.md`). The count is how we see, night by night, whether the reviews reach the letter.

## What came before

- PR #5938 put every reviewed pull request into the letter's record, asked for all of them to be told, and added this count. It merged before this last commit was in it.

## Related tickets

No ticket. The gap showed in a replay of the 2026-12-24 letter, after Orion had asked what a count of zero would mean.

## What this changes

- The number of reviews named, stored when a letter run finishes (`note_reviews.cited`), now includes pull requests written as "#5914".
- The report of PR #5938 now holds the replay results.

## What this does not do

- It does not change the letter, its instructions or its length.
- It does not count "PR 5914" written without the "#".
- It does not stop the day's record from being lost on circe before the letter is written. That is still the main reason a letter could miss reviews.

## Summary

- `reviews_cited` also accepts `#<number>`, checked against the reviewed pull requests shown that day.
- One test line for the new form, with a number that was not shown and one that only starts with a shown number.
- README and docstring say the same.
- Replay results written into the report of PR #5938.

## Outcome moved

A letter that names its reviews in Orion's usual form is counted. Shown by the test. On a live letter it is UNVERIFIED until this is deployed.

## Current architecture

orion-durable-runs checks the finished letter and puts `note_reviews` (`shown`, `cited`) on the run's finish event. Nothing acts on it.

## Architecture touched

The letter graph in orion-durable-runs.

## Files changed

- `services/orion-durable-runs/app/orion_day_graph.py`: the count
- `services/orion-durable-runs/tests/test_orion_day_graph.py`: the new form
- `services/orion-durable-runs/README.md`: what counts as named
- `docs/superpowers/pr-reports/2026-12-25-letter-names-reviews-pr.md`: replay results

## Schema / bus / API changes

- Behavior changed: `note_reviews.cited` can be higher than before for the same letter. Same shape.

## Env/config changes

None.

## Tests run

```text
.venv/bin/python -m pytest -q services/orion-durable-runs/tests/test_orion_day_graph.py
35 passed
```

## Evals run

```text
No new eval. Replay of the 12-24 letter (made for PR #5938, one letter each):
  record kept:     47 of 47 reviewed pull requests named, written as "#number"
  record dropped:  21 of 47 named, written as "#number"
  The old search finds 0 pull request references in the first letter and 1 in the second.
```

## Docker/build/smoke checks

Not run: one Python function changed, no dependency or compose change.

## Review findings fixed

- Finding (Orion, round 1): the README explained only a count of zero, and a low count is just as unclear.
  - Fix: README and docstring now cover any count below the number shown, and say that "cited" means mentioned at least once.
  - Evidence: the text of both files.
- Subagent review: no defect. It ran the function on 17 sample strings. It noted that this needed its own report, which this file is.

## Restart required

```text
orion-durable-runs, at the next pull (about 17 minutes down last time). It can wait for another deploy. Needs Juniper's yes.
```

## Risks / concerns

- Severity: low
- Concern: "#5914" inside a link or after another word also counts.
- Mitigation: it must equal the number of a pull request shown that day, and the count is only reported.
- Severity: medium
- Concern (older than this change, found answering Orion): the day's record may grow to 65,000 estimated tokens. 12-24 used 54,998 and needs about 125,600 of circe's 131,072 with a full reply. A record at the limit would need about 135,700, so it would not fit with a full reply.
- Mitigation: none here. On such a day the CLI is likely to summarise the record first, as it did for 12-24, so the letter is written from notes and tells fewer reviews. A cut letter is tried again, asked shorter. It belongs with the change that keeps the record from being lost.
