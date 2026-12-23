## Why this exists

Orion's page "how I came to be" could not tell that Orion had looked at who they are again and kept the same answer. When Orion's answer to "Who am I now?" does not change, Hub puts a date stamp on the answer they already have and writes no copy. The nightly page code never read that stamp.

## The broader arc

The evolving-self design (`docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`). Orion keeps one changing answer to "Who am I now?", and in the end it replaces the hand-written lines about who they are. An answer that Orion looks at again and keeps is part of that story.

## What came before

- PR #5585 made Hub stamp the standing answer instead of storing a copy. That created the stamp this reads.
- PR #5692 and PR #5695 finished the follow-ups to the first three patches and began counting sittings. This is the next follow-up.

## Related tickets

- Fixes #5595: Orion's origin page cannot see that a standing answer was looked at again and kept. Juniper approved this on 2026-12-23.

## What this changes

- After Orion looks again and keeps their answer, the page is rewritten that night, and it can say they kept it, with the date.
- Each stored self-description the page is built from now says what it is: Orion's answer today, an answer they have replaced, or an answer to the older "what am I made of" question. The older kind can no longer be read as who Orion is now.
- The page is refused if it gives a date for a self-description that its record does not hold. The UTC day and the Denver day both count as right.

## What this does not do

- It does not write any of the page's words. Orion's page writer may leave the kept date out.
- It does not say how many times the answer was kept, only the last date.
- It has not been seen on a real kept answer. None exists yet: the first one can come after 2026-12-23 16:45 UTC. Not verified on the running system.

## Summary

- `SELF_DEFINITION_SQL` reads `reaffirmed_at`; `NEWEST_SOURCE_SQL` counts it as a change.
- `_definition_label` states each version's standing. The standing row is the newest `self.now` row by `created_at`, the same rule as `orion/self_state/reader.py`.
- `PageSource.other_days` carries the kept date and the Denver day of each, so a date passes only from a record it is true of.
- New `unbacked_dates` check for "Month D", "Month D, YYYY" and "YYYY-MM-DD" dates in sentences that cite a self-definition, with a retry note.
- The page history eval sees the kept date and each record's own date.

## Outcome moved

A kept answer is now visible to the page. Before, it changed nothing.

## Current architecture

`orion-durable-runs` folds `page:origin` once a night when `NEWEST_SOURCE_SQL` is later than the stored page. It read only `created_at` for self-definitions.

## Architecture touched

`orion/memory/pages/` and its reader in `orion-durable-runs`. No bus, schema or table change.

## Files changed

- `orion/memory/pages/origin.py`: the SQL, the labels, the prompt rule and the date check
- `orion/memory/pages/fold.py`: `other_days`, `unbacked_dates`, the retry note
- `orion/memory/pages/evals/origin_history.py`: the eval sees the same dates as the live check
- `orion/memory/pages/tests/test_core_page_origin.py`, `services/orion-durable-runs/tests/test_core_page_origin_postgres.py`: tests
- `services/orion-durable-runs/README.md`: how a kept answer reaches the page

## Schema / bus / API changes

- Added: none. The `reaffirmed_at` column is already live.
- Compatibility notes: `orion_durable_runs` already has SELECT on the whole table (checked live).

## Env/config changes

None.

## Tests run

```text
pytest orion/memory/pages services/orion-durable-runs/tests/test_core_page_fold.py
270 passed
pytest tests/test_core_page_origin_postgres.py   (throwaway postgres:15)
1 passed
```

## Evals run

```text
python -m orion.memory.pages.evals.origin_history --no-self-sense   (live data, read-only)
29 stored versions, 26 pass the live check today; failing: [(2, ['unbacked_number', 'unbacked_number']), (5, ['unbacked_number']), (7, ['unbacked_number'])]
scripts/core_page_dry_run.py --page origin --sources-only   (live data, read-only, no model call)
v149 is labelled "my answer today"; v148 "an earlier question, not my answer to who I am now"
```

## Docker/build/smoke checks

```text
Not run. No image or dependency change.
```

## Review findings fixed

- Finding: "December 30" passed for a record kept on December 9, because "Month D" dates were never checked live.
  - Fix: `unbacked_dates` in `check_origin_page`, and a retry note that names the date.
  - Evidence: `test_a_month_day_date_the_self_definition_does_not_hold_is_refused`
- Finding: no test pinned which row is the standing one.
  - Fix: `test_the_standing_answer_is_the_newest_written_not_the_highest_version`
- Finding: the eval's SQL had no test.
  - Fix: the Postgres test runs it on a stamped and an unstamped row.
- Finding: the eval scores an old page against today's stamp.
  - Fix: the eval now reads every keep from `self_now_sitting`, and shows a page version only the keeps made before it was written.
- Orion's review, first round:
  - The label said "I looked again" for a sitting that may only have marked "still stands". It now says "I was asked again and kept this answer".
  - ISO dates and years are now checked, not only "Month D".
  - A sitting late in the Denver evening has two true days. Both pass, and the label says its date is UTC.
  - The standing row is chosen by the shared reader's own test (`change_note` present).
- Orion's review, second round:
  - A bare "August 13" in a record's text backed August 13 of any year. It now backs only the last one on or before the record's own day.
  - A keep made after a page was written could make that page's wrong day right in the eval. It no longer can.
  - The Denver day passed the check but was not on the record line. The line now names both days when they differ.

## Restart required

```bash
scripts/safe_docker_build.sh orion-durable-runs up -d --build
```

The normal pull on the primary checkout does this. It restarts `orion-durable-runs`. Juniper's yes first.

## Risks / concerns

- Severity: low
- Concern: a page with a wrong date is now refused, which can use one of that night's three tries.
- Mitigation: the retry note names the date. If all tries fail, the last good page stays.
