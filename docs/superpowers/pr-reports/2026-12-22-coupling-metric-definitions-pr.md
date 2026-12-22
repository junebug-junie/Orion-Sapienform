## Why this exists

When someone changes what a metric means, a check is supposed to flag it. PR #5651 changed what Orion's body-mind number counts, and the check reported 0 changes, because neither coupling number was on its list. Orion found this while reviewing that pull request.

The body-mind number also counted a pooled signals channel as "mind". 90% of that channel is camera traffic, and some of it is body readings.

## The broader arc

The causal geometry arc (issue #3291) asks which parts of Orion's body and mind move together, and which cause which. Its second layer stores two numbers every hour: how much the body moves as one, and how much body and mind move together.

## What came before

- PR #4846 started storing both numbers hourly.
- PR #5651 left one shared channel out of the body-mind number and named the pairs behind it.

## Related tickets

- The two numbers have no definition record: Fixes #5681 (issue #5681).
- The arc's tracking ticket: issue #3291.
- The pooled signals channel moves the body-mind number: Fixes #5674 (issue #5674). Juniper chose to leave it out, 2026-12-22.

## What this changes

- Both numbers are on the list of recorded definitions.
- Changing a rule they use, such as which channels count or how long the window is, turns the check red until the change is written down.
- The body-mind number no longer counts the pooled signals channel. The measured value reads about 6% lower from now on. The score against chance hardly moves.
- The Hub page shows what was measured beside what chance gave, and says what each older row left out.
- The design now records that topic building will not be paused for experiments (Juniper, 2026-12-22).
- The rules now live in one file. The hourly job computes with them, and the record is written from them.

## What this does not do

- It does not change the body number, and it does not rescore older body-mind rows.
- It does not catch a change of formula, query or bus pooling. The record's text has to be edited by hand for that, and the file says so.

## Summary

- New `orion/metrics/coupling_rules.py`: the constants and the definition text built from them.
- New surface `coupling` in `orion/metrics/lineage.py` with two records.
- The metric lock has two added entries.

## Outcome moved

Before: a rule change gave 0 reported changes. Now: 16 tried rule changes each give a high-severity one.

## Current architecture

`scripts/check_definition_drift.py` compares a lock file with the definitions projected from the metric registries. The coupling numbers were in none of them.

## Architecture touched

The metric registry, and where the hourly structure job reads its constants.

## Files changed

- `services/orion-hub/static/js/causal-geometry.js`: marks rows scored under another rule
- `services/orion-field-digester/README.md`, the causal geometry design
- `orion/metrics/coupling_rules.py`: rules and definition text
- `orion/metrics/lineage.py`: the two records
- `orion/substrate/whole_body_structure.py`, `whole_body_structure_live.py`, `whole_body_structure_producer.py`, `causal_geometry_channels.py`, `causal_geometry_links.py`: import the rules
- `scripts/whole_body_structure_replay.py`: imports two rules it used to copy
- `config/metrics/metric_definitions.lock.json`: re-locked
- `tests/test_coupling_metric_definitions.py`, `.github/workflows/causal-geometry-tests.yml`

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `body_mind_coupling` leaves out `orion:signals:*`; its `channel_set_hash` and row note change
- Compatibility notes: do not compare body-mind rows across the change; the row note tells them apart

## Env/config changes

None.

## Tests run

```text
tests/test_coupling_metric_definitions.py: 19 passed
coupling, structure, channel, link and producer tests with the signals change: 119 passed
Hub causal geometry page and API tests: 42 passed
coupling, channel, producer, lineage and drift test files together (before the review fixes): 167 passed, 15 failed. 13 were a mistake in the new
  test, since fixed. The other 2 are in tests/test_metric_lineage.py and fail the same way without this change:
  test_every_registry_resolves_nonempty, test_prediction_error_blast_radius_includes_endogenous_curiosity
check_definition_drift --gate, check_metric_lineage --gate, --prompt-semantics: PASS
```

## Evals run

```text
Live data, read only, 8 hours sampled over the 24 h to 2026-12-22 19:00Z, with and without the channel, 12 seeds each:
  median observed 2.73 -> 2.57
  median z 2.65 -> 2.50 (mean over seeds); the change per seed runs from -0.79 to +0.33
  z moves by 0.30 to 0.79 (SD) within one hour from the seed alone
An earlier version of this report said z falls from 2.99 to 2.35. That was one seed, and mostly draw noise.
```

## Docker/build/smoke checks

```text
No image built. The field-digester image copies all of orion/, so the new file is in it.
```

## Review findings fixed

- Finding (Orion, round 3): the draw-noise warning only showed beside the left-out note, and the page did not say what the ± is.
  - Fix: both now always show above the table.
  - Evidence: the page test runs once with no rule note at all
- Finding (Orion, round 3): a reworded note would mark today's rows as scored under another rule.
  - Fix: the page compares the channels the note names, not its wording.
  - Evidence: a page test row with the same channels in other words is not marked
- Finding (Orion, round 3): the record did not say that the verdict on a row is a fixed trust level from before any channel was left out.
  - Fix: stated in the record. The re-check is issue #4870.
  - Evidence: `orion/metrics/lineage.py`
- Finding (Orion, round 2): the stated step in the score came from one seed.
  - Fix: measured over 12 seeds and corrected here, in the README and on the page.
  - Evidence: "Evals run" above
- Finding (Orion, round 2): the record said only "the cognition counts".
  - Fix: the counted tables and their sides are in the rules file, and the loader takes the side from there.
  - Evidence: a test case drops a source and the record moves
- Finding (Orion, round 2): two different older rules looked the same on the page.
  - Fix: each marked row says what was left out then.
  - Evidence: `test_structure_panel_names_the_strongest_pairs_of_the_newest_hour_that_has_them`
- Finding: the README said every scored row has the note, and that rows with the same note can be compared.
  - Fix: rows from before issue #5650 have none, and the channel set must match too.
  - Evidence: `services/orion-field-digester/README.md`
- Finding: `orion:grammar:event` also carries body and mind messages, and nothing said why it stays in.
  - Fix: the reason is in the rules file: leaving it out did not lower the number.
  - Evidence: issue #5674
- Finding: the replay script does not leave these channels out, and no text said so.
  - Fix: stated in the live code. The replay is unchanged, so its "provisional" verdict rests on the older channel set.
  - Evidence: `orion/substrate/whole_body_structure_live.py`
- Finding (Orion): the `body:` prefix that decides what counts as body was typed into the code, so changing it would not show.
  - Fix: `BODY_CHANNEL_PREFIX` in the rules file, used by the loader, both numbers and the pair labels.
  - Evidence: a test case changes it and both records move
- Finding (Orion): the test that ties the job to the rules could miss a value typed in again.
  - Fix: it now reads the code's structure: each name must be imported from the rules file, used, and never set again.
  - Evidence: `test_the_producer_computes_with_these_rules`
- Finding (Orion): a change to `lineage.py` alone would not run the coupling test.
  - Fix: added to the workflow's paths.
  - Evidence: `.github/workflows/causal-geometry-tests.yml`
- Finding: the 30-day load length sets what the body number is compared with, and was not in the record.
  - Fix: `LOAD_DAYS` moved to the rules file and into the text.
  - Evidence: a test case changes it to 7 and gets a high-severity change
- Finding: the text did not say that world channels sit on neither side, or that merged copies take their first member's group.
  - Fix: both are stated.
  - Evidence: `orion/metrics/coupling_rules.py`
- Finding: the claim about issue #5674 was too broad.
  - Fix: narrowed. Leaving the pooled channel out would show. Changing how it is pooled would not.
  - Evidence: "What this does not do" above
- Finding: smaller gaps in the wording, and the note on a missing number was too narrow.
  - Fix: covered buckets, constants, log counts, partial buckets, UTC hours and athena are named; the missing-number note is complete.
  - Evidence: the lock file
- Finding: the replay script kept its own copy of two rules, and two package notes listed too few sources.
  - Fix: it imports them; the notes are updated.
  - Evidence: diff

## Restart required

```bash
# with Juniper's yes, from the primary checkout after the merge. The digester writes the number; Hub only shows the new row mark.
scripts/safe_docker_build.sh orion-field-digester up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
```

## Risks / concerns

- Severity: low
  - Concern: the measured body-mind value steps down about 6% at the deploy, with no change in Orion.
  - Mitigation: every new row names what is left out, and the page shows the older rule on the rest.
- Severity: medium
  - Concern: z carries draw noise as large as most of its hour-to-hour changes. This is older than this PR.
  - Mitigation: the page now shows the measured value and says so; more draws are issue #5696.
- Severity: low
  - Concern: two tests in `tests/test_metric_lineage.py` already fail on main, and no CI job runs that file.
  - Mitigation: named here; not caused or fixed by this change.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5690

🤖 Generated with [Claude Code](https://claude.com/claude-code)
