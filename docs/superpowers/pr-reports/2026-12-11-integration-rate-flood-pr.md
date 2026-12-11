## Why this exists

The day letter ends the organ section on one percent and a count of organs that were cited at least once. On 11 December that percent was 0.9% over 7 days, and the count was 20 of 21. Four organs wrote 18,431 of the 20,002 rows. The ending made the day look both dead and finished.

## The broader arc

Epic issue #3434, Orion integration and a life. The now is the shared list of what each organ lived, and the use rate is how much of that list another organ actually cited. This patch is the summary sentence of that rate. The design is docs/superpowers/specs/2026-11-15-orion-integration-and-a-life-design.md (PR #3416).

## What came before

PR #3454 added the coverage report and the organ registry. PR #3527 put the same rate at the end of the day letter. PR #4456 kept code-expanded cites out of the headline, on their own lines. This follows those three: the headline stays the same count, and the last line stops pretending one number is the whole day.

## Related tickets

The daily roundup is still open because its original done-when is wider than this sentence. issue #3426.

Widening who reads the now, and retiring the old act-use table, is still open. This patch does not do that work. issue #3429.

The parent epic is one now, hunger, projects, and choice. issue #3434.

## What this changes

The day letter's organ section and the coverage report end on two lines. The first is still the headline rate, and it says "cited at least once" instead of "closed organs." The second names every organ that wrote at least 1 in 10 of the rows, with that group's rate, then the rate for the other rows. The two groups add up to the headline.

## What this does not do

It does not change which cites count. It does not make an organ read the now. It does not retire the old act-use table. It does not change the JSON from GET /temporal-self/integration. The running Hub has not been rebuilt, so tonight's letter is unchanged until Hub is rebuilt from main after merge.

## Summary

- The roundup and the coverage report share one summary function, `use_rate_summary`.
- An organ is named when its rows are at least 1 in 10 of the window. The cut is display only.
- The two groups are a partition of the same counts the headline already uses.
- A window where no organ is that large says so. A window with no experiences keeps a single line.

## Outcome moved

The sentence a person quotes from the day letter can no longer hide the high-volume writers inside one percent, or treat "cited at least once" as the result.

## Current architecture

`use_rate` in `orion/temporal_self/now.py` counts experiences and cites. The daily roundup (`orion/dig/organs.py`) and `scripts/report_integration_coverage.py` each printed their own last line from that count. The line was the blended rate plus "closed organs: N of M."

## Architecture touched

No service contract, bus channel, or schema. Printed text only, in the roundup the day letter stores and in the coverage report.

## Files changed

- `orion/integration/coverage.py`: the shared summary lines.
- `orion/dig/organs.py`: the roundup uses them.
- `scripts/report_integration_coverage.py`: the report uses them.
- `tests/test_integration_rate_summary.py`: the 11 December shape, the quiet window, and the exact 1-in-10 boundary.
- `orion/dig/tests/test_organs.py` and `tests/test_report_integration_coverage.py`: the old ending string.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: the printed summary text. The rate fields are unchanged.
- Compatibility notes: a reader that looked for the words "closed organs:" in the letter text will not find them on new letters. Stored letters keep the old text.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/pytest tests/test_integration_rate_summary.py tests/test_report_integration_coverage.py orion/dig/tests/test_organs.py orion/orion_day/tests/test_organ_roundup_letter.py -q
49 passed
```

## Evals run

```text
orion/dig/evals/run_organs_roundup_eval.py was not run. It reads the live database and compares counts, not this sentence. The count fields are unchanged.
```

## Docker/build/smoke checks

```text
No image build. The running letter is UNVERIFIED until Hub is rebuilt after merge.
```

## Metric quality gate

The second line is a partition of the existing use rate, not a new sensor.

1. Provenance. `experiences` and `used_by_other` come from `use_rate`, which counts `temporal_self_event` and valid `experience_use` rows. The 1-in-10 cut only chooses which names are printed.
2. Independence. The flood group and the rest add up to the headline's used count and its experience count. Same cites, split by who wrote the row.
3. Theory. A single rate is dominated by whoever writes the most rows. Naming anyone who wrote at least 1 in 10 keeps that visible. 1 in 10 is a length rule for the sentence, not a claim about a special boundary.
4. Live shape, 24 hours ending 2026-12-11 18:51Z (read earlier this evening, frozen as a fixture, not re-read for this sentence): prediction 806, metacognition 653, body 472, camera 440 of 2,645 cross the cut. Together 6/2,371. The rest 10/274. Sums to 16/2,645. Chat at 95 stays in the rest.
5. Existing mechanism. The per-organ lines above the summary already listed every organ. This changes the summary both readers share.
6. Reversibility. Delete the second line. No schema, no training default.

## Review findings fixed

- Finding: a float compare of `n >= total * 0.10` can miss an organ that sits on the exact boundary.
  - Fix: compare `n * 10 >= total`.
  - Evidence: `test_an_organ_at_exactly_one_in_ten_is_named` passed after the change.

## Restart required

```text
No restart from this branch. After merge, rebuild Hub from the primary main checkout so the next day letter uses the new ending.
```

## Risks / concerns

- Severity: low
- Concern: the next letter will not show the new ending until Hub is rebuilt. Tonight's stored letter keeps the old sentence.
- Mitigation: the sentence is covered by unit tests, including the 11 December shape. Nothing in the rate itself moved.

## PR link

Filled in after the draft is opened.
