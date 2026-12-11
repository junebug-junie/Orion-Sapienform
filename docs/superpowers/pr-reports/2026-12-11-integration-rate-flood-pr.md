## Why this exists

The day letter ends the organ section on one percent and a count of organs that were cited at least once. The newest stored letter is the Denver day of 10 December. That day was 26 of 2,680 experiences cited, 0.97%, and 13 of 21 organs cited at least once. Four organs wrote 2,390 of those 2,680 rows. The ending made the day look both dead and finished.

A separate 7-day coverage read, ending 2026-12-11 18:51Z, was 175 of 20,002, about 0.9%, with 20 of 21 organs cited at least once, and four organs writing 18,431 of the 20,002 rows. That read is not a letter day. The letter never prints it.

## The broader arc

Epic issue #3434, Orion integration and a life. The now is the shared list of what each organ lived, and the use rate is how much of that list another organ actually cited. This patch is the summary sentence of that rate. The design is docs/superpowers/specs/2026-11-15-orion-integration-and-a-life-design.md (PR #3416).

## What came before

PR #3454 added the coverage report and the organ registry. PR #3527 put the same rate at the end of the day letter. PR #4456 kept code-expanded cites out of the headline, on their own lines. This follows those three: the headline stays the same count, and the last line stops pretending one number is the whole day.

## Related tickets

The daily roundup is still open because its original done-when is wider than this sentence. issue #3426.

Widening who reads the now, and retiring the old act-use table, is still open. This patch does not do that work. issue #3429.

The parent epic is one now, hunger, projects, and choice. issue #3434.

The next stored letter, after Hub is rebuilt, is the live check that this sentence arrived. issue #5037.

## What this changes

The day letter's organ section and the coverage report end on two lines. The first is still the headline rate. It says "cited at least once" for the set the field `closed_organs` already counts, and it names the clock of the read. The second names every organ that wrote at least 1 in 10 of this window's registered rows, with that group's rate, then the rate for the other rows. The two groups have to add up to the headline. When they do not, the second line says the flood line was withheld and prints both totals. A row with no used count, or two used counts that disagree, is refused instead of printed as zero.

## What this does not do

It does not change which cites count. It does not make an organ read the now. It does not retire the old act-use table. It does not change the JSON from GET /temporal-self/integration, and it does not rename the field `closed_organs`. It does not rewrite letters already stored. The running Hub has not been rebuilt, so tonight's letter is unchanged until Hub is rebuilt from main after merge.

## Summary

- The roundup and the coverage report share one summary function, `use_rate_summary`. Its arguments are keyword-only.
- An organ is named when its rows are at least 1 in 10 of this window's registered rows. The same two ints drive the compare and the words. The cut is display only.
- The two groups are a partition of the same counts the headline already uses. If they do not add up, the flood sentence is withheld.
- A window where no organ is that large says so. A window with no experiences keeps a single line.

## Outcome moved

The sentence a person quotes from the day letter can no longer hide the high-volume writers inside one percent, or treat "cited at least once" as the result.

## Current architecture

`use_rate` in `orion/temporal_self/now.py` counts experiences and cites. The daily roundup (`orion/dig/organs.py`) and `scripts/report_integration_coverage.py` each printed their own last line from that count. The line was the blended rate plus "closed organs: N of M."

## Architecture touched

No service contract, bus channel, or schema. Printed text only, in the roundup the day letter stores and in the coverage report.

## Files changed

- `orion/integration/coverage.py`: the shared summary lines.
- `orion/dig/organs.py`: the roundup uses them. The letter reader and the dig reader can stamp the read clock.
- `orion/orion_day/gather.py` and `orion/dig/__main__.py`: the live readers pass that clock.
- `scripts/report_integration_coverage.py`: the report uses them, and stamps its own read.
- `tests/test_integration_rate_summary.py`: a 24-hour coverage shape from 2026-12-11 18:51Z (not a letter day), the quiet window, the exact 1-in-10 boundary, a missing used count, and a withheld flood line.
- `orion/dig/tests/test_organs.py` and `tests/test_report_integration_coverage.py`: the new ending string.
- `orion/orion_day/tests/test_organ_roundup_letter.py`: the letter fixture's ending is the shared summary, and the rendered letter includes those lines.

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
58 passed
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

1. Provenance. `experiences` and `used_by_other` come from `use_rate`, which counts `temporal_self_event` and valid `experience_use` rows. The 1-in-10 cut only chooses which names are printed. The words "this window's registered rows" match that total: kinds no organ claims stay in `unregistered_kinds` and out of the headline.
2. Independence. The flood group and the rest add up to the headline's used count and its experience count, or the flood sentence is withheld. Same cites, split by who wrote the row. The cut is `n * 10 >= total`, from `FLOOD_NUMERATOR = 1` and `FLOOD_DENOMINATOR = 10`.
3. Theory. A single rate is dominated by whoever writes the most rows. Naming anyone who wrote at least 1 in 10 keeps that visible. 1 in 10 is a length rule for the sentence, not a claim about a special boundary. Which organs cross it depends on the window. A daily letter can name camera while a 7-day coverage window does not. The header already names the window.
4. Live letter day, Denver 10 December, read through `scripts/orion_sql_read.py`. The stored letter was written at 2026-12-11 07:24:58Z and prints `23 / 2679 = 0.86%`, 10 of 21 organs. A later re-read of the same window (2026-12-10 07:00Z to 2026-12-11 07:00Z) is 26 of 2,680 (0.97%), 13 of 21, 0 unregistered. Three cites that the 24 h rule still counts landed after that letter: personality at 07:27:24Z, intention and projects at 10:02:42Z. The denominator grew by one experience after the letter. Which organ wrote that row is UNVERIFIED. Those three cites are not the four large writers (prediction 798, metacognition 795, camera 443, body 354, together 2,390 on the later read; 7 of them cited). The flood's used count on this day did not move with the letter clock. The headline and the cited-once list did. The new line prints the read clock so a stored letter can be compared with a later re-read. The rate is still whatever had been written at that clock.
5. Existing mechanism. The per-organ lines above the summary already listed every organ. This changes the summary both readers share.
6. Reversibility. Delete the second line. No schema, no training default.

The 24-hour shape frozen in `tests/test_integration_rate_summary.py` is the coverage window ending 2026-12-11 18:51Z (16 of 2,645, four organs 2,371). It is a fixture for the sentence. It is not the letter's day.

## Review findings fixed

- Finding: a float compare of `n >= total * 0.10` can miss an organ that sits on the exact boundary.
  - Fix: compare `n * 10 >= total`, from `FLOOD_NUMERATOR` and `FLOOD_DENOMINATOR`. The sentence is built from the same ints.
  - Evidence: `test_an_organ_at_exactly_one_in_ten_is_named`.
- Finding: the report treated a 7-day coverage window as the day letter.
  - Fix: the letter example is Denver 10 December. The 18:51Z numbers are labeled as a coverage window.
  - Evidence: `queries()` binds one Denver day. Live re-read of that day is in the metric gate.
- Finding: a missing used count printed as 0, so the flood line could contradict the headline.
  - Fix: a missing count raises. When the organ rows do not add up to the headline, the flood sentence is withheld and both totals are printed.
  - Evidence: `test_a_row_with_no_used_count_is_refused`, `test_a_flood_line_is_withheld_when_the_rows_do_not_add_up`.
- Finding: five positional arguments could be swapped without a test noticing.
  - Fix: keyword-only.
  - Evidence: `test_the_summary_refuses_positional_arguments`. Both call sites pass keywords.
- Finding: "the rows" could be read as including kinds the headline leaves out.
  - Fix: the sentence says "this window's registered rows."
  - Evidence: the letter, report, and summary tests assert that phrase.
- Finding: the letter fixture still hard-coded the old ending.
  - Fix: the fixture tail is `use_rate_summary` output, and the rendered letter must include it.
  - Evidence: `test_the_letter_renders_the_shared_summary_lines`.
- Finding: the withheld line cannot fire on either live caller, and a raise inside the roundup would drop the whole organ section.
  - Fix: the withhold stays insurance for two different totals. A test pins that one `use_rate` result, as objects and as the report's dicts, is not withheld. The letter passes those objects, so the dict raise is not on the letter path. The existing gather rule still names a broken source and drops that section. It was not changed.
  - Evidence: `test_one_use_rate_result_is_not_withheld`. `gather_organ_roundup` is still inside `_read`.
- Finding: two used-count keys could disagree, and a row missing its name failed with `KeyError`.
  - Fix: disagreeing keys raise `ValueError`. A row missing `organ` or `experiences` raises `ValueError`.
  - Evidence: `test_two_used_counts_that_disagree_are_refused`, `test_a_row_missing_its_name_or_its_experiences_is_refused`.
- Finding: the stored 10 December letter prints 23 of 2,679 at 07:24:58Z, and a later re-read of that day is 26 of 2,680. The headline is the read, not a settled day.
  - Fix: the letter, the dig command, and the coverage report print `Read at` with the clock of that read.
  - Evidence: the stored row and the three later cites, in the metric gate. `test_the_read_clock_is_printed_on_the_headline`. The letter gather test asserts the stamp.
- Finding: the print says "Cited at least once" while the spec, the JSON, and eval E4 still say closed organs.
  - Fix: the summary docstring and the report docstring record the alias. The field name stays `closed_organs`. The next done-when count is that field, which is the same set the sentence lists.
  - Evidence: `use_rate_summary` docstring. E4 compares `closed_organs`, `experience_use_rate`, and `experiences`, not the sentence.
- Finding: the coverage report stamped `datetime.now` at render time, while the read clock is `window_end`.
  - Fix: the report stamps `window_end`.
  - Evidence: `tests/test_report_integration_coverage.py` expects `Read at 2026-11-15T12:00:00+00:00`, the fixture window's end.
- Finding: a window under 10 rows names every writer as flood, because one row is already 1 in 10 of a total that small.
  - Fix: under 10 registered rows, the line says the cut is not applied. Letter days in the last 35 days were all far above that.
  - Evidence: `test_a_window_under_ten_rows_does_not_call_every_writer_a_flood`.
- Finding: nothing on the merge path proves the new lines reach a stored letter. E4 compares counts only.
  - Fix: not in this pull request. The check is after the Hub rebuild.
  - Evidence: issue #5037.

## Restart required

```text
No restart from this branch. After merge, Juniper rebuilds Hub from the clean primary main checkout. The next stored letter is the check in issue #5037: the flood line (or the under-10 line), the two groups adding up to the headline, and a Read at clock just after that Denver day closed.
```

## Risks / concerns

- Severity: low
- Concern: the next letter will not show the new ending until Hub is rebuilt. Tonight's stored letter keeps the old sentence.
- Mitigation: the sentence is covered by unit tests. Nothing in the rate itself moved. The live letter check is issue #5037. It waits on the Hub rebuild after merge.

## PR link

Draft: https://github.com/junebug-junie/Orion-Sapienform/pull/5030
