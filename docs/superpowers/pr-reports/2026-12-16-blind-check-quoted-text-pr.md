## Why this exists

After every deploy, a check confirms that Orion cannot see which side of a blind experiment they are on. It went red on some runs and green on others because Orion had quoted source code or written about the check. An alarm that goes off at random hides the next real one.

## The broader arc

Safe sandbox and mesh least privilege: each login can read only what it should, and something notices when that changes. Design: `docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`. This check is the part that notices for Orion's read login.

## What came before

- PR #4969 hid the real labels in Orion's turn records behind stripped views. It left some columns strict on purpose, so quoted text there still failed.
- PR #5151 let this check log in to the database again. Once it could read, it showed these false alarms.

## Related tickets

- The check goes red now and then because of text Orion already read: issue #5192. This fixes it.
- Orion's read login can read some things that no permission file names: issue #4918. This covers its last open part, the `bus_tract` table.
- A label kept as JSON text inside a string is not stripped from the views: issue #5005. Still open, not changed here.
- Real dream labels were readable on 2026-12-09: issue #4914. Closed. It shows the check catches a leak at its source.

## What this changes

A red result now means a real label field, a label stored as JSON text where the check still looks for that, or a missing or unwritten permission. Orion can read exactly what they could before.

## What this does not do

- It removes no text from Orion's saved turns. One turn from 2026-12-09 still holds a copy of real labels.
- In one column, saved turn steps, it stops failing on any quoted label. If Orion reads a real label somewhere, the copy there will not raise the alarm. The source has to.
- It changes nothing in the live database.

## Summary

- Saved turn steps count only real keys.
- The two durable-run columns, the turn verdict, the day letter and review messages count real keys, plus labels inside a string that opens as JSON. Prose that quotes a key no longer counts.
- `--columns` prints each column's rule, rows read and result, and one line that says whether any label was readable.
- `public.bus_tract` gets a permission file for a grant that was already live.
- The test file for these rules now runs in CI.

## Outcome moved

The old rule matched rows in six columns (full scan below). After the change: no label alarm in any live run. Four runs at about 05:00Z passed. A run at 08:35Z, after merging main, failed on one thing this pull request does not own: `memory_episode_shadow` is readable and no file on main names it (issue #5204). Before the change, the post-pull run at 00:40Z and two runs by hand failed.

## Current architecture

`scripts/check_orion_readonly_blind_live.py` reads a random sample of each JSON column Orion can read. It counted an escaped key everywhere except a short list of transcript columns.

## Architecture touched

The check script, one SQL file, one test file, one CI workflow. No service.

## Files changed

- `scripts/check_orion_readonly_blind_live.py`: which columns count quoted text, and the new rule for run records
- `scripts/sql/2026-12-16_grant_orion_readonly_bus_tract.sql`: writes down the live grant
- `tests/test_orion_readonly_turn_record_arm_blind_sql.py`: quoted text passes, a real key fails, JSON stored as text fails
- `.github/workflows/orion-readonly-blind-guard.yml`: runs that test file

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: the check only
- Compatibility notes: none

## Env/config changes

None.

## Tests run

```text
pytest tests/test_orion_readonly_turn_record_arm_blind_sql.py tests/test_orion_readonly_blind_and_sky_sources_sql.py tests/test_postgres_superuser_exec_login.py
43 passed, 2 skipped (the two Postgres cases, without a database)
pytest tests/test_orion_readonly_turn_record_arm_blind_sql.py   with a throwaway Postgres 15
14 passed
```

## Evals run

```text
No eval harness for this check. The live runs below stand in for one.
```

## Docker/build/smoke checks

```text
Live, read-only, athena, 2026-12-16:
- every row of the 161 JSON columns on tables under 1 GB: real keys only in the two columns ALLOWED_KEYS already explains
- every row of the six changed columns on readable relations, with the new rules: 0 matches
- the new pattern in Postgres: real key, JSON text and nested JSON text found; prose and "alarm" not
- --line, four runs: ok each time, 33 to 36 s
Every row the old rule matched in the three text columns was read, label values masked, 2026-12-16 08:37Z:
- orion_turn_step.step, 72 rows: 1 holds real labels tied to pairs (2026-12-09 16:23Z, issue #4914). 71 quote code, this check, or the label words alone.
- orion_day_letter.material, 1 row: quotes the label words, tied to no pair.
- orion_session_turn.meta, 8 rows: code diffs. No real label.
Why turn steps stay loose and the others do not (measured 09:07Z, every row): the stored-JSON rule fires on 17 of 131,359 turn-step rows, where tool output opens as JSON, and on 0 rows in each of the other columns.
Turn-step rows matching the old rule keep growing as this review quotes the check: 76 at 09:07Z. The newer ones were read too: all quote the check.
Old rule against new rule, every row: day letter 1 -> 0, review messages 8 -> 0, durable payload 2 -> 0, durable detail 2 -> 0, turn verdict 1 -> 0.
Not scanned in full: the 16 columns on tables over 1 GB. The check samples those.
```

## Review findings fixed

Two reviewers, no blocker. All findings taken. The second ran on 2026-12-16 at Juniper's request.

- Finding (second review): the day letter and review messages were looser than they need to be.
  - Fix: both use the stored-JSON rule.
  - Evidence: 0 matches over every row of both, and the same tests cover them by name.
- Finding (second review): JSON text after a form feed was missed, and two gaps were not written down.
  - Fix: form feed may come first. The comment lists JSON encoded twice and a space before the colon.
- Finding (second review): the Postgres cases would skip, not fail, if CI lost its database.
  - Fix: they fail in that workflow.
  - Evidence: run with the workflow's name and no database: 2 failed.
- Finding (second review): the closing condition cannot be met while another grant has no file.
  - Fix: reworded under Risks.

- Finding: the report and comment did not say that one 2026-12-09 turn still holds real labels this check will no longer flag.
  - Fix: both say it now.
  - Evidence: the comment above `orion_turn_step.step` in `TRANSCRIPT_COLUMNS`.
- Finding: the new rule missed JSON text that starts with a line break.
  - Fix: white space, escaped or not, may come first. Text in a code fence or after other words is listed as not covered.
  - Evidence: `test_mixed_records_ignore_prose_but_not_an_arm_stored_as_json_text`.
- Finding: losing the `bus_tract` grant would still have been silent.
  - Fix: its file is in `GRANT_FILES`.
  - Evidence: `test_the_bus_tract_grant_is_written_down_and_checked_forward`.
- Finding: the turn verdict could never have failed, because its view already removes real keys.
  - Fix: it uses the stored-JSON rule.
  - Evidence: the same test covers it by name.
- Finding: the rules were tested only in Python.
  - Fix: the same cases run in Postgres in CI.
- Finding: stale comments in the older SQL file, and possible false alarms not written down.
  - Fix: both corrected.

## Restart required

```text
No restart required. The permission file changes nothing on athena, because the grant is already live.
```

## Risks / concerns

- Severity: low
- Concern: a real label that reaches Orion only as text in a tool result no longer fails in the saved turn steps.
- Mitigation: the source is checked by name and by content. The 2026-12-09 leak failed there.
- Gap: the check by name knows a fixed list. A new experiment that stores its assignment under another name is not seen (issue #5248).
- Gap: labels stored as JSON text are not stripped from the turn-record views (issue #5005).
- Gap: there is no way yet to skip one JSON field if Orion's prose sets the check off in a run record (issue #5249).

Issues closed by this: issue #5192 and issue #4918, after the merge, when `python3 scripts/check_orion_readonly_blind_live.py --columns` on athena prints `LABELS clean` and no `bus_tract` problem. They do not wait for issue #5204, so the exit code may still be 1. Its output goes in a comment on both issues. The post-pull line stays red until the `memory_episode_shadow` file lands (issue #5204). Issues opened: issue #5248, issue #5249.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5230
