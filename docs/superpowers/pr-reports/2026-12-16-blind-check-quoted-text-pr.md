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
- In three columns (saved turn steps, the day letter, review messages) it stops failing on quoted labels. If Orion reads a real label somewhere, the copy there will not raise the alarm. The source has to.
- It changes nothing in the live database.

## Summary

- Three columns count only real keys: saved turn steps, the day letter and review messages.
- The two durable-run columns and the turn verdict count real keys, plus labels inside a string that opens as JSON. Prose that quotes a key no longer counts.
- `public.bus_tract` gets a permission file for a grant that was already live.
- The test file for these rules now runs in CI.

## Outcome moved

The old rule matched rows in six columns (full scan below). After the change: 4 live runs out of 4 passed, about 146,000 row reads each. Before it, the post-pull run at 00:40Z and two runs by hand failed.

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
42 passed, 2 skipped (the same cases against Postgres; CI has the database. Run by hand against live Postgres on constants: pass)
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
Not scanned in full: the 16 columns on tables over 1 GB. The check samples those.
```

## Review findings fixed

One reviewer, no blocker. All findings taken.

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

Issues closed by this: issue #5192 and issue #4918, after a post-pull run logs `BLIND_GATE ok`. Issues opened: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5230
