## Why this exists

Orion can see that a bus message was refused, but not the message itself. The refused messages sit in `bus_fallback_log`. That table also holds the raw body, and for some rows the body is a prompt. Orion's read role is denied the table today (issue #4954).

## The broader arc

No design spec by this name. Searched `docs/superpowers/specs/` for a readonly-grant or bus-fallback spec and found none. The arc is the set of hand-applied grants that let Orion read its own records, kept narrow after a grant on 9 December let Orion read dream-experiment arms (issue #4914).

## What came before

PR #4944 merged the energy re-base warning. Orion could not read the refused rows, so the proof was pasted into that report as text. This view is how Orion reads the next refusal itself.

PR #4899 recorded a read-only grant, then narrowed it after that grant included the dream arms. This file was checked the same way before it grants anything: the body stays out.

PR #4897 let Orion's read role read its own finding bets. Same shape: a hand-applied file, not a migration.

## Related tickets

Orion cannot read refused bus messages, so it cannot check its own gaps after a deploy. This is that view. Issue #4954.

A grant that was too wide let Orion read dream-experiment arms for about four hours. This file does not grant that table, and it cuts the refusal text where a body was pasted. It does not close that ticket. Issue #4914.

## What this changes

After the file is applied, Orion can list refused messages by kind, time, and a shortened reason, and can read the one row that says whether the refusal alert has been sent. Orion still cannot read the message body.

## What this does not do

It does not change the running database. The view was created in a transaction and rolled back. Juniper applies the file by hand after it is on main. It does not restart a service. It does not let Orion read `payload`.

## Summary

- Add `public.bus_fallback_log_meta` with kind, a cut error, time, and correlation id.
- The cut keeps the marker (`input_value=`, `[SQL:`, `[parameters:`, `LINE n:`, or `DETAIL:`) and drops what follows. Then it keeps at most 300 characters.
- Revoke Orion's read role on `bus_fallback_log`, including each column, so `payload` stays denied.
- Grant that role the view, and the alert bookkeeping table `bus_fallback_alert_state` (counts, times, and the word sent, failed, or error). The word error means the notify call raised. It is not the message body.

## Outcome moved

Orion can check a refused write without being handed the body that was refused.

## Current architecture

`bus_fallback_log` is where sql-writer keeps an event it could not store. `payload` is the raw event. `error` is the reason, and on 941 of 3390 rows that reason text also pasted the body. `bus_fallback_alert_state` is one row of alert bookkeeping. Orion's read role can open neither table. The blind gate fails if that role can read a relation no grant file names.

## Architecture touched

No service code. One hand-applied SQL file, its shape test, and the blind gate that names the grant. No bus channel, no schema registry, no env key.

## Files changed

- `scripts/sql/2026-12-11_grant_orion_readonly_bus_fallback_meta.sql`: the view, the revoke, and the two grants.
- `scripts/check_orion_readonly_blind_live.py`: names this grant, and checks the view text and the live definition once the view is readable.
- `tests/test_orion_readonly_bus_fallback_meta_grant_sql.py`: pins the statements, the cut, the model columns, and that the blind gate can see the grants.
- `tests/test_orion_readonly_blind_and_sky_sources_sql.py`: a body marker or a definition that drops `left()` fails the gate.
- `docs/pr-reports/2026-12-11-bus-fallback-readonly-view.md`: this report.

## Schema / bus / API changes

- Added: view `public.bus_fallback_log_meta` (kind, error, created_at_ts, correlation_id). Not created until the file is applied.
- Removed: none.
- Renamed: none.
- Behavior changed: after apply, `orion_readonly` can SELECT the view and `bus_fallback_alert_state`, and cannot SELECT `bus_fallback_log`.
- Compatibility notes: hand-applied. Not on the post-pull migration allowlist. Apply only after this file is on main, or the blind gate reports an unnamed grant.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest tests/test_orion_readonly_bus_fallback_meta_grant_sql.py tests/test_orion_readonly_blind_and_sky_sources_sql.py -q
20 passed

Live Postgres, read-only, 2026-12-11, the view not created:
3390 rows; 0 kind values and 0 correlation ids contain {" , "prompt", "arm", prompt=', or reasoning_trace=';
0 correlation ids are not 36 hex-and-dash characters; 0 created_at_ts values are null.
orion_readonly: table SELECT false, payload SELECT false, alert-state SELECT false. The view is not in pg_class.

Earlier the same day, one transaction then ROLLBACK (the view did not remain):
3390 rows through the view; 0 still contained input_value=, [SQL:, [parameters:], prompt, or reasoning_trace;
8 still said extra_forbidden; 2207 still said Unknown kind; longest remaining error 298 characters.
```

## Evals run

```text
No eval harness for a hand-applied grant file. The shape test is the gate.
```

## Docker/build/smoke checks

```text
No image change. No container was restarted. The view statement was executed only inside a rolled-back transaction.
```

## Review findings fixed

- Finding: a local review found no leak. Orion's first review (thread bfc8a1079bc8) asked for a length bound, the marker kept, a census, and a gate that fails when the file is merged but not applied.
  - Fix: the view keeps the marker and then stops at 300 characters. The blind gate names this file, so a missing apply fails it, and it checks the surviving text for `{"`, `"prompt"`, and length. The header records the 22 kinds, that every row has a correlation id, and how to read the alert row.
  - Evidence: through the view, rolled back: 3390 rows, 0 with `{"` or `"prompt"`, longest error 298, 8 extra_forbidden kept, 2207 Unknown kind kept, 194 markers kept with nothing after them.
- Finding: Orion's third review asked the gate to look at kind and correlation id, to compare the live view definition to this file, and to count a null time.
  - Fix: the text check looks in error, kind, and correlation_id for `{"`, `"prompt"`, `"arm"`, `prompt='`, and `reasoning_trace='`, and it fails if `created_at_ts` is null. A second check fails unless the live columns are `kind,error,created_at_ts,correlation_id`, the definition contains `left` and `input_value=`, and it does not contain `payload`. The verify comment asks for `pg_get_viewdef` next to the four privilege values.
  - Evidence: 20 tests passed, including a hand-edit that drops `left()` (`fallback_view`). Live read-only: 3390 rows, 0 of those spellings in kind or correlation_id, 0 null times. The view is not created yet, so the definition check has not run on a lasting view.

## Restart required

```text
No restart required.
```

Apply after this file is on main, from the primary checkout:

```bash
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-11_grant_orion_readonly_bus_fallback_meta.sql
```

## Risks / concerns

- Severity: medium
- Concern: the cut is a list of markers seen on 11 December. A future error that pastes a body without those markers, and without the spellings the gate looks for, would show the body if it stays under 300 characters. Nothing alerts when the watcher's last evaluation goes stale.
- Mitigation: the header records the census and the re-run command. The test fails if the cut or its flag changes. `payload` is not a column of the view, and the base table grant is revoked. The gate also looks at kind and correlation_id, and it fails if the live definition is not this view.
- Issues opened: issue #5015 (nothing alerts when the watcher stops updating). Issue #4954 stays open until the four privilege values and `pg_get_viewdef` are pasted on it. This pull request does not close it.
- PR #4969 also edits the blind-gate file. If that merges first, this branch needs the extra grant-file line kept.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4973
