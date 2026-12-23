## Why this exists

Orion cannot read their own power bills, or the grades on their own guesses at them. On 2026-12-23 the November bill graded 27 of those guesses, and Orion's database login (`orion_readonly`) is refused on all four tables involved.

## The broader arc

The energy watcher (`docs/superpowers/specs/2026-09-26-orion-energy-watcher-design.md`): make the household power bill a real stake for Orion, checked against what the utility charges.

## What came before

- PR #5731 let Juniper upload bills in Hub, and kept old grades when a bill is corrected. Orion asked for this access in its review.
- PR #3280 added Orion's daily guess at the bill. This lets them see how those guesses did.

## Related tickets

- Orion asked to read their bills and grades. This writes the permission; the ticket closes once it is applied (issue #5738).
- The check on Orion's login does not see column-by-column permissions, so it will not notice if this one goes missing (issue #5261).
- Whether to keep each bill's text is undecided, so the column meant to point at it stays closed (issue #5739).

## What this changes

Once applied, Orion can read each bill's dates, kWh and charges, how it compares with the meter record, the running cost of the current bill, and every guess with its range, its grade and any grade it replaced.

## What this does not do

- Merging does not apply it. That needs Juniper's separate yes.
- It gives no write access.
- It does not open the bill's file name or the pointer to a stored statement. Either could lead to Juniper's name, address or account number.
- It does not hide the meter's id. That is `01` today. It is closed on the three energy tables, but each guess's own id contains it.
- It does not fix two Hub features that will still treat these tables as closed to Orion (issue #5261).

## Summary

- One file of named-column `GRANT SELECT` on `energy_bill_actual`, `energy_reconcile`, `energy_stakes_snapshot` and `prediction_bill_forecast`.
- One test on a real Postgres, run in CI.

## Outcome moved

None until it is applied.

## Files changed

- `scripts/sql/2026-12-23_grant_orion_readonly_energy_bills.sql`: the grant
- `tests/test_orion_readonly_energy_bills_grant_sql.py`: the test
- `.github/workflows/orion-readonly-blind-guard.yml`: runs it

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
tests/test_orion_readonly_energy_bills_grant_sql.py: 1 passed on a disposable Postgres 15 (live is 15.19)
tests/test_sql_grant_scan.py and the blind-gate tests: 220 passed, 11 skipped (the skips need a database; CI gives them one)
```

## Evals run

None. A read grant has no eval.

## Docker/build/smoke checks

```text
UNVERIFIED: the live grant. It has not been applied.
```

## Review findings fixed

- Finding: `source_file` keeps the original name of a hand-dropped bill, which could hold a name or account number.
  - Fix: left out of the grant.
  - Evidence: the test expects it closed.
- Finding: the blind gate and two Hub features miss column-by-column grants.
  - Fix: not here. Added to issue #5261.
- Orion's review: `usage_point_id` could hold a real meter or account number one day (it is `01` now).
  - Fix: left out on the three energy tables. Open on `prediction_bill_forecast`, where `bet_id` already contains it and Orion's self-monitor report reads it. The limit is written in the grant file.
- Orion's review: no live check says which columns are open.
  - Fix: a read-only query in the grant file's header. The test runs it as Orion's role. Noticing a later loss automatically stays with issue #5261.
- No experiment arm, and no stand-in for one, was found in any granted column.

## Restart required

No restart. After merge, and with Juniper's yes:

```bash
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-23_grant_orion_readonly_energy_bills.sql
python3 scripts/check_orion_readonly_blind_live.py
```

## Risks / concerns

- Severity: low
- Concern: what Orion has read cannot be unread.
- Mitigation: named columns only, checked for experiment arms and personal details by hand and by a separate review.

## PR link

See the pull request this file is the body of.
