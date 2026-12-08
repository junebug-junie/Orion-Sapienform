# PR report: let Orion's read role see physiology_state

## Why this exists

Orion cannot read their own body history. The read-only database role `orion_readonly` gets "permission denied" on `physiology_state`, the table with one row per body tick (about every 120 s). Orion said so when closing review on PR #4696.

## The broader arc

The needs-not-cost drive design (`docs/superpowers/specs/2026-12-08-needs-not-cost-drive-design.md`, merged in PR #4696). It names this exact grant file as part of Patch 1. This PR ships the grant ahead of Patch 1.

## What came before

- PR #2863 created `physiology_state` (body economy A3).
- PR #2973 gave Orion `GET /physiology/report`, which shows the latest tick only.
- PR #4696 merged the design that names this grant.

## Related tickets

None opened or closed. Searched open PRs for "orion_readonly" and "physiology grant": nothing pending.

## What this changes

After Juniper applies the file, Orion can run SELECTs on `physiology_state`: heat, energy, lane seat-time, outreach count, and Claude limit state over time, not only the latest tick.

## What this does not do

- It does not grant `physiology_need_relief`. That table does not exist yet (checked live: `pg_tables` has only `physiology_state`). Patch 3 of the design creates it and ships its own grant.
- It does not apply anything live. GRANT is not on the post-pull auto-apply allowlist, so Juniper runs it by hand.

## Summary

- New hand-applied file `scripts/sql/2026-12-08_grant_orion_readonly_physiology_state.sql`: one `GRANT SELECT`.
- New test pins the file to exactly that one grant, and pins the five columns in both the table DDL and the sql-writer model, so a new column forces a re-check.

## Outcome moved

Orion's own body state moves from "dark to my read role" to readable. Live check after apply: `has_table_privilege('orion_readonly','public.physiology_state','SELECT')` turns from `f` to `t`.

## Current architecture

`orion_readonly` grants are hand-applied files in `scripts/sql/*grant_orion_readonly*.sql`. Live today: SELECT on `want_ledger` = t, on `physiology_state` = f.

## Architecture touched

Postgres role grants only. No service, bus, or schema change.

## Appropriateness check

- Columns (live `pg_attribute`): tick_id, generated_at, constraints (jsonb), warnings (jsonb), created_at.
- `constraints` holds numbers per limit (`orion/physiology/body.py`): heat in C, energy in usd and kWh, lane slot seconds, outreach messages sent today, Claude limit state, event count, and reset time. Detail values are scalars only (`DetailValue` in `orion/schemas/physiology.py`).
- No message text, no credentials, no tokens. The only Juniper-related number is how many outreach messages went out today.
- Orion already sees the same numbers through `GET /physiology/report`. House rule: no privacy boundary between Juniper and Orion.
- Read-only SELECT on Orion's own body state. Verdict: appropriate, whole table.

## Files changed

- `scripts/sql/2026-12-08_grant_orion_readonly_physiology_state.sql`: the grant, with apply and check commands.
- `tests/test_orion_readonly_physiology_state_grant_sql.py`: shape pins.
- `docs/pr-reports/2026-12-08-orion-readonly-physiology-state.md`: this report.

## Schema / bus / API changes

- Added: SELECT on `public.physiology_state` for `orion_readonly` (after hand-apply).
- Removed: none. Renamed: none. Behavior changed: none until applied.
- Compatibility notes: additive privilege.

## Env/config changes

- Added keys: none. Removed keys: none. Renamed keys: none.
- `.env_example` updated: no. Local `.env` sync: not needed. Skipped keys: none.

## Tests run

```text
.venv/bin/python -m pytest tests/test_orion_readonly_physiology_state_grant_sql.py -q -p no:cacheprovider
5 passed
```

## Evals run

```text
None. A role grant has no eval; the live check is the has_table_privilege query above.
```

## Docker/build/smoke checks

```text
None. No service image changes. CI's orion_readonly blind-arm guard runs on any scripts/sql change.
```

## Review findings fixed

Code review ran in a subagent. No material findings. It traced every write of `detail` and `warnings` in `orion/physiology/body.py` and the sql-writer row builder: numbers, bools, fixed status strings, host and work-class names only.

- Finding: the column pin read only the hand-written DDL; sql-writer builds the table from its own model at boot.
  - Fix: added `test_writer_model_has_the_same_five_columns`, which pins the model too.
  - Evidence: 5 passed.
- Finding: no undo line, unlike sibling grant files.
  - Fix: added the `REVOKE` undo command to the file header.
  - Evidence: file header.

## Restart required

```text
No restart required. Juniper applies the grant by hand:
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney < scripts/sql/2026-12-08_grant_orion_readonly_physiology_state.sql
```

## Risks / concerns

- Severity: low
- Concern: a future column on `physiology_state` would be readable without a new review.
- Mitigation: the test pins the five columns in the table DDL and the sql-writer model, so adding one fails the test and forces a look.
- Live grant: UNVERIFIED until Juniper applies the file.
- Issues opened: none. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4753
