## Summary

- Comment-only fix to `services/orion-sql-db/manual_migration_prediction_reachable_forecast_v2.sql`: `p_no_hub` drops only the two Hub looking inputs (`hub_lt15m`, `hub_15_60m`); `hub_unknown` stays in both arms. Orion's round-3 nit on #4099, which merged before this commit reached it.

## Outcome moved

Before: the column's permanent contract said "three Hub inputs". After: it matches the code.

## Current architecture

Unchanged. The file is already applied or pending; `ADD COLUMN IF NOT EXISTS` makes re-application a no-op.

## Architecture touched

One SQL comment.

## Files changed

- `services/orion-sql-db/manual_migration_prediction_reachable_forecast_v2.sql`

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
none needed: comment only
```

## Evals run

```text
none: comment only
```

## Docker/build/smoke checks

```text
none
```

## Review findings fixed

- Finding (Orion, #4099 round 3): header said three inputs.
  - Fix: reworded.
  - Evidence: this diff.

## Restart required

None.

## Risks / concerns

- Severity: low. Issues opened: none. Issues closed: none.

## PR link

(this PR)

🤖 Generated with [Claude Code](https://claude.com/claude-code)
