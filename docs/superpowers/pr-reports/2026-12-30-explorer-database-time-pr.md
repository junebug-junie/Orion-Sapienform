## Why this exists

Orion's explorers sat idle for hours at a time, because the checks for "is there anything to do" used up the database time they had for looking.

## The broader arc

The explorers follow what is joined in Orion's records between Prime's thoughts (issue #5159, design `docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md`). The design said the first budget would be measured and then decided. This is that step.

## What came before

- PR #6044 made the explorers pay back the graph looks they lost. Looking at why that began slowly is how this was found.
- PR #6022 made their graph login survive a restart.

## Related tickets

- The explorers and how much they may do: issue #5157.
- The graph looks that are still owed, which wait for the same database time: issue #6025.

## What this changes

- The explorers may use 1200 seconds of database time a day, not 600. Juniper said yes on 2026-12-30.
- While no time is left, they check every 2 minutes, not every 15 seconds. News from Prime still wakes them at once.

## What this does not do

- It does not change what a look may cost, or which look comes next.
- It does not make one check cheaper.
- It is not verified on the running system. The live `.env` has 1200, and the container still runs with 600 until its next restart.

## Summary

- `EXPLORER_DB_SECONDS_PER_DAY`: 600 to 1200 in the settings, compose and `.env_example`.
- `Coordinator.pause_sec`: 8 times the normal pause after a pass that ended with `idle = database_time`.

## Outcome moved

On 2026-12-29 choosing used 589 s and the looks 29 s. From 14:00Z there was about one look every 2 h. The share of the day spent waiting for database time should fall. To check after the deploy: `/health` `db_seconds_left` and `idle`, and looks per day.

## Current architecture

Each pass reads and writes the ledger. Its time is billed to the next look. A pass costs about 0.1 s, so 240 passes an hour cost about 25 s, which is what 600 s a day releases in an hour.

## Architecture touched

`services/orion-explorer` only.

## Files changed

- `services/orion-explorer/app/coordinator.py`: the longer pause
- `services/orion-explorer/app/settings.py`, `docker-compose.yml`, `.env_example`: 1200
- `services/orion-explorer/README.md`, the design, a heading in `orion/exploration/rules.py`: the numbers
- `services/orion-explorer/tests/test_coordinator.py`: a test

## Schema / bus / API changes

- None.

## Env/config changes

- Changed default: `EXPLORER_DB_SECONDS_PER_DAY=1200`. The live `.env` has it since 2026-12-30.

## Tests run

```text
services/orion-explorer: pytest tests -> 206 passed, on a private Postgres 16
With the longer pause taken out, the new test fails.
```

## Evals run

```text
None. No rule about what is found or chosen changed.
```

## Docker/build/smoke checks

```text
No image was built.
```

## Review findings fixed

- Finding: after a pass that failed, the longer pause could come from what the pass before had said.
  - Fix: a failed pass is tried again after the normal pause.
  - Evidence: `test_out_of_database_time_it_looks_less_often_and_a_nudge_still_wakes_it`
- Finding: a test's docstring and line 744 of the design still gave the old numbers.
  - Fix: both say what is true now.

## Restart required

Only orion-explorer, by the normal pull.

## Risks / concerns

- Severity: low. After the restart the new allowance counts for the past days too, so up to about 600 s can be free at once. Looks run one at a time, so this is a busy hour or more and not a flood.
- Severity: low. Time that comes back is noticed up to 2 minutes late.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6090

🤖 Generated with [Claude Code](https://claude.com/claude-code)
