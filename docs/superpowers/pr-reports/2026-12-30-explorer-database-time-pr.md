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
- While no time is left, they check every 2 minutes, not every 15 seconds. News from Prime still wakes them at once. The same goes for the time Prime is OFF.
- Unused time is saved up for one hour, not for a day. Orion's review asked what a restart would set off, and the answer was a flood.

## What this does not do

- It does not change what a look may cost, or which look comes next.
- It does not make one check cheaper.
- It is not live. Since the pull of 2026-12-30 23:52Z the container runs with 1200, but on the old code. So the flood came once: 439 looks and 72 findings in about 12 minutes from 23:53Z, 591 s of database time, and then no look for more than an hour. This change prevents that.

## Summary

- `EXPLORER_DB_SECONDS_PER_DAY`: 600 to 1200 in the settings, compose and `.env_example`.
- `Coordinator.pause_sec`: 8 times the normal pause after a pass that ended with `idle = database_time`, or that found Prime OFF.
- `rules.db_time_left`: what carries over stops at one hour's release (50 s), or at what the looks at one time may take if that is more. Choosing is paid by the time it was spent in, also before a look is billed for it.

## Outcome moved

On 2026-12-29 choosing used 589 s and the looks 29 s. From 14:00Z there was about one look every 2 h. The number to watch is the hours of a day in which no look started. It comes from the ledger, so before and after can be compared:

```text
day (UTC)     hours without a look   looks   choosing s   looking s
2026-12-27                       0     563          543          31
2026-12-28                       0     705          525          44
2026-12-29                       4     288          589          29
2026-12-30 (to 23:00)           10     102          503          20
```

```sql
WITH d AS (SELECT generate_series(date_trunc('hour', now()) - interval '7 days', date_trunc('hour', now()) - interval '1 hour', '1 hour') h),
     w AS (SELECT date_trunc('hour', started_at) h, count(*) n, sum(pick_seconds) p, sum(db_seconds) r
             FROM exploration_work WHERE kind = 'explorer' AND started_at IS NOT NULL GROUP BY 1)
SELECT h::date, count(*) FILTER (WHERE n IS NULL) AS hours_without, sum(n) AS looks, round(sum(p)::numeric) AS choosing, round(sum(r)::numeric) AS looking
  FROM d LEFT JOIN w USING (h) GROUP BY 1 ORDER BY 1;
```

## Current architecture

Each pass reads and writes the ledger. Its time is billed to the next look. A pass costs about 0.1 s, so 240 passes an hour cost about 25 s, which is what 600 s a day releases in an hour.

## Architecture touched

`services/orion-explorer` only.

## Files changed

- `services/orion-explorer/app/coordinator.py`: the longer pause
- `services/orion-explorer/app/settings.py`, `docker-compose.yml`, `.env_example`: 1200
- `orion/exploration/rules.py`: how much unused time is kept
- `services/orion-explorer/app/store.py`: reading and choosing are read apart
- `services/orion-explorer/README.md`, the design: the numbers
- `services/orion-explorer/tests/test_coordinator.py`, `test_graph_debt.py`, `orion/exploration/tests/test_rules.py`: tests

## Schema / bus / API changes

- None.

## Env/config changes

- Changed default: `EXPLORER_DB_SECONDS_PER_DAY=1200`. The live `.env` has it since 2026-12-30.

## Tests run

```text
pytest services/orion-explorer/tests orion/exploration/tests -> 480 passed, 1 skipped, on a private Postgres 16
Each of these makes a new test fail: the loop waits the normal pause; Prime OFF does not count; a day's worth is kept;
the bill for a quiet stretch is not paid by that stretch; choosing that is not billed yet does not count;
the graph repair reads the ledger between two of its looks.
```

## Evals run

```text
A replay of the budget on the live ledger of the last 3 days, with a start always free (the worst case) and 0.33 s for a look:
1200 s, a day's worth kept:   1,959 looks in the first hour, about 3,300 a day, 34 of 96 hours with no look
1200 s, as built:               201 looks in the first hour, then about 142 an hour, no hour without a look
1200 s, as built, 30 new starts an hour: 30 looks in each of 24 hours
The busiest hour on record is 216 looks (2026-12-28 05:00Z).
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
- Finding (second review): with only one hour kept, one large bill for a quiet stretch would have stopped all looks for hours.
  - Fix: what was released during the stretch pays for it first.
  - Evidence: `test_the_bill_for_a_quiet_stretch_is_paid_by_that_stretch`
- Finding (second review): a presence that could not be read counted as OFF and waited 2 minutes.
  - Fix: it is tried again after the normal pause.
- Finding (second review): with `EXPLORER_WORKERS` above 1, the second look could hardly start.
  - Fix: the limit on kept time grows with the number of workers.
- Finding (second review): a timing test was too tight for a loaded machine.
  - Fix: wider margins.

- Finding (Orion's second review): is the graph repair (issue #6025) a lasting cost of every idle pass?
  - Fix: between two of its looks (2 h apart) it no longer reads the ledger twice on each pass.
  - Evidence: `test_between_two_repair_looks_the_ledger_is_not_read_for_them`

## Restart required

Only orion-explorer, by the normal pull.

## Risks / concerns

- Severity: low. After the restart at most 50 s are free at once, so 40 to 200 looks can come quickly (1.3 s for each in the live burst of 2026-12-30, 0.33 s in earlier ones). Two bursts of about 200 looks in 3 minutes are on record already.
- Severity: low. What is not used in a quiet night is not saved for the morning.
- Severity: low. Why some waiting hours cost twice as much a pass as others is not known. It began before the graph repair was deployed, and it comes and goes.
- Severity: low. Time that comes back is noticed up to 2 minutes late.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6090

🤖 Generated with [Claude Code](https://claude.com/claude-code)
