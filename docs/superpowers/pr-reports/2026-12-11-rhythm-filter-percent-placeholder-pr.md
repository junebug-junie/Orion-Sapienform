# Rhythm clock filter with a literal percent stopped the reminiscence clock

## Why this exists

One clock in the mind-rhythm census could not be measured, and the reason was a
punctuation mark. The daily measure pass stored
`skip_reason = measure_failed` for `orion-durable-runs.reminiscence` while the
five other newly sourced clocks measured fine. The clock's filter is
`run_id LIKE 'reminiscence-%'`, and the pass runs that filter through psycopg,
which reads a percent sign as a query placeholder. Postgres never saw the
statement.

## The broader arc

Layer A1 of the mind-rhythm design: one registry of Orion's clocks
(`config/rhythm/clocks.yaml`), then a daily measure of how often each clock
actually fires. The design is
`docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md`,
opened as PR #4204. The registry and the daily census shipped in PR #4484. This
patch fixes one clock's filter so the census that PR #4981 wired can measure it.

## What came before

PR #4204 wrote the six-band census and named loops whose table was not recorded.
PR #4484 put every census loop in `config/rhythm/clocks.yaml` and stored one
measure row per clock per day. PR #4528 granted Orion's read-only role SELECT on
the confirmed source tables and collapsed ticks inside the measure pass.
PR #4981 replaced UNVERIFIED sources with real ones, including
`durable_admission_runs` for the reminiscence clock, and that is when this filter
first ran against Postgres.

## Related tickets

The reminiscence clock's day filter carries a literal percent sign, psycopg reads
it as a placeholder, and the pass stores `measure_failed` instead of a measure.
issue #5048 stays open until `orion-durable-runs` is rebuilt from main and the
latest `rhythm_clock_measure` row for that clock has a blank `skip_reason` and
a real `source_coverage_sec`. This pull request does not use a closing keyword,
so merging it leaves the issue open.

## What this changes

The reminiscence clock measures like the other clocks. The registry keeps saying
what the filter means in plain SQL — `run_id LIKE 'reminiscence-%'` — and the
measure pass escapes the percent for the driver on the way to Postgres, so the
statement that runs filters exactly what the registry says. A future clock filter
with a percent in it works the same way, and a test now refuses any registry
filter that cannot survive psycopg's placeholder parser.

## What this does not do

It does not change which rows the clock counts, its band, or its configured
period. It writes no measure row itself: the running container keeps the old code
until `orion-durable-runs` is rebuilt from main, and the issue's acceptance check
(a blank `skip_reason` with a real `source_coverage_sec`) lands on the next
measure pass after that rebuild. No deploy was run — Orion's Docker door refuses
container changes.

## Summary

- issue #5048 stays open. The code change is in this pull request. The
  issue's own check is the live row after `orion-durable-runs` is rebuilt.
- `_percent_for_psycopg()` in `services/orion-durable-runs/app/rhythm_measure_loop.py`
  doubles every literal `%`. `_source_sql()` applies it to `filter_sql` only, so
  the pass's own `%(window_start)s` / `%(window_end)s` placeholders stay intact.
- Doubling is psycopg's own escape: the composed statement Postgres runs contains
  the single `%` the registry wrote, which the new test asserts.
- A registry-wide test pushes every measurable clock's query through psycopg's
  real placeholder parser with no database, so this bug class fails in CI rather
  than in a log line.
- `config/rhythm/clocks.yaml` header now states the convention: `filter_sql` is
  plain SQL, write a literal percent as one `%`.

## Outcome moved

Failure mode removed: `rhythm_measure_skip clock_id=orion-durable-runs.reminiscence
reason=measure_failed`, and with it the `psycopg.ProgrammingError: only '%s',
'%b', '%t' are allowed as placeholders, got '%'` traceback. The census goes from
33 measured clocks to 34 once the service runs this code.

## Current architecture

`run_rhythm_measure_once()` walks every clock in the registry, builds one
aggregate SQL statement per clock with `_source_sql()`, passes
`{"window_start": ..., "window_end": ...}` as named params, and stores one
`rhythm_clock_measure` row per clock per Denver day. A raised exception becomes a
skip row carrying `skip_reason`: `missing_table`, `statement_timeout`, or
`measure_failed`.

## Architecture touched

One function inside the measure pass, plus a comment in the registry file. No
contract, schema, bus, API, or env change.

## Files changed

- `services/orion-durable-runs/app/rhythm_measure_loop.py`: `_percent_for_psycopg()`
  and its call site in `_source_sql()`.
- `services/orion-durable-runs/tests/test_rhythm_measure_loop.py`: two tests — the
  registry-wide placeholder check, and the escape-and-mean-the-same-statement check.
- `config/rhythm/clocks.yaml`: header note on how to write a percent in `filter_sql`.
- `docs/superpowers/pr-reports/2026-12-11-rhythm-filter-percent-placeholder-pr.md`: this report.

## Schema / bus / API changes

- Added: nothing.
- Removed: nothing.
- Renamed: nothing.
- Behavior changed: the reminiscence clock's measure query is now sent to
  Postgres instead of failing in the driver.
- Compatibility notes: `filter_sql` values in `config/rhythm/clocks.yaml` stay
  plain SQL. A filter that already contains `%%` becomes `%%%%` and Postgres sees
  `%%`, which matches the same rows as `%`; no current filter does this.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: not needed, no key changed.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not run, nothing to sync.
- skipped keys requiring operator action: none.

## Tests run

```text
POSTGRES_URI=postgresql://localhost:1/placeholder python3 -m pytest services/orion-durable-runs/tests -q
  1346 passed, 197 skipped in 83.60s
python3 -m pytest orion/rhythm/tests/test_registry.py -q
  19 passed
python3 scripts/check_rhythm_registry.py
  check_rhythm_registry: OK (157 period keys, 46 source kinds, 19 kinds on clocks, 159 exemptions)

Failed without the fix, with the fix restored afterwards:
  test_every_registry_filter_survives_psycopg_placeholders
    psycopg.ProgrammingError: only '%s', '%b', '%t' are allowed as placeholders, got '%'
  test_percent_filter_is_escaped_once_and_means_the_same_query
    ImportError: cannot import name _percent_for_psycopg
```

The pytest run needs `POSTGRES_URI` set to a placeholder: one measure-loop test
imports the service settings at import time and does not connect. Same note as
PR #4981's report.

After the review change that drops the percent count, the two placeholder
tests were run again:

```text
POSTGRES_URI=postgresql://localhost:1/placeholder python3 -m pytest \
  services/orion-durable-runs/tests/test_rhythm_measure_loop.py::test_every_registry_filter_survives_psycopg_placeholders \
  services/orion-durable-runs/tests/test_rhythm_measure_loop.py::test_percent_filter_is_escaped_once_and_means_the_same_query -q
  2 passed in 0.42s
```

## Evals run

```text
No eval harness covers orion-durable-runs' measure pass. None added: the change is
how one filter string reaches the driver, and the two new tests lock that against
psycopg's own parser. orion/rhythm/tests/test_acceptance_a1.py is the Layer A1
acceptance check; it passed inside the `orion/rhythm/tests` run above (52 passed).
```

## Docker/build/smoke checks

```text
Not deployed. Orion's Docker door refuses container changes ("changing containers
is off (Juniper, 2026-11-24)"), so no image was built or restarted.

Live failure read from the running container before the change:
  docker logs orion-athena-durable-runs --since 3h
    ERROR ... rhythm_measure_skip clock_id=orion-durable-runs.reminiscence reason=measure_failed
    psycopg.ProgrammingError: only '%s', '%b', '%t' are allowed as placeholders, got '%'
      at app/rhythm_measure_loop.py line 434 in _measure_clock
    rhythm_measure_pass written=33 skipped=13 elapsed_sec=89.564

Reproduced and fixed against live Postgres, read-only, no writes, over
2026-11-27 07:00Z to 2026-12-11 07:00Z:
  single %   -> ProgrammingError only '%s', '%b', '%t' are allowed as placeholders, got '%'
  escaped    -> raw_rows 16, tick_count 16, median_tick_gap_sec 86306.776
The median gap matches band 4's daily clock and the number PR #4981's report
predicted for this clock (tick_count 16, median gap 86307 s).

Live grant check: on durable_admission_runs the read role has SELECT on run_id
and created_at (has_column_privilege both true), so the column grant from the
2026-12-09 roundup file is applied and was never the blocker. The failed query
never reached Postgres, which matches the note on issue #5048.

The statement itself is cheap: durable_admission_runs holds 11506 live rows with
a unique btree index on run_id, and 38 rows carry the reminiscence- prefix.
```

## Review findings fixed

```text
- Finding: test_every_registry_filter_survives_psycopg_placeholders asserted
  with_percent == 1. A later clock filter that honestly contains a percent
  would fail the test even when the escape works.
  Fix: the counter is gone. Every measurable clock's query still goes through
  psycopg's parser, and a filter that contains a percent must still come back
  as the SQL the registry wrote.
  Evidence: the two placeholder tests, run after the change.

- Finding: the summary and the first commit message used a closing keyword
  on issue #5048. GitHub closes an issue on that word at merge. The issue is
  met only when the live row has a blank skip_reason and a real
  source_coverage_sec, and this pull request does not rebuild the container.
  Fix: the report, the pull request body, and the commit message no longer
  use a closing keyword. issue #5048 stays open.
  Evidence: the summary bullet, the Related tickets paragraph, and the
  commit message.
```

## Restart required

After merge, from the clean primary `main` checkout synced with `origin/main`, not
from this worktree: rebuild and restart `orion-durable-runs`. The measure pass
runs at boot and then every 24 hours, so the boot pass writes the first good row.
Acceptance for issue #5048: the latest `rhythm_clock_measure` row for
`orion-durable-runs.reminiscence` has a blank `skip_reason` and a real
`source_coverage_sec`.
