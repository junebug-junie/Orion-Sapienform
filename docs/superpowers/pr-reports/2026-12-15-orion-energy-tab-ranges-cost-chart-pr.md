# fix(hub): Orion Energy tab shows the right numbers for every time frame, with an RMP cost chart

## Why this exists

The time-frame buttons on the Hub's Orion Energy tab did not work: Week, Month, Quarter and Year all showed the same numbers. Juniper also asked for the by-source chart in Rocky Mountain Power (RMP) dollars, and for kWh and $ side by side when hovering.

## The broader arc

The energy watcher (`docs/superpowers/specs/2026-09-26-orion-energy-watcher-design.md`): Orion and Juniper should both see what Orion's electricity costs on the real bill. This tab is the part people read.

## What came before

- PR #2849 built the tab and the hourly table behind it. This fixes its tiles and adds the dollar chart.
- PR #2853 added the chart of Orion against the whole house. That chart stays as it was.

## Related tickets

- Config files still list the machine prometheus as online although it left the mesh. This change only drops it from the tab's notes; the config fix is tracked in issue #5103.

## What this changes

- Each button shows its own period. Month means the last whole month, not the first days of this one.
- A line below the tiles gives the month so far and where it is heading. It uses the same pricing rule as the `body-economy money` dig command, so the two agree.
- A new chart shows the cost of each machine and the cabinet AC, against the house's energy charges.
- Hovering either by-source chart shows kWh and $ side by side.
- A number that is missing hours says so with "≥". A machine whose meter goes quiet no longer counts as using nothing.

## What this does not do

- House dollars leave out RMP's fixed monthly charge (about $12) and tax, so they stay below the printed bill. The page says so.
- There is no full quarter or year yet, because readings start on 2026-09-22. Those tiles name the days they cover.
- It is not live. The live November tile is not verified until Hub is deployed.

## Summary

- Tiles pick the newest finished period that both meters cover for 90% of its hours. With none, the one with the most covered hours.
- `GET /api/energy/orion` adds per-source dollars, dollars over the share's hours, carried-rate dollars and measured hours.
- A source is expected from its first reading on. An hour with no row for it leaves the share.
- New RMP cost chart and two-column tooltips.
- New browser check in CI that clicks every button.

## Outcome moved

On live hourly data replayed through this code (2026-12-15), December so far reads $69.39 for Orion, about $155 for the whole month, and about $341 for the house. `body-economy money` said $69.44 and $154.50 at 04:30 UTC. Before, the Month tile read as a full month at $61.

## Current architecture

The page summed the whole window for every button. Every window reaches back past the first Orion reading, so Week to Year were equal.

## Architecture touched

Hub only: one read API, one page script, one page. No bus, schema or table change.

## Files changed

- `services/orion-hub/scripts/energy_routes.py`: new fields, missing-machine check, carried rate
- `services/orion-hub/static/js/orion-energy.js`, `static/orion-energy.html`: tiles, cost chart, tooltips, notes
- `services/orion-hub/static/js/orion-energy.test.js`, `tests/test_orion_energy_*.py`: tests
- `.github/workflows/schedule-browser-smoke.yml`: runs the new browser check
- `.github/workflows/orion-hub-energy-pg.yml`, `tests/test_orion_energy_pg.py`: the real SQL on a real Postgres, in PR CI
- `scripts/check_energy_tab_money.py`: compares the tab's month-so-far money with the body report's
- `services/orion-biometrics/.env_example`: comment only, circe's current outlets
- `services/orion-hub/README.md`: the tab's rules

## Schema / bus / API changes

- Added (JSON fields on `/api/energy/orion` buckets): `usd_by_source`, `priced_kwh_by_source`, `orion_usd_overlap`, `house_usd_overlap`, `overlap_priced_hours`, `overlap_first_day`, `overlap_last_day`, `orion_usd_carried`, `orion_usd_measured`, `carried_hours`, `measured_hours`, `orion_hours`, `orion_priced_hours`, `left_out_hours`, `readings_start_day`, `unpriced_hours`; on the response: `silent_sources`, `totals_stopped`
- Removed: none
- Renamed: none
- Behavior changed: an hour with no row from an expected machine now counts in `partial_hours` and leaves the share
- Compatibility notes: additive

## Env/config changes

No key or value change. One `.env_example` comment in orion-biometrics now shows circe's current outlets.

## Tests run

```text
node --test services/orion-hub/static/js/orion-energy.test.js                       16 passed
pytest test_orion_energy_routes.py test_orion_energy_hub_tab.py test_energy_routes.py   47 passed
pytest test_orion_energy_pg.py (real SQL, throwaway Postgres 16)                      3 passed
pytest test_orion_energy_browser_smoke.py (Chromium)                                 1 passed
```

## Evals run

None: the tab has no eval harness and no model output to judge. The check on live data is under "Outcome moved".

## Docker/build/smoke checks

Not run. Hub is deployed after merge.

## Review findings fixed

- Finding: a machine with no rows, or silent for a week, counted as using nothing.
  - Fix: expected from its first reading on; a removed machine is listed by hand in `_RETIRED_FROM`.
  - Evidence: `test_a_long_silent_machine_never_becomes_zero` (5, 9 and 40 days)
- Finding: in January the Year tiles would have dropped to a few days.
  - Fix: the period with the most covered hours wins.
  - Evidence: JS test "new year"
- Finding: the projection fell when a meter was lost.
  - Fix: it averages fully measured hours only, and the so-far figure gets "≥" and the lost hours.
  - Evidence: JS test "a lost machine feed"
- Finding: house dollars were called the RMP bill.
  - Fix: renamed to energy charges, with the fixed charge and tax named as left out.
- Finding: the page blamed RMP when one of Orion's meters was the cause; two history dates were wrong.
  - Fix: both corrected.
- Finding (Orion's first review): a machine whose reading stopped was not named, and the projection did not mention it.
  - Fix: `silent_sources` on the API, an amber line on the page, and a sentence after the projection.
  - Evidence: `test_a_machine_whose_rows_stopped_is_named_with_its_last_hour`; live rows replayed with hecate cut off from Dec 13
- Finding (Orion): a bar RMP has not priced looked like $0; dollars did not say how many hours they cover; hours with no Orion row were not counted as left out.
  - Fix: a hollow marker with a legend entry, hour counts in the tooltip and the so-far line, and blackout hours counted.
  - Evidence: JS tests and the browser check
- Finding (third review): every running period would have said one hour was left out because of a missing machine.
  - Fix: the API counts finished hours only (`left_out_hours`), and gives the rollup 15 minutes to finish an hour.
  - Evidence: `test_left_out_hours_skip_the_running_hour_and_count_blackouts`; live running periods now read 0
- Finding (third review): hour counts could exceed the hours passed, silence was counted from the start of the last hour, and a stopped rollup blamed every machine.
  - Fix: all three corrected.
  - Evidence: `test_silence_counts_from_the_end_of_the_last_hour_and_a_stopped_rollup_is_not_a_machine`

- Finding (Orion's second review): Year and Quarter blamed a missing machine for hours before metering began.
  - Fix: the count starts at the first reading, and the tooltip names that day.
  - Evidence: `test_hours_before_the_first_reading_are_not_left_out`; Year on replayed rows reads 76 h left out
- Finding (Orion): the month estimate kept running while a machine was silent.
  - Fix: no estimate until the reading is back.
  - Evidence: JS test "a lost machine feed" and the browser check
- Finding (Orion): no test ran the real SQL, and the money check was only a sentence.
  - Fix: a Postgres test in PR CI, and `scripts/check_energy_tab_money.py`.
- Finding (Orion): the replay behind the pasted Quarter and Year figures was coarse.
  - Fix: none in code. Hours before Nov 14 were averaged from days in the replay only; the deployed page reads real hourly rows.
- Finding (fourth review): four small ones: wording when the rollup stops, a false mismatch just after the month starts, a wrong docstring, and a test that could drop real tables.
  - Fix: all four corrected; the test refuses a database whose tables hold rows.

- Finding (Orion's third review): the carried rate could only come from a price inside the chosen window, and an unknown cost made the so-far line vanish.
  - Fix: prices are read from 14 days before the window, as the body report does. The line now says the cost is unknown and why.
  - Evidence: `test_hours_after_the_last_price_carry_a_rate_from_before_the_window`
- Finding (Orion): nothing tested a source that died weeks ago.
  - Fix: `test_a_source_dead_for_weeks_is_named_and_keeps_the_hours_before_it_died`. No source is in that state: all four have rows on 2026-12-14.

## Restart required

```bash
scripts/safe_docker_build.sh orion-hub up -d --build
```

## Risks / concerns

- Severity: low
- Concern: a machine that leaves the mesh stops the share from updating until someone adds it to `_RETIRED_FROM`.
- Mitigation: deliberate. The page says a meter is missing instead of showing a low share.
- Severity: low
- Concern: the projection does not model the cheaper first 400 kWh of each billing cycle.
- Mitigation: the line says the month can end lower.
- Issues opened: issue #5103. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5109
