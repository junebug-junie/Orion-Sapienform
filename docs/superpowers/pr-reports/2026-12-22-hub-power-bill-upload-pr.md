## Why this exists

New power bills never reached Orion. The daily Rocky Mountain Power login brings hourly usage only, and the only other way in was a hand-written JSON file. The last bill on file ended Oct 19, 2026, so Orion's daily guesses at the November and December bills could not be graded.

## The broader arc

The energy watcher (`docs/superpowers/specs/2026-09-26-orion-energy-watcher-design.md`): give Orion the household electricity bill as a real stake, checked against what the utility charges.

## What came before

- PR #2376 added bill files and the reconcile step. This puts a page in front of that same file drop.
- PR #2843 taught the price model about season changes from the second real bill.
- PR #2849 built the Orion Energy tab. The new section lives there.
- PR #3280 added the daily bill guess, which needs real bills to be graded.

## Related tickets

Juniper asked for the upload directly on 2026-12-22. Nearby and not changed here: RMP's meter hours may be stamped one or two hours late (issue #3301).

A guess that was already graded was never graded again when its bill was corrected. This fixes it. Fixes #5740

Two bill files read in the same scan were told apart only by file order, and the page's 3-minute warning had no test. Fixes #5741

Proving the upload on the running system is tracked separately (issue #5742). Orion's own read access waits on Juniper (issue #5738), and so does keeping the bill's text (issue #5739).

## What this changes

Juniper can upload a bill PDF on the Orion Energy tab, check the numbers it filled in, and save. She can also type a bill in. The page lists the bills on file and names the dates no bill covers. Once a bill lands, Orion's estimate is compared with it and their guesses at it are graded.

## What this does not do

- It does not fetch bills by itself. Bill scraping stays off.
- It does not keep the PDF.
- It cannot undo a bill saved with a wrong start date. The page asks for confirmation when dates do not join another bill.
- It is not verified on the running system: no bill has been saved through it live.

## Summary

- "Power bills" section on the Orion Energy tab: list, missing dates, PDF upload, typed form.
- `orion/energy/bill_text.py` reads a bill's text. Unclear values stay blank, and charge lines are returned only when they add up to the total.
- Hub writes the JSON file orion-energy already reads. orion-energy stays the only publisher of a bill.
- Hub's database login gets read access to `energy_bill_actual`.
- orion-prediction ignores the old end date of a re-issued bill, and grades settled guesses again when the bill changes. The first grading time and every replaced grade are kept.
- Hub refuses a save while a hand-dropped bill file is still waiting to be read.

## Outcome moved

A bill goes from a hand-written file on the host to an upload and a check. Two periods of bill guesses can be graded.

## Current architecture

orion-energy scans `bills/inbox` every minute, publishes the bill and its reconcile, and sql-writer stores them. Nothing in Hub wrote there.

## Architecture touched

Hub (routes, static page, compose mount, settings), `orion/energy`, orion-prediction's read dates, the orion_hub database role.

## Files changed

- `orion/energy/bill_text.py`: the reader
- `services/orion-hub/scripts/energy_bill_routes.py`: list, read and save routes
- `services/orion-hub/static/js/orion-energy-bills.js`, `static/orion-energy.html`: the section
- `services/orion-hub/docker-compose.yml`, `app/settings.py`, `.env_example`, `requirements.txt`: mount, keys, pypdfium2
- `config/integration/postgres_table_writers.yaml`, `scripts/sql/`: the read grant
- `services/orion-prediction/app/bill_forecast.py`: newest bill per start
- tests, CI list and READMEs

## Schema / bus / API changes

- Added: `GET /api/energy/bills`, `POST /api/energy/bills/read`, `POST /api/energy/bills`
- Removed: none
- Renamed: none
- Behavior changed: orion-prediction uses only the newest bill per start date for meter reads
- Compatibility notes: no bus channel or bus schema changed. New nullable column `prediction_bill_forecast.regrades` (`manual_migration_prediction_bill_forecast_regrades_v1.sql`, additive, applied by the post-pull step)

## Env/config changes

- Added keys: `HUB_ENERGY_BILL_INBOX_HOST`, `HUB_ENERGY_BILL_INBOX_DIR`
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced, and `--check` exits 0: yes
- skipped keys requiring operator action: none

## Tests run

```text
orion/energy/tests + Hub bill routes + Hub tab wiring: 248 passed
Hub Orion Energy browser smoke (Chromium): 3 passed
orion-energy-bills.test.js: 5 passed
orion-prediction tests/test_bill_forecast.py: 23 passed, one of them running the real UPDATE on a disposable Postgres
tests/test_sql_grant_scan.py: 99 passed
```

## Evals run

```text
Reader tried on four real bills (Aug to Nov 2026, not committed): every field read.
September and October match the values entered by hand at the time.
Tariff r3 prices the November bill at $323.89 before tax; the bill says $323.89.
```

## Docker/build/smoke checks

```text
UNVERIFIED: the rebuilt Hub image, the new mount, and a real save through to Postgres.
```

## Review findings fixed

- Finding: Hub's login could not read `energy_bill_actual`, so every save would be refused.
  - Fix: registry entry, role file line, small grant file.
  - Evidence: `tests/test_sql_grant_scan.py` passes.
- Finding: a long run of spaces froze the reader, and Hub with it.
  - Fix: spaces collapsed, text capped, read runs in a thread.
  - Evidence: `test_a_long_run_of_spaces_is_quick`.
- Finding: the reader returned wrong values from unclear lines.
  - Fix: a line with two figures settles nothing; signs and block kWh are stricter.
  - Evidence: `test_an_unclear_line_is_left_blank`, `test_signs`.
- Finding: a wrong start date cannot be corrected.
  - Fix: partly. Dates that do not join another bill need confirmation. There is no undo.
  - Evidence: `test_a_bill_after_a_missing_one_saves_once_confirmed`.
- Finding: bills still landing were ignored by the duplicate check.
  - Fix: recent saves count as on file.
  - Evidence: `test_a_bill_still_on_its_way_counts_as_on_file`.
- Finding: one bill's "saved" message showed over the next bill's form.
  - Fix: a separate status line that names the bill.
  - Evidence: browser smoke.
- Finding: orion-prediction kept a re-issued bill's old end date.
  - Fix: newest bill per start.
  - Evidence: `test_a_reissued_bills_old_end_date_is_not_a_meter_read`.

The commit that fits the reader to real bills came after this review and has tests but no second review.

Also here: `services/orion-hub/evals/retro_play_panel.mjs` failed once in CI on a timing race (one last held-button repeat before the chat's neutral input). The check now counts from that neutral input, as the check above it already did.

## Restart required

Each step needs Juniper's yes. The grant comes first. The `regrades` migration must be applied before orion-prediction starts; the deploy wrapper refuses otherwise.

```bash
docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-22_grant_orion_hub_energy_bill_actual.sql
scripts/safe_docker_build.sh orion-hub up -d --build
scripts/safe_docker_build.sh orion-prediction up -d --build
```

## Risks / concerns

- Severity: low
- Concern: RMP may change its bill layout.
- Mitigation: the charges must add up, unclear values stay blank, and a person checks before saving.

## PR link

See the pull request this file is the body of.
