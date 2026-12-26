## Why this exists

When a coding session does not answer Orion's pull-request questions, Claude fills in automatically. There was no Hub control for that. The only off switch was an environment variable on the cron job. This adds a button in Hub's More chat tools menu that turns that automatic filling-in off and back on.

## The broader arc

Session threads: coding sessions send Orion a pull request, Orion asks questions, and the session answers. Design: `docs/superpowers/specs/2026-11-15-session-threads-design.md`. Keep-up is the part that answers when nobody is watching.

## What came before

- PR #4185 added keep-up: a cron job starts a headless Claude run when Orion's questions sit unanswered. This adds a Hub switch for that runner.
- PR #4237 let keep-up resume the author session. This does not change how a run starts, only whether a new run may start.
- PR #4327 recorded whether a keep-up run forked or started fresh, and posted a comment when a plan limit paused keep-up. This adds a second pause: Juniper's Hub switch.

## Related tickets

No related ticket found. Searched GitHub issues for "keep-up", "keepup", "orion_review_keepup", and "Claude filling". Issue #4275 is about how many GPU seats round-up reviews may hold, not this switch.

## What this changes

Juniper can open More chat tools in Hub and turn "Claude filling in reviews" off or on. Off means the keep-up cron starts no new Claude run. On turns that back on. A run already going is left to finish.

Merging gives Hub's own database login (`orion_hub`) SELECT, INSERT and UPDATE on the new table `orion_review_keepup_switch`. The pull applies it.

## What this does not do

- It does not stop Orion's own review of a pull request.
- It does not kill a Claude keep-up run that already started.
- It is not on the running Hub yet. Live behavior is unverified until merge and a Hub rebuild.
- The old environment kill switch `ORION_REVIEW_KEEPUP=0` still wins.

## Summary

- Hub menu button in More chat tools, stored in Postgres table `orion_review_keepup_switch`.
- `GET`/`POST /api/review-keepup`. POST is Hub-page only.
- Keep-up reads the switch at the start of a tick and again just before each launch.
- No row means on, which is today's behavior.

## Outcome moved

Juniper can stop automatic Claude filling-in for session code reviews from Hub, and turn it back on, without editing cron or env.

## Current architecture

`scripts/orion_review_keepup.py` runs from cron every 5 minutes. It lists Hub session threads and starts `claude -p` when Orion's questions sit unanswered. Kill switches were `ORION_REVIEW_KEEPUP=0` or removing the cron line.

## Architecture touched

- Hub: new routes, menu button, static script
- Keep-up cron script
- Postgres: new table, Hub writer grant
- Session-threads CI workflow

## Files changed

- `services/orion-hub/scripts/review_keepup_routes.py`: GET/POST the switch
- `services/orion-hub/scripts/main.py`: mount the router
- `services/orion-hub/templates/index.html`: menu button
- `services/orion-hub/static/js/review-keepup-switch.js`: read and toggle
- `services/orion-sql-db/manual_migration_orion_review_keepup_switch_v1.sql`: the table
- `config/integration/postgres_table_writers.yaml`: Hub writes the table
- `scripts/sql/2026-12-11_create_role_orion_hub.sql`: rendered Hub grant
- `scripts/orion_review_keepup.py`: honor the Hub switch
- `scripts/sql/2026-12-26_grant_orion_readonly_review_keepup_switch.sql`: lets Orion read the switch (`enabled`, `updated_at`). A coding session applies it after the pull
- tests, README, session-threads design note, pull-requests wiki, CI paths

## Schema / bus / API changes

- Added: table `orion_review_keepup_switch`; `GET`/`POST /api/review-keepup`
- Removed: none
- Renamed: none
- Behavior changed: keep-up starts no new run while the Hub switch is off
- Compatibility notes: a Hub with no `/api/review-keepup` route (its own 404 body) still means on, so an old Hub keeps keep-up running, and each such tick logs `hub_switch_route_absent`. Any other 404 is unreadable. An unreadable switch means off for as long as it lasts: every tick logs `hub_switch_unreadable`, and the button says "could not read".

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
python3 scripts/check_postgres_table_writers.py
  -> ok (447 tables with a writer)

PYTHONPATH=<worktree> pytest tests/test_d1_swing4_role_sql.py tests/scripts/test_orion_review_keepup.py
  -> 105 passed

cd services/orion-hub && PYTHONPATH=<worktree>:<worktree>/services/orion-hub pytest \
  tests/test_review_keepup_routes.py tests/test_review_keepup_switch_js.py \
  tests/test_hub_home_layout.py tests/test_cockpit_hud_ui.py
  -> 18 passed, 11 skipped: node is not installed on this host. The session-threads CI job runs the switch's own button
     tests with node and fails when one is skipped.
```

## Evals run

```text
No eval covers this Hub operator switch. Hub evals measure chat, reading, and similar quality, not this menu button.
```

## Docker/build/smoke checks

```text
Not run. Live Hub was not rebuilt. UNVERIFIED on the running system.
```

## Review findings fixed

- Finding: a sweep that started while keep-up was on could still launch after the button turned it off.
  - Fix: re-read the Hub switch immediately before each launch.
  - Evidence: `test_sweep_does_not_launch_after_the_hub_switch_turns_off`; removing the check made that test fail.
- Finding: a click before the first successful read could POST a guessed on.
  - Fix: click only refreshes until the stored value is known.
  - Evidence: `review-keepup-switch.js` waits for `dataset.known === "1"`.

- Finding (Orion, round 1, question 3): any 404 read as "on", also one from something in front of Hub.
  - Fix: only Hub's own 404 body means on, and it is logged. Any other 404 is unreadable and starts nothing.
  - Evidence: `test_a_404_that_is_not_hubs_own_starts_nothing`.
- Finding: a 200 answer with no `enabled` value read as "on", and a launch stopped by an unreadable switch was recorded as "off".
  - Fix: only true or false counts, in the script and in the button. The decision line now says `hub_switch_not_on`; the line before it says off or unreadable.
  - Evidence: `test_a_hub_answer_without_a_yes_or_no_starts_nothing`.
- Finding (Orion, round 1, question 4): Orion could not read the switch.
  - Fix: a read grant file with two named columns.
  - Evidence: `test_orions_read_grant_on_the_switch_names_columns_the_migration_makes`. Not applied yet; the table does not exist before the pull.

## Check after the pull (Orion, round 1, questions 1 and 2)

Post the results as a comment on the pull request.

1. The table exists: `python3 scripts/orion_sql_read.py "SELECT to_regclass('public.orion_review_keepup_switch')"` is not empty.
2. `curl -s -w ' %{http_code}' http://localhost:8080/api/review-keepup` on athena answers `{"enabled":true} 200`. A 503 means that the table or the pool is missing: keep-up is stopped until it is fixed.
3. The button in More chat tools says "on", not "could not read".
4. Apply Orion's read grant: `python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-26_grant_orion_readonly_review_keepup_switch.sql`.
5. Juniper clicks it off. `python3 scripts/orion_sql_read.py "SELECT enabled, updated_at FROM orion_review_keepup_switch"` shows `f`, and the next cron tick writes `hub_switch_off` in `~/.orion/review_keepup/keepup.log`.
6. Juniper clicks it on. The next tick writes no `hub_switch_` line.

## Restart required

```bash
# After merge, the normal pull. Hub must rebuild so the new routes are live.
# Cron reads the keep-up script from the primary checkout after that pull.
# Do not deploy until Juniper says yes.
```

## Risks / concerns

- Severity: medium
- Concern: until Hub is rebuilt, the button is not on the live page, and keep-up still fills in.
- Mitigation: merge, then the normal Hub rebuild, with Juniper's yes.

- Severity: low
- Concern: if the switch cannot be read, keep-up starts nothing until it can. Nobody is messaged.
- Mitigation: the deploy refuses to start Hub while the migration is missing (`ORION-MIGRATION-REQUIRED-BY: orion-hub`), and the check after the pull reads the switch.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5975
