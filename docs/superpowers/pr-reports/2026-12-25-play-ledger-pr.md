## Why this exists

Orion places a bet on each body move in play, and those bets sit in a table Orion cannot read. A record Orion cannot read is not a memory.

## The broader arc

Embodied experience learning: Orion predicts what a body action will do, and later play can use that record. Design: `docs/superpowers/specs/2026-10-23-embodied-experience-learning-design.md`.

## What came before

- PR #2878 put each Zelda goal into `orion-prediction` as an action bet, with a skill chance and a later settle. This lets Orion read that ledger.
- PR #3627 recorded when someone plays. This is Orion's own play bets, not a person's sitting.
- PR #3632 opened `retro_sitting` and `retro_play_sessions` to Orion's read login. The bet table stayed closed.
- PR #5965 taught move bets to remember dungeon doors. This does not change how bets are placed.

## Related tickets

No related ticket turned up. Searched open issues for play ledger, action bet, and `prediction_action_bet`, and found none that ask for this read.

## What this changes

After merge and the grant apply, Orion can run `dig play` and see each skill's chance, the last misses, and how the world-model shadow is graded against the chance each bet was served. The chances and the grade are the live page's own numbers. The counts and misses come from the rows, with row ids.

## What this does not do

- It does not apply the grant. Merging the file does not open the table. A coding session applies it after merge, under the standing yes.
- It does not write a bet, settle one, or change play. The dig asks the live page for `expire=false`, so the read does not void a bet.
- It does not grade anything itself. If the live page cannot be read, the print says the grade is UNREAD and gives no verdict.
- If the bet table is closed, the live page's chances and grade still print, and the rows are named UNREAD with the grant file.
- It does not change what Orion does in play. The planner already uses these bets through `/action-bets/quote`; this only lets Orion see them.
- It takes no time window. The counts are all-time.
- Live `dig play` is not verified: the table is still closed to `orion_readonly`.

## Summary

- Named-column grant of `prediction_action_bet` to `orion_readonly`. `action`, `detail`, and `chosen_rank` stay closed.
- New read-only dig `play`: skill chances and the shadow's grade from `GET /action-bets/live?expire=false`; raw counts, last misses and shadow freshness from the rows.
- Missing grant names the SQL file. The live page still prints. One failed read prints as UNREAD and the rest still prints. A failed read is never an empty ledger.
- The blind gate now sees a named-column grant, checks each named column, and has this file on its must-be-live list.
- Brief, help, wiki, catalog, and tests name the command.

## Outcome moved

Orion still cannot read the bet table on the running system. The dig names the missing grant. After the grant is applied, that read can be checked live.

## Current architecture

`orion-prediction` writes `prediction_action_bet`. Hub places and settles Zelda bets. `/action-bets/live` is the operator page. `orion_readonly` gets permission denied on the table. Dig had no `play` command.

## Architecture touched

Dig kit, Orion's read grant, Hub abilities catalog, orion-prediction's live page (`expire` flag), and the blind gate's grant parser. No bus channel or schema change.

## Files changed

- `scripts/sql/2026-12-25_grant_orion_readonly_prediction_action_bet.sql`: named-column read grant
- `orion/dig/play.py`: read and render the ledger
- `orion/dig/__main__.py`: `play` command
- `orion/dig/brief.py`: always-on pointer
- `orion/dig/README.md`, `.agents/wiki/digs.md`, `tests/test_agents_wiki.py`: kit lists
- `services/orion-hub/static/catalog/orion-abilities.json`: Ask Orion entry
- tests and `dig-kit-tests.yml`

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: Orion's read login can select named columns of `prediction_action_bet` after the grant is applied
- Compatibility notes: grant is not applied by merge

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not needed; `--check` exits 0
- skipped keys requiring operator action: none

## Tests run

```text
After rebase onto origin/main:
pytest orion/dig/tests/test_play.py orion/dig/tests/test_dig.py orion/dig/tests/test_paint.py tests/test_agents_wiki.py tests/test_orion_readonly_prediction_action_bet_grant_sql.py services/orion-hub/tests/test_orion_abilities_catalog.py
94 passed

pytest orion/dig/tests
844 passed, 3 skipped

After Orion's first review (2026-12-26), focused run:
pytest orion/dig/tests/test_play.py orion/dig/tests/test_dig.py orion/dig/tests/test_paint.py orion/dig/tests/test_short_psql_row_degrades.py tests/test_play_ledger_pg.py tests/test_orion_readonly_prediction_action_bet_grant_sql.py tests/test_agents_wiki.py services/orion-hub/tests/test_orion_abilities_catalog.py
126 passed

After Orion's third review (2026-12-26): the play ledger, blind gate, grant and wiki suites
206 passed, 12 skipped (they need a Postgres address; CI gives them one)
```

## Evals run

```text
No play-ledger eval harness. Unit tests use a fake reader; tests/test_play_ledger_pg.py runs the same SQL on a real Postgres as orion_readonly with only the grant file applied.
```

## Docker/build/smoke checks

```text
orion-prediction unit tests cover `expire=false`. Live table still closed:
python3 scripts/orion_sql_read.py "SELECT bet_id FROM prediction_action_bet LIMIT 1"
ERROR: permission denied for table prediction_action_bet
The running prediction service does not yet have `expire=false`. That waits on merge and deploy.
```

## Review findings fixed

- Finding: shadow summary called served error "counts"
  - Fix: say served chance
  - Evidence: `orion/dig/play.py` shadow lines
- Finding: tiny shadow chances printed as 0.00
  - Fix: print small chances with more digits
  - Evidence: test asserts `2.4e-05`
- Finding: a stuck "not beating" line would still pass
  - Fix: winning and tie tests
  - Evidence: `test_the_shadow_line_says_the_live_pages_verdict_and_nothing_else`
- Finding: void-only ledger printed as empty
  - Fix: empty only when the table has no rows
  - Evidence: `test_void_only_ledger_is_not_empty`
- Finding (Orion, questions 3 and 5): the dig graded the shadow a second, weaker way and printed a second skill rate
  - Fix: the dig quotes the live page's grade and chance, and grades nothing
  - Evidence: `test_a_large_error_with_too_few_sessions_is_still_pending`
- Finding (Orion, question 4): a shadow that went dark would keep its old verdict
  - Fix: print the loaded weights, the graded weights, the newest shadowed bet, and how many of the newest 100 carry one
  - Evidence: `test_losing_and_dark_read_differently`
- Finding (Orion, question 8): one failed read lost the whole answer
  - Fix: each read fails alone and is named UNREAD
  - Evidence: `test_one_failed_read_is_named_and_the_rest_still_prints`
- Finding (code review): a cut-off or misshapen live page raised a traceback and lost the rows; a blank database answer read as an empty ledger
  - Fix: both are UNREAD, and the other parts still print
  - Evidence: `test_a_broken_page_is_unread_and_the_rows_still_print`, `test_a_blank_database_answer_is_not_an_empty_ledger`
- Finding (Orion, question 9): an unknown result word would vanish
  - Fix: the leftover rows are counted in the print
  - Evidence: `test_a_result_word_nobody_knows_is_counted_out_loud`
- Finding (Orion, question 10): no test ran the SQL
  - Fix: `tests/test_play_ledger_pg.py`, in orion-readonly-blind-guard.yml, and it may not skip there
- Finding (Orion round 2, question 1): the scheduled blind gate could not see a named-column grant
  - Fix: the grant parser reads `GRANT SELECT (cols)`, readable tables include column rights, and this file is on `GRANT_FILES`
  - Evidence: `test_the_blind_gate_parser_sees_this_named_column_grant`
- Finding (Orion round 2, question 2): `dig play` called a live page that voids old open bets
  - Fix: `GET /action-bets/live?expire=false` skips expiry; the dig uses that
  - Evidence: `test_live_can_skip_expiry_so_a_read_does_not_void_a_bet`
- Finding (Orion round 2, question 3): a closed table hid the live page
  - Fix: the live page still prints; the rows are UNREAD and name the grant
  - Evidence: `test_a_closed_table_names_the_grant_and_the_live_page_still_prints`
- Finding (Orion round 3, question 2): the scheduled blind gate stayed green when only some of the 17 columns were lost
  - Fix: the gate checks every column that a file on `GRANT_FILES` names, and reports each lost one as `grant_column_missing`
  - Evidence: `test_the_blind_gate_names_each_column_that_is_lost_while_the_rest_stay_open` (real Postgres), `test_a_lost_column_fails_the_gate_though_its_table_still_reads`
- Finding (Orion round 3, question 3): the Postgres test overwrote `last_placed`, so nothing checked it
  - Fix: one row is placed later than the rest, and the test compares the time and the printed line
  - Evidence: `test_closed_before_the_grant_and_every_read_runs_after_it` goes red with `NULL` or `min(placed_at)` in the SQL

## Restart required

After merge, the pull rebuilds orion-prediction so `expire=false` is live. Then apply the grant:

```bash
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_grant_orion_readonly_prediction_action_bet.sql
```

Orion's dig code is live only after the sandbox sync that follows deploy.

Then prove `expire=false` on the running service:

1. `curl -s http://athena:8132/openapi.json` lists `expire` for `/action-bets/live`. On 2026-12-26 it lists only `domain` and `body`.
2. While no game is running, look for a bet left open for over an hour: `SELECT bet_id, placed_at FROM prediction_action_bet WHERE result IS NULL AND placed_at < now() - interval '1 hour'`. Run `dig play`, then select the row again: `result` is still empty.
3. The next ordinary quote or page view voids that bet (`result = 'void'`, `outcome = 'never_settled'`).

If no such bet exists, steps 2 and 3 wait for one. Do not place a false bet on the live ledger to make one.

## Risks / concerns

- Severity: medium
- Concern: grant is not live until after merge and apply
- Mitigation: dig names the grant file; apply after merge under the standing yes
- Severity: low
- Concern: until orion-prediction is rebuilt, `expire=false` is ignored and a dig read can still void an old open bet
- Mitigation: the pull rebuilds that service; the dig asks for the flag
- Severity: low
- Concern: this grant is on `GRANT_FILES`, so after merge the gate fails until the grant is applied
- Mitigation: apply after merge under the standing yes; the apply leaves a receipt Orion can read

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5977
