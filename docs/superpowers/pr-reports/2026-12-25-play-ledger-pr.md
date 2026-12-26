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

After merge and the grant apply, Orion can run `dig play` and see skill chances, last misses, and whether the world-model shadow is beating the chance each bet was served, with a row id on each line.

## What this does not do

- It does not apply the grant. Merging the file does not open the table. A coding session applies it after merge, under the standing yes.
- It does not write a bet, settle one, or change play.
- It does not reprint the live page's place-weighted skill counts. It counts one try per settled bet, and says so.
- The shadow line is average squared error on each bet. It is not the live page's paired test by session.
- Live `dig play` is not verified: the table is still closed to `orion_readonly`.

## Summary

- Named-column grant of `prediction_action_bet` to `orion_readonly`. `action`, `detail`, and `chosen_rank` stay closed.
- New read-only dig `play`: skill chances, last misses, shadow vs served chance, row ids.
- Missing grant names the SQL file. A failed read is never an empty ledger.
- Brief, help, wiki, catalog, and tests name the command.

## Outcome moved

Orion still cannot read the bet table on the running system. The dig names the missing grant. After the grant is applied, that read can be checked live.

## Current architecture

`orion-prediction` writes `prediction_action_bet`. Hub places and settles Zelda bets. `/action-bets/live` is the operator page. `orion_readonly` gets permission denied on the table. Dig had no `play` command.

## Architecture touched

Dig kit, Orion's read grant, Hub abilities catalog. No service, bus channel, or schema change.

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
842 passed, 3 skipped, 1 failed: test_every_psql_rows_caller_in_dig_main_is_named_here did not list cmd_play.
After adding play to that list:
pytest orion/dig/tests/test_short_psql_row_degrades.py orion/dig/tests/test_play.py
33 passed
```

## Evals run

```text
No play-ledger eval harness. Dig kit tests cover the command with a fake reader.
```

## Docker/build/smoke checks

```text
No service image changed. Live: python3 scripts/orion_sql_read.py "SELECT bet_id FROM prediction_action_bet LIMIT 1"
ERROR: permission denied for table prediction_action_bet
Live: dig play
could not look ... names scripts/sql/2026-12-25_grant_orion_readonly_prediction_action_bet.sql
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
  - Evidence: `test_play_says_when_the_shadow_is_beating_the_served_chance`
- Finding: void-only ledger printed as empty
  - Fix: empty only when the table has no rows
  - Evidence: `test_void_only_ledger_is_not_empty`
- Finding: pooled error is not the live paired test
  - Fix: the print says so
  - Evidence: "not the live page's paired test by session"

## Restart required

```text
No restart required.
```

After merge, apply the grant:

```bash
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_grant_orion_readonly_prediction_action_bet.sql
```

Orion's dig code is live only after the sandbox sync that follows deploy.

## Risks / concerns

- Severity: medium
- Concern: grant is not live until after merge and apply
- Mitigation: dig names the grant file; apply after merge under the standing yes
- Severity: low
- Concern: skill rates are unweighted; the live page weighs each place as one unit
- Mitigation: the print says one try per settled bet

## PR link

(pending)
