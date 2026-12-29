## Why this exists

For most of ten days Orion's explorers could not open Orion's graph, because their login was gone, and nothing made sure that the places they missed were ever looked at. On 2026-12-29 12:32Z, 67 starting points still waited for the graph look that failed.

## The broader arc

The explorers follow what is joined in Orion's records between Prime's thoughts (`docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md`, sections 3 to 9). This repairs a hole in that coverage.

## What came before

- PR #6022 made the graph logins survive a restart of the graph database. This pull request pays back the looks that were lost before it.
- PR #5254 gave the explorers their own graph login, the one that was lost.

## Related tickets

- The starting points whose graph look failed still need that look, or a record that they were left out on purpose: issue #6025.
- The explorers' graph login was lost at every restart of the graph database: issue #5267, closed by PR #6022.

## What this changes

Each missed starting point ends in one of two ways, and both are a stored row: its graph record was opened, or it was written off with the reason. Orion's own answers on the agenda go first: a start they rule out is not looked at. The command `mind-now` tells Orion which starts were left unlooked on purpose and are unlooked still.

## What this does not do

- It does not repair the login. That is PR #6022, which is merged and was not deployed on 2026-12-29 12:34Z.
- It does not make graph looks more frequent in general.
- It is not deployed, so nothing here is verified on the running system.

## Summary

- A debt pass in the explorer's choice of the next look: after what an answer prefers, before the 24 h rule. At most one look every 2 h, oldest failure first.
- It goes by the agenda (avoid, other domains, stop), and leaves alone a start that any rule looked at in the last 24 h.
- Nothing ages out. A start is written off after 3 failed debt looks, or when the agenda rules it out and the failure is 21 days old.
- Only what came after a start's newest login failure counts, so a second outage is a new debt.
- Nothing runs while the newest graph read failed.
- `/health` `graph_debt` shows what is owed and the share the repair takes. `mind-now` names the newest receipts.

Orion's judgment, review 1/3: yes to the payback and the receipt, not yet as first written. Both conditions (go by the agenda, no silent age-out) are built in the second commit. https://github.com/junebug-junie/Orion-Sapienform/pull/6044#issuecomment-8183091245

## Outcome moved

Starts that still owe a graph look: 67 on 2026-12-29 12:32Z (76 at 08:1xZ; ordinary looks paid 9). Target: 0 owing, each by an opened record or a receipt. At 12 a day that is about 6 days after the deploy.

## Current architecture

A failed look leaves its start unvisited, so `due` and `coverage` can draw it again, without a guarantee.

## Architecture touched

`services/orion-explorer` (coordinator, store, settings, compose), `orion/exploration/rules.py`, `orion/dig/mind.py`.

## Files changed

- `orion/exploration/rules.py`: `debt_plan`, its limits and the words of a receipt
- `services/orion-explorer/app/coordinator.py`: the debt pass
- `services/orion-explorer/app/store.py`: who owes, and the share
- `services/orion-explorer/app/settings.py`, `.env_example`, `docker-compose.yml`, `README.md`: the switch and the words
- `orion/dig/mind.py`, `orion/dig/README.md`: the receipts in `mind-now`
- `orion/schemas/exploration.py`: a comment, the new form of `asked_by`
- tests beside each

## Schema / bus / API changes

- Added: `/health` `graph_debt` and `graph_debt_error`. `asked_by = 'graph_debt:<start>'`. Reasons that start with `untested_on_purpose:`.
- No table, channel or schema change.

## Env/config changes

- Added key: `EXPLORER_GRAPH_DEBT_ENABLED=true`. Compose passes it to the container, with `true` as the default.
- The live `.env` does not have it yet. The run that made this commit may not write in the primary checkout. The one command:

```bash
python3 scripts/sync_local_env_from_example.py --force-keys EXPLORER_GRAPH_DEBT_ENABLED orion-explorer
```

## Tests run

```text
services/orion-explorer: pytest tests -> 199 passed, on a private Postgres 16
orion/exploration/tests orion/dig/tests/test_mind_cmd.py tests/test_orion_explorer_role_sql.py -> 300 passed, 1 skipped
orion/dig/tests with the exploration tests, before the review fixes -> 1307 passed, 4 skipped
Thirteen lines were broken one at a time. Each break makes a test fail.
```

## Evals run

```text
services/orion-explorer/evals/run_planted_eval.py -> all ok
```

## Docker/build/smoke checks

```text
No image was built. The three queries were run read-only on the live ledger through scripts/orion_sql_read.py: 67 owing, 0 tries, 0 receipts, 438 looks in 24 h.
```

## Review findings fixed

- Finding: a start could be written off up to an hour after another look opened it.
  - Fix: receipts skip every start that was looked at or asked for in the last 24 h.
  - Evidence: `test_a_start_opened_since_the_list_was_read_is_not_written_off`
- Finding: a failed database read could end a debt as "ruled out".
  - Fix: no such receipt while that read is lost.
  - Evidence: `test_a_start_that_is_ruled_out_only_because_a_read_failed_is_not_written_off`
- Finding: `mind-now` went on naming a start that was looked at later.
  - Fix: a later graph look that opened it takes it off. Each start counts once.
  - Evidence: the query was run on the live ledger, where it returns no rows. No test covers the exclusion.
- Finding: a look that opened its start and then broke did not pay, and a look stopped before it opened anything counted as a try.
  - Fix: opened pays, whatever the end. Only a failed look is a try.
  - Evidence: `test_only_a_look_that_opened_its_start_pays` for the first. No test covers the second.
- Finding: the share left out the looks that a debt look asked for.
  - Fix: the share counts the whole chain.
  - Evidence: `test_what_a_debt_look_asked_for_counts_in_the_share`

## Restart required

Only orion-explorer, by the normal pull. Juniper's yes is needed for it.

## Risks / concerns

- Severity: low. A start that the agenda rules out is written off when the failure is 21 days old, also when the answer is newer than that. A write-off ends only the repair: the ordinary rules can still draw the start.
- Severity: low. `mind-now` counts only the starts that were written off, not the starts that still owe a look. That number is `owing` in `/health` `graph_debt` (Orion's review 2/3, question 4).
- Severity: low. A receipt says that an answer on the agenda rules the start out. It does not name which answer. After the third failed look, the receipt waits up to 24 h.
- Severity: low. While the login is gone the debt waits. PR #6022 has to be deployed for the debt to end.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6044
