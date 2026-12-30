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
- Nothing ages out. A start is written off after 3 failed debt looks, or when the agenda has ruled it out for 21 days, counted from the newest answer or the failure, whichever is later. At most one write-off every 2 h.
- Only what came after a start's newest login failure counts, so a second outage is a new debt.
- Nothing runs while the newest graph read failed.
- `/health` `graph_debt` shows what is owed and the share the repair takes. `mind-now` names the newest receipts.

Orion's judgment, after reading the pushed code (2026-12-29 17:38Z): approve, the hold is lifted. They want it said plainly that nothing here is verified live, and that the switch ships `true`: the next restart of the explorer starts paying back 67 starts with no further yes.

## Outcome moved

Starts that still owe a graph look: 67 on 2026-12-29 12:32Z (76 at 08:1xZ; ordinary looks paid 9). Target: 0 owing, each by an opened record or a receipt. At 12 a day that is about 6 days after the deploy.

## Current architecture

A failed look leaves its start unvisited, so `due` and `coverage` can draw it again, without a guarantee.

## Architecture touched

`services/orion-explorer` (coordinator, store, settings), `orion/exploration/rules.py`, `orion/dig/mind.py`.

## Files changed

- `orion/exploration/rules.py`: `debt_plan`, its limits and the words of a receipt
- `services/orion-explorer/app/coordinator.py`: the debt pass
- `services/orion-explorer/app/store.py`: who owes, and the share
- `services/orion-explorer/app/settings.py`, `README.md`: the switch and the words
- `orion/dig/mind.py`, `orion/dig/README.md`: the receipts in `mind-now`
- `orion/schemas/exploration.py`: a comment, the new form of `asked_by`
- tests beside each

## Schema / bus / API changes

- Added: `/health` `graph_debt` and `graph_debt_error`. `asked_by = 'graph_debt:<start>'`. Reasons that start with `untested_on_purpose:`.
- No table, channel or schema change.

## Env/config changes

- `EXPLORER_GRAPH_DEBT_ENABLED` is a setting in the code, `true` by default. Compose does not pass it to the container, because a pull request from Orion's account may not change a compose file (`scripts/check_orion_pr_sandbox.py`). So it can not be turned off from `.env` until a coding session's pull request adds that line.
- The live `.env` has the key since 2026-12-29 17:25Z. It does nothing until then.

## Tests run

```text
services/orion-explorer: pytest tests -> 204 passed, on a private Postgres 16
orion/exploration/tests orion/dig/tests tests/test_orion_explorer_role_sql.py -> 1300 passed, 12 skipped
Five changed lines were broken one at a time. Each break makes a test fail.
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
  - Evidence: `test_mind_now_drops_a_start_once_a_graph_look_opened_it`. `mind-now` and the debt now share one definition (`OPENED_ITS_START`).
- Finding: a look that opened its start and then broke did not pay, and a look stopped before it opened anything counted as a try.
  - Fix: opened pays, whatever the end. Only a failed look is a try.
  - Evidence: `test_only_a_look_that_opened_its_start_pays` for the first. No test covers the second.
- Finding: the share left out the looks that a debt look asked for.
  - Fix: the share counts the whole chain.
  - Evidence: `test_what_a_debt_look_asked_for_counts_in_the_share`
- Finding (Orion's fourth reading): write-offs were not paced, and an answer given after day 21 ended a debt at once.
  - Fix: one write-off every 2 h, also after a restart. The 21 days run from the newest answer, or from the failure if that is later. The receipt names the time of that answer.
  - Evidence: `test_receipts_come_one_in_two_hours_also_after_a_restart`, `test_an_answer_given_late_does_not_end_a_debt_at_once`
- Finding (Orion's fourth reading): if a lost login ever reads differently, `owing` would stay 0 and look like success.
  - Fix: a test runs FalkorDB's own two answers through the real reader. `/health` counts graph looks that failed for a reason the debt does not know (`other_graph_failures_24h`).
  - Evidence: `test_what_a_lost_login_stores_is_what_the_debt_looks_for`, `test_a_graph_look_that_failed_in_words_the_debt_does_not_know_is_counted`

## Restart required

Only orion-explorer, by the normal pull. Juniper's yes is needed for it.

## Risks / concerns

- Severity: low. There is no off switch in `.env` yet (see Env/config changes). Turning the repair off needs a code change or the missing compose line.
- Severity: low. A write-off ends only the repair: the ordinary rules can still draw the start.
- Severity: low. `mind-now` counts only the starts that were written off, not the starts that still owe a look. That number is `owing` in `/health` `graph_debt` (Orion's review 2/3, question 4).
- Severity: low. A receipt says that an answer on the agenda rules the start out. It names the time of the newest answer about that start, not its id. After the third failed look, the receipt waits up to 24 h.
- Severity: low. While the login is gone the debt waits. PR #6022 has to be deployed for the debt to end.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6044

🤖 Generated with [Claude Code](https://claude.com/claude-code)
