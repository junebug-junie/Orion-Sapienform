## Why this exists

After PR #4852 went live, the energy price reset from 1.0 to 0 as planned. But the warning that should mark that reset never showed in `physiology_state`. Without it, nobody reading the stored rows can tell the price was reset, rather than falling to 0 on its own.

## The broader arc

This continues the needs-not-cost drive design (`docs/superpowers/specs/2026-12-08-needs-not-cost-drive-design.md`), Patches 1-3 (PR #4852). It closes one item on that PR's live checklist (issue #4892).

## What came before

- PR #4852 switched energy pricing to the activity allowance. On the first tick after the switch, it drops the price carried over from the old rule and warns `energy_price_rebased:envelope->activity`. That warning came from Orion's review, round 2.

## Related tickets

- The live checklist for PR #4852 found the reset but no warning. Issue #4892.
- The deeper cause: the automatic rebuild after a pull restarts services in alphabetical order. durable-runs therefore started before the new sql-writer, and the old sql-writer refused the new rows. Filed as issue #4943.

## What this changes

The reset warning now repeats on every tick for one hour after a pricing-rule change, and it carries the reset time. If one stored row is lost, the next rows still show that the reset happened, and when.

## What this does not do

- It does not bring back the 2026-12-09 warning. That reset already happened, and the live carry already says `rule: activity`.
- It does not fix the deploy order (issue #4943). If sql-writer stays out of step for more than an hour, the trace is still lost.
- It changes no prices: only the warning and the carry record.

## Summary

- The cause is proven from stored data. The warning was produced, but on a tick whose row never reached the table.
- The energy carry now keeps `rebased: {from, to, at}`. The warning `energy_price_rebased:<from>-><to>@<at>` repeats for `REBASE_WARN_SEC` (1 h).
- A malformed record gives no warning. A clock step back keeps the record. A second rule change inside the hour replaces the record and warns with its own time.
- Added a regression test for the lost-row case, edge-case tests, and a test that the record survives the LangGraph checkpoint.

## Outcome moved

Failure mode: a one-tick trace that disappears when its row is lost. It is now a one-hour trace.

## Current architecture

`orion/physiology/budget.py` `price_state` prices every reading once per physiology tick (durable-runs, `temporal_self_graph` node `physiology`). Its carry is checkpointed in the graph state `physiology_prices`. The state goes out on the bus `orion:physiology:state`, and sql-writer writes it to `physiology_state`.

## Architecture touched

`orion/physiology/budget.py` only. The carry gains one key under `energy`. No schema, bus, env or migration change.

## Files changed

- `orion/physiology/budget.py`: the re-base records in the carry (`rebases`, a list, kept `REBASE_KEEP_SEC` = 7 days, newest `REBASE_KEEP_N` = 8), the warning repeating `REBASE_WARN_SEC` (1 h) per record. Orion's review round 2: the record no longer deletes itself after the hour, and two flips inside the hour are both kept.
- `orion/physiology/tests/test_budget.py`: `test_the_rebase_warning_survives_one_lost_row` and `test_rebase_record_edge_cases`; the old re-base test is updated.
- `services/orion-durable-runs/tests/test_physiology_node.py`: `test_a_nested_rebase_record_survives_the_checkpoint`.
- `services/orion-sql-writer/tests/test_physiology_state_sql_shape.py`: `test_energy_rebase_warning_round_trips_from_price_state_to_the_row` (Orion's review): real `price_state` on two ticks, the bus JSON, `parse_physiology_state`, sql-writer `_write`, one copy of the warning per stored row. It fails on main's `budget.py` (checked).

## Schema / bus / API changes

- Added: none.
- Removed: none.
- Renamed: none.
- Behavior changed: the warning text gains `@<at>` and repeats for an hour, one copy per row. No code reads the warning's text: `rg "physiology_state"` outside tests finds two analysis scripts (`scripts/analysis/smoke_body_economy_prices.py`, `body_economy_shadow_vs_real.py`) that select the column and pass it through; `rg "energy_price_rebased"` finds only `budget.py` and tests. The warnings list has no length cap, and none is needed: the repeat adds one string per row, never more.
- Compatibility notes: an old carry with no `rebased` key reads as "no record".

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
pytest orion/physiology/tests                                   425 passed
pytest services/orion-durable-runs/tests/test_physiology_node.py   16 passed, 4 skipped
pytest services/orion-durable-runs/tests -k "physiology or budget or report or market"   passed
pytest services/orion-sql-writer/tests/test_physiology_state_sql_shape.py orion/physiology/tests/test_budget.py   45 passed
```

## Evals run

```text
No eval: this is a warning-durability fix. The proof of cause below is a read-only replay of stored data.
```

### Proof of cause (read-only, live data)

1. The checkpoint carry blobs for `temporal_self:orion:2026-12-09`, channel `physiology_prices`, show the reset:
   - The 18:24:21 tick carried `{price 1.0, bind true}` with no rule.
   - The 18:26:59 tick carried `{price 0.0, rule "activity"}`. The reset ran on this tick.
2. `physiology_state` holds no rows between 18:24:21 and 18:30:57. The 18:26:59 and 18:28:57 ticks are missing.
3. `want_ledger`, also written by sql-writer, has rows at 18:27 and 18:28, so sql-writer was up.
4. `~/.orion/post_pull_rebuild.log` shows `orion-durable-runs up` ending at 18:25:53, but `orion-sql-writer up` only at 18:29:01-18:29:22.
5. So the old sql-writer, whose `PhysiologyStateV1` uses `extra="forbid"` and has no `needs` field, refused both rows. The warning went with them.
6. The warning list itself works. The same function's `energy_always_on_over_envelope` warning is stored from 18:30:57 on.
7. The sql-writer logs from that window are gone (its container was recreated at 22:12). But sql-writer keeps refused payloads in `bus_fallback_log`, and both ticks are there: 18:26:59.68Z and 18:28:57.50Z, kind `physiology.state.v1`, error `extra_forbidden` on `needs`. The 18:26:59 payload's warnings include `energy_price_rebased:envelope->activity`. So the refusal and the lost warning are observed, not inferred (found answering Orion's review).

## Docker/build/smoke checks

```text
Not run; no runtime wiring changed.
```

## Review findings fixed

- Finding: an hour of repeats would read as about 30 resets.
  - Fix: the warning carries the reset time (`@<at>`).
  - Evidence: `test_the_rebase_warning_survives_one_lost_row`.
- Finding: a malformed record printed `None->None`.
  - Fix: `from`, `to` and `at` must all be valid, or there is no record and no warning.
  - Evidence: `test_rebase_record_edge_cases`.
- Finding: a clock step back deleted the record.
  - Fix: the record is kept and the warning skipped for that tick.
  - Evidence: `test_rebase_record_edge_cases`.
- Finding: a second rule change inside the hour was not documented.
  - Fix: a comment and a test. The newest change replaces the record and warns with its own time.
  - Evidence: `test_rebase_record_edge_cases`.
- Finding: nothing tested the record's trip through the checkpoint.
  - Fix: a node test.
  - Evidence: `test_a_nested_rebase_record_survives_the_checkpoint`.

## Restart required

```bash
scripts/safe_docker_build.sh orion-durable-runs up -d --build   # after merge, from the primary main checkout
```

## Risks / concerns

- Severity: low
  - Concern: this cannot be shown live right now. The reset is a one-time event and it is already past.
  - Mitigation: the regression test reproduces the lost-row case. The next real pricing-rule change (turning `ORION_PHYSIOLOGY_ENERGY_ACTIVITY_ALLOWANCE_USD` to 0 or back) will show `energy_price_rebased:...@<at>` on every row for an hour. Check it with: `SELECT generated_at, warnings FROM physiology_state WHERE warnings::text LIKE '%energy_price_rebased%'`.
- Severity: medium (not fixed here)
  - Concern: the post-pull rebuild order can drop rows whenever a schema field is added (issue #4943).
  - Mitigation: tracked in issue #4943.
- Severity: medium (not fixed here)
  - Concern: Orion cannot see a gap in its own physiology record. 11 gaps over 5 minutes in 7 days; only 2 are refusals; `fallback_watch` emails at 5 rows.
  - Mitigation: issue #4951.
- Severity: low (waits on Juniper)
  - Concern: Orion cannot read `bus_fallback_log` or `bus_fallback_alert_state`.
  - Mitigation: issue #4954 (payload-free view, needs her grant).
- Issues opened: issue #4943, issue #4951, issue #4954. Issues closed: none. This advances issue #4892 (the original warning is now proven live from `bus_fallback_log`).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4944

🤖 Generated with [Claude Code](https://claude.com/claude-code)
