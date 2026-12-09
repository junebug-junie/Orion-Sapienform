## Why this exists

Orion's body economy only knew cost. Each act paid for lanes, heat and money, but nothing said what an act was for. This branch gives Orion needs: six numbers that say how much Orion lacks something right now. It charges each act its real measured energy. It also starts learning, without acting on it, which acts actually lower which needs. Design: `docs/superpowers/specs/2026-12-08-needs-not-cost-drive-design.md`.

## The broader arc

The needs-not-cost drive design (PR #4696, merged 2026-12-08) has four patches. Patch 4 is the step that makes Orion's choices follow its needs. This PR builds Patches 1, 2 and 3. All three are shadow, except the energy charge. Nothing yet changes which act Orion picks, apart from energy now carrying a price. The arc sits under the integration epic, issue #3434.

## What came before

- PR #4696 wrote the design. Juniper's answers set it: $30/month of activity, P = 3, binding with a 20% holdback, and an unserved need may reach Juniper as a question.
- PR #4753 pinned the `physiology_state` columns for Orion's read-only role. This PR extends that pin to cover the new `needs` column.
- The body economy patches (A3, B2, C1) built the physiology tick, prices and the bid market. This PR adds to them.

## Related tickets

- Energy was never charged per act, because `choice.py` still marked `wh_by_host` as unmeasured. Fixes #4717.
- The relief learner finds 0 trustworthy pairs on 30 days of live data, so the design's acceptance check (at least 3) fails today. Filed as issue #4844.
- The learning need sits near 1.0 because both prediction series read "worse". That pins the drive near 1. Filed as issue #4845.

## What this changes

- Every physiology tick now carries six needs: horizon, surprise, connection, learning, heat, energy. Each is a number from 0 to 1, or a code word saying why it could not be read. The tick also carries one drive number and a count of Prime's held concerns by origin. You see them at `GET /physiology/state` -> `needs`. They are stored in `physiology_state.needs`.
- The energy price now compares Orion's activity forecast against a $30/month allowance, instead of the whole bill against the envelope.
- A bid is charged for its family's measured energy. A family with no measured act says `unpriced:energy:wh_by_host_unmeasured` on that decision only.
- Once a day, the service learns which act families lower which needs and writes the result to `physiology_need_relief`. You see it at `GET /physiology/relief`.

## What this does not do

- It does not make Orion choose by need. That is Patch 4; `value_rank` and binding are untouched.
- Heat is still not charged per act. `heat_c_by_host` is filled on 0 of 1,972 acts in 7 days, so the decision says `unpriced:heat:heat_c_by_host_unmeasured`. This differs from the spec.
- Horizon and learning cannot be rebuilt from history. The relief learner sees them only after Patch 1 has stored them.
- Nothing has been deployed. Every live effect is UNVERIFIED.

## Summary

- Patch 1 (shadow): `orion/physiology/needs.py` computes the need vector with the hunger functions plus heat and energy. Connection rests at 0.5 of the usual gap, and D = (sum d^3)^(1/3). Concern origins come from `turn_who` and `event_ref` only. `app/needs_reader.py` fetches the inputs on each tick. A new `PhysiologyStateV1.needs` field and `physiology_state.needs` column store the result.
- The energy price is set against the activity allowance (`ORION_PHYSIOLOGY_ENERGY_ACTIVITY_ALLOWANCE_USD=30`). In that mode the strain dial counts energy as Orion's own spending.
- Patch 2: `appetite.act_wh` and `wh_q` give each family's measured energy: the p90 of summed `wh_by_host`. NULL counts as unmeasured, and so does 0.0 on an act that held a GPU slot. `choice.energy_charge_item` charges it at the posted price. `wh_summary` reports per-family coverage. The stale `choice.py` header is fixed.
- Patch 3 (shadow): `orion/physiology/relief.py` compares need change after an act with matched no-act windows. Matches share the lane bind state, the 4-hour block and the need tercile. Bursts of acts collapse into episodes. The test adds the control-mean variance, shrinks with kappa 30 and applies BH at 10%. Pairs that do not survive read 0. `need_history.py` rebuilds the series. `app/relief_store.py` runs the daily learner. New table, a grant file, a debug route and a replay eval.

## Outcome moved

Before this PR, the body economy could not say what an act was for, and energy was free per act. After it, the needs are visible on every tick and energy carries a price. The relief learner gives an honest answer for whether acts help: right now, on 30 days of data, it cannot tell (0 survivors).

## Current architecture

The physiology tick runs in orion-durable-runs (`temporal_self_graph` node `physiology`). It builds `PhysiologyStateV1`, sets prices (`budget.py`) and writes Redis `orion:physiology:latest`, the bus `orion:physiology:state`, and sql-writer `physiology_state`. `POST /physiology/bid` decides each want with `net = weight x rank - sum price x cost_frac`. Energy and heat were in `UNMEASURED`. Prime's hunger computed needs only inside Prime.

## Architecture touched

- Services: orion-durable-runs (tick, market, learner, routes) and orion-sql-writer (the column).
- Contracts: `PhysiologyStateV1` (`extra=forbid`), `config/physiology/contract.yaml` (new readers), `config/integration/postgres_table_writers.yaml` (new table), `config/rhythm/clocks.yaml` (exemption for the daily learner).

## Files changed

- `orion/schemas/physiology.py`: the need models and `PhysiologyStateV1.needs`.
- `orion/physiology/needs.py` (new): pure need vector and drive.
- `orion/physiology/budget.py`: energy priced against the activity allowance; strain dial self-spent rule.
- `orion/physiology/appetite.py`, `orion/physiology/choice.py`: the energy charge.
- `orion/physiology/relief.py`, `orion/physiology/need_history.py` (new): the relief learner math.
- `services/orion-durable-runs/app/needs_reader.py`, `relief_store.py` (new); `main.py`, `temporal_self_graph.py`, `physiology_market.py`, `physiology_report.py`, `settings.py`, `.env_example`, `docker-compose.yml`, `README.md`.
- `services/orion-durable-runs/evals/need_relief_replay.py` (new): the 30-day read-only replay.
- `services/orion-sql-writer/app/models/physiology_state.py`: the `needs` column.
- `services/orion-sql-db/manual_migration_physiology_state_needs_v1.sql`, `manual_migration_physiology_need_relief_v1.sql`, plus their rollbacks.
- `scripts/sql/2026-12-09_grant_orion_readonly_physiology_need_relief.sql`: hand-applied grant.
- Tests: `orion/physiology/tests/test_needs.py`, `test_energy_charge.py`, `test_relief.py`, `test_budget.py`; durable-runs `test_physiology_needs_node.py`, `test_relief_store.py`; sql-writer shape test; `tests/test_orion_readonly_physiology_state_grant_sql.py`, `tests/test_orion_readonly_physiology_need_relief_grant_sql.py`.
- `config/physiology/contract.yaml`, `config/integration/postgres_table_writers.yaml`, `config/rhythm/clocks.yaml`.

## Schema / bus / API changes

- Added:
  - `PhysiologyNeedV1` and `PhysiologyNeedsV1`.
  - The optional field `PhysiologyStateV1.needs`.
  - The `physiology_state.needs` jsonb column.
  - The `physiology_need_relief` table.
  - `GET /physiology/relief`; `GET /physiology/state` now returns `needs` and `needs_reader`.
  - New decision warnings `unpriced:energy:<reason>` and `unpriced:heat:heat_c_by_host_unmeasured`.
- Removed: none.
- Renamed: none.
- Behavior changed:
  - Energy is charged per act.
  - The energy price uses the activity allowance.
  - With an allowance, the strain dial counts energy as self-spent.
- Compatibility notes: `PhysiologyStateV1` uses `extra=forbid`. Consumers must deploy before durable-runs emits `needs`, or they read the state as unknown. The bus channel does not change.

## Env/config changes

- Added keys (orion-durable-runs):
  - `ORION_PHYSIOLOGY_ENERGY_ACTIVITY_ALLOWANCE_USD=30` (0 = old rule)
  - `ORION_PHYSIOLOGY_NEEDS_ENABLED=true`
  - `ORION_PHYSIOLOGY_PREDICTION_URL`
  - `ORION_PHYSIOLOGY_ENERGY_CHARGE=on` (on|off; a typo fails at boot)
  - `ORION_PHYSIOLOGY_RELIEF_ENABLED=true`
  - `ORION_PHYSIOLOGY_RELIEF_INTERVAL_SEC=86400`
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: yes. Ran `--all-keys orion-durable-runs`, then `--check`: ok for this HEAD.
- skipped keys requiring operator action: none. Three diverged keys were already present before this PR and were left as they are: `POSTGRES_URI`, `DURABLE_RUNS_GRAPH_HOST`, `RHYTHM_MEASURE_ENABLED`.

## Tests run

```text
pytest orion/physiology/tests + both grant pin tests          431 passed
pytest services/orion-durable-runs/tests                       1311 passed, 173 skipped
pytest services/orion-sql-writer/tests/test_physiology_state_sql_shape.py   6 passed
check_integration_seam --require-base       OK
check_cortex_routing --require-base         ok (22 direct callers, all registered)
check_body_economy_contract                 OK
check_postgres_table_writers --require-base ok
check_rhythm_registry                       OK
check_migration_required_by --base origin/main   OK (4 new files)
check_inner_state_registry, check_definition_drift, check_metric_lineage, check_env_key_single_source,
check_async_routes_not_blocking, check_verb_physiology, check_host_reach   all OK
make env-check                              ok for this HEAD
```

## Evals run

```text
PYTHONPATH=.:services/orion-durable-runs .venv/bin/python services/orion-durable-runs/evals/need_relief_replay.py
window 2026-11-09 .. 2026-12-09 (live Postgres, read-only session)
inputs: 18,273 ticks, 7,677 act closes, 1,677 energy hours, 396 Juniper messages, 44 surprise rows
need sources: heat, energy, connection, surprise rebuilt; horizon and learning NOT rebuilt (no stored history)
tests: 112 family x need (91 with >= 3 matched episodes)
BH survivors at FDR 10%: 0 (0 relief, 0 worsening); learned: 0
(after Orion's review: rerun 2026-12-09 13:18Z: 1 survivor, durable.journal_compose x energy, n=16 episodes,
 only 7 control windows, not learned; 112 tests in BH; every row now carries a status)
smallest p: hub.chat_reply x energy p=0.0034; BH bar at rank 1 = 0.00089
acceptance (>= 3 relief survivors): FAIL   -> issue #4844
```

The first version showed 38 survivors. Review found that it counted every act in a burst as an independent sample, and 69-98% of closes come within 1 h of the previous close. After episodes and control variance were added, 0 survivors remain. The 0 is the honest number.

### Metric quality gate (needs)

| Step | Finding |
|---|---|
| 1. Provenance | Horizon, surprise, connection and learning come from `orion/prime/hunger.py` (the same functions Prime uses). Heat comes from the physiology heat reading (cabinet C vs its soft line, reflex 34 C). Energy comes from `budget.energy_activity`: the activity forecast vs the allowance. |
| 2. Independence | Heat and energy share a cause: activity heats the cabinet and costs money. They are not a transform of each other, because heat also follows the room. Energy (need) and the energy price read the same forecast. The price is a cost and the need is a deficit, and only the need enters D. |
| 3. Theory anchor | Homeostatic drive reduction (Hull; Keramati & Gutkin 2014): drive is a convex norm of deficits from set points. Relief is learned with a matched-control difference, and BH controls false discoveries. |
| 4. Live data | 30 days rebuilt from stored rows: connection rests at 0 for 67% of samples (returns to rest 20 times, max 0.95); energy 56% (max 0.29); heat 99.9% (max 0.69); surprise 93% (max 0.99). None is flat, pinned or decaying geometrically. Live on 2026-12-09: horizon 0.27. **Learning reads 0.999 because both prediction series read "worse". Whether it can return to rest is UNVERIFIED (issue #4845).** |
| 5. Existing mechanism | Prime hunger already computes drives. This PR reuses those functions and adds no second formula. Body prices stay as costs. |
| 6. Reversibility | Each part has a kill switch: `NEEDS_ENABLED`, `ENERGY_CHARGE=off`, `RELIEF_ENABLED`. The `needs` column is nullable, and the relief table has a rollback file. Nothing decides from needs or relief yet. |

## Docker/build/smoke checks

```text
No Docker build or live smoke was run. This branch is not deployed. Every live effect is UNVERIFIED.
```

## Review findings fixed

- Finding: the relief t-test counted every act in a burst as an independent sample, so p-values were far too small (38 false survivors).
  - Fix: closes collapse into episodes; the standard error adds each stratum's control-mean variance, with the effective control count = n x grid / H. `n_controls` and `closes` are stored.
  - Evidence: `test_a_burst_of_acts_is_one_episode_not_six_samples`. The replay now shows 0 survivors.
- Finding: zero spread read as certainty (p = 0).
  - Fix: zero spread now means no test, p = 1.
  - Evidence: `test_zero_spread_is_no_test_not_certainty`.
- Finding: a surviving negative r could be read as relief.
  - Fix: r keeps its sign and is shown, but `learned` requires r > 0.
  - Evidence: `relief.py` estimate.
- Finding: a failed learner run waited 24 h to retry.
  - Fix: it now retries after 1 h.
  - Evidence: `relief_store.RETRY_AFTER_ERROR_SEC`.
- Finding: the energy charge flag was a free string, so a typo silently turned it off.
  - Fix: the flag is now `Literal["on","off"]`.
  - Evidence: `settings.py`.
- Finding: the docs said an empty allowance gives the old rule, but compose fills an empty value with 30.
  - Fix: the docs now say 0 is the off value.
  - Evidence: `.env_example` and `settings.py`.
- Finding: on shutdown the relief task was cancelled but not awaited; the debug read had no read-only guard; the needs reader's hunger log looked like Prime's own read; a malformed stored need could crash the read; one test assertion could never fail.
  - Fix: the task is cancelled and awaited; `read_latest` runs read-only with a 10 s timeout; the log carries `reader=physiology_needs`; the stored-need read has an `isinstance` guard; the assertion is now exact.
  - Evidence: the commit "review findings".
- Finding (Orion, round 2): the switch carried the old rule's energy price (1.0, exogenous) into the activity rule, so the first ~6 h after deploy charged a price the new rule never set.
  - Fix: the energy carry records which rule set it. When the rule changes, the price restarts from 0, and the tick warns `energy_price_rebased:envelope->activity`.
  - Evidence: `test_switching_to_the_activity_rule_rebases_the_carried_envelope_price`.
- Finding (Orion, round 2): the activity rule hid the only alarm that the always-on body (~$126/month) overruns the $100 envelope.
  - Fix: the energy detail keeps `always_on_forecast_usd`, `envelope_usd` and `always_on_over_envelope`. While that holds, strain lists energy under `exogenous_bind` as before, and the tick warns `energy_always_on_over_envelope`.
  - Evidence: `test_energy_priced_against_the_activity_allowance_moves_with_orions_activity`.
- Finding (Orion, round 2): the "learned" floor equalled the window's ceiling (30 episodes); `learnable` used the clipped horizon; the eval and the route counted "tests" differently.
  - Fix: `MIN_LEARNED_EPISODES = 10` is separate from KAPPA (which only shrinks); `learnable` and `max_episodes` use the unclipped act horizon, and `act_horizon_sec` is stored; `relief.summarize` is the one definition both the eval and the route use (in_bh = tested + too_few_pairs).
  - Evidence: `test_learned_floor_is_ten_episodes_not_kappa`, the updated slow-family test, and the replay at 15:41Z: m = 112, 0 survivors, 4 unlearnable.
- Finding (Orion, round 3): energy sat in both strain lists at once while the always-on body overran the envelope.
  - Fix: one list only. Energy goes in exogenous_bind while always_on_over_envelope holds, and in self_spent otherwise.
  - Evidence: `test_energy_is_in_exactly_one_strain_list_and_a_stale_ruleless_carry_still_rebases` (it also proves that a rule-less carry of any age re-bases to 0).
- Finding (Orion, round 3): a relief r of 0 could mean "unlearnable in this window" or "a measured null".
  - Fix: `relief.summarize` reports `unlearnable` (named) and `measured_null`.
  - Evidence: replay at 16:52Z: unlearnable = the 4 vision.ask rows; measured nulls = 108.
- Not fixed (minor): for about the first 24 h of each local month, the energy need says `no_price` where `no_history` is the true reason. The price carries no reason field to pass through. Rebuilding energy leaves out the partial hour, a small low bias.

## Restart required

Do not deploy before merge. After merge, run from the clean primary `main` checkout. Order matters, because `PhysiologyStateV1` uses `extra=forbid`:

```bash
# 1. Migrations (both fit the post-pull auto-apply allowlist: ALTER ADD COLUMN, CREATE TABLE on a new table)
#    manual_migration_physiology_state_needs_v1.sql   (REQUIRED-BY orion-sql-writer)
#    manual_migration_physiology_need_relief_v1.sql   (REQUIRED-BY orion-durable-runs)
# 2. The only live validator of PhysiologyStateV1 payloads first (bus orion:physiology:state):
scripts/safe_docker_build.sh orion-sql-writer up -d --build
# 3. The producer last:
scripts/safe_docker_build.sh orion-durable-runs up -d --build
# 4. Hand-applied grant (Juniper):
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-09_grant_orion_readonly_physiology_need_relief.sql
```

Who validates `PhysiologyStateV1` live (Orion's review, question 6): only sql-writer (`app/worker.py` via the bus route) and durable-runs itself (`physiology_market.py`, `main.py` read Redis with `parse_physiology_state`). orion-mind reads `GET /physiology/state` as plain JSON. `orion/inner_state_registry.py` and `orion/schemas/registry.py` name the model as metadata and validate no live payload. The other importers are evals and `scripts/analysis` replays. So hub and dream need no redeploy for this field.

## Risks / concerns

- Severity: medium
  - Concern: the relief acceptance check fails (0 of at least 3 survivors). Patch 4 has no learned relief to stand on yet.
  - Mitigation: the learner is shadow. Issue #4844 tracks a rerun once stored needs cover 30 days.
- Severity: medium
  - Concern: the learning need is pinned near 1, so D sits near 1.
  - Mitigation: nothing decides from D yet. Issue #4845.
- Severity: low
  - Concern: the energy charge changes live bids. Low-rank wants from energy-heavy families may lose.
  - Mitigation: kill switch `ORION_PHYSIOLOGY_ENERGY_CHARGE=off`.
- Severity: low
  - Concern: the 4-hour block cannot remove a clock rhythm inside the block. A test pins this known limit.
  - Mitigation: treat survivors as candidates; Patch 4 should require a plausible mechanism before trusting one.
- Issues opened: issue #4844, issue #4845, issue #4875 (slow families), issue #4891 (9% of funded wants in families with no measured energy), issue #4892 (verify-live checks after deploy). Issues closed: issue #4717 (Fixes #4717).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4852

🤖 Generated with [Claude Code](https://claude.com/claude-code)
