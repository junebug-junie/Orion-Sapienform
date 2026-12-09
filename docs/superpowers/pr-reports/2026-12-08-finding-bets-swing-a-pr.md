# PR report: finding bets (swing A) + page-help gate eval (swing B, read-only)

Links:
- Design: PR #4603, `docs/superpowers/specs/2026-12-07-motive-from-the-mesh-design.md` (branch `docs/curiosity-findings-prime-intentions`).
- Partner design: PR #4696, `docs/superpowers/specs/2026-12-08-needs-not-cost-drive-design.md` (branch `docs/needs-not-cost-drive`). Context only; nothing from it is implemented here.
- Juniper accepted the design's default decisions on 2026-12-08.

## Summary

- A curiosity run now ends its finding in a bet, or says it has none. The outcome section of the kickoff asks the run to write `bet_observable`, `bet_expected`, `bet_deadline`, `bet_stated_p`, and `bet_why` on its own `:TurnOutcome`, or `no_bet`.
- Code parses the clause (`orion/curiosity/finding_bet.py`, pure). A clause that does not parse places no bet. Hub stores the clause, or the no_bet reason, in a new table `curiosity_finding_bet`. Nothing is inferred from prose.
- orion-prediction grades each bet at its deadline. It runs the query once, read-only, as `orion_readonly`, with a statement timeout. It writes one `prediction_turn_self_bet` row (faculty `curiosity.finding`, caller `curiosity`).
- The bet is void when its query reads a table that the curiosity lane, the intention/project lane, the act ledger, the bet tables, or Orion's own turn records write. A test derives that set from the real writers in the code.
- The settled row becomes one `temporal_self_event` of the new kind `finding_bet`. Its `surprise_nats` is `outcome_surprisal(stated_p, hit)`, with `surprise_kind = 'surprisal'`. Prime hunger reads it through `is_outcome_surprisal`. `orion/prime/hunger.py` and `SERIES` are not changed.
- The next investigation kickoff shows settled bets on the same thread: the continued run's bet, and bets whose finding sat nearest the same earlier writing (`nearest_ref`). With none, it shows the most recent bets.

## Outcome moved

Before this patch, a curiosity finding was prose. Nothing checked it. After it, a finding can make a risky prediction about a measurement Orion did not write. A confident miss (for example, stated 95%, wrong, which is ln 20 = 3.0 nats) passes the surprise bar (ln 10) and wakes Prime with a real error. A hit at the same chance wakes nothing. Over weeks, the calibration of these bets measures whether Orion's theories about itself predict anything.

## Current architecture

- The curiosity run writes a `:TurnOutcome` node (continue_line, reach_out, focus_disposition). durable-runs and Hub read it after the run.
- `prediction_turn_self_bet` holds settled turn self-bets only. Stance states the bet elsewhere (`thought_decision.self_prediction`), and orion-prediction inserts the settled row.
- Hunger's surprise need reads `temporal_self_event` rows at or above ln 10 whose payload says `surprise_kind = 'surprisal'`.
- Curiosity findings got a register row (label, novelty, `nearest_ref`) but no prediction.

## Architecture touched

- **Placement (Hub).** The clause lives on the run's graph node, and Hub already reads that node at turn end (`focus_disposition`). So Hub is the thin seam. It writes one insert-only row per run in its own new table. This follows the turn self-bet pattern: the clause is stored where its producer writes, and orion-prediction writes the settled row. No bus channel or schema registry change was needed.
- **Grader (orion-prediction).** It runs inside the existing turn self-bet settle loop (`_settle_self_bets_forever`), in its own try block, under the existing flag `PREDICTION_TURN_SELF_BETS_ENABLED` (ON). So there are no new env keys.
- **Read path.** Each bet gets a fresh connection, closed afterwards. The query runs inside `BEGIN READ ONLY` with `SET LOCAL statement_timeout = 10 s`, then `SET LOCAL ROLE orion_readonly`, and is always rolled back. It runs wrapped (`SELECT * FROM (<sql>) AS observable LIMIT 2`) as a prepared statement, so a second statement is a server syntax error and nothing runs. The EXPLAIN plan is checked first: tables, and functions that run SQL text.
- **Chronicle (durable-runs).** A new `SourceQuery("finding_bet")` and the adapter `orion/temporal_self/sources.py:finding_bet`.
- **Integration.** `finding_bet` is registered on the `curiosity` organ (magnitude `surprise_nats`). Curiosity already reads the now (`scripts/curiosity_now.py`). `check_integration_seam` passes.
- **Self-monitor.** It adapts the new faculty through the existing `turn_self_bet` adapter. Finding bets are kept out of `turn.run`. `curiosity_finding_bet` gets a written reason in `NOT_GRADED_STATED_P`, because its grade is the `prediction_turn_self_bet` row.
- **Reverie.** Lost-bet seeds skip finding bets. Their seed text describes turn bets.

## Files changed

- `orion/curiosity/finding_bet.py`: new pure module. It holds the parser, the observable check, the deny set, the wrapper, plan checks, the settle row, and the surprisal.
- `orion/curiosity/kickoff_prompt.py`: the bet request in `_outcome_section`, and the earlier-bets section (`prior_finding_bets`).
- `services/orion-hub/scripts/curiosity_finding_bets.py`: new. It places the bet and reads earlier bets for the kickoff.
- `services/orion-hub/scripts/curiosity_investigation.py`: schedules placement at the three turn-end sites, and passes earlier bets to the investigation kickoff.
- `services/orion-prediction/app/finding_bets.py`: new. The grader.
- `services/orion-prediction/app/store.py`: `pending_finding_bets` and `read_observable`.
- `services/orion-prediction/app/main.py`: the grader in the settle loop, and a health block (`turn_self_bets.finding_bets`).
- `services/orion-sql-db/manual_migration_curiosity_finding_bet_v1.sql`: new table (required by orion-hub).
- `services/orion-sql-db/manual_migration_prediction_turn_self_bet_finding_idx_v1.sql`: partial `settled_at` index, CONCURRENTLY, performance only.
- `orion/schemas/temporal_self.py`, `orion/temporal_self/sources.py`, `orion/temporal_self/now.py`, `orion/sky_trail/hops.py`, `config/integration/organs.yaml`: the `finding_bet` kind.
- `services/orion-durable-runs/app/temporal_self_sources.py`: the chronicle read.
- `orion/self_monitor/collect.py`, `orion/self_monitor/catalog.py`: the faculty handling above.
- `services/orion-thought/app/reverie_seeds.py`: lost-bet seeds skip finding bets.
- `services/orion-prediction/evals/run_page_help_gate_eval.py`: the swing B gate probe.
- Tests: `orion/curiosity/tests/test_finding_bet.py`, `orion/curiosity/tests/test_finding_bet_deny_set.py`, `orion/temporal_self/tests/test_finding_bet_source.py`, `orion/self_monitor/tests/test_finding_bet_faculty.py`, `services/orion-prediction/tests/test_finding_bets.py`, `services/orion-prediction/tests/test_page_help_gate_eval.py`, `services/orion-hub/tests/test_curiosity_finding_bets.py`. Edited: `orion/temporal_self/tests/test_now.py`, `orion/self_monitor/tests/test_self_monitor_record.py` (its sqlite table needs a `faculty` column).

## Schema / bus / API changes

- Added: table `curiosity_finding_bet`. TemporalSourceKind `finding_bet` (additive on `TemporalNowItemV1`). `prediction_turn_self_bet` rows with faculty `curiosity.finding` (bet_id `curiosity.finding:<run_id>`, correlation_id `finding:<run_id>`, so they never collide with turn rows). Graph properties `bet_*` and `no_bet` on `:TurnOutcome`.
- Removed: none.
- Renamed: none.
- Behavior changed: the self-monitor's `turn.run` query excludes the new faculty. Reverie's lost-bet query excludes it too.
- Compatibility notes: a database without the new migration skips the chronicle kind (`optional_table`). orion-prediction reads no pending bets until the table exists (`to_regclass`). Deploy the now's readers before durable-runs writes the first `finding_bet` row. All of them read `TemporalSourceKind` from `orion/schemas`, so they ship together on one pull.
- Bets table reuse: Juniper decided to reuse `prediction_turn_self_bet`. **The bets-arc owner (act-consequence bets) has not confirmed yet.**

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed.
- skipped keys requiring operator action: none.

## Metric quality gate: `finding_bet` surprise (CLAUDE.md "Metric quality gate", steps 1-6)

1. **Provenance.** `surprise_nats` = `outcome_surprisal(stated_p, hit)` (`orion/prediction/surprisal.py:91`), computed in `orion/temporal_self/sources.py:finding_bet`. `stated_p` is the run's own number (clamped to [0.02, 0.98] in `finding_bet.parse_stated_p`). `hit` is `Expected.holds(value)`, where `value` is the scalar that `store.read_observable` read at the deadline.
2. **Independence.** It is a new source. The outcome is a read of a table the curiosity, intention/project, act-ledger, and bet lanes and Orion's turn records do not write: the deny set, enforced lexically and by plan. So it is not a transform of `curiosity_run` (which counts what a run moved in its own graph) or of turn self-bets (graded on the turn's own record). It shares a unit and formula with `prediction_surprise` and `action_outcome`, not a source.
3. **Theory anchor.** Falsification: a theory earns trust by risky predictions that could fail. Outcome surprisal -ln q(y) is the log score of a stated chance. For a calibrated forecaster its mean is the binary entropy H(p), so a confident and right run of bets stays near 0.05 nats per bet at p = 0.95.
4. **Live data.** **UNVERIFIED.** No producer is live and there are zero rows. Rest point, checked by hand: a hit at p = 0.95 is 0.051 nats and a miss at 0.6 is 0.92 nats, both under ln 10 = 2.30. So a calm stretch produces no wake, and the need can return to rest. The surprise need fires only on a miss at a stated chance of at least 0.9 (tested). Re-read live two weeks after deploy: bets placed, settled, void (by reason), calibration, and the share of misses at or above ln 10.
5. **Existing mechanism.** It reuses `prediction_turn_self_bet`, `outcome_surprisal`, `is_outcome_surprisal`, the surprise need, and the chronicle. No new need, organ, or channel.
6. **Reversibility.** Cheap. Drop `curiosity_finding_bet`, delete the faculty's rows, and remove the prompt section and the SourceQuery. The kind stays in `TemporalSourceKind` only so history rows still parse (the same pattern as `RETIRED_KINDS`). Nothing is baked into `SERIES` or a training default.

## Part 2: swing B gate (page:juniper predicts her), result

```text
$ python3 services/orion-prediction/evals/run_page_help_gate_eval.py
BLOCKED: no prompt logprobs
  - cortex request contract: no prompt_logprobs / echo parameter
  - bus LLM request schema: no prompt_logprobs / echo parameter
  - cortex-exec executor: no prompt_logprobs / echo parameter
  - gateway backend payload: no prompt_logprobs / echo parameter
  - gateway backend payload: sets completion-side logprobs only (payload lines [1288, 1289])
  - gateway OpenAI passthrough: no prompt_logprobs / echo parameter
exit=2
```

No route Orion may use can score tokens it was given. The gateway asks for logprobs on generated tokens only (`services/orion-llm-gateway/app/llm_backend.py:1288-1289`). The OpenAI passthrough serves `/v1/chat/completions` only, with no legacy `/v1/completions` and `echo`. The cortex contracts carry no logprob field. So median gain, share at or below 0, length correlation, and quiet-week calm were **not measured**. The eval made no model call and stored no text from her. `summarize()` holds the report's math for when a route exists. To unblock: a cortex verb on a vLLM lane with `prompt_logprobs`, through the gateway.

## Tests run

```text
orion/curiosity/tests orion/self_monitor/tests orion/temporal_self/tests   1035 passed, 29 skipped
orion/curiosity/tests + orion/prime/tests + orion/sky_trail/tests + above  1516 passed, 29 skipped (before the review fixes)
services/orion-prediction tests/test_finding_bets.py test_turn_self_bets.py test_page_help_gate_eval.py   67 passed
services/orion-prediction tests (full)   644 passed, 27 failed; the same 27 fail on main fd6c4334d0 (test_heat_balance, test_backtest, ...; local environment), none only on this branch
services/orion-hub tests -k "curiosity or kickoff or focus or finding"   829 passed, 4 skipped
services/orion-hub tests/test_curiosity_finding_bets.py   7 passed
services/orion-durable-runs tests -k "temporal or chronicle"   66 passed, 24 skipped
services/orion-thought tests -k "reverie_seed or lost_bet"   4 passed, 1 skipped
tests/test_curiosity_worldview.py tests/test_deploy_migration_gate.py tests/test_sql_migration_drift_gate.py   300 passed
tests/test_check_integration_seam.py tests/test_report_integration_coverage.py orion/integration/evals   37 passed
```

Gates (taken from `.github/workflows/orion-static-gates.yml`. `scripts/check_schema_registry.py` and `scripts/check_bus_channels.py` do not exist in this repo):

```text
check_integration_seam.py --require-base   OK (20 organs; 39 source kinds covered)
check_cortex_routing.py --require-base     ok (21 direct model callers, all registered); this patch adds no model call
check_migration_required_by.py             OK (2 new migration files)
auto_apply_refusals on both new migrations []
check_metric_lineage.py --gate             PASS
check_definition_drift.py --gate           PASS
check_inner_state_registry.py              OK
check_sentience_instruments.py --static-only  All claims hold
check_env_key_single_source.py             OK
check_pe_alarm_readers.py                  OK
check_async_routes_not_blocking.py         ok
git diff --check                           clean
```

## Evals run

```text
services/orion-prediction/evals/run_page_help_gate_eval.py   BLOCKED (exit 2), see Part 2
```

There is no eval yet for calibration of finding bets: there are no rows. That eval is the two-week live read in the metric gate, step 4.

## Docker/build/smoke checks

Live, read-only smoke of the grader's read path against the real database. It used the store code from this branch, from the host, and made no writes:

```text
SELECT count(*) FROM chat_history_log            -> ([{'count': 1663}], None)
SELECT 1; SELECT 2                               -> SyntaxError at ";" (wrapped; nothing ran)
SELECT current_user::text                        -> orion_readonly
SELECT count(*) FROM generate_series(1, 1e8)     -> QueryCanceled (statement timeout)
grade_one on SELECT count(*) FROM grammar_acts   -> void self_graded:grammar_acts (never ran)
connection user afterwards                       -> postgres (role drop did not leak)
pending_finding_bets on live                     -> [] (table not migrated yet)
```

No Docker build was run. Hub placement, the grader inside its container, and the chronicle row are **UNVERIFIED** live until deploy.

## Review findings fixed

- Finding (blocker): an `E'\''` escape string hid a `;COMMIT;...` chain from the literal stripper. psycopg's simple protocol would run every statement, so the statements after `COMMIT` would run as the service's superuser.
  - Fix: the query runs only wrapped in a subquery with `LIMIT 2`, as a prepared statement. Backslashes, `E''` strings, and `U&''` strings are refused. A fresh connection is opened per bet and closed afterwards.
  - Evidence: regression tests (`test_review_bypasses_are_refused`). Live: `SELECT 1; SELECT 2` fails to parse and nothing runs.
- Finding (blocker, found while fixing): a quoted identifier (`"set_config"(`) slipped past the call check.
  - Fix: the call check now reads identifiers with their quotes removed, not blanked.
  - Evidence: regression test.
- Finding (major): functions that run SQL from text (`ts_stat`, `*_to_xml`) bypass both the table check and the plan check.
  - Fix: refused by name, and by `Function Name` in the plan.
  - Evidence: tests (`test_a_plan_that_calls_a_denied_function_is_refused_before_it_runs`).
- Finding (major): a dropped connection voided a bet forever.
  - Fix: connection failures (`OperationalError` other than `QueryCanceled`, and `InterfaceError`) raise `ReadUnavailable`, and the bet waits. A statement timeout still voids the bet.
  - Evidence: live `QueryCanceled` smoke; tests.
- Finding (minor): the whole result was loaded before it was cut to 2 rows.
  - Fix: the wrapper caps it with `LIMIT 2`.
- Finding (minor): bets on Orion's own turn records were not blocked.
  - Fix: `thought_decision` and `harness_turn_trace` are added to the deny set. `chat_history_log` remains a known gap (see Risks).
- Finding (minor): a grader outage read as Orion's miss.
  - Fix: the void reason is `expired_unread`, which the self-monitor drops.
  - Evidence: `test_a_grader_that_could_not_read_is_not_orions_miss`.
- Finding (minor): reverie's lost-bet seed described finding bets with turn-bet words.
  - Fix: finding bets are filtered out of the seed.
- Finding (minor): the chronicle join could not use the key, and the table had no `settled_at` index.
  - Fix: the join uses `b.run_id = substr(s.correlation_id, 9)`, and a partial CONCURRENTLY index is added.
- Finding (minor): the model was never told which tables it could read.
  - Fix: the prompt says only tables the read role can see. Permission errors get their own void reason, `permission_denied`.

## Orion review round 1

Orion reviewed PR #4711 with 11 points. Seven are fixed in this PR, one commit each. Three are recorded as deliberate v1 choices.

### Fixed

- (3) Finding bets leaked into turn-bet aggregates. Commit 7377f7f4c5.
  - `store.turn_self_bets()`, `evals/run_turn_surprise_replay_eval.py` and `scripts/analysis/reverie_patch0_measure.py` (both queries) now skip faculty `curiosity.finding`. `live_summary` drops those rows too. A separate `finding_bets` block reports them.
  - Already safe: `orion/prediction/tests/surprisal_golden.py` and `scripts/smoke_reverie_seeds.py` name turn faculties. `orion/self_monitor/collect.py` and `services/orion-thought/app/reverie_seeds.py` were fixed in the first commit.
  - Test: `services/orion-prediction/tests/test_finding_bets_not_in_turn_aggregates.py`. It checks that adding finding rows leaves `live_summary` equal, and that every turn-bet reader carries the exclusion.
  - No published calibration number moved. Live on 2026-12-08: 0 of 58,282 `prediction_turn_self_bet` rows have faculty `curiosity.finding`.
- (4) The prompt showed `bet_stated_p = 0.8` as an example. Commit 7f3e042a15.
  - The example is now a `<P>` placeholder. The prompt asks for an honest chance and says an inflated P that misses is a calibration error.
  - The prompt states the arithmetic. A miss costs -ln(1 - P) nats. Prime wakes at ln 10 (2.30 nats), so only a miss at P >= 0.9 wakes it. A miss at 0.8 is 1.61 nats. The 0.22 in Orion's note is the hit surprisal at 0.8, -ln 0.8. A test checks these numbers.
- (5) The prompt listed no readable tables. Commit 0ab0cc991f.
  - Listing them is cheap, so the void-rate fallback was not needed. Live: 113 tables, about 2,400 characters of names.
  - Hub reads them with `has_table_privilege('orion_readonly', ...)` over `pg_class`. It caches the list for one hour, and a failure is not cached. The self-grading deny set is removed before printing.
- (6) A statement timeout voided as `query_error`. Commit c3e624bc80. `QueryCanceled` still voids, now with its own `void_reason` `timeout`.
- (8) `_schedule_finding_bet` returned silently with no pool. Commit ecabe2b4ba. It now logs `finding_bet_skipped_no_pool run_id=...` and counts it. Hub `/health` shows `curiosity_finding_bets: {scheduled, skipped_no_pool}`.
- (10) The earlier-bets list showed each stated chance, which anchors the next one. Commit 41b3b62a31.
  - Each line now shows the query, the expected value, and held, missed or void. A test asserts no percentage appears.
  - New pure helper in `orion/curiosity/finding_bet.py`: `one_per_observable_thread_day`, with `independence_key` and `normalize_observable`. It keeps at most one bet per (normalized query, thread, UTC day). The thread is `curiosity_finding_register.nearest_ref`, or the run itself when it has none.
  - Two consumers use it. The kickoff list shows a re-bet once. The prediction summary computes the finding hit rate and Brier score on the independent set; `n_graded_all` keeps the raw count.
- (11) Chronicle events for void bets. Commit 4f0d925260.
  - Nothing read a void finding-bet event. The adapter and the durable-runs reader now skip void rows. Void rates by reason stay in prediction `/health` (`turn_self_bets.finding_bets.counts`).
  - Graded events carry `correlation_id = 'finding:<run_id>'`.

### Recorded as deliberate v1 choices

- (1)/(2) The deny set is by table, not by row and time.
  - The design says "rows written by the curiosity or intention lane after placement". The static table set is stricter for the listed tables: it voids a bet even when nothing was written in the window. It is equal for every other table.
  - The scope is the bet author's own lanes (curiosity, intention/project), plus the act ledger, the bet tables, and turn records.
  - Other organs' tables (`want_ledger`, `episode_memory`, `vision_events`, ...) are legal observables. That is deliberate.
- (7) One bet per run, by construction. `:TurnOutcome` has one set of `bet_*` properties, so a second finding has no clause slot. This is a known limit, not silent loss: the run's one clause is placed or recorded as `no_bet`.
- (9) The observable is one SELECT in v1, deliberately, for safety. Substrate-node, health-route and test observables are deferred.

## Restart required

After merge, from the clean primary `main` checkout. Post-pull auto-apply runs the two migrations (`curiosity_finding_bet` first, because Hub needs it):

```bash
scripts/safe_docker_build.sh orion-hub up -d
scripts/safe_docker_build.sh orion-prediction up -d
scripts/safe_docker_build.sh orion-durable-runs up -d
scripts/safe_docker_build.sh orion-thought up -d
```

(The `orion-thought` restart is for the reverie seed filter. durable-runs also hosts the self-monitor collector.)

## Risks / concerns

- Severity: major (mitigated). Concern: the grader logs in as the service's superuser and drops to `orion_readonly` with `SET LOCAL ROLE`, which is not a hard boundary. Mitigation: the layers above, live-checked. Follow-up: issue #4709 (a real `orion_readonly` login reachable from the container).
- Severity: minor. Concern: `chat_history_log` holds Juniper's messages and Orion's replies in the same rows, so a bet on Orion's own reply count is not voided. Mitigation: named in the deny set's comment. Row-level provenance would be the fix.
- Severity: minor. Concern: a user-defined plpgsql or SQL function that reads a lane table hides it from the plan. Mitigation: the `orion_readonly` grants bound what can be read. Issue #4709 tightens this further.
- Severity: minor. Concern: the bets-arc owner has not confirmed reuse of `prediction_turn_self_bet`. Mitigation: rows are separable by faculty. Every existing reader was checked: `live_summary`, `turn_surprise`, `turn_size_history`, and the turn settler ignore the faculty. Self-monitor and reverie are handled explicitly.
- Severity: minor. Concern: "earlier bets on this thread" is the smallest honest version. It covers the continued run plus runs with the same `nearest_ref`, else the most recent bets, and only on the investigation kickoff. The self-inquiry kickoff does not show them yet.
- Severity: info. Concern: swing B is BLOCKED (no prompt-side logprobs route). Nothing about B was built.
- Issues opened: issue #4709. Issues closed: none.

## PR link

Added by the orchestrator.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
