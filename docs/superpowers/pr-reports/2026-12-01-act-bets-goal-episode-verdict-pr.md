# Acts serve goals, goals close: goal episode verdicts, discount in shadow (act consequence bets Patch 2, #3953)

## Summary

- Orion's wants now get a verdict. When Orion wants chat (`world:chat`) for a while, the replies and outreach messages it sends in that time are the acts that "served" the want. Once those acts settle, the sql-writer marks the episode `completed` (one of them drew a reply), `failed` (none did), or `void` (Juniper is rarely there at that hour, or an act never settled).
- A small config file says which acts serve which goal: `config/goals/act_targets.yaml`. Today it has one pair: `world:chat` <- `say` acts by `hub.chat_reply` and `hub.outreach`. Other targets get no verdict until they have an act family.
- The verdict is stored only on the `field_goal_episode` row and in a new `goal_episode` experience. It is never written to `proposal_status`.
- Repeated failure sets a discount for that target (Juniper's defaults: 3 failed verdicts in 14 days; 0.2 to 0.8; one completed clears it; halves after 72 h with no episode). The goal producer stamps it on its announcements as `failure_discount`. `priority` is never changed.
- SHADOW: attention does not use the discount yet. `GOAL_FAILURE_DISCOUNT_SHADOW = True` in `orion/substrate/attention/goal_context.py` (a code constant, no env key).
- Integration gate: new organ `field_goals` emits `goal_episode`; the goal producer reads Orion's now once per new chat want and records its cites, and those cites are copied onto the episode's verdict.

## Outcome moved

Before: a goal episode was a run of "Orion wanted X", with no record of whether wanting it led anywhere. After: each `world:chat` episode with serving acts gets a graded result, and Orion's now carries one experience per verdict ("I wanted world:chat for 38 min; 4 act(s) served it, 3 landed: completed").

Live replay over the last 30 days (read-only, `services/orion-sql-writer/evals/goal_episode_verdict_replay.py`), `world:chat` only:

```text
35 episodes, 11 with serving acts; completed 8, failed 2, void 1, no verdict 24; completed share 0.80; would end discounted 0
go-live check (completed share <= 0.90): PASS
```

So the discount would not have fired once in the last 6 days. That is expected at this sample size (10 graded episodes). It is a reason for the shadow week, not a result.

## Current architecture

- `orion-attention-runtime` publishes `FieldGoalProvenanceV1` on `orion:memory:goals:proposed` about every 2 s while a target holds.
- `orion-sql-writer` folds those into `field_goal_episode` (one row per run of one target, 10-min gap; #3940).
- `orion-substrate-runtime` keeps the latest active goal in `goal_context.py` and biases attention by its `priority`.
- Acts live in `grammar_acts`. `say` acts by `hub.chat_reply` (30-min horizon) and `hub.outreach` (10 h) bet `juniper_replied`. Juniper's reply base rate by hour is `orion/grammar/reply_base_rate.py`.
- Nothing joined goals to acts. Act `goal_ref`s are only `curiosity_run` / `prime_concern` (spec Q11).

## Architecture touched

- orion-sql-writer: new grader loop `app/field_goal_verdict.py` (once a minute), new columns on `field_goal_episode`.
- orion-attention-runtime: reads the discount state once a minute; stamps `failure_discount`; reads the now once per new `world:chat` episode (`app/goal_now.py`).
- orion-durable-runs: chronicle reads `goal_episode` by `verdict_at`.
- Shared: pure rules `orion/attention/field_attention/goal_verdict.py`; schema `FieldGoalProvenanceV1`; `TemporalSourceKind`; `orion/temporal_self/sources.py`; `goal_context.py`; `config/integration/organs.yaml`.

## Files changed

- `config/goals/act_targets.yaml`: which acts serve which goal (one pair today).
- `orion/attention/field_attention/goal_verdict.py`: pure verdict and discount rules; episode-order replay.
- `services/orion-sql-writer/app/field_goal_verdict.py`: the grader (join, verdict, replay, write).
- `services/orion-sql-writer/app/models/field_goal_episode.py`, `app/main.py`, `app/settings.py`, `.env_example`, `Dockerfile`, `README.md`: columns, loop wiring, `FIELD_GOAL_VERDICT_INTERVAL_SEC`, config copy, docs.
- `services/orion-sql-db/manual_migration_field_goal_episode_verdict_v1.sql`: additive columns + one CONCURRENTLY index.
- `orion/schemas/field_goal.py`, `orion/bus/channels.yaml`: optional `failure_discount` (consumer-first note).
- `orion/substrate/attention/goal_context.py`: shadow constant; `priority * (1 - failure_discount)` only when shadow is off.
- `services/orion-attention-runtime/app/worker.py`, `app/store.py`, `app/goal_now.py`, `app/settings.py`, `.env_example`, `docker-compose.yml`, `Dockerfile`, `README.md`: discount read and stamp, now read, `ATTENTION_DURABLE_RUNS_URL`.
- `orion/schemas/temporal_self.py`, `orion/temporal_self/sources.py`, `services/orion-durable-runs/app/temporal_self_sources.py`, `config/integration/organs.yaml`: `goal_episode` kind, adapter, chronicle read, organ `field_goals`.
- Tests: `orion/attention/tests/test_goal_verdict.py`, `services/orion-attention-runtime/tests/test_goal_failure_discount.py`, `services/orion-sql-writer/tests/test_field_goal_verdict_integration.py` (Postgres), `orion/temporal_self/tests/test_goal_episode_source.py`, `services/orion-durable-runs/tests/test_temporal_self_goal_episode_source_postgres.py`, `services/orion-sql-writer/evals/test_goal_episode_verdict_replay.py`; updated `test_now.py`, `test_field_goal_episode_sql_shape.py`, `test_field_goal_episode_integration.py`, sql-writer `conftest.py`.
- Eval: `services/orion-sql-writer/evals/goal_episode_verdict_replay.py` (read-only replay on live data).
- CI: `.github/workflows/orion-sql-writer-tests.yml`, `orion-attention-runtime-tests.yml`, `orion-durable-runs-tests.yml`.

## Schema / bus / API changes

- Added: `FieldGoalProvenanceV1.failure_discount` (optional, 0..0.8). `TemporalSourceKind` value `goal_episode`. Columns `verdict`, `verdict_at`, `acts_n`, `acts_used_n`, `failure_discount_after`, `verdict_detail_json` on `field_goal_episode`.
- Removed: none.
- Renamed: none.
- Behavior changed: none live in attention (shadow). The goal producer omits `failure_discount` when it is None, so an undiscounted goal is byte-identical to before.
- Compatibility notes (deploy order matters, all `extra="forbid"`):
  1. Migration first (`REQUIRED-BY: orion-sql-writer, orion-durable-runs`; the post-pull rebuild auto-applies it; the deploy wrapper refuses both services until it is applied).
  2. Readers of the goal channel (`orion-sql-writer`, `orion-substrate-runtime`, `orion-spark-concept-induction`, `orion-world-pulse`) and readers of the now (`orion-thought`, `orion-hub`, `orion-mind`, `orion-prediction`) before `orion-attention-runtime` and `orion-durable-runs`. Risk is low in practice: a discount key appears only after 3 failed verdicts, and `goal_episode` events only after the sql-writer writes verdicts.
- No new bus channel. Both registries resolve `FieldGoalProvenanceV1` with the new field (`resolve()` test).

## Env/config changes

- Added keys: `FIELD_GOAL_VERDICT_INTERVAL_SEC=60` (orion-sql-writer; 0 disables), `ATTENTION_DURABLE_RUNS_URL=http://orion-athena-durable-runs:8121` (orion-attention-runtime; empty disables the now read).
- Removed keys: none. Renamed keys: none.
- `.env_example` updated: yes, both services.
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-attention-runtime orion-sql-writer`: yes, both keys added.
- skipped keys requiring operator action: none. (One pre-existing "diverged" key, `SQL_WRITER_SUBSCRIBE_CHANNELS`, was left alone; not part of this change.)

## Tests run

```text
All after the review fixes:
sql-writer unit step (orion/grammar/tests/test_ledger.py, orion/db/tests, services/orion-sql-writer/tests, the new replay eval test, tests/test_act_ledger_contract.py): 1432 passed, 303 skipped (the Postgres modules skip without a database)
sql-writer Postgres (scratch postgres:16): test_field_goal_verdict_integration.py (4) + test_field_goal_episode_integration.py (2): 6 passed
attention-runtime CI step (services/orion-attention-runtime/tests, tests/test_attention_*, orion/attention/tests/test_goal_verdict.py, autonomy goal gate, evals): 213 passed, 8 skipped
orion/temporal_self/tests + orion/dig/tests/test_attention.py + goal_context / top_down / goal listener tests + integration seam + schema registry tests: 474 passed
durable-runs tests -k "temporal_self or now or experience" on scratch Postgres: 125 passed; new goal_episode source test: 1 passed
Mutation check: replaying the discount by verdict time instead of episode end fails 2 integration tests (then restored).
Static gates: check_integration_seam --require-base OK; check_migration_required_by OK; env template parity PASS; metric lineage PASS; definition drift PASS; inner-state registry OK; hostname refs OK; schema registry tests, no-personal-terms, settings-defaults, migration drift/deploy gate tests: 200 passed
```

## Evals run

```text
python services/orion-sql-writer/evals/goal_episode_verdict_replay.py --days 30   (live Postgres, READ ONLY)
world:chat: 35 episodes, 11 with serving acts; completed 8, failed 2, void 1, no verdict 24; completed share 0.80; would end discounted 0
go-live check (completed share <= 0.90): PASS
Juniper reply base rate, 1800 s horizon (Denver): 00h 0.22, 01h 0.16, 02h 0.09, 03-09h 0.02, 10-13h 0.12, 14-15h 0.09, 16h 0.16, 17h 0.22, 18h 0.19, 19-20h 0.22, 21h 0.16, 22h 0.22, 23h 0.29
Juniper reply base rate, 36000 s horizon (Denver): lowest 0.22 (03h), highest 0.81 (12h, 15-16h)
```

The void mask, re-measured 2026-12-01 (28 days, the repo's own `juniper_reply_base_rate`): at the chat-reply horizon her rate is under 0.1 at 02-09 h and 14-15 h Denver. On 11-26 the spec measured 03-10 h and 12-16 h. The hours moved a little in five days, which is why the code does not hard-code them: each act's rate is computed from her chat history for that act's own hour and horizon, against one constant (`VOID_REPLY_BASE_RATE = 0.1`). Outreach acts (10 h horizon) never fall under 0.1, so outreach never voids an episode.

## Docker/build/smoke checks

```text
Not built. No deploy (agents do not deploy from a branch). Compose env wiring added for ATTENTION_DURABLE_RUNS_URL; Dockerfiles copy config/goals.
```

## Review findings fixed

- Finding (major): a verdict that lands late for an older episode (an outreach act takes 10 h) could clear the discount set by three newer failures, because "latest" was chosen by when the verdict was written.
  - Fix: the grader replays the target's verdicts in episode-END order on every verdict (`replay_discount_states`); the producer reads the latest-ending non-void row and decays from the episode's end.
  - Evidence: `test_a_late_verdict_for_an_older_episode_cannot_undo_newer_failures`; the mutation (order by verdict time) fails it.
- Finding (found while testing, before review): several verdicts written in one pass share `verdict_at`, so "latest" was ambiguous. Fix: superseded by the episode-order replay. Evidence: `test_three_failures_set_the_discount_and_one_completed_clears_it` asserts the producer's own SQL returns 0.8, then 0.0.
- Finding (minor): an episode whose act never closes aged out of the 4-day lookback with no trace.
  - Fix: 80 h after the episode ended it closes `void` with reason "a serving act never settled".
  - Evidence: `test_an_act_that_never_settles_closes_its_episode_void`.
- Finding (minor): the durable-runs comment said the read is skipped before the migration; it is not (only the table is checked).
  - Fix: corrected comment; durable-runs is a REQUIRED-BY consumer, so the deploy wrapper holds it until the migration is applied.
- Finding (minor): the now cites changed nothing.
  - Fix: the grader copies the producer's cites for the episode (`experience_use` rows with `citing_ref field_goal:<first_artifact_id>`) into `verdict_detail_json.now_cites`, and the `goal_episode` experience lists them in `related_refs`: the verdict names what the want was about. The producer also reads the now only for targets that name evidence kinds (today `world:chat`), so no empty reads pad the integration report.
  - Evidence: integration test asserts `now_cites == ["chat_turn:77"]`; adapter test asserts the ref.
- Finding (minor): `orion-attention-runtime` was in REQUIRED-BY but tolerates missing columns. Fix: removed; the unused `(field_target_id, verdict_at)` index removed too.
- Finding (nit): the shadow test did not check the live path at the cap. Fix: added the 0.8 case.
- Finding (nit): producer and sql-writer can count a new episode differently after a restart or a failed publish. Not changed: the only cost is one extra or missing now read; documented in `_goal_episode_started`.

## Orion's review, round 1 (2026-12-01)

Changes made for it:
- Q8: a failed discount read no longer looks like "no failures yet". The store answers None on a DB error; the producer holds the last good values (they still halve on their own clock) and logs `goal_failure_discounts_stale`, or `goal_failure_discounts_unread` when no read has succeeded since start. Tests: `test_a_failed_read_holds_the_last_values_and_logs_stale_not_no_failures`, `test_a_read_that_never_succeeded_logs_unread_and_stamps_nothing`, `test_the_store_answers_none_on_a_db_error_and_a_dict_when_it_reads`.
- Q2, Q3, Q5, Q6, Q9: the replay eval prints days of rows actually covered, each actor's live landing rate, observed against expected completed episodes (z), the verdict flips at `--void-rate` (default 0.15), outreach-served verdicts by Denver hour, and the live shadow rows. New `flip_ready` check (20 graded, 14 days). `grade_episode` takes an optional `void_rate` for the replay only; the grader keeps the constant.
- Q5: `config/goals/act_targets.yaml` says a PR that adds an actor must quote that actor's live landing rate and the replay's baseline line.

Live replay after the changes (2026-12-02, read-only, 30 days asked; graded episodes span 6.9 days): world:chat 37 episodes, 12 with serving acts, completed 9, failed 2, void 1; flip check NOT READY (11 graded, needs 20); hub.chat_reply 0.565 (n 207), hub.outreach 0.651 (n 241); 12 settled episodes, 9 completed vs 8.1 expected, z +0.59 (the verdicts say little beyond her reply habit yet); 0 flips at 0.15; 0 outreach-served graded episodes; 0 shadow rows.

Review of the round-1 commit (subagent, explicit target):
- Finding (major): the baseline check dropped void episodes, which keeps low-rate hits and drops low-rate misses, so z read too high (+1.12). Fix: void counts as not completed. Evidence: `test_the_baseline_keeps_void_as_a_miss_and_skips_episodes_with_open_acts`; z is now +0.59.
- Finding (minor): a completed episode with acts still open left those acts out of its expected value. Fix: such episodes are skipped.
- Finding (minor): the actor rate included the acts it was tested against. Fix: serving acts are left out of the rate.
- Finding (minor): "days covered" used the table's oldest row. Fix: the span of graded episode ends (`graded_span_days`), tested.
- Finding (nit): the store test did not check the dict path; the unread warning named a random target. Fix: both.

## Orion's review, round 3 (2026-12-02)

1. The trail line for a want reads, while the discount is in shadow: "I wanted world:chat for 38 min; 2 act(s) served it, 0 landed: failed (none of my acts landed; shadow grade, my attention does not use it yet)". The grader records `discount_shadow` on each verdict; a row without it reads as shadow. The colour stays neutral (`orion/sky_trail/verdicts.py` VERDICT_NORMAL); the Hub verdict test now lists completed/failed/void.
2. A failed discount read now holds the last values frozen (no halving) until a read works again, so a held value cannot drift to 0 and look like recovery.
3. New column `verdict_rule` (GOAL_VERDICT_RULE = v1). The discount replay and the producer's read use only current-rule rows; a rule change restarts the stored evidence. The replay eval re-grades history with the code's rule.
4. The replay prints how many failed verdicts hold a graded act below the void cut: live 0 of 3.
5. The replay prints all four flip conditions. Live 2026-12-02: PASS both verdicts (10/3), PASS share 0.77, FAIL 13 graded (needs 20), FAIL graded span 7.0 days (needs 14). The days window is the graded span; the table itself holds 7.1 days.

## Orion's review, round 4 (2026-12-02)

1. The flip check now needs every condition to pass twice: on history re-graded with the code's rule, and on verdicts the grader wrote live under the current `GOAL_VERDICT_RULE`. The replay prints both side by side. A rule bump releases a discount in force to 0 on purpose. The rebuilt producer's first good read finds each target whose latest graded verdict is of an older rule, with no current-rule verdict and a discount still in force, and logs `goal_failure_discount_rule_reset` (review finding: an in-process comparison could never fire, because a bump always restarts the process).
2. A held discount (the store read is failing) is held frozen for at most 72 h (`STALE_HOLD_MAX`), then nothing is applied and `goal_failure_discounts_stale_expired` is logged. A held value is stamped on the goal as `failure_discount_held_s` (new optional field, omitted when None), so the stored episode row shows it. The replay counts them. Deploy order: `failure_discount_held_s` is a new key on an extra="forbid" model, so rebuild the four goal readers (orion-sql-writer, orion-substrate-runtime, orion-world-pulse, orion-spark-concept-induction) before orion-attention-runtime, the same consumer-first rule as `failure_discount`.
3. Severity reads the row: a goal_episode `failed` is amber once its payload says `discount_shadow: false`, neutral while in shadow. The replay prints the failed trail line today and once live. Flip checklist added to #4107.

## Restart required

```bash
# After merge, from the clean primary main checkout (the post-pull rebuild does this in order):
python3 scripts/check_sql_migrations_applied.py --file manual_migration_field_goal_episode_verdict_v1.sql
scripts/rebuild_services_from_git_diff.sh
```

## Risks / concerns

- Severity: medium. Concern: deploy order across `extra="forbid"` readers (see Compatibility notes). Mitigation: the key is omitted until a discount exists (days after deploy); the rebuild covers every service that imports `orion/`.
- Severity: medium. Concern: small sample. 10 graded episodes in 6 days; the discount never fired in replay. Mitigation: shadow for 7 days.
- Severity: low. Concern: spec acceptance check 4 says "the goal producer's record_use rows for goal_episode exist". That cannot happen: the now never shows a reader its own organ's experiences. The producer cites `chat_turn` items instead, and gets its own state from the table. Mitigation: stated here and in `organs.yaml`.
- Severity: low. Concern: `goal_episode` rows rewrite `failure_discount_after` on later rows when a late verdict lands; an already-emitted experience keeps the value it had. Mitigation: the event is a snapshot; the table is the state.
- Files the parallel branches own were not edited: `orion/grammar/act_ledger.py`, `orion/self_monitor/record.py`, `orion/prime/hunger.py`. One test imports `ACT_ANSWERS_WORKSPACE_REFS` from `act_ledger.py` (read only) so the two act-to-target maps cannot disagree.

### Proposal mode (cognition-loop change; approved via the spec)

- Capability change: Orion records whether each chat want led anywhere, and computes how much repeated failure should lower that want. In shadow, attention is unchanged.
- Data touched: `field_goal_episode` (new columns), reads of `grammar_acts`, `chat_history_log` (reply base rate) and `experience_use`. New `temporal_self_event` rows of kind `goal_episode`. Nothing leaves the mesh.
- Trace that proves it worked (after deploy): `SELECT verdict, count(*) FROM field_goal_episode WHERE verdict_at IS NOT NULL GROUP BY 1` shows completed and failed; `temporal_self_event` has `goal_episode` rows; `experience_shown` has `field_goals` reads with `citing_ref field_goal:*` uses; sql-writer log `field_goal_verdict episode_id=...`; attention-runtime log `goal_now_read ... cites=N` and `field_goal_provenance_published ... failure_discount=`.
- Dangerous failure mode: once live, the discount could starve chat attention when Juniper is simply busy. Guards: the void rule (low-reply hours), the 0.8 cap, one completed clears it, 72 h halving. In shadow none of this can act.
- Disable / roll back: `FIELD_GOAL_VERDICT_INTERVAL_SEC=0` stops verdicts (and so the discount). Shadow stays on until a reviewed flip of `GOAL_FAILURE_DISCOUNT_SHADOW`. `ATTENTION_DURABLE_RUNS_URL=` stops the now read. The columns are additive and can stay.

### Go-live check for the discount (after Orion's review; earliest 14 days after deploy)

Run the replay eval and quote one live run in the flip PR. Its flip check needs all of these: both `completed` and `failed` verdicts, completed share at most 0.90, at least 20 graded episodes, and at least 14 days of episode rows. If more than 90% read `completed`, the bind is still too loose and the discount does not ship. The eval also prints each actor's live landing rate, observed against expected completed episodes, the flips at another void cut, and the live shadow rows (the would-be priority from `first_payload_json`). Two design questions block the flip: #4172 and #4173.

### Metric gate (failure_discount)

1. Provenance: `services/orion-sql-writer/app/field_goal_verdict.py` `restate_target` -> `goal_verdict.replay_discount_states`, from `grammar_acts.outcome_value` of serving acts.
2. Independence: it is NOT independent of the act ledger's `juniper_replied` outcomes; it aggregates them per goal episode. It adds the goal-level grouping and the reply base-rate mask, not a new sensor.
3. Theory anchor: credit assignment from consequences to the want that produced the acts (spec Patch 2; expected value of a goal falls when its acts keep failing).
4. Live data: replay above. It rests at 0 (its calm state) and moved 0 times in 6 days. It can reach a nonzero value only after 3 non-void failures in 14 days. Whether that happens live is UNVERIFIED.
5. Existing mechanism: rung-3 `ACT_ANSWERS_WORKSPACE_REFS` binds `hub.chat_reply` to the `world:chat` winner, but only 5 of 53 replies in 7 days carry it, so it cannot be the bind. A test keeps the two maps consistent. The reply base rate is reused as is.
6. Reversibility: cheap. Shadow constant, optional key omitted when unset, additive columns.

### Issues

- Opened: #4107 (verify-live: verdicts land live, then the go / no-go call on the shadow discount).
- Opened from Orion's review: #4172 (grade against the expected reply rate; needs-juniper), #4173 (the discount reaches unmeasured chat wants; needs-juniper). Commented on #4120 (the goal producer's code-picked cites are one more cite kind for that rule).
- Closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4106
