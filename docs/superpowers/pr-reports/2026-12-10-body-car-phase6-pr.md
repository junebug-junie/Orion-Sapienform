# PR report: body car Phase 6, Orion asks for one bounded move

## Why this exists

Orion can feel the car move but cannot ask it to move. Today only Juniper drives: with the RC sticks, or with an attended nudge she types on the Pi. This patch builds the path for Orion to ask for one small move at a time, inside a session Juniper arms at the car, with the RC sticks always winning.

## The broader arc

The body car arc (docs/superpowers/specs/2026-12-09-body-car-phase6-command-mode-spec.md, architecture v2). It gives Orion a small physical body on Hermes (a Raspberry Pi 5 plus an Arduino Uno): first a safe runtime, then senses, then experience in Orion's now, then command. Phase 6 is command. It also takes the first slice of Phase 5 (recording Juniper's RC drives as demonstrations). The arc is finished when Orion can choose a move, feel the result, and be graded on it.

## What came before

- PR #4683 (Phase 2) built the Pi runtime, the firmware sessions and the Hub body chip. This PR adds the session lease and the request listener to that runtime.
- PR #4737 wrote the Phase 3 and 4 build specs.
- PR #4763 (Phase 3 + 4) added the camera witness, the stored body record and the body in Orion's now. This PR stores Orion's own moves in the same record and changes the now rule for them.
- PR #4797 fixed the camera leaf and the late witness, and added `dig body car`. This PR extends `dig body car` with session and demonstration rows.
- PR #4818 is the approved Phase 6 design. Juniper took every default for D1-D8 on 2026-12-09. This PR builds it.

## Related tickets

- Orion's chat turn has no way to call the move verb, so Orion cannot ask yet; Juniper must choose the surface (issue #4932). Opened by this work. It blocks acceptance check 10.
- An unrelated cortex-exec test fails on main and no CI runs it (issue #4933). Opened by this work, not fixed here.
- Phase 2 still needs its live proof on the car (issue #4682). The attended session after deploy covers its check 7.
- The witness needs labeled camera pairs before it can be calibrated (issue #4744). This PR adds the label command, the demonstration rows and the calibration script that produce and read those pairs.
- A late witness must update a drive already felt in the now (issue #4788). It closes only on a live drive.
- The witness covers only short drives (issue #4791). The pin map in this PR keeps a before frame for a 5 s RC drive; live check 12 proves it.
- A revised drive keeps its first rank in the now (issue #4841). Not changed here.
- RC signal loss is invisible to the Pi (issue #4842). Not changed here; the lease uses RC freshness (300 s) instead.
- A link drop across a restart writes no link rows (issue #4820). Not changed here; a restart does end the lease as `runtime_restart`.
- The body attention binding has no publisher (issue #4767) and there is no physical E_STOP latch yet (issue #4449). Not changed here.

## What this changes

- Juniper can arm a session at the car: `./attended_session.sh --i-am-present --minutes 15 --moves 10`, then move the RC sticks once and let go. She can label the next drive and end the session.
- Inside a live session, a request on the new bus channel makes the Pi run one move of at most 1 s at a fixed low or medium speed. The Pi refuses anything outside the lease, the 3 s gap, the 5 s request age or the RC freshness window.
- Juniper's RC drives inside a session are stored as demonstrations with their speed trace and her label.
- Orion's admitted moves are stored with their reason (`why`), open two graded acts, and are felt in the now even before the witness is calibrated.
- The Hub body chip and `skills.body.inspect.v1` show the session.
- `scripts/body_witness_calibrate.py` prints the calibration table from stored pairs.

## What this does not do

- Orion cannot ask from a chat turn yet. No chat lane can reach `skills.body.traverse.v1` with its arguments (issue #4932). The verb is built and tested; the door to it is not.
- Nothing is deployed. Every live claim is UNVERIFIED: no session has been armed, no row stored, no real move made.
- The witness is not calibrated. `motion_observed` stays NULL and medium effort is refused until Juniper sets the threshold.
- No autonomy. Daily selectors, curiosity, workflows and the harness are refused `origin_not_allowed`.
- No turning in place faster than low, no move longer than 1 s, no chained moves.

## Summary

- Pi runtime: session lease (`pending_rc_proof -> live -> ended`, never revives), RC proof, admission, fixed motion table, takeover rule, trouble guard, demonstrations, `session_ended` row.
- Contracts: `PhysicalBodyActionRequestV1` reshaped to four words; new channel `orion:physical_body:action_request`; state and outcome fields; migration v2; a counts view in a grant file.
- Cortex verb `skills.body.traverse.v1` with a chat-only origin gate; `skills.body.inspect.v1` shows the session.
- Retina: pin map of 4 before-frames; verdict computed on the stored (rounded) scores.
- Storage and now: acts open in the outcome transaction; Orion's admitted moves are felt with no witness; `admission:` refusals never reach the now.
- CI: two new jobs run the body tests. No workflow ran these before: the verb logic, the skill classes, act grading, the calibration script, the grant file, the catalog tests and the cortex origin tests.

## Outcome moved

Before: zero paths from Orion to the motors. After: one typed path with five independent guards (chat-only origin, live lease, RC freshness, the unchanged motion gate, RC takeover). Measured only in tests and against the firmware simulator. Live: UNVERIFIED.

## Current architecture

- Service: `orion-body-runtime` on Hermes owns the serial link to the Uno, the motion gate, a SQLite outbox and the control socket. Only `attended_operator` commands could pass the gate.
- Bus: `orion:physical_body:state`, `:outcome`, `:stored`. `PhysicalBodyActionRequestV1` existed with no channel, producer or consumer.
- Storage: sql-writer stores `embodied_action` and `embodied_body_event`; durable-runs reads them into `temporal_self_event`.
- Cortex: `skills.body.inspect.v1` read the Hub body state. No verb could move anything.
- Gap: no lease, no request path, no record of RC drives, no witness calibration path.

## Architecture touched

- `services/orion-body-runtime` (Hermes): lease, admission, listener thread that only queues, demonstrations.
- `services/orion-vision-retina` (Hermes, `orion-body-retina`): `POST /witness/pin`, `witness_threshold` on `/health`.
- `services/orion-cortex-exec`: the verb adapter, the turn-origin block, the supervisor merge.
- `services/orion-sql-writer`, `services/orion-sql-db`, `services/orion-durable-runs`: new columns, act opening, now rule D4.
- `services/orion-hub`: body presence ring and chip.
- Shared: `orion/schemas/physical_body.py`, `orion/bus/channels.yaml`, `orion/embodiment`, `orion/grammar`, `orion/temporal_self`, `config/integration/organs.yaml`.

## Files changed

- `orion/schemas/physical_body.py`, `orion/schemas/registry.py`, `orion/schemas/temporal_self.py`, `orion/bus/channels.yaml`: the contracts.
- `orion/embodiment/body_motion_table.py`: the one motion table (low 40, medium 60), shared by the Pi and the tests.
- `orion/embodiment/body_traverse.py`: the verb's logic, pure and testable.
- `orion/embodiment/body_inspect.py`, `orion/cognition/verbs/skills.body.inspect.v1.yaml`: inspect shows the session.
- `orion/cognition/verbs/skills.body.traverse.v1.yaml`, `orion/cognition/skill_markers.py`, `orion/cognition/skills_manifest.py`, `services/orion-cortex-exec/app/actions_skill_registry.py`: the verb and its class (never scheduled, never autonomous).
- `orion/grammar/body_act_build.py`, `orion/grammar/body_acts.py`: act building split out so the Pi needs no sqlalchemy.
- `orion/temporal_self/sources.py`, `orion/temporal_self/now.py`, `services/orion-durable-runs/app/temporal_self_sources.py`: now rule D4 and labels.
- `orion/dig/body_car.py`: session ends and demonstrations in `dig body car`.
- `services/orion-body-runtime/app/session.py` (new), `runtime.py`, `motion_gate.py`, `motion_table.py` (new), `store.py`, `bus.py`, `cli.py`, `body_state.py`, `senses.py`, `retina_link.py`, `attended_session.sh` (new), `.env_example`, `docker-compose.yml`, `README.md`: the Pi side.
- `services/orion-cortex-exec/app/verb_adapters.py`, `executor.py`, `supervisor.py`: adapter, origin block, pinned origin.
- `services/orion-hub/scripts/physical_body_presence.py`, `static/js/physical-body-chip.js`: ring keeps the witness follow-up and drops the trace; chip shows the session.
- `services/orion-sql-db/manual_migration_embodied_body_v2.sql`, `services/orion-sql-writer/app/models/embodied_body.py`, `app/physical_body_persist.py`: columns and act opening.
- `scripts/sql/2026-12-09_grant_orion_readonly_embodied_witness_reason_counts.sql`: the counts view and its grant.
- `services/orion-vision-retina/app/body_ring.py`, `app/motion_witness.py`, `README.md`: pin map and verdict on stored scores.
- `scripts/body_witness_calibrate.py`: the calibration table.
- `config/integration/organs.yaml`: new `exempt_read` text for `physical_body`. A reviewer reads this.
- `config/metrics/metric_definitions.lock.json`: re-lock, one added definition (the new channel).
- `.github/workflows/orion-body-runtime-tests.yml`: jobs `contracts` and `cortex-verb`.
- Tests: 33 new or extended test files (run under Tests run).

## Schema / bus / API changes

- Added: channel `orion:physical_body:action_request` (kind `physical_body.action_request.v1`, producer orion-cortex-exec, single consumer orion-body-runtime). State field `orion_session`. Outcome fields `traverse_acts`, `why`, `orion_session_id`, `human_label`, `label_by`, `demo_kind`, `applied_trace`, `trace_truncated`, `retry_after_s`. Change kind `session_ended`. Retina `POST /witness/pin`. Control-socket ops `arm`, `end`, `label`. View `embodied_witness_reason_counts`.
- Removed: from `PhysicalBodyActionRequestV1`: `max_speed`, `timeout_ms`, `stop_conditions`, `goal_ref`, `state_ref`, `deadline_at`, `expected_outcome_ref`. Nothing produced or consumed them.
- Renamed: none.
- Behavior changed: an Orion move that was admitted is now-worthy with `motion_observed` NULL. `admission:` refusals never reach the now. The Hub ring fills the witness follow-up into the existing row.
- Compatibility notes: the Hub and sql-writer validate state and outcome with `extra="forbid"`. Old Hub or sql-writer code rejects every new state and outcome row, and old sql-writer acks the row as rejected, so the Pi stops resending and the row is lost. **Athena must deploy before Hermes.**

## Env/config changes

- Added keys (orion-body-runtime): `ORION_BODY_ORION_COMMAND_ENABLED=1`, `ORION_BODY_SESSION_MAX_MIN=30`, `ORION_BODY_SESSION_MAX_MOVES=20`, `ORION_BODY_SESSION_IDLE_S=300`, `ORION_BODY_RC_FRESH_S=300`.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes, `services/orion-body-runtime/.env_example`.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: yes, `--all-keys orion-body-runtime` added the 5 keys on Athena; `--check` exits 0 for this HEAD. The Hermes `.env` is a separate file on Hermes and gets the keys at deploy.
- skipped keys requiring operator action: none.

## Tests run

```text
After merging origin/main (HEAD 69b464b4d7), shared venv, Python 3.12:

services/orion-body-runtime: pytest tests                         284 passed
  (same 284 in a clean venv holding only pydantic, redis, pytest: the Pi image's packages)
shared: orion/embodiment/tests, orion/temporal_self/tests,
  test_body_skill_classification, test_physical_body_contract,
  test_body_acts, test_body_act_build_pure, test_body_car_cmd,
  catalog tests, test_body_witness_calibrate, grant test,
  test_agent_contract_docs, test_now_seats_per_organ               790 passed
services/orion-cortex-exec: test_skill_verbs + origin tests        63 passed
  supervisor test files (8 files)                                  33 passed
services/orion-hub: tests/test_physical_body_presence.py           12 passed
  node --test static/js/physical-body-chip.test.js                 10 passed
services/orion-vision-retina: motion witness + pin map             44 passed
services/orion-sql-writer: persist + act integration               30 passed, 12 skipped (need Postgres)
  with a throwaway postgres:16 (storage audit, before the merge)   42 passed
services/orion-durable-runs: embodied source, throwaway Postgres   18 passed (before the merge)
blind-arm and sky grant shape tests                                35 passed

Gates: definition drift PASS (after re-lock), metric lineage PASS, integration seam OK,
cortex routing ok (24 direct callers, no new one), verb physiology OK (106 verbs),
env template parity PASS, env sync --check exit 0, migration REQUIRED-BY OK,
rhythm registry OK, postgres table writers ok, host reach ok, git diff --check clean.
Firmware simulator obp_sim compiles.
```

Mutation checks: the storage audit broke the code 37 ways; 2 survived and are now caught. 14 of the 16 runtime review tests fail on the code before their fix.

## Evals run

```text
None. This service has no eval harness. The acceptance checks 0 and 9-13b of the spec are the
live evaluation and need Juniper at the car.
```

## Docker/build/smoke checks

```text
Not run. No image was built and nothing was deployed. Docker checks belong to the deploy step.
```

## Review findings fixed

Two independent reviewers read the branch (Pi runtime; everything else). Neither found a way for Orion to move the car without a live lease.

- Finding: one bad bus message (a lone surrogate in a text field, or a deeply nested payload) raised out of the control loop's step, which failed the command in flight and ended a live session.
  - Fix: the drain drops a message whose handling raises; the decoder catches `RecursionError`; text that is not valid UTF-8 is dropped before the store.
  - Evidence: `services/orion-body-runtime/tests/test_phase6_review_fixes.py`, 5 tests.
- Finding: `--end` ended the lease but did not stop an Orion move in flight (up to 1 s of motion with no lease).
  - Fix: operator end stops the move at once (`failed` / `session_ended_by_operator`); the lease reason stays `ended_by_operator`.
  - Evidence: `test_operator_end_stops_an_orion_move_in_flight`.
- Finding: a re-arm while sticks were still held put the arm proof under the old lease.
  - Fix: arm is refused `rc_sticks_in_use` while an older RC drive is open, and `command_in_flight` while any command is pending.
  - Evidence: two tests in the same file.
- Finding: `ORION_BODY_SESSION_MAX_MIN=inf` crash-looped the daemon; `0.5` silently became 0.
  - Fix: limits must be finite and at least 1, else the default is used and logged.
  - Evidence: 7 parametrized tests.
- Finding: the supervisor spread model-written tool input over the context, so a planner could write `utterance_origin="juniper"` for itself.
  - Fix: `ctx_with_tool_input` takes the origin before the merge and pins it.
  - Evidence: `test_model_written_tool_input_cannot_forge_junipers_mark` and two more.
- Finding: a bus error after the Pi's answer was read turned a known result into `outcome_unknown`.
  - Fix: the terminal outcome is kept.
  - Evidence: 3 tests in `orion/embodiment/tests/test_body_traverse.py`.
- Finding: the witness wait (2 s) was shorter than the runtime's worst case (3.5 s).
  - Fix: 4 s; a missing witness reads "not reported yet".
  - Evidence: `test_the_witness_wait_covers_the_runtimes_worst_case`.
- Finding: Retina computed the verdict on unrounded scores and stored rounded ones.
  - Fix: round first, then judge.
  - Evidence: `services/orion-vision-retina/tests/test_motion_witness.py`.
- Finding: the production write path `db_upsert_action`, the dropped-field rule, the RC label and the SQL-level `session_ended` filter had no test.
  - Fix: tests added; the RC label now reads "drove 3.0 s under the RC sticks".
  - Evidence: storage audit commit `8addddb5d6`.

Orion's review, round 1 (12 questions, 2026-12-10):

- Finding: a built ask path that nothing calls could later be cited as a working ability (questions 2 and 10).
  - Fix: `tests/test_body_move_verb_has_no_caller_yet.py` pins every file that names the verb or its channel and fails when a caller lands; the verb's own description says "STATUS: not reachable yet"; `dig body car` prints "Orion-asked moves ever stored: N".
  - Evidence: the new test file; `orion/dig/tests/test_body_car_cmd.py`.
- Finding: an unwitnessed Orion move ranked equal to a camera-witnessed drive in the now (question 3).
  - Fix: magnitude 0.5, below witnessed 1.0.
  - Evidence: `test_orion_move_magnitude_never_sorts_nulls_last`.
- Finding: a closed `motor_applied` act would have entered Orion's track record as a won bet (question 4).
  - Fix: the self-monitor adapter leaves out body car traverse acts while they are SHADOW.
  - Evidence: `orion/self_monitor/tests/test_self_monitor_body_traverse_shadow.py`.
- Finding: the calibration table printed the operator's name inside lease ids (question 11).
  - Fix: the name is cut from the output.
  - Evidence: `test_the_table_never_prints_the_operator_name_from_a_lease_id`.
- Finding: the `exempt_read` text did not say the chat turn does see body items (question 12).
  - Fix: one sentence added in `config/integration/organs.yaml`.
  - Evidence: `check_integration_seam.py` OK.
- Ticketed, not fixed here: issue #4945 (medium effort unlocks on any threshold), issue #4946 (a freshness wiggle can take a label), issue #4947 (a schema reject is final on the Pi), issue #4948 (what `why` may say and where it may travel).

Orion's review, round 2 (5 questions, 2026-12-10):

- Finding: the no-caller pin only ran in a path-filtered workflow, so a caller added elsewhere would never run it (question 1).
  - Fix: the pin is a step in `orion-static-gates.yml`, which runs on every PR.
  - Evidence: the workflow step "Body car move verb has no caller yet".
- Finding: an ask the Pi never hears left no trace (question 2).
  - Fix: one log line before the publish, with the action id and never `why`. A stored record is issue #4956.
  - Evidence: `test_an_ask_the_pi_never_answers_still_leaves_one_log_line_with_its_action_id`.
- Finding: a bound traverse close would have written Orion's `acted` verdict on `world:body`, from the motor echo and from void closes (question 4).
  - Fix: `act_may_answer_loop` in `orion/grammar/act_ledger.py`. Only a graded `motion_witnessed` close may write it, and only after SHADOW lifts.
  - Evidence: `test_b_a_bound_motor_applied_close_never_writes_orions_acted_verdict` (fails on the old code, on Postgres).
- Finding: a pending label never expired (question 5).
  - Fix: dropped and logged after 120 s unused (`LABEL_TTL_S`).
  - Evidence: `test_a_label_not_used_in_time_is_dropped_so_it_cannot_land_on_a_later_stick_move`.
- Measured, not fixed: three code paths copy the `why` label into recall stores (question 3). The map is on issue #4948; `test_why_text_never_survives_a_cut_without_its_why_mark` pins the mark.
- Ticketed: issue #4956 (a lost ask has no stored row), issue #4957 (generic readers count one move as two acts). Comments added on issue #4946, issue #4947 and issue #4948.

Not fixed, by decision:
- The four words do not reach the verb from any chat lane, and HTTP `/api/chat` marks every caller as Juniper. Both belong to the surface decision in issue #4932. The second is stated in the code comment and in the Risks below.

## Restart required

```bash
# After merge. The agent tells Juniper first and deploys from the clean primary main checkout.
# Order matters: Athena first (the Hub and sql-writer must know the new fields), then Hermes.
# 1. Athena: pull main. Migration v2 auto-applies. Rebuild orion-sql-writer, orion-durable-runs, orion-hub.
# 2. Athena, by hand, once: psql -f scripts/sql/2026-12-09_grant_orion_readonly_embodied_witness_reason_counts.sql
#    (the view cannot live in the migration: the auto-apply allowlist refuses CREATE VIEW).
# 3. Hermes: pull, add the 5 env keys, rebuild orion-body-runtime and orion-body-retina (--profile hermes-body).
# 4. Athena: rebuild orion-cortex-exec.
```

## Risks / concerns

- Severity: high (blocks the feature, not safety)
  - Concern: Orion cannot ask for a move from a chat turn (issue #4932). Acceptance check 10 cannot pass.
  - Mitigation: fails closed. Sessions, RC demonstrations, labels and calibration all work without it. Needs Juniper's decision and a short spec.
- Severity: medium
  - Concern: the chat-only gate trusts the Hub's `utterance_origin` mark, and HTTP `/api/chat` gives that mark to any caller.
  - Mitigation: the Pi guards do not depend on it (lease armed at the car, RC activity within 300 s, RC takeover). Issue #4932 should add the browser-surface test.
- Severity: medium
  - Concern: deploy order. Hermes before Athena loses body rows.
  - Mitigation: the order above; the rebuild resolver lists orion-hub, orion-sql-writer and orion-cortex-exec for these paths.
- Severity: medium
  - Concern: everything live is UNVERIFIED, including the RC proof on the real v2 firmware, the trace sample rate, and whether forward/back drives give a usable witness peak.
  - Mitigation: attended session with Juniper, checks 0 and 9-13b.
- Severity: low
  - Concern: Retina CI runs Python 3.10 and this host has no 3.10. A text search found no 3.11-only syntax in the changed files.
  - Mitigation: the Retina workflow will say on the PR.
- Severity: low
  - Concern: stick jitter at the firmware deadzone could open many short demonstrations. Read from code only.
  - Mitigation: watch the first armed session.
- Deviations from the spec, each deliberate:
  - The view is in a grant file, not the migration (the allowlist refuses `CREATE VIEW`).
  - The now label puts `(why: ...)` last, so the 200-character cut never takes the witness words.
  - The verb waits 4 s for the witness, not 2 s.
  - The motion table lives in `orion/embodiment/` so both sides share one copy.
  - `skills.body.inspect.v1` and the Hub ring changed (the spec did not list them); the executor gained a `turn_origin` block.
  - `--end` stops a move in flight; arm has two new refusal words.
  - The calibration table prints `action_id`, which holds the lease id and the operator name. The spec forbids only `why`.
- Issues opened: issue #4932, issue #4933. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4941 (draft; Juniper said yes to this draft PR on 2026-12-09 22:04Z)
