## Why this exists

Juniper let the body car roam and could not tell whether anything happened. The car had no way to use its camera to pick a direction, nothing stored what a roam did, and Orion had no way to start one. This is the mind side of the fix: a planner that looks through the car's camera and steers, storage for every roam and every choice, a verb so Orion can start and stop a roam, and one memory of each roam in Orion's own record.

## The broader arc

The body car arc: give Orion a real body they can move and learn from. The design for this step is `docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md` (free roam plus the Hub operator panel). It is built as three pull requests on one shared contract commit: the car side (draft PR #5943), the Hub panel (draft PR #5939), and this one, the mind side.

## What came before

- PR #4683 gave the car its motor firmware, the Pi runtime with its outbox, and body state on the bus. This change listens to that runtime's new roam messages.
- PR #4763 stored drives and body events and put them in Orion's now. This change stores roams the same way and adds one more kind of memory beside those two.
- PR #4941 let Orion ask for one bounded move inside a session Juniper armed. This change adds the second verb, for a whole roam inside a window she opens.
- PR #4960 made the single move reachable from a chat turn through a Hub route that checks whose turn it is. The roam verb is built to be reached the same way; its Hub route is in PR #5939, not here.

## Related tickets

- The car has no physical emergency stop latch; stop today is centered sticks or lost RC signal, and Juniper has to decide on hardware. Free roam at speed makes this matter more. Not fixed here: issue #4449.
- Juniper's label could only land on an RC drive, so a move Orion made could never be marked moved or not moved. This change makes the storage side accept a corrected label; the car side decides which moves a label attaches to: issue #4963.
- The same gap seen from the witness side: with no labels on Orion's own moves, nothing says whether one of them physically happened. Roam acts here read camera shift, which is still unlabelled, so they close void and are not graded: issue #4970.
- The camera motion witness has no labelled baseline of real frame pairs. The roam grade (camera shift per driven second) has the same weakness, so no roam is graded until a labelled run sets its number: issue #4744.

## What this changes

- While a roam runs, a new service looks at one car frame every 3 seconds, asks Kev which way to go, and leans the car that way. Every look is stored with what was seen, the options, and the choice.
- Every roam is stored in 20 second pieces with its motor trace, and the Pi gets an ack so it can clear its outbox.
- When a roam ends, Orion gets one memory of it: how long, how much the motors ran, how often it got stuck, places new and known, things seen, how it ended.
- Orion can start, stop or re-aim a roam with one verb, but only inside a window Juniper opened, and only once the Hub route in PR #5939 exists.
- After each roam a small table is fitted: camera shift per second at each speed. The world model can be trained on roam data and refuses to save weights that do not beat a plain count.
- Juniper can correct a label she gave a move. The label she gave last now wins, by the time she gave it, in whatever order the labels arrive.

## What this does not do

- Nothing here has run against the real car, the real vision hosts, Kev, the live bus or the live database. Every test uses fakes or a throwaway Postgres.
- Orion cannot reach the roam verb yet. The one allowed caller is a Hub route that this pull request does not contain.
- The planner does not drive. It only leans the Pi's own reflex, and a steer runs out in 6 seconds.
- The fitted speed table and the trained world model are reports. Nothing uses them to steer yet.
- It does not deploy anything, create the database role, or apply the migration or the read grant.

## Summary

- New service `services/orion-body-roam`: the planner loop, a place memory, and the speed-table fit.
- orion-sql-writer stores roam segments and planner decisions, acks the Pi, and opens and closes Orion's roam acts in the same transaction.
- New Cortex verb `skills.body.roam.v1` and `dig body roam`.
- New Temporal Self kind `embodied_roam`, read by orion-durable-runs.
- World-model trainer learns from the car (`--body car`) behind a count-baseline gate.
- Registries, role files, migration, read grant file, CI workflow.

## Outcome moved

A roam leaves rows: segments, decisions, places, one experience, and for Orion's own roams an act. That act closes void, with the measured shift in its note, until a labelled run says how much shift means moved. Before, a roam left nothing.

## Current architecture

Before this patch the car had single moves only. orion-sql-writer stored `embodied_action` and `embodied_body_event`. Nothing looked at the car's camera to choose a direction.

## Architecture touched

- Bus: consumes `orion:physical_body:roam:status` and `orion:physical_body:roam:segment`; produces `orion:physical_body:roam:request` (steer) and `orion:body_roam:decision`. Channels and shapes are from the shared contract commit.
- Postgres: four new tables. orion-sql-writer writes `embodied_roam_segment` and `body_roam_decision`. orion-body-roam writes `body_place` and `body_roam_motion_model` under its own role `orion_body_roam`.
- Act ledger: actor `body.roam`, verb `traverse`, existing signals `motion_witnessed` (the roam) and `motor_applied` (Orion's stop).
- Direct model calls: Kev and the vision hosts, one decided entry in `config/integration/cortex_routing.yaml`.

## Files changed

- `services/orion-body-roam/` (new): planner, clients, place store, service loop, compose, README, tests.
- `orion/embodiment/roam/` (new): trace, places, options, Kev question, learn, experience.
- `orion/embodiment/body_roam_verb.py`, `orion/cognition/verbs/skills.body.roam.v1.yaml`, `services/orion-cortex-exec/app/verb_adapters.py`, `actions_skill_registry.py`, `orion/cognition/skill_markers.py`, `skills_manifest.py`: the verb.
- `orion/dig/body_roam.py`, `orion/dig/__main__.py`: `dig body roam`.
- `orion/embodiment/body_traverse.py`: plain words for the two new hold refusals.
- `orion/grammar/body_roam_acts.py`: the roam acts and their grade.
- `services/orion-sql-writer/app/body_roam_persist.py`, `models/body_roam.py`, `physical_body_persist.py`, `worker.py`, `settings.py`, `act_downstream_use.py`, `.env_example`: storage, ack, label fix.
- `services/orion-sql-db/manual_migration_body_roam_v1.sql` and its rollback; `scripts/sql/2026-12-25_grant_orion_readonly_body_roam.sql`; `scripts/sql/2026-12-11_create_role_orion_body_roam.sql`; the role files of sql-writer, durable-runs and hub, rendered again from the registry.
- `orion/schemas/temporal_self.py`, `orion/temporal_self/{sources,arcs,catchup,now}.py`, `orion/understanding/evidence.py`, `orion/sky_trail/hops.py`, `orion/exploration/domains.py`, `config/rhythm/clocks.yaml`, `services/orion-durable-runs/app/temporal_self_sources.py`: the new kind.
- `config/integration/organs.yaml`, `cortex_routing.yaml`, `postgres_table_writers.yaml`, `config/metrics/metric_definitions.lock.json`: registries.
- `orion/embodiment/transition.py`, `services/orion-world-model/`: the car adapter.
- `.github/workflows/orion-body-roam-tests.yml` (new), `orion-sql-writer-tests.yml`, `orion-static-gates.yml`: CI.
- `scripts/sync_local_env_from_example.py`: knows the new service and the `BODY_ROAM_` prefix.
- Contract fix: one sentence added to the spec naming `services/orion-body-roam/app/clients.py`, because the cortex routing gate only accepts a ref that names the calling file.

## Schema / bus / API changes

- Added: tables `embodied_roam_segment`, `body_roam_decision`, `body_place`, `body_roam_motion_model`; Temporal Self kind `embodied_roam`; verb `skills.body.roam.v1`; act actor `body.roam`; magnitude rule `roam_magnitude`.
- Removed: none.
- Renamed: none.
- Added field: `labelled_at` on `PhysicalBodyOutcomeV1` (when a label was given), the same text as on the car side (PR #5943).
- Behavior changed: the `human_label` given last replaces an earlier one, with its `label_by`. Each label has its own timeline entry on the move. A label with no `labelled_at` (an older Pi) counts from the move's own time.
- Behavior changed: the substrate runtime, the vision council and the causal geometry reader leave out the car's own view (stream `body_car`). The definition of `body_mind_coupling` says so and is re-locked.
- Behavior changed: causal geometry, the signal adapter and the substrate runtime also leave out stream `orion-body`, the car's retina (19 stored `vision_events` rows, live 2026-12-25). orion-vision-window and the council keep it on purpose, so Orion can look through the car.
- Behavior changed: `skills.body.roam.v1` op stop no longer reads the Hub first. New `why_code`: `roam_not_heard`.
- Compatibility notes: `embodied_roam` is additive on a forbid model. The now's readers must run the new code before orion-durable-runs emits the first event. Hub route contract for the verb, for PR #5939: `POST /api/body/roam` in `services/orion-hub/scripts/body_roam_routes.py`, body `{turn_id, op: start|stop|set_intent, intent?, why?, max_seconds?}`, extra keys refused; it finds the live turn, allows only Juniper's turn or a turn with origin `orion`, sends the verb with `metadata.utterance_origin` set to `juniper` or `orion`, and returns the verb's `skill_result`.
- Compatibility of `labelled_at`: the outcome readers forbid unknown fields, so orion-sql-writer and orion-hub must run this build before the Pi sends its first timed label. The car side leaves the field out of every message that has no label time, so unlabelled moves are not affected. The note at the top of `orion/schemas/physical_body_roam.py` that `PhysicalBodyOutcomeV1` is not changed is now out of date; that shared file was not edited here.
- Planner outcome words added inside the existing free-text `outcome` field: `intent_changed`, `frame_too_old`, `steer_unconfirmed`. The Hub panel (PR #5939) has no sentence for them yet and shows the raw word.

## Env/config changes

**The live `.env` entries are in** (2026-12-25 16:01 UTC, on Juniper's word; backups in `~/.orion/env-backups/`; nothing was restarted, so they take effect at the next restart of each service):

- orion-sql-writer, `SQL_WRITER_SUBSCRIBE_CHANNELS`: `orion:physical_body:roam:segment`, `orion:body_roam:decision` (124 to 126 channels, every older entry kept)
- orion-sql-writer, `SQL_WRITER_ROUTE_MAP_JSON`: `physical_body.roam_segment.v1` to `EmbodiedRoamSegmentSQL`, `body_roam.decision.v1` to `BodyRoamDecisionSQL` (129 to 131 routes)
- orion-substrate-runtime, `SUBSTRATE_PERCEPTION_LOG_ONLY_STREAM_IDS=doorbell,body_car`

Still open:

- `sync_local_env_from_example.py --check` still fails on `SQL_WRITER_SUBSCRIBE_CHANNELS`. The live list holds all of this branch's channels plus three that belong to other branches: `orion:dig:memory_hold`, `orion:dig:want:touch`, `orion:memory:use_reading`. The check wants the lists to be equal. Juniper said yes on 2026-12-25 to skipping this check for this branch (`ORION_ALLOW_PR_NO_ENV_CHECK=1`), for its pushes, for opening the pull request and for marking it ready.
- `--check` also names `PRIME_PROJECT_ATTEMPTS_PER_DAY` of orion-mind. It came in with main and is not from this branch.
- orion-body-roam: no live `.env` exists (new service). It is made at the deploy, with the role password.
- orion-durable-runs, orion-cortex-exec, orion-hub: nothing missing.

Do not use `--force-keys` on orion-sql-writer: the live route map holds an entry the template does not (`orion.want.touch_mark.v1`), and a forced overwrite would drop it. The settings code also adds the two channels and two routes by default, but the live `.env` values win.

**Merge note:** the branch `feat/use-leaves-a-mark` conflicts with this one in `services/orion-sql-writer/app/worker.py` and in `SQL_WRITER_SUBSCRIBE_CHANNELS`. Keep both sides. This branch's worker change is one dispatch branch, two imports and two map lines, and its two channels are appended at the end of the list.

- Added keys: all of `services/orion-body-roam/.env_example` (`BODY_ROAM_PG_DSN`, `BODY_ROAM_PLANNER_ENABLED=true`, `BODY_ROAM_LEARN_ON_ROAM_END=true`, `BODY_ROAM_PLAN_PERIOD_S`, `BODY_ROAM_STEER_TTL_S`, `BODY_ROAM_STATUS_MAX_AGE_S`, `BODY_ROAM_LEARN_DELAY_S`, `BODY_ROAM_PI_URL`, `BODY_ROAM_PI_TIMEOUT_S`, `BODY_ROAM_FRAME_MAX_AGE_MS`, `BODY_ROAM_STEER_FRAME_MAX_AGE_S`, `BODY_ROAM_PERCEPT_STORE_URL`, `BODY_ROAM_PERCEPT_STORE_TOKEN`, `BODY_ROAM_VISION_HOST_URL`, `BODY_ROAM_CAPTION_HOST_URL`, `BODY_ROAM_VISION_TIMEOUT_S`, `BODY_ROAM_CAPTION_TIMEOUT_S`, `BODY_ROAM_CAPTION_PROMPT`, `BODY_ROAM_DETECT_PROMPTS`, `BODY_ROAM_KEV_URL`, `BODY_ROAM_KEV_MODEL`, `BODY_ROAM_KEV_TIMEOUT_S`, `BODY_ROAM_PLACE_DISTANCE_THRESHOLD`, `BODY_ROAM_BLOCKED_FREE`, `BODY_ROAM_SLOW_FREE`, `BODY_ROAM_FAST_FREE`, `BODY_ROAM_PORT`).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: orion-body-roam (new), orion-sql-writer (two list values), orion-substrate-runtime (one list value).
- local `.env` synced: yes for orion-sql-writer and orion-substrate-runtime. `--check` exits 0: no, for the two reasons above.
- skipped keys requiring operator action: the password inside `BODY_ROAM_PG_DSN`.

## Orion's first review (2026-12-25), what changed

- No roam is graded until a labelled run sets the shift number (`void:shift_uncalibrated`). Test: `test_no_roam_is_graded_while_the_shift_is_not_calibrated`.
- A roam cut by a dead car program was already void (`runtime_restart`). Now pinned: `test_a_roam_cut_by_a_dead_program_is_void_also_once_calibrated`.
- The memory line says early how the roam ended, which stretches were missing, that the car steered itself and how often Kev picked the way, and when place memory was not confirmed saved.
- One list names the car's view (`CAR_VIEW_STREAM_IDS`), and the planner's stream name is a constant, no longer an env key.
- `scripts/check_body_roam_ready.py`: one command that says what a half-done deploy lacks. Run live 2026-12-25: `NOT READY`, exit 1.
- The one-caller test lets the Hub files be absent only while the route file is absent.
- A subagent reviewed the commit and found three defects: the readiness list lacked orion-cortex-orch and orion-body-roam, a long line lost its ending, and a slow save was called not saved. All three are fixed.
- Tests after the fixes: orion/embodiment and the roam source 348 passed; orion-body-roam 59 passed, 2 skipped; sql-writer roam files 54 passed, 11 skipped; substrate-runtime perception and street 22 passed; registry tests 484 passed, 36 skipped. Of the skipped ones, the 13 roam tests need a test Postgres, which this run could not start: CI runs them.

## Tests run

After the review fixes (2026-12-25):

```text
services/orion-body-roam/tests, on a throwaway Postgres                57 passed
sql-writer: physical_body_persist, body_roam_persist, and the two
  act integration files on a throwaway Postgres                       76 passed
services/orion-sql-writer/tests, whole, no database                   1625 passed, 556 skipped
durable-runs test_temporal_self_embodied_roam_source_postgres.py      2 passed
services/orion-vision-council/tests, whole                            161 passed
services/orion-world-model/tests (torch from a scratch folder)        81 passed
cortex-exec test_skill_verbs + direct dispatch                        73 passed
orion/embodiment, orion/dig/tests, orion/vision, contract and
  one-caller pins, coupling definitions                               1226 passed, 3 skipped
orion/temporal_self, sky_trail, grammar, understanding                1095 passed
orion/substrate: integration rung load and measure, causal geometry
  channels and links, whole-body producer; orion/metrics              88 passed
orion/substrate/tests, whole                                          NOT FINISHED: stopped at 900 s. CI runs it.
services/orion-substrate-runtime/tests (one file left out: it
  cannot be imported on this host)                                    671 passed, 15 failed, 9 errors
  The same 15 and 9 fail on the commit before the review fixes, where 669 passed.
static gates: every run step but the Hub npm one                      65 of 65 green
```

Before the review:

```text
orion/embodiment/roam/tests + test_embodied_roam_source.py            50 passed
services/orion-body-roam/tests (with BODY_ROAM_TEST_ADMIN_DSN)        42 passed
sql-writer: physical_body_persist, body_roam_persist, and the two
  act integration files on a throwaway Postgres                       73 passed
services/orion-sql-writer/tests, whole, no database                   1622 passed, 556 skipped
  (test_gpu_pool_event_stream_intake.py left out: the venv has no fakeredis)
durable-runs embodied readers on a throwaway Postgres                 9 passed
services/orion-durable-runs/tests, whole                            NOT RUN here: 46 files need langgraph,
  which the host venv lacks. UNVERIFIED locally; CI runs it.
orion/embodiment/tests, orion/dig/tests, body skill classification,
  contract test, both one-caller pins                                 1045 passed, 3 skipped
cortex-exec test_skill_verbs + direct dispatch                        73 passed
services/orion-world-model/tests (torch from a scratch folder)        80 passed
orion/temporal_self, understanding, sky_trail, grammar, exploration   1269 passed, 1 skipped
```

Break-the-code checks: picking the oldest label instead of the newest fails `test_a_second_label_from_juniper_replaces_the_first`. The grants test logs in as `orion_body_roam` and is refused a write to sql-writer's table.

Static gates, every `run:` step of `.github/workflows/orion-static-gates.yml` run locally: all exit 0 except "Hub frontend unit tests" (exit 243 on this host; no Hub file is touched here). Also green: integration seam, cortex routing, Postgres table writers, rhythm registry, definition drift (after a re-lock), migration required-by, `check_single_consumer_channels.py` against the live bus (read only), `check_bus_reply_channels.py`.

Known red that is not from this change: `orion/substrate/tests/test_integration_rung.py::test_heartbeat_replay_uses_every_unbroken_run` (cannot import `app.substrate` on this host).

## Evals run

```text
train_transition.py --body car, empty input:      "no segments yet ... no weights written", exit 0, no file
train_transition.py --body car, real Postgres, 1 segment: "too few rows for a verdict", exit 0, no file
python -m orion.embodiment.roam.learn --no-store, real Postgres: printed the one speed bin
```

No eval against real frames exists yet. There are no real roams.

## Docker/build/smoke checks

```text
The FastAPI app boots with no bus and no database: GET /health 200,
  place_store "down: no database URL (BODY_ROAM_PG_DSN is empty)".
docker build of services/orion-body-roam: NOT run. UNVERIFIED.
```

## Review findings fixed

Each fix below has a test that was seen to fail with the fix taken out.

- Finding: the frame's age was checked only at the start, so a slow caption, a slow Kev or a hung place save still steered from an old frame.
  - Fix: the age is checked again just before the steer, against `BODY_ROAM_STEER_FRAME_MAX_AGE_S` (5 s, UNVERIFIED value). Too old: `reflex_only`, `frame_too_old`, no steer, and the age as `frame_age` in `timings_ms`. The age is that of the older of the picture and the floor reading, both on the Pi's clock. No stage is waited for longer than that limit. A place save gets 1 s, one save runs at a time, and its statement stops after 2 s. A bus publish gets 2 s: a steer the bus did not confirm is stored as `steer_unconfirmed` and not claimed.
  - Evidence: `test_a_frame_that_grew_old_while_a_model_worked_is_not_steered_from`, `test_a_picture_older_than_the_floor_reading_counts_as_old`, `test_a_place_save_that_hangs_does_not_hold_the_steer`, `test_a_stage_that_never_answers_ends_as_that_stages_failure`, `test_a_steer_the_bus_does_not_confirm_is_not_claimed`, `test_a_save_that_hangs_does_not_collect_threads`.
- Finding: the planner read the intent when the row was written, so a new intent mid-step was stored beside a choice made for the old one.
  - Fix: the step keeps the intent it began with. When it changed before the steer: `reflex_only`, `intent_changed`, no steer.
  - Evidence: `test_an_intent_changed_during_the_step_sends_no_steer_and_the_row_keeps_the_old_intent`.
- Finding: the substrate runtime would score the car's view as the room camera.
  - Fix: `body_car` joins the log-only streams (default, compose, `.env_example`). That list also named the street cameras, so a driving car would have made a dark street read as calm: `body_car` is taken out there. The live `.env` still needs the entry, see above.
  - Evidence: `test_the_body_cars_view_feeds_no_node_by_default`, `test_a_car_frame_does_not_make_the_street_visible`.
- Finding: the vision council spent model calls on the car's windows and could write events for them, and causal geometry counted any such event as something in the world.
  - Fix: the council drops `body_car` windows before the model. The causal geometry query leaves the stream out.
  - Evidence: `test_only_house_cameras_reach_the_model`, `test_the_body_cars_view_is_not_a_world_channel`.
- Finding: `embodied_roam` was in no list of the weekly integration measure, so the first stored roam would have made the week "could not measure".
  - Fix: placed in `ADDED_LATER` (`orion/substrate/integration_rung_load.py`). The frozen parts and their hash do not change. This report said a new hash was needed; that was wrong.
  - Evidence: `test_every_kind_orion_can_have_is_placed`, `test_a_stored_roam_does_not_stop_the_weekly_measure`.
- Finding: the Pi writes -1 for "no fresh frame" and "shift not measured", and both were read as 0.
  - Fix: both are "not known" now. The act grade, the speed table and the mean free floor leave them out of the sum and of the seconds. The trainer skips such samples. A roam with under 3 s of measured shift closes void (`shift_not_measured`), never as a 0.
  - Evidence: `test_minus_one_is_not_known_and_never_zero`, `test_the_speed_table_leaves_unmeasured_shift_out_of_the_sum_and_the_seconds`, `test_a_shift_the_pi_did_not_measure_is_not_a_shift_of_zero`, `test_the_free_floor_mean_leaves_out_samples_with_no_fresh_frame`, `test_a_sample_with_no_measured_shift_or_no_fresh_frame_is_no_training_row`.
- Finding: every label of a move carries the move's own time, so a late replay of an older label could win. The comment said it could not.
  - Fix: labels are compared by `labelled_at`, one timeline entry each, and the comment is corrected.
  - Evidence: `test_the_label_given_last_wins_whatever_order_the_labels_arrive_in` (all 24 orders, each replayed), `test_a_label_from_an_older_pi_with_no_time_works_and_loses_to_a_timed_one`.
- Finding: Orion's stop was refused when the Hub could not read the body.
  - Fix: a stop does not ask the Hub. It takes the roam's id from the car's own status stream. The contract refuses a stop with no roam id, and the Pi would book such a message as Juniper's stop, so with a silent car nothing is sent and the answer says the car may still be roaming (`roam_not_heard`).
  - Evidence: `test_stop_goes_out_whatever_the_hub_knows`, `test_a_stop_with_a_silent_car_does_not_say_no_roam_is_running`.
- Finding: the place store tried the database once, at start.
  - Fix: tried again after 5 s, then twice as long each time, up to 5 minutes. When it answers, stored places are read and the ones made meanwhile are saved.
  - Evidence: `tests/test_place_store_retry.py`.

- Finding: orion-vision-window made windows, scene inventories, presence and person crops from the car's view.
  - Fix: it skips stream `body_car` at the intake.
  - Evidence: `test_only_house_cameras_are_buffered`.
- Finding: when the Pi's program dies in a roam, its next start stores an ending with no time in it. Orion's memory would have said they roamed "for 0 s".
  - Fix: the summary carries `end_observed`, and the label says "at least" the stored time, or an unknown time, and that the end was not seen.
  - Evidence: `test_a_roam_cut_by_a_crash_says_its_end_was_not_seen`.

Second review, of the fixes themselves (a subagent, by hand; 30 pieces of the fixes taken out, 28 made a test fail, and the two gaps are closed or named here):

- Finding: when the bus stalled long enough to leave a steer unconfirmed, the decision row that says so was dropped too.
  - Fix: the row waits 30 s, the steer still 2 s. A row that is lost all the same is counted as `decision_not_sent`.
  - Evidence: `test_a_bus_stuck_longer_than_the_steer_limit_still_gets_the_row`.
- Finding: a steer held up on the bus could reach the car seconds later and be obeyed for its full life. Fixed on the car side (PR #5943): the Pi refuses a steer asked for more than 3 s before.
- Finding: a camera shift nobody measured was told to Orion as "0 px". Now "not measured".
  - Evidence: `test_a_camera_shift_nobody_measured_is_not_told_as_zero`.
- Finding: with a silent car, a re-aim was told to "choose stop again", and a stop with no window open was told the car may still be roaming.
  - Fix: one neutral sentence, and after silence the Hub is asked once whether a window is open.
  - Evidence: `test_a_re_aim_with_a_silent_car_is_not_told_to_choose_stop`, `test_a_stop_with_a_silent_car_asks_the_hub_only_whether_a_window_is_open`.
- Finding: the car's view was kept out of the room node only by an env list, so an old live `.env` would let it in.
  - Fix: the code leaves it out as well. The live entry is still wanted, for the env check, but nothing breaks without it.
  - Evidence: `test_the_body_cars_view_feeds_no_node_by_default`.
- Finding: orion-signal-gateway made an outside-world signal from each car frame.
  - Fix: its vision adapter skips `body_car`.
  - Evidence: `orion/signals/tests/test_vision_adapter_body_car.py`.
- Finding: the late reload could write an older copy of a place over a newer one.
  - Evidence: `test_a_visit_while_the_unsaved_places_are_written_is_not_written_back_older`.
- Not covered by a test: the 2 s statement limit on a place save (it needs a real Postgres that hangs).

## Restart required

Nothing was deployed. Order for when Juniper says yes, each step needing her yes:

```text
1. Apply services/orion-sql-db/manual_migration_body_roam_v1.sql.
2. Create the role: scripts/sql/2026-12-11_create_role_orion_body_roam.sql (command in its header).
   Re-apply the grants of orion_sql_writer, orion_durable_runs and orion_hub (their role files changed).
3. Apply scripts/sql/2026-12-25_grant_orion_readonly_body_roam.sql (read grant for Orion; blind lists checked, no hits).
4. The orion-sql-writer and orion-substrate-runtime .env entries are already in. Make services/orion-body-roam/.env from .env_example
   and put the role password in BODY_ROAM_PG_DSN.
5. Rebuild the now's readers first: orion-thought, orion-hub, orion-mind, orion-prediction.
6. Rebuild orion-sql-writer, then orion-cortex-orch and orion-cortex-exec, then orion-durable-runs. Then orion-substrate-runtime,
   orion-vision-window, orion-vision-council, orion-signal-gateway and orion-field-digester, so the car's view is left out before the first roam.
   orion-sql-writer and orion-hub must be on this build before the Pi sends a timed label.
7. Start orion-body-roam on athena.
   Then: ORION_BUS_URL=<bus> python3 scripts/check_body_roam_ready.py. Exit 0 is ready, anything else is not.
8. The car side (PR #5943) and the Hub route (PR #5939) deploy on their own.
```

## Risks / concerns

UNVERIFIED, all of it on the running system: the Pi's `/frame.jpg` and `/nav` shapes, the `X-Frame-Ts` header format, the vision hosts under a 3 second loop, Kev's answers on real options, the live bus path, the docker image, the role file on the live database, and that the Pi puts a window lease where the verb reads it.

- Severity: high. Concern: Orion cannot reach the verb, because no code sets origin `orion` on a Cortex request and the Hub route is not here. Mitigation: build the route in PR #5939 to the contract above.
- Severity: medium. Concern: the vision host broadcasts every car-frame result on `orion:vision:artifacts`. orion-vision-window, the council, the substrate runtime, the signal gateway and causal geometry leave the car's view out, each by its stream name. A new reader of that channel would have to do the same. Mitigation: a no-broadcast flag on the vision host if another reader appears.
- Severity: medium. Concern: the bus does not keep order between segments. A segment that is stored after the roam's last one is kept as a row, but it is missing from Orion's memory of the roam and from the act's grade, which are both made once, when the last segment lands. Not fixed. Mitigation: `segments_missing` in the memory says how many were absent at that moment; the stored rows are whole.
- Severity: medium. Concern: nothing keeps a roam off the house cameras' vision hosts. Every 3 s it sends one detect and one embed to the shared host (first come, first served, one job at a time per GPU) and one caption to the walkway's caption host, whose queue holds 2. The planner has at most one of each waiting, but a job it gave up on still runs. The slowdown is unmeasured. Mitigation: read both hosts' waits in the first roam; `BODY_ROAM_PLANNER_ENABLED=false` takes the load away.
- Severity: low. Concern: no row says Orion knew a window was open. `body_operator_request` (PR #5939) proves the window; an ask the verb refuses leaves no row in these tables. Mitigation: the `unproven_acts` entry says to ask Orion before reading silence as a choice.
- Severity: low. Concern: a car that shakes against a wall shifts the picture, so the Pi may not see it as stuck and the fitted table counts the shift. Mitigation: the act is void, the table steers nothing, and the labelled run must hold such drives.
- Severity: low. Concern: a new vision or planner limit is a guess. If a normal step takes longer than 5 s, the planner looks but never steers, and every row says `frame_too_old`. Mitigation: read `timings_ms` after the first roam and set `BODY_ROAM_STEER_FRAME_MAX_AGE_S` from it.
- Severity: medium. Concern: every threshold is hand-set (place distance 0.25, blocked 0.15, slow 0.35, fast 0.8, and no "moved" number at all yet), and camera shift is unlabelled (issue #4744, issue #4970). Mitigation: after the first ten roams, read the fitted table and the decision rows and set them from data.
- Severity: medium. Concern: a roam whose last segment never arrives leaves no experience, and its act closes as "no row" only at the horizon. Mitigation: the car side (PR #5943) now stores an ending at its next start after a crash. Still open: a power cut can lose it. Later: a reader pass for roams with no end after an hour.
- Severity: low. Concern: labels from an older Pi carry no time. Between two of those on one move, going back to the earlier word looks like a replay and is ignored. Mitigation: the car side in PR #5943 stamps each label.
- Severity: low. Concern: `psycopg2` is not in the world-model image, and the trained car weights are served by nothing. Mitigation: run the trainer with `--segments-json`, and wire the weights only after the gate has passed on real roams.
- Severity: low. Concern: no physical stop latch on a car that now drives itself (issue #4449). Mitigation: Juniper's hardware decision.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5949

🤖 Generated with [Claude Code](https://claude.com/claude-code)
