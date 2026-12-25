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
- The same gap seen from the witness side: with no labels on Orion's own moves, nothing says whether one of them physically happened. Roam acts here are graded from camera shift, which is still unlabelled: issue #4970.
- The camera motion witness has no labelled baseline of real frame pairs. The roam grade (camera shift per driven second) has the same weakness until labelled pairs exist: issue #4744.

## What this changes

- While a roam runs, a new service looks at one car frame every 3 seconds, asks Kev which way to go, and leans the car that way. Every look is stored with what was seen, the options, and the choice.
- Every roam is stored in 20 second pieces with its motor trace, and the Pi gets an ack so it can clear its outbox.
- When a roam ends, Orion gets one memory of it: how long, how much the motors ran, how often it got stuck, places new and known, things seen, how it ended.
- Orion can start, stop or re-aim a roam with one verb, but only inside a window Juniper opened, and only once the Hub route in PR #5939 exists.
- After each roam a small table is fitted: camera shift per second at each speed. The world model can be trained on roam data and refuses to save weights that do not beat a plain count.
- Juniper can correct a label she gave a move. The newer label now wins.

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

A roam leaves rows: segments, decisions, places, one experience, and for Orion's own roams a graded act. Before, a roam left nothing.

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
- Behavior changed: a newer `human_label` on the same move replaces the older one, with its `label_by`. Each label is also kept on its timeline entry.
- Compatibility notes: `embodied_roam` is additive on a forbid model. The now's readers must run the new code before orion-durable-runs emits the first event. Hub route contract for the verb, for PR #5939: `POST /api/body/roam` in `services/orion-hub/scripts/body_roam_routes.py`, body `{turn_id, op: start|stop|set_intent, intent?, why?, max_seconds?}`, extra keys refused; it finds the live turn, allows only Juniper's turn or a turn with origin `orion`, sends the verb with `metadata.utterance_origin` set to `juniper` or `orion`, and returns the verb's `skill_result`.

## Env/config changes

**The live `.env` files still lack these entries** (`scripts/check_env_template_parity.py` prints PASS because it warns only on whole missing keys; the list entries below come from comparing the live file with this branch's `.env_example`, and `sync_local_env_from_example.py --check orion-sql-writer` names the same route entries):

- orion-sql-writer, `SQL_WRITER_SUBSCRIBE_CHANNELS`: `orion:physical_body:roam:segment`, `orion:body_roam:decision`
- orion-sql-writer, `SQL_WRITER_ROUTE_MAP_JSON`: `physical_body.roam_segment.v1` to `EmbodiedRoamSegmentSQL`, `body_roam.decision.v1` to `BodyRoamDecisionSQL`
- orion-body-roam: no live `.env` exists at all (new service). The sync script cannot make one from nothing.
- orion-durable-runs, orion-cortex-exec, orion-hub: nothing missing.

**The branch is NOT pushed.** `git push -u origin feat/body-roam-mind` was refused by the pre-push env check on 2026-12-25 for exactly the three orion-sql-writer entries above. The hook offers two ways through: `--force-keys` (which would drop the live-only `orion.want.touch_mark.v1` route, so it was not used) or a one-time skip, `ORION_ALLOW_PR_NO_ENV_CHECK=1 git push -u origin feat/body-roam-mind`. The agent did not use the skip on its own: it bypasses a guard. The clean fix is to add the two channels and the two routes to the live value by hand, keeping every entry already there, then push.

Do not use `--force-keys` on orion-sql-writer: the live route map holds an entry the template does not (`orion.want.touch_mark.v1`), and a forced overwrite would drop it. The settings code also adds the two channels and two routes by default, but the live `.env` values win, so the entries must be added.

**Merge note:** the branch `feat/use-leaves-a-mark` conflicts with this one in `services/orion-sql-writer/app/worker.py` and in `SQL_WRITER_SUBSCRIBE_CHANNELS`. Keep both sides. This branch's worker change is one dispatch branch, two imports and two map lines, and its two channels are appended at the end of the list.

- Added keys: all of `services/orion-body-roam/.env_example` (`BODY_ROAM_PG_DSN`, `BODY_ROAM_PLANNER_ENABLED=true`, `BODY_ROAM_LEARN_ON_ROAM_END=true`, `BODY_ROAM_PLAN_PERIOD_S`, `BODY_ROAM_STEER_TTL_S`, `BODY_ROAM_STATUS_MAX_AGE_S`, `BODY_ROAM_LEARN_DELAY_S`, `BODY_ROAM_PI_URL`, `BODY_ROAM_PI_TIMEOUT_S`, `BODY_ROAM_FRAME_MAX_AGE_MS`, `BODY_ROAM_PERCEPT_STORE_URL`, `BODY_ROAM_PERCEPT_STORE_TOKEN`, `BODY_ROAM_VISION_HOST_URL`, `BODY_ROAM_CAPTION_HOST_URL`, `BODY_ROAM_VISION_TIMEOUT_S`, `BODY_ROAM_CAPTION_TIMEOUT_S`, `BODY_ROAM_CAPTION_PROMPT`, `BODY_ROAM_DETECT_PROMPTS`, `BODY_ROAM_VISION_STREAM_ID`, `BODY_ROAM_KEV_URL`, `BODY_ROAM_KEV_MODEL`, `BODY_ROAM_KEV_TIMEOUT_S`, `BODY_ROAM_PLACE_DISTANCE_THRESHOLD`, `BODY_ROAM_BLOCKED_FREE`, `BODY_ROAM_SLOW_FREE`, `BODY_ROAM_FAST_FREE`, `BODY_ROAM_PORT`).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: orion-body-roam (new), orion-sql-writer (two list values).
- local `.env` synced, and `--check` exits 0: NOT done. `--check orion-sql-writer` exits 0 but prints the two missing route entries and "could not check orion-body-roam". The coordinator said to report the gap and not force it.
- skipped keys requiring operator action: the password inside `BODY_ROAM_PG_DSN`.

## Tests run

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

- Finding: the code review skill has not been run on this branch (the orchestrator runs it).
  - Fix: none yet.
  - Evidence: none.

## Restart required

Nothing was deployed. Order for when Juniper says yes, each step needing her yes:

```text
1. Apply services/orion-sql-db/manual_migration_body_roam_v1.sql.
2. Create the role: scripts/sql/2026-12-11_create_role_orion_body_roam.sql (command in its header).
   Re-apply the grants of orion_sql_writer, orion_durable_runs and orion_hub (their role files changed).
3. Apply scripts/sql/2026-12-25_grant_orion_readonly_body_roam.sql (read grant for Orion; blind lists checked, no hits).
4. Add the four orion-sql-writer .env entries listed above. Make services/orion-body-roam/.env from .env_example
   and put the role password in BODY_ROAM_PG_DSN.
5. Rebuild the now's readers first: orion-thought, orion-hub, orion-mind, orion-prediction.
6. Rebuild orion-sql-writer, then orion-cortex-exec, then orion-durable-runs.
7. Start orion-body-roam on athena.
8. The car side (PR #5943) and the Hub route (PR #5939) deploy on their own.
```

## Risks / concerns

UNVERIFIED, all of it on the running system: the Pi's `/frame.jpg` and `/nav` shapes, the `X-Frame-Ts` header format, the vision hosts under a 3 second loop, Kev's answers on real options, the live bus path, the docker image, the role file on the live database, and that the Pi puts a window lease where the verb reads it.

- Severity: high. Concern: Orion cannot reach the verb, because no code sets origin `orion` on a Cortex request and the Hub route is not here. Mitigation: build the route in PR #5939 to the contract above.
- Severity: high. Concern: the live orion-sql-writer `.env` lacks the two channels and two routes, so roam rows would not be stored and the Pi would never get an ack. Mitigation: add the four entries before the deploy.
- Severity: medium. Concern: the vision host broadcasts every car-frame result on `orion:vision:artifacts`, where the window, council and substrate readers may take the car's view for the office camera. Tasks are tagged `stream_id=body_car`, but what those readers do with it is unknown. Mitigation: add a filter on that stream id in those readers, or a no-broadcast flag on the vision host, before the first long roam.
- Severity: medium. Concern: `orion/substrate/integration_rung.py` refuses a kind nobody decided about, and its list is frozen by a hash. `embodied_roam` is not on it, so the weekly integration measure may fail once a roam is stored. Mitigation: a dated revision of that design adding `embodied_roam` to the left-out list ("too rare") with the new hash, before the first roam.
- Severity: medium. Concern: every threshold is hand-set (place distance 0.25, blocked 0.15, slow 0.35, fast 0.8, moved at 2 px of shift per driven second), and camera shift is unlabelled (issue #4744, issue #4970). Mitigation: after the first ten roams, read the fitted table and the decision rows and set them from data.
- Severity: medium. Concern: a roam whose last segment never arrives leaves no experience, and its act closes as "no row" only at the horizon. A segment stored after the last one is not in the event. Mitigation: have the Pi send the last segment from its outbox on restart; add a reader pass for roams with no end after an hour.
- Severity: low. Concern: a label re-sent with the same time and a different word replaces the first, so an old replay with that exact time could flip it back. Mitigation: have the car side stamp each label with its own time.
- Severity: low. Concern: `psycopg2` is not in the world-model image, and the trained car weights are served by nothing. Mitigation: run the trainer with `--segments-json`, and wire the weights only after the gate has passed on real roams.
- Severity: low. Concern: no physical stop latch on a car that now drives itself (issue #4449). Mitigation: Juniper's hardware decision.

## PR link

Not opened. The orchestrator opens it from branch `feat/body-roam-mind`.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
