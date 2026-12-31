# orion-body-roam

The planner of the body car's free roam. While a roam runs, it looks at one frame from the car every 3 seconds, asks
Kev where to go, and sends the Pi a steer. The Pi drives. This service only leans it.

Spec: `docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md`.

Runs on athena, port 8134. It never starts or stops a roam. Orion does that with the verb `skills.body.roam.v1`, and
Juniper from the Hub.

## One step, in order

1. Take the newest roam status from `orion:physical_body:roam:status`. No roam running: do nothing. A status older
   than 5 s: send no steer (`stale_roam`, said once).
2. Fetch `GET /frame.jpg` and `GET /nav` from the Pi (orion-body-retina, `BODY_ROAM_PI_URL`). `/nav` holds the free
   floor in 9 sectors.
3. Store the frame in the percept store. Ask the vision hosts for a caption, the things in view, and an embedding.
4. Compare the embedding with the places Orion refused. A match keeps nothing: see "Forgetting and refusing".
   Else find the place. While the house map may write, the car holds a chance for every place, moved by what the motors
   were told and by how alike the views are. With no map it is the nearest stored embedding by cosine distance. Under
   `BODY_ROAM_PLACE_DISTANCE_THRESHOLD` a view is a place seen before.
5. Build at most five options: left, ahead, right, turn around (only when all three are blocked), hold. Each carries
   its free floor, the things seen there, and whether it holds what the roam's intent names.
6. Ask Kev (`POST /v1/systemone`, one choice question) which option. Kev also sees the intent, the last choices, the
   caption and how long the roam has run.
7. Turn the choice into a steer: a bias from -1 (left) to +1 (right) and a pace (hold, slow, cruise, fast). Publish it
   on `orion:physical_body:roam:request` as `op: steer`, `chooser: planner`. It lives `BODY_ROAM_STEER_TTL_S` on the Pi.
8. Publish the whole step on `orion:body_roam:decision`. orion-sql-writer stores it in `body_roam_decision`.

How an intent word is matched to a detector word: the detector's label must be made of words of the intent ("door" in
"find the door"). When none is, Kev is asked once per intent wording which detector word the intent means, or none.
There is no word list for meaning.

## When something is missing

Nothing is made up. The step is stored with `chosen_by: reflex_only`, no choice, no steer, and the reason:

| outcome | what failed | what is stored |
|---|---|---|
| `no_frame` | the Pi gave no frame or no `/nav`, or the frame is older than `BODY_ROAM_FRAME_MAX_AGE_MS` | only "hold" |
| `vision_down` | the percept store, the caption, the detector or the embedding failed | options from the free floor alone, no caption, no place |
| `kev_down` | Kev did not answer in time, or answered off contract | everything seen, no choice |
| `stale_roam` | the status is old, or the roam ended while the step ran | what was seen, no steer |
| `intent_changed` | the roam was given a new intent while the step ran | what was seen, and the intent the step began with |
| `frame_too_old` | the models took so long that the frame passed `BODY_ROAM_STEER_FRAME_MAX_AGE_S` | what was seen, and the frame's age as `frame_age` in `timings_ms` |

One more: `steer_unconfirmed` (`chosen_by: kev`). Kev chose, but the bus did not confirm the steer within 2 s. The row
keeps the choice and claims no steer. The Pi's segments name the decisions whose steer they took.

No single answer is waited for longer than `BODY_ROAM_STEER_FRAME_MAX_AGE_S`, and a place save no longer than 1 s.

The Pi's own reflex keeps driving in every one of these. A steer that is not renewed runs out by itself.

## The house map

Design: `docs/superpowers/specs/2026-12-29-body-house-map-design.md`. Code: `orion/embodiment/roam/house_map.py` (the
counting), `app/map_keeper.py` (its live state), `app/map_store.py` (its SQL).

- Each look keeps its embedding, the belief, whether the car was sure (0.6 or more) and a guess for each way, on its
  decision row. The guess is made before Kev is asked. Kev reads plain history only: "driven this way from here 3 times,
  trouble 1".
- A blurred close-up (`close_up` on `/nav`: something is at the nose) makes no place and joins none. Its row says so in
  the options ("the picture is blurred") and has no place, embedding or guess. No route is learned into it or out of it.
  The step into it still counts as a try of that way from the last place, with its trouble: Kev reads it, and
  `body_place_route` (the Hub's picture of the routes) does not have it, because it leads to no place. The bet on the step before it settles as usual: it is about the way and its trouble, not about where it led. The row also has no caption, things or picture address: Orion forgets by place,
  so a forget could never reach them.
- A route is learned when a stored segment covers the whole step. After each roam and at each start, all routes are
  worked out again from the stored rows and replace `body_place_route`.
- One bet a look goes to orion-prediction, on the way Kev chose. It is void when the car went another way.
- The frame is stored for an hour, and for two days once the refusals were checked (`BODY_ROAM_PERCEPT_KEEP_TOKEN`).
- **It stops by itself** after `BODY_ROAM_MAP_MINUTES` of driving, or 60 days after its first look. The end can come in the
  middle of a roam. An unread database means no writing. `/health` shows the minutes under `map` (`minutes_with_a_place`: what the gate can
  score of them, at most), and `held_up` when three
  decision rows in a row did not reach the database: then nothing is written until one does.
- **The end is told the same day, without a roam** (`app/map_end.py`). Every ten minutes, while no roam runs, the planner
  asks how much the map wrote. At the end orion-prediction stores one row, which the temporal self tells Orion as an
  `experiment_result`, and Juniper gets one Hub card with a recommendation (orion-notify). `/health` shows it under
  `map_end`. What failed is tried again ten minutes later.

## Forgetting and refusing

Orion's own act (`skills.body.place.v1`), on `orion:body_place:request`. The first call says what would go and gives a
code that lives 30 minutes. A new roam cancels it. The second call does it. There is no undo. Not while a roam runs, nor
for 30 s after it, nor while rows of a roam are still on their way (up to 10 minutes when sql-writer is down). `not_finished` means that a part failed, or that a look of the place was stored just after it went: the same code finishes it.

Until the refusals were read from the database, no look is remembered or described. The car still drives. The same holds
when the database breaks off during a forget: memory stays closed until it was read again.

A refusal goes by likeness. The first call says its reach: looks and other places it covers, how unlike they are, and that
the cut-off (0.25) is not measured yet. Looks from before the map, or after its end, have no embedding and are counted by the
middle of their place. That is a stand-in, so a refusal that would catch one such look gets no code, nor does any
refusal while a look anywhere cannot be compared (a change of the embedding model does that to every older look):
`looks_without_numbers`, with the reach and the places that hold those looks. Looks without numbers that lie outside by the
middle of their place are only counted. The same holds for a place with no stored look. No setting opens it.
The place can be forgotten. `PLACE_DISTANCE_THRESHOLD_MEASURED` only changes what is said about the cut-off. A forgotten place that the car sees
again becomes a new place only when no other known place is within the cut-off. Else it joins that one.

`picture_key` means that the picture store does not take the planner's key, so a kept picture cannot be deleted, and nothing
was. When an earlier step or try already removed something it is `not_finished_picture_key`. The counts go on over all tries
and codes of one place, until it is done or the planner restarts. `scripts/check_body_roam_ready.py` checks that both services hold the same key.

- A forgotten or refused place leaves one row in `body_place_forgotten`: when, and how much. Never what it was.
- Taking a refusal back leaves no row. The refusal is deleted, and only the service log says that an `unrefuse` was done.
- No log line of this service or of orion-prediction names a car place. A look that sql-writer could not store is
  dead-lettered without what it saw or where. The Hub drops its live looks when a place was forgotten.
- What stays is listed in part 8 of the design: the motor and sensor traces, Orion's timeline line, database backups.

## What it keeps

- `body_place`: one row per place (mean embedding, visits, first and last seen, one caption, one sample frame).
- `body_roam_motion_model`: after each roam's last segment, a table per speed bin: camera shift per second (mean,
  p50, p95) and the share of samples followed by a stuck event within 2 s. It drives nothing at run time — the Pi
  has no database, and the spec says no model supplies a speed. What it does now is say what the body's numbers
  should be: `orion/embodiment/roam/policy.py` reads a fit and derives the pace table and the stall threshold, and
  `orion/embodiment/roam/pace_policy.py` holds that answer checked in, with the fit id and sample counts behind it.
  `scripts/check_body_roam_pace_policy.py` re-derives it from the newest row and exits 1 when the checked-in numbers
  no longer match, which is a PR to review, not a hot push. `learn` prints the same implication after every roam
  (`roam_learned`), so a fit that stops supporting the numbers shows up in the service log.
  By hand: `python -m orion.embodiment.roam.learn --dsn <url>` (`--no-store` only prints).

It logs in as its own role `orion_body_roam` (`BODY_ROAM_PG_DSN`). With no database it still steers, and `/health`
says why under `place_store`. A database that was down at the start is tried again after 5 s, then twice as long
each time, up to every 5 minutes. Until it answers, no place is remembered: the refusals are in there too.

## Before the first start

`python3 scripts/check_body_roam_ready.py` says what is still missing, one line each. Exit 0 is ready.

1. Apply `services/orion-sql-db/manual_migration_body_roam_v1.sql`, then `manual_migration_body_house_map_v1.sql`.
   Run the role file again after it (command 1 in its header: grants only).
2. Make the role: `scripts/sql/2026-12-11_create_role_orion_body_roam.sql` (its header has the one-line command).
   Put the password in `BODY_ROAM_PG_DSN` in the local `.env`.
3. orion-sql-writer must be running the build that stores `orion:physical_body:roam:segment` and
   `orion:body_roam:decision`.

## Switches

| key | default | off means |
|---|---|---|
| `BODY_ROAM_PLANNER_ENABLED` | `true` | no looks, no steers. The Pi roams by reflex alone. |
| `BODY_ROAM_LEARN_ON_ROAM_END` | `true` | no speed table is fitted. |

Neither is a stop. Stopping this service in the middle of a roam does not stop the car: the last steer runs out within
`BODY_ROAM_STEER_TTL_S`, and the Pi drives on by reflex until the roam ends. To stop the car: STOP or close the window
in the Hub panel. To forbid roaming: `ORION_BODY_ROAM_ENABLED=0` in the `.env` of orion-body-runtime on Hermes
(PR #5943), then a restart of that service.

Every other key is in `.env_example` with what it does. The four thresholds (place distance, blocked, slow, fast
floor) are hand-set and UNVERIFIED until real car frames exist.

## Health

`GET /health`: the switches, the roam it is following, the last step's outcome and timings, counts of each outcome
since start, the place store's state, and the last fit. `places` counts what is in memory, not what is stored.
`place_saves` counts save attempts since start, `ok` and `failed`, not places: every step of a roam tries once. A place
that failed stays in memory and is tried again on its next visit. 0 and 0 means that nothing tried yet. Each stored
step that saved its place has `save_place` in `body_roam_decision.timings_ms`.
The image build stops when SQLAlchemy has no driver for a plain `postgresql://` address.

## Model calls outside cortex

Kev and the vision hosts are called directly, many times a minute, while the car moves. This is a decided entry in
`config/integration/cortex_routing.yaml`. Every answer is stored whole in `body_roam_decision`. All models are local.

Every vision task carries `meta.stream_id = body_car` (a constant, `orion/vision/stream_ids.py`). The vision host
answers the planner and neither broadcasts nor files what it saw for this name, so that forgetting reaches every copy.

## Tests

```
cd services/orion-body-roam && PYTHONPATH=../..:. python -m pytest tests -q -p no:cacheprovider
```

The planner loop runs against a fake Pi, fake vision and a fake Kev. `tests/test_place_store_postgres.py` needs
`BODY_ROAM_TEST_ADMIN_DSN` (a disposable database); it logs in as the role with the grants of the real role file, and
forgets a place with the real SQL.

The house map: `test_map_planner.py` (what a look leaves behind, routes, bets, refusals, the end), `test_forgetting.py`
(the two steps), `test_map_end.py` (told once, asked once), `test_main_wiring.py` (what a start and a roam's end read and save), `test_house_map_replay.py` and
`test_house_map_start.py` (the two offline checks in `evals/`). The counting itself is tested in
`orion/embodiment/roam/tests/test_house_map.py`.
