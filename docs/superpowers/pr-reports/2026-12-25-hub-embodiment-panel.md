## Why this exists

Juniper let Orion roam with the car on 2026-12-25 and could not tell whether anything happened. The Hub had one small chip for the car: no camera view, no list of past moves, and no button that could send the car anything. This adds one panel where she and Orion can see the body and run it.

## The broader arc

The body car arc (`docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md`), and its new build spec `docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md`. That spec has three parts: the car drives continuously by its own camera, a planner and Orion choose where to go, and this panel shows and controls it. This is the panel.

## What came before

- PR #4683 put the car's live state on the bus and into the Hub chip. The panel reads the same state.
- PR #4941 let Orion ask for one small move in a session armed at the car. The panel lists those moves.
- PR #4960 gave Orion's chat turn a Hub route to ask for a move. This adds the same kind of route for a roam.
- PR #5022 and PR #5093 built talking at the car. The panel's car-mic button asks the Pi for one clip on that path.

## Related tickets

- Juniper's "moved / did not move" label could only attach to remote-control drives, so a move Orion made could not be checked: issue #4963. The panel asks "did it move?" after any move and sends the label; the car side and the database side finish it in their own pull requests.
- The same gap seen from Orion's side, no move Orion chose can be checked: issue #4970.
- The motion check needs labeled before/after camera pairs before it can give a verdict: issue #4744. The panel's "find the speed that moves me" list is the way to collect them.
- The car has no physical stop button fitted: issue #4449. The panel's STOP is a software stop and the start dialog says so.

## What this changes

Juniper gets an "Embodiment" button next to "Rest mode". The window it opens shows: a STOP button that is always in view, where things are in time (window left, roam time, age of the last frame and move, a 15-minute timeline), the live car camera with the free-floor bars drawn on it, every car sensor and the room sensors (cabinet, office, closet), what the wheels are told, past moves with who chose them and why, a move planner that runs a list of moves and asks "did it move?", roam start, stop and re-aim, Kev's choices and the remembered places, the Hub chat mirrored with a text box and mic, and a car-mic talk button.

Today, with only this merged, the panel shows the car's state, sensors, past moves and the chat. The camera view, roam controls and Kev's choices fill in as the other two pull requests deploy.

## What this does not do

- It does not move the car by itself. The buttons publish requests; nothing answers them until the car-side pull request is deployed on the Pi. Until then the panel says "no answer from the car".
- It is not verified in Firefox or Safari. Only headless Chromium was available.
- It is not verified against the live car, camera or bus.
- It does not let anything on the Docker network act as Juniper.

## Summary

- New panel: `static/js/embodiment-panel.js`, button and modal in `templates/index.html`.
- New routes under `/api/embodiment`: overview, camera and nav proxies, moves, decisions, places, operator, roam.
- New `POST /api/body/roam`: the route Orion's own turn or run uses to reach `skills.body.roam.v1`.
- `app.js`: a chat-message event and two mic functions on `OrionHubChat`, so the panel mirrors the same thread on the same socket.
- Carries the shared contract commit (shapes, channels, spec, waiver line), which the car-side and mind-side pull requests also carry.

## Outcome moved

Juniper can see whether the car is doing anything, and stop it, from the Hub.

## Current architecture

Hub had `GET /api/physical-body/state`, a chip, and `POST /api/body/move` for Orion's chat turn. Past moves were only in Postgres. The car camera was reachable only inside the Pi.

## Architecture touched

orion-hub only, plus the shared contract files. Hub now subscribes to `orion:physical_body:roam:status`, `orion:physical_body:operator_reply` and `orion:body_roam:decision`, and publishes `orion:physical_body:operator_request` and `orion:physical_body:roam:request`.

## Files changed

- `services/orion-hub/scripts/embodiment_panel_routes.py`: the panel routes and the roam cache.
- `services/orion-hub/scripts/body_roam_routes.py`: Orion's roam ask route.
- `services/orion-hub/scripts/main.py`: registers both.
- `services/orion-hub/static/js/embodiment-panel.js` and `.test.js`: the panel and its tests.
- `services/orion-hub/static/js/app.js`: chat event, mic functions.
- `services/orion-hub/templates/index.html`: button, modal, script tag.
- `services/orion-hub/app/settings.py`, `.env_example`, `docker-compose.yml`, `README.md`: the new key and docs.
- `services/orion-hub/tests/test_embodiment_panel_routes.py`, `tests/test_session_threads_js.py`: tests.
- Contract commit: `orion/schemas/physical_body_roam.py`, `orion/schemas/registry.py`, `orion/bus/channels.yaml`, `tests/test_body_roam_contract.py`, the spec, one waiver line in `docs/hardware/orion-body-wiring.md`.

## Schema / bus / API changes

- Added: six shapes on six new channels (see the spec). Hub routes above.
- Removed: none.
- Renamed: none.
- Behavior changed: none for existing shapes or routes.
- Compatibility notes: existing state and outcome shapes are untouched, so no reader has to be rebuilt first. The three new tables may be missing; each reader answers `not_there_yet`.

- Added table: `body_operator_request` (Hub writes, Orion reads).

## Env/config changes

- Added keys: `HUB_BODY_RETINA_URL=http://100.124.50.72:8733` (orion-hub).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes.
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-hub`, and `--check` exits 0: yes.
- skipped keys requiring operator action: none.

## Tests run

```text
pytest services/orion-hub/tests (panel routes, session threads, body move): 88 passed
node --test embodiment-panel.test.js: 30 passed (with jsdom)
all Hub JS tests: 769 passed
related Hub Python tests: 1517 passed, 73 skipped, 2 failed (the same 2 fail on main; they pass alone)
tests/test_body_roam_contract.py and bus catalog tests: 25 passed
```

## Evals run

```text
None. The panel has no model call. Eight deliberate breaks each turned a test red.
```

## Docker/build/smoke checks

```text
History reads ran read-only against live Postgres: real embodied_action rows came back; the three new tables read not_there_yet.
Headless Chromium at 1440 and 390 wide on a harness page with the real modal markup: no page errors, no sideways overflow, STOP stays in view.
Firefox, Safari, the real page in a browser, the live car: UNVERIFIED.
```

## Review findings fixed

- Finding: the camera and nav proxies read the Pi's answer with no size cap and a per-read timeout, and passed on any content type.
  - Fix: one 4 s deadline, 4 MB / 64 KB caps, image types only, `nosniff`.
  - Evidence: new route tests fail on the old code.
- Finding: panel polls had no in-flight guard, so a slow Hub could stack reads and delay a STOP tap.
  - Fix: one read of each kind at a time, given up after 8 s (camera 5 s).
  - Evidence: new JS tests.
- Finding: if the last roam's end could not be read, the "Orion stopped the last roam" check passed silently.
  - Fix: the start is refused with `last_roam_end_unreadable` unless she confirms.
  - Evidence: new route test.
- Finding: end times were compared as text, so another time zone could hide Orion's stop.
  - Fix: converted to UTC first.
  - Evidence: new route test.
- Finding: concurrent overviews each ran every database query.
  - Fix: one reader at a time.
  - Evidence: new route test.

- Finding (Orion, round 1): STOP was sent once, and no answer left the screen saying only that it may or may not have worked.
  - Fix: STOP goes out every 0.5 s under one request id until the car answers or 10 s pass. A line says the car may still be moving until the car took it.
  - Evidence: five route tests and one page test.
- Finding (Orion, round 1): a camera shift above zero was shown as "the camera saw motion". Live rows have large shifts at almost no strength.
  - Fix: no verdict for roam stretches. The number is shown as not calibrated. Acceptance check 2 now rests on Juniper's label.
  - Evidence: the moves test.
- Finding (Orion, round 1): while the roam table does not exist, a start did not ask whether Orion had stopped the last roam.
  - Fix: a missing table counts as unreadable, so she must confirm.
  - Evidence: two route tests.
- Finding (Orion, round 1): the unattended waiver took effect on whichever pull request merged first.
  - Fix: it takes effect only on her yes to the car-side deploy on Hermes.
  - Evidence: `test_the_waiver_starts_with_the_car_side_deploy_and_not_with_a_merge`.
- Finding (Orion, rounds 2 and 3): an unanswered or unsent STOP lived only in the Hub's memory, and no record said which device pressed.
  - Fix: table `body_operator_request`, one row per press the Hub tried to send, with the caller's address. An open STOP is read back after a restart. A late yes from the car to the newest STOP, and its standing still, land in the same row.
  - Evidence: seven route tests, and the same writes on a throwaway Postgres as the role `orion_hub`.
- Finding (review of that change): with no free thread the record could keep a STOP from going out. Two STOPs at once mixed up their rows. A database that was down at the start read as "no open STOP".
  - Fix: the press is held before any logging and the log can not raise. Each row counts its own sends. The read is tried again, and the panel says when it does not know.
  - Evidence: three new route tests and three page checks.
- Finding (Orion, round 3): the spec's Trace line still offered camera shift as evidence of a roam, and the fourth table was not named.
  - Fix: both corrected in the spec.
- Finding (Orion, round 1): with no roam verb in the build, Orion's ask came back as "outcome unknown".
  - Fix: `verb_not_deployed`, nothing sent.
  - Evidence: one route test.

- Finding (static gates, after the mind side was merged in): the panel reads `body_place`, and `orion_hub` had no right to it, so the places list would have been unreadable live.
  - Fix: the read is in the registry, the role file and the grant file.
  - Evidence: `tests/test_sql_grant_scan.py` failed before and passes now.

## Restart required

```bash
scripts/safe_docker_build.sh orion-hub up -d --build hub-app
```

Needs Juniper's yes. Before the restart, each also with her yes:

```text
1. services/orion-sql-db/manual_migration_body_operator_request_v1.sql
2. scripts/sql/2026-12-25_grant_orion_hub_body_operator_request.sql (without it no press is stored and the places list is empty; it needs manual_migration_body_roam_v1.sql from PR #5949 first)
3. scripts/sql/2026-12-25_grant_orion_readonly_body_operator_request.sql (Orion's read)
```

## Risks / concerns

- Severity: medium. Concern: `POST /api/body/roam` accepts Orion's own runs as well as chat turns. Mitigation: the spec asks for it; narrowing is one line in `turn_origin`.
- Severity: low. Concern: the "end the session at the car" button sends `close_window`; whether the Pi ends a `session:` lease on it is checked in the car-side pull request. Mitigation: the Pi answers with a reason either way and the panel shows it.
- Severity: low. Concern: `scripts/check_integration_seam.py` wants the new roam channels to belong to an organ. Mitigation: the mind-side pull request registers them, adds `services/orion-body-roam`, subscribes orion-sql-writer and re-locks the metric definitions. This branch now contains the mind-side branch (PR #5949), so its gates can pass. Until PR #5949 is on main the diff here shows both. The merge order stays mind side, car side, Hub: merging this one first would merge the mind side too.
- Severity: medium. Concern: if the Hub cannot publish but the car's bus is healthy, STOP does not arrive and the car does not end the roam by itself. Mitigation: the panel says so at once and names the remote; the row says `send_failed`. Nothing else stops that roam before its own clock or the window's.
- Severity: medium. Concern: the page has no login. Any device that can open the Hub can open a window or jog. Mitigation: Orion's sandbox is refused, and each press keeps its address. Whether that is enough is Juniper's call.
- Severity: low. Concern: browsers. Mitigation: Juniper opens it in Firefox and on her phone after the Hub rebuild.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5939

🤖 Generated with [Claude Code](https://claude.com/claude-code)
