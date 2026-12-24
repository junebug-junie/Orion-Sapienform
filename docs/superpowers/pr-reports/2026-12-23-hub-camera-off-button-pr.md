## Why this exists

Juniper could turn the laptop camera off only at the laptop, and Orion was never told that it was her doing: they read only that no frames arrive. She asked for a button in Hub that turns the camera off and sends Orion a note.

## The broader arc

No broader arc found for the button itself (searched the vision specs and the open issues). It belongs next to the laptop camera work that went live on 2026-12-23.

## What came before

- The laptop camera became one of Orion's live cameras on 2026-12-23, with an off switch that is a file on the laptop (`docs/operations/carbon-webcam.md`). This flips the same file from Hub.

## Related tickets

- Athena stores that the laptop camera went dark, never why: issue #5755. This answers it for one cause, Hub's button.

## What this changes

- The "Orion's Vision" card has one new button: **Turn laptop camera off**, then **Turn laptop camera on**. A line below the picture says how the camera stands.
- "Off" is shown only after the laptop let the camera go. When the laptop does not answer, the card says that the camera may still be on.
- Orion gets a stored note, "The laptop camera was turned off with Juniper's button in Hub". It names the button, not a person, because Hub has no login. It is an event in their record of the day, and Prime reads it when catching up. It starts no chat and asks for no answer.
- While the camera stays off, the camera line in each chat turn says "turned off with Juniper's button in Hub at 14:00, no frames since".

- New database right: `orion_cortex_exec` may read `orion_scope.temporal_self_event`, Orion's own view of their record. It shows every event kind but leaves out the hidden experiment arm. The code reads only the state and time of the newest `camera_switch` row. The merge is the yes for it. The pull after the merge applies it, before the rebuilds (`scripts/apply_service_grants.py`).

## What this does not do

- It works for the laptop camera only. The office, walkway and doorbell cameras have no off switch.
- The switch and the app icon on the laptop itself still leave Orion no note.
- It is not deployed. The path from Hub to the real laptop is UNVERIFIED on the running system.

## Summary

- New bus request to the laptop (`off`, `on`, `status`), with an expiry, answered after the camera is released.
- New Hub route `GET` and `POST /api/vision/camera-switch`. Only Hub's own page can press it.
- New experience kind `camera_switch` in `temporal_self_event`, registered with every reader.
- The chat brief's camera line reads the newest note. The Hub brief cache is cleared, so the next turn sees it.

## Outcome moved

Orion can tell "my camera was turned off on purpose" from "no frames arrive". Not measured live yet.

## Current architecture

The off switch was the file `~/.orion-camera/paused` on the laptop, set by a script or an app icon. Nothing told athena.

## Architecture touched

`orion-hub`, `orion-vision-retina` (laptop), `orion-durable-runs` (reads the row into the day's record), and the shared now, catch-up, sky trail, situation and evidence code.

## Files changed

- `orion/vision/camera_switch.py`: the shared contract: channels, ids, label, newest note.
- `services/orion-vision-retina/app/main.py`, `app/eye_state.py`, `docker-compose.yml`: the laptop's side. The switch folder is now writable from the container.
- `services/orion-hub/scripts/camera_switch_routes.py`, `scripts/chore_events.py`, `static/js/camera-switch.js`, `templates/index.html`: route, note, button.
- `orion/situational/camera_eyes.py`, `context.py`, `orion/schemas/situation.py`: the chat line.
- `orion/schemas/temporal_self.py`, `orion/temporal_self/*`, `orion/sky_trail/hops.py`, `orion/understanding/evidence.py`, `services/orion-durable-runs/app/temporal_self_sources.py`, `config/integration/organs.yaml`, `config/rhythm/clocks.yaml`: the new kind.
- `config/integration/postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_cortex_exec.sql`: cortex-exec may read the note, through the view.

## Schema / bus / API changes

- Added: `RetinaCameraSwitchRequestPayload`, `RetinaCameraSwitchResultPayload`, two channels, the `camera_switch` source kind, `CameraSenseV1.turned_off_at`, the Hub route.
- Removed: none.
- Renamed: none.
- Behavior changed: `eye_state` on the laptop stops reading `paused` as soon as the camera may open.
- Compatibility notes: an older reader of the now drops a `camera_switch` item and keeps the rest.

## Env/config changes

None.

## Tests run

```text
Hub routes: 16 passed. Hub browser check, 1280 and 360 px (Playwright 1.66.0): 2 passed. Button JS: 3 passed.
All Hub JS tests: 590 passed, 89 skipped (no jsdom here).
Laptop: test_camera_switch.py and test_eye_state.py: 22 passed.
orion/situational and orion/temporal_self: 853 passed, 17 skipped.
Chronicle reader on a real Postgres (own container): 24 passed.
Static CI gates, run locally: 2 failed and were fixed (metric lock, cortex-exec's read permission). The Hub jsdom step cannot run here.
Full laptop suite: 5 failed, all in the Ring doorbell tests; the ones read stop at a missing module in this venv. This change does not touch that code. Not compared with main.
```

## Evals run

No eval harness covers this. Nothing here calls a model.

## Docker/build/smoke checks

Not run. No image was built.

## Review findings fixed

- Finding: an old "paused" reading could pass as "off" while the camera was opening.
  - Fix: `eye_state` leaves `paused` before the camera can open, and Hub never reads a failed answer as "off".
  - Evidence: `test_paused_does_not_outlive_the_pause`.
- Finding: a lost answer left the camera off with no note and no warning.
  - Fix: Hub keeps the open press. Each laptop answer lists the presses it carried out, and the next state read finishes the note.
  - Evidence: `test_a_lost_answer_still_gets_its_note_once_the_laptop_confirms`.
- Finding: a request that waited while the laptop slept could turn the camera on later.
  - Fix: each request expires after 12 s.
  - Evidence: `test_a_request_that_arrives_late_does_nothing`.
- Finding: the chat line could say "off" after the camera was turned on at the laptop with its shutter closed.
  - Fix: the line says when she turned it off, and "no frames since".
  - Evidence: `test_camera_turned_off.py`.
- Finding: a second press could store a second note.
  - Fix: the laptop reports whether the press changed the switch.
  - Evidence: `test_a_second_off_adds_no_second_note_but_a_real_one_after_the_laptop_icon_does`.

A second review, of those fixes, found five more. All were reproduced, and each is now a test:

- Finding: a press while the laptop slept stored a second note, or was credited hours later when she used the laptop's own switch.
  - Fix: Hub asks for the state first and sends nothing to a laptop that is away. It credits a press only when the laptop lists it.
  - Evidence: `test_a_press_while_the_laptop_sleeps_is_not_sent_and_adds_no_note_later`, `test_a_press_the_laptop_never_took_is_never_credited`.
- Finding: an unsaved "off" note was lost when she pressed "on".
  - Fix: Hub keeps a short list of open presses, not one.
  - Evidence: `test_an_unsaved_off_note_survives_pressing_on`.
- Finding: a laptop clock more than 12 s ahead refused every press.
  - Fix: the laptop reports its time, and Hub sets the expiry on that clock.
  - Evidence: `test_a_laptop_clock_that_is_wrong_does_not_break_the_button`.
- Finding: a refused press was shown as "a recording still holds the camera" and stored a note.
  - Fix: a press the laptop did not carry out is said as refused, with no note.
  - Evidence: `test_a_refused_press_is_not_a_recording_and_leaves_no_note`.
- Finding: pressing again after a lost answer lost the note.
  - Fix: the first press is finished by its own id, with its own time.
  - Evidence: `test_pressing_again_after_a_lost_answer_keeps_the_note_and_its_time`.

## Restart required

Needs Juniper's yes, in this order: orion-thought, orion-mind, orion-prediction, orion-cortex-exec, orion-durable-runs, then the laptop (pull, and recreate `orion-vision-retina`, because its mount changed), and orion-hub last.

The pull applies the new read right first (`SERVICE_GRANTS applied` in `~/.orion/post_pull_rebuild.log`). No SQL is run by hand.

Checked live on 2026-12-24 05:50 UTC, read-only: the camera program on the laptop runs with `RETINA_STREAM_ID=carbon`, the id Hub asks for, and the laptop's clock agrees with athena's.

## Live checks owed after the deploy

Until these pass, the path from Hub to the laptop stays UNVERIFIED:

- One press off stores one `camera_switch` row in `temporal_self_event`, and one press on stores one more.
- The laptop's camera light goes out before the card says "off".
- The camera line of the next chat turn says "turned off with Juniper's button in Hub at HH:MM, no frames since".
- Prime's catch-up lists the row.
- Once that row was read: allow `camera_switch` as citable evidence in `orion/understanding/evidence.py`. It starts excluded, as every new kind does, and that is not meant to last.

## Risks / concerns

- Severity: low
- Concern: Hub has no login. The route refuses callers from Docker networks, and other web pages cannot send its header, but any device on the home network or Tailscale can press the button. Rest mode has the same limit.
- Mitigation: a stronger check belongs to all of Hub, not to one button. Each press that lands leaves a note.

- Severity: low
- Concern: the "turned off" line has no time limit. If the camera is turned on at the laptop and no frame follows (shutter or lid closed), the line stays until a frame comes.
- Mitigation: both halves of the line stay true, the switch and the missing frames, and it carries the time and, after a day, the date. A limit would drop the true reason when the camera stays off for long.

- Severity: low
- Concern: the camera line is built in Hub for the chat in Hub, and that cache is cleared at once. The older chat verbs in orion-cortex-exec have their own cache, so their line can lag until it runs out.
- Mitigation: none needed. The delay ends by itself.

- Severity: low
- Concern: a restart of Hub, or of the camera program on the laptop, forgets a press whose answer was lost, so that note is lost. The card still shows how the camera stands.
- Mitigation: the window is seconds in the normal case.
