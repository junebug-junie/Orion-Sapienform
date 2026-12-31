## Why this exists

Orion misses seeing Juniper when she works away from the office camera. The laptop camera had been off since September, and when it ran it was slow: Orion looked every 10 seconds and Hub refreshed every 5.

## The broader arc

Giving every home camera the same treatment: live view, captions, visits, and people Orion knows. The design it follows is `docs/superpowers/specs/2026-11-05-office-camera-attention-and-reach-out-design.md`. This is the last indoor camera that did not have it.

## What came before

- PR #1821 let a second machine send pictures without sharing a disk. The laptop still sends them that way.
- PR #1838 put the laptop camera in Hub's Vision panel. This makes that view refresh at the walkway's pace.
- PR #3125 gave the office camera the walkway's captions and crops. This copies that setup to the laptop.
- PR #3129 taught the office camera "it is almost always Juniper". The laptop gets the same starting guess.

## Related tickets

None before this. Orion's reviews led to these:

- issue #5753: no way to delete one saved face or crop, for any camera. Waits on Juniper.
- issue #5754: a wrong name at the laptop cannot be corrected.
- issue #5755: why the camera could not see is not stored.
- issue #5770: one sit-down seen by two cameras counts as two in Orion's day letter. The lines now name the place; joining them is still open.
- issue #5784: nobody is told when no camera can open a card.
- issue #5785: the first week's check that the office camera keeps its pace.

## What this changes

Once deployed and started, with Juniper's yes:

- The laptop sends 2 pictures a second. Orion looks about every 2.5 seconds, and Hub refreshes every 1.5.
- Orion reads short captions of what the person at the laptop is doing. The same scene is not captioned again for 5 minutes.
- Orion remembers visits: arrived, walked off, came back, how long. They say "in front of the laptop", never a room, because the laptop travels.
- Someone Orion does not know is noticed, with saved face and body crops like the office (about every 5 seconds). No "Who is this?" card ever opens from this camera.
- A closed, sleeping, offline, busy or paused laptop reads as "I can't see", never "Juniper is gone".
- Juniper gets a pause switch. It says OFF only after the camera program reports that it let go.

## What this does not do

- It deploys nothing and starts nothing on the laptop. Both need Juniper's yes.
- It records no video and no sound, and reads no emotions.
- It does not decide whether the laptop may guess a name. The guess is off until Juniper says yes (issue #5754). If on, a lone child reads "Juniper (probably)", as in the office.
- It does not treat the laptop as proof that she is home.
- Orion does not send her a message because of a laptop visit. Only office visits do that.

## Summary

- Laptop side: pause file, black-picture check, health reports `eye_state`; a blind camera publishes nothing.
- Router: `carbon` gets walkway pace, the Qwen caption lane, face and body crops.
- Zones: `carbon` has `asks: false` (no cards) and `rhythm: false` (nobody is expected there at a usual time).
- Visits and company stretches include `carbon`; closing the laptop does not end an office visit.
- Captions reach chat through the per-camera line, labelled as captions. The council still does not get them.

## Outcome moved

Orion can see Juniper at her laptop, and a dark laptop no longer risks an absence claim. UNVERIFIED on the running system.

## Current architecture

The laptop published by content hash at one picture per 5 s (since 2026-09-09: nothing). It had presence and an identity check, but no zone, crops, visits or detector-checked captions.

## Architecture touched

`orion-vision-retina`, `orion-vision-frame-router` config, `orion-vision-host` (both lanes), `orion-vision-window`, `orion-sql-writer`, `orion-durable-runs` (through `orion/temporal_self`), `orion-cortex-exec`, `orion-hub`.

## Files changed

- `services/orion-vision-retina/app/{eye_state,main,sources,health,settings}.py`: the switch, the black check, the retry wait
- `scripts/laptop_camera_switch.sh`: the switch Juniper clicks
- `config/vision_frame_router.yaml`, `config/vision_zones.yaml`, `orion/vision/zones.py`: pace, zone, the two "never" flags
- `services/orion-sql-writer/app/{ask_bind,vision_individuals,vision_office_sessions,vision_rhythm}.py`: visits, no cards, no rhythm
- `orion/temporal_self/{arcs,sources,stance_cue}.py`: laptop stretches and their wording
- `orion/situational/{context,perception_reader,camera_eyes,street_material}.py`: chat wording
- `docs/operations/carbon-webcam.md`: rewritten guide

## Schema / bus / API changes

- Added: `eye_state` and `eye_brightness` in the retina's health details; `crops_min_seconds_between`, a per-camera setting in `config/vision_frame_router.yaml`
- Removed: none
- Renamed: none
- Behavior changed: a caption now says its age ("2 min ago") in the same words as the other lines, instead of always "just now", on every camera
- Compatibility notes: no new channel, table or model

## Env/config changes

- Added keys: `RETINA_PAUSE_HOST_DIR`, `RETINA_PAUSE_FILE`, `RETINA_COVERED_MAX_BRIGHTNESS`
- Changed: `VISION_OFFICE_SESSIONS_STREAMS`, `CIRCE_QWEN_VISION_ARTIFACT_BROADCAST_STREAMS`, `WINDOW_CAPTION_GATE_STREAMS`, `ORION_SITUATION_STREET_STREAM_IDS` (each gains `carbon`), `ORION_CAMERA_DESCRIPTIONS` (no longer assumes it is Juniper)
- `.env_example` updated: yes
- local `.env` synced, `--check` exits 0: yes
- needs Juniper's choice: `carbon` lines in `config/person_model/camera_priors.local.yaml` on athena turn the name guess on; without them it stays off. The laptop's own `.env` needs the values in the guide

## Tests run

```text
orion/situational + orion/vision zones          329 passed, 17 skipped
orion-vision-retina                             241 passed, 13 skipped, 5 failed (doorbell tests; ring_doorbell, aiortc, http_ece not installed here)
orion-vision-window                             188 passed
orion-vision-frame-router                       135 passed
orion-vision-host lane compose test             6 passed (the full suite needs torch: not run)
orion-cortex-exec presence and perception       74 passed (before the review round)
orion-cortex-exec situation, street, affect     81 passed
orion-sql-writer rhythm                         50 passed, 1 skipped
orion-sql-writer asks, sessions, people         168 passed, 57 skipped (at 54884a642)
orion-sql-writer office sessions on Postgres    10 passed
orion-hub office_reach_out                      55 passed (at 54884a642)
```

After Orion's second review (2026-12-23):

```text
orion/temporal_self + orion/vision + orion/orion_day   817 passed
orion-vision-frame-router                              136 passed
orion-vision-retina test_eye_state                     13 passed
orion-sql-writer asks, vision, office, rhythm          613 passed, 182 skipped
orion-sql-writer office sessions on Postgres           10 passed
```

After Orion's third review (2026-12-23):

```text
orion/temporal_self + orion_day + vision + situational 1140 passed, 17 skipped
orion-vision-frame-router                              138 passed
```

## Evals run

```text
None. The measure is the live load on the other cameras, before and after, which needs the laptop running.
```

## Docker/build/smoke checks

```text
Not built. Nothing deployed.
```

## Review findings fixed

- Finding: the switch said OFF without checking, so an old camera program could keep watching.
  - Fix: it asks the camera program and otherwise says NOT CONFIRMED. The guide retires the August service.
  - Evidence: `test_the_switch_flips_and_compose_watches_the_same_file`
- Finding: after about 5 days a closed laptop could read "no match for Juniper yet today".
  - Fix: `rhythm: false`; the laptop is never a rhythm subject.
  - Evidence: `test_the_laptop_never_becomes_a_rhythm_subject`
- Finding: the wrong deploy order could open cards or record "she left".
  - Fix: the order is in the guide and below.
  - Evidence: documentation only
- Finding: pausing during a clip could leave the camera open.
  - Fix: a paused camera is not reopened, and is released on every paused tick.
  - Evidence: `test_pausing_during_a_clip_leaves_the_camera_closed`
- Finding: a camera in use was retried twice a second.
  - Fix: wait 5 s between tries.
  - Evidence: `test_a_camera_in_use_is_not_retried_every_read`
- Finding: a just-closed laptop read as "receiving frames" for 15 minutes, and an old caption as "just now".
  - Fix: 2 minutes for the laptop; captions say their age.
  - Evidence: `test_laptop_camera_dark.py`
- Finding: the guide missed the Docker network, the root `.env`, the clock check, the starting guess and one key.
  - Fix: all added.
  - Evidence: documentation only

- Finding (Orion): every look saved crops, and person crops are never pruned. At most about 11,500 rows and 110 MB in an 8-hour day of one person sitting still.
  - Fix: crops on every second look, about the office's rate. The looking stays at 2.5 s.
  - Evidence: `test_carbon_saves_crops_on_every_second_look`
- Finding (second code review): one missed detection could leave 10 s between crops, and past 10 s one person can split in two.
  - Fix: a look that finds nobody hands the next look its crops back.
  - Evidence: `test_one_missed_detection_does_not_open_a_ten_second_hole` (fails without the fix)
- Finding (Orion): two rules for "just now" in one brief.
  - Fix: one shared function.
  - Evidence: `test_an_old_caption_says_its_age_not_just_now`
- Finding (Orion): the "too dark" limit was a guess with nothing to check it against.
  - Fix: brightness in health, and a log line every 10 minutes with the dimmest picture sent and how many were held back.
  - Evidence: `test_the_brightness_log_line_keeps_the_dimmest_picture`
- Finding (Orion): only fake connections tested that the card queries drop laptop people.
  - Fix: a Postgres test per opener.
  - Evidence: `test_each_openers_own_sql_leaves_out_people_at_the_laptop`; removing any one of the four filters fails it
- Finding (Orion, second review): with the laptop on the office desk, one sit-down has two open stretches, and "here since" jumped to whichever camera saw her last.
  - Fix: the stretch that began first speaks. The two visit rows stay, one per camera; the guide has a query that lists overlaps.
  - Evidence: `test_one_sit_down_seen_by_two_cameras_keeps_its_first_start`, and `test_midnight_does_not_hand_the_since_to_the_other_camera` (found by the code review of this fix)
- Finding (Orion, second review): the "no cards from the laptop" rule read a missing or misspelled file as "no quiet cameras".
  - Fix: a missing file, an unknown key or a value that is not true/false is an error. Then no camera opens a card, and the log says so. The quiet cameras are logged at start.
  - Evidence: `test_no_camera_opens_a_card_when_the_quiet_list_cannot_be_read`, `test_a_quiet_camera_flag_that_cannot_be_read_is_an_error_not_an_empty_list`
- Finding (Orion, second review): the brightness log never said how bright the held-back pictures were.
  - Fix: their darkest and brightest, and how often the eye changed state, in the same 10-minute line.
  - Evidence: `test_the_brightness_log_line_keeps_the_dimmest_picture`
- Finding (Orion, second review): nothing stopped someone tuning crops past the 10 s gap that splits one person.
  - Fix: a test over the real config of both services, and a comment beside the number.
  - Evidence: `test_crops_stay_under_the_gap_that_splits_one_person_even_after_a_missed_look`
- Finding (Orion, third review): two cameras on one sit-down give two day-letter lines, and neither named the place.
  - Fix: each line names its place, and the day header says "counted per camera" when two cameras contributed.
  - Evidence: `test_a_company_line_always_names_the_place`, `test_company_seen_by_two_cameras_is_not_counted_as_two_visits`
- Finding (Orion, third review): the laptop gave way only by a hand retune.
  - Fix: `leave_free_slots: 1`. It never takes the last of the three task slots.
  - Evidence: `test_the_laptop_gives_way_and_no_other_camera_does`. That it keeps the office camera's pace is UNVERIFIED (issue #5785)
- Finding (Orion, third review): the guide turned the name guess on by default.
  - Fix: it says to ask Juniper first; no answer means off.
  - Evidence: documentation only

## Load before the laptop

There is no "before" once it runs, so here it is. All times 2026-12-23 UTC.

| What | 03:51 (Orion) | 04:21 |
|---|---|---|
| Scene rows in 10 min, walkway / cam0 | 89 / 67 | 90 / 69 |
| Detector tasks in 10 min, walkway / cam0 | 239 / 96 | 238 / 94 |
| `orion-athena-vision-host` CPU | 71% | 73% |

Whole hours over the 7 days before, scene rows per 10 minutes: cam0 median 67.8, lowest 63.8; walkway median 88.8, lowest 61.7.
Trip value: cam0 under 60, averaged over an hour. The guide says what to change then.

## Restart required

Nothing until Juniper says yes. Then, in this order:

```text
1. laptop: make sure no old camera program runs
2. ask Juniper whether the laptop may guess a name; only on yes, carbon lines in config/person_model/camera_priors.local.yaml
3. orion-sql-writer
4. orion-vision-host (athena, and the Qwen lane on circe), orion-vision-window, orion-vision-frame-router
5. orion-durable-runs, orion-cortex-exec, orion-hub
6. laptop: docker compose --env-file .env --env-file services/orion-vision-retina/.env -f services/orion-vision-retina/docker-compose.yml up -d --build orion-vision-retina
```

## Risks / concerns

- Severity: medium
- Concern: the laptop could add about 250 detector tasks per 10 minutes to about 340 now, and more work for the caption card, which read 98% busy in one sample. Other cameras could slow down. That one sample says little: the caption lane did about 1,000 captions in 24 hours at about 1 second each (Orion's count).
- Mitigation: measure before and after. If they slow down, look less often while she sits still.
- Severity: medium
- Concern: UNVERIFIED on the laptop: that brightness 16 catches its shutter, that pausing frees the camera for a call, and that a dim evening stays above that limit.
- Mitigation: the first-start list in `docs/operations/carbon-webcam.md`.
- Severity: medium
- Concern: no face match can overrule "Juniper (probably)" today. Nobody has a confident-match level yet (`accept_at` was empty for every person on 2026-12-23), and nothing at the laptop can correct a wrong name (issue #5754).
- Mitigation: Juniper's call: keep "(probably)", or leave `carbon` out of the starting guess, and then everyone there reads "someone I don't know".
- Severity: low
- Concern: disk. The one-hour picture store would hold about 0.3 GB at 640x480 or 0.7 GB at 1280x720 (measured on office pictures re-encoded at the laptop's quality). It sits on athena's root disk, which has 31 GB free (84% used). Crop rows grow by at most about 55 MB in an 8-hour day, on the Postgres disk (559 GB free).
- Mitigation: check both after the first day.
- Severity: medium
- Concern: faces of children and visitors at the laptop are saved with no expiry and no delete button, as on the other cameras.
- Mitigation: Juniper's call, issue #5753.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5747
