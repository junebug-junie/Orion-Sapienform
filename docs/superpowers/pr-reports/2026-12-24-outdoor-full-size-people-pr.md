## Why this exists

Orion cannot recognize people outside, because the good picture of them is thrown away. The camera host finds a person at full size, looks for a face once, and keeps a copy 160 pixels high. A face in that copy is about 15 to 20 pixels wide, so no better model can ever read it again. Inside, a second problem showed on 2026-12-24: Orion stopped asking "is that you?" when two people's faces fitted almost equally well.

## The broader arc

Orion should recognize anyone Juniper has labelled, at every camera. The plan is in `docs/superpowers/specs/2026-12-24-recognize-anyone-one-push-design.md`, which is part of this pull request. Juniper asked on 2026-12-24 for the design and a reasonably sized first build together. Later parts: better outdoor faces and the albums, one belief per person and visit, and one sitting where Juniper checks about 60 past visits before any new name is spoken.

## What came before

- PR #5835 stores what a newer face model (AdaFace) sees, silently. The two trials here use it.
- PR #5843 lets chat say "Juniper (from the face)" from her own labelled pictures. This one makes that harder to use as a reason not to ask.
- PR #5838 added the button that deletes one saved picture. It now deletes the full-size one too.

## Related tickets

- Nobody could delete one saved face or person picture (issue #5753). The new pictures follow the same delete.
- When Juniper corrects a name, what Orion already said or remembered stays wrong (issue #5788). Not solved here. The design says it must be solved before any new name is spoken.
- Somebody has to check that the laptop camera does not slow the other cameras (issue #5785). This adds a file write per outdoor person picture, so the reading after the deploy matters.

## What this changes

- Every picture of a person who walks past the doorbell or the walkway is kept, small and at full size. That includes the first look, which was never kept before.
- Somebody who stays in one spot gets one picture per 10 seconds, as before, and full-size ones for the first 5 minutes only.
- Deleting a picture in the Hub removes both files.
- Orion may ask "is that you?" again when Juniper's face barely leads somebody else's, or when the newest minutes fit somebody else better. The words "Juniper (from the face)" stay.
- When Orion asks in that case, the text they get says the face fits Juniper but does not settle it. The old text said they had no identity read, right beside a line that named her.
- All ways of asking who is at one camera share one 20-minute pause. Before, one sitting could be asked twice in it.

## What this does not do

- Orion recognizes nobody new yet. This keeps the pictures and measures what can work.
- Old outdoor pictures stay small. They cannot be rescued.
- It does not add the promised alarm for when the job that writes room visits stops. That is in the next part.
- It does not store new face readings for Juniper's labelled pictures. She said yes to that once a trial looked right. It is in the next part.
- The Hub does not show the full-size pictures.
- Nothing is proven on the running system yet. It needs a deploy.

## Summary

- `orion-vision-host` writes `<thumb dir>/full/<thumbnail hash>.jpg` for passing people at the cameras in `VISION_FULL_CROP_STREAMS` (doorbell, walkway).
- `Whereabouts` (in memory) tells a passing person from one who stays put. At most 5,000 full-size pictures per camera and day.
- `orion/vision/room_visit.py`: `near_tie` is set unless the face leads by 0.05 and the newest minutes lead too.
- `orion/situational/context.py`: a near-tie never silences the question, and the question has its own wording beside a face-based name.
- Trial 1: enlarging a small face 3 times helps up to about 20 pixels. At 12 pixels, 161 of 196 faces are found, against 12.
- Trial 2: a live face and its saved copy give nearly the same vector (303 pairs, median cosine 0.98), for faces of 60 pixels or more.

## Outcome moved

- Outdoor person pictures that a better model can read later: from none to every picture of a passing person.
- Replay of the whole rule over 13 laptop visits: a face on the full bar silenced the question in 542 minutes before, and in 295 now. With a turn every minute that is 41 asks against 31.
- On the 17 real chat turns of 2026-12-24 whose face said Juniper, 13 could now ask. The 20-minute pause would let about 4 through in 70 minutes.

## Current architecture

Before: one 160-pixel picture per camera and label every 10 seconds, only on the router's "triggered" tier. Any positive lead of a face silenced the question.

## Architecture touched

`orion-vision-host` (crop step, picture delete), the shared `orion/vision/room_visit.py` and `orion/situational/context.py`. No bus channel, no table.

## Files changed

- `services/orion-vision-host/app/crop_embeddings.py`: full-size files, `Whereabouts`, prune of both folders
- `services/orion-vision-host/app/picture_files.py`: delete removes the full-size file first
- `services/orion-vision-host/app/runner.py`, `app/settings.py`, `docker-compose.yml`, `.env_example`, `README.md`: wiring and the key
- `orion/vision/room_visit.py`, `orion/situational/context.py`: the clear lead and the question's wording
- `services/orion-sql-writer/evals/face_model_trial/`: `small_faces.py`, its result (counts only), README
- `docs/superpowers/specs/2026-12-24-recognize-anyone-one-push-design.md`: the design
- Tests beside each

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `thumb_ref` is now set more often for people at the outdoor cameras, also on the baseline tier. A visit's picture is its newest one, so it is now more often the last picture of somebody leaving.
- Compatibility notes: `RoomVisit` has a new field with a default.

## Env/config changes

- Added keys: `VISION_FULL_CROP_STREAMS=doorbell,walkway` (empty = off)
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced: yes, `--check` is green for `orion-vision-host`
- skipped keys requiring operator action: none

## Tests run

```text
pytest orion/vision/tests/test_room_visit.py orion/situational/tests services/orion-cortex-exec/tests/test_situation_perception_context.py
  426 passed, 19 skipped. test_age_boundary_is_inclusive_of_the_threshold failed on main whenever a run took a second to reach it,
  because it took its clock when the file was loaded. It now takes it at the read.
orion-vision-host tests, inside its own image, without network
  451 passed, 5 skipped, 6 failed. The same 6 fail on origin/main in the same image (one needs huggingface.co, five are in
  test_run_identity_face.py).
pytest tests/test_adaface_is_silent.py services/orion-sql-writer/tests -k "face or adaface or visit"
  134 passed, 31 skipped
```

## Evals run

```text
small_faces.py, 209 pictures, 16 people: results/2026-12-24-small-faces.json. Table in the design.
embed.py on the laptop's live export: 303 of 303 embedded. Pair cosine: 5% 0.968, median 0.980. Same nearest person 303 of 303.
  Only 3 pairs under 60 px (0.78 to 0.92), so nothing is claimed for small faces. The bundle holds real people and is not committed.
```

## Docker/build/smoke checks

```text
docker compose config renders VISION_FULL_CROP_STREAMS. No image was built, nothing was deployed.
```

## Review findings fixed

- Finding: the first look at every passer-by was not kept, because it always comes on the baseline tier.
  - Fix: a new or moved person is kept on both tiers.
  - Evidence: `test_the_first_look_at_somebody_is_kept_and_it_is_always_a_baseline_one`
- Finding: a figure that reads as a person all day could write a full-size file every 2 seconds, forever.
  - Fix: `Whereabouts`, 5 minutes of full size per spot, and a daily cap.
  - Evidence: `test_a_figure_that_never_moves_does_not_fill_the_disk`, `test_a_camera_has_a_daily_share`
- Finding: a face could still silence the question when the newest minutes fitted somebody else better.
  - Fix: the newest minutes must lead too.
  - Evidence: `test_a_face_that_barely_leads_is_a_near_tie`
- Finding: beside "Juniper (from the face)" the question said there was no identity read.
  - Fix: its own wording.
  - Evidence: `test_a_near_tie_is_said_but_never_silences_the_question`
- Finding: the trial did not count wrong names, though the design's gate asks for them.
  - Fix: counted, also at one fixed bar, and run again. The gate is not fully met, and the design says so.
- Finding: some texts were out of date.
  - Fix: docstring, `.env_example`, README and design.
- Finding (Orion, round 2): after a deploy nobody could count near-ties, and a missing number looked like one.
  - Fix: each turn stores `perception_face_fit`: clear, near_tie or unmeasured. The design has a query that counts asks per sitting.
  - Evidence: `test_the_turn_keeps_which_reason_asked`, `test_a_face_that_barely_leads_is_a_near_tie`
- Finding (from Orion's round 2 and a second review): "is that you?" had two reasons, each with its own 20-minute pause, so one sitting could be asked twice in one pause.
  - Fix: both reasons share one pause per camera. The question for a dark camera keeps its own.
  - Evidence: `test_one_pause_covers_every_way_of_asking_who_is_at_this_camera`
- Finding (Orion, round 2): the daily cap did not hold back small pictures of a person whose box wobbles.
  - Fix: after the cap, small pictures go through the 10-second limit again. Failed full-size writes count too.
  - Evidence: `test_a_camera_has_a_daily_share`, `test_a_folder_that_refuses_full_size_pictures_does_not_open_the_gate_for_small_ones`
- Finding (second review): the acceptance query ran into the 60-second limit and could hide a third ask.
  - Fix: rewritten, and run on the live table.
- Finding (Orion, round 2): a day with no writes looked the same as a quiet day.
  - Fix: one log line per full-size picture, with the count so far.
  - Evidence: `test_each_full_size_picture_leaves_one_log_line_and_a_failed_one_none`
- Finding (Orion, round 2): when the live face check did not recognize her, Orion was told only that the face fits.
  - Fix: the text says both.
  - Evidence: `test_a_near_tie_is_said_but_never_silences_the_question`
- Finding (Orion, round 3): the question's text listed three possible reasons and none was checked.
  - Fix: it names only what this turn measured.
  - Evidence: `test_the_question_names_only_the_reasons_this_turn_measured`
- Finding (Orion, round 3): "more than 2 asks in a sitting" would fail any long sitting.
  - Fix: 3 asks within 60 minutes with one person seen. The design says what counts when few turns come.
- Accepted (Orion, round 3): somebody unknown who arrives within 20 minutes of a question is asked about up to 20 minutes late.
- Not fixed, accepted: the daily count starts again after a restart. There is no button to delete everything from one stretch of time. A visit's picture is now more often the last one. And if the message about a picture is lost, its files stay with no row, as the small ones already do.

## Restart required

From the primary checkout after the merge, only with Juniper's yes. The pull rebuilds what changed:

```bash
git pull --ff-only
```

By the rebuild plan: orion-vision-host, orion-cortex-exec, orion-sql-writer, orion-durable-runs, orion-hub, orion-thought, orion-mind. The camera caption copy of orion-vision-host is rebuilt too, because its folder changed.

## Risks / concerns

- Severity: low
- Concern: more files on disk. About 40 full-size pictures a day per camera at the traffic of the last 14 days, 125 on the busiest day. The worst day on record (2026-10-15, a figure that read as a person) would have been 3,255. The cap allows about 300 MB a day.
- Mitigation: the still-person rule, the cap, and `VISION_FULL_CROP_STREAMS=` turns it off.
- Severity: medium
- Concern: full-size pictures of visitors and children are kept until Juniper deletes them.
- Mitigation: same rules as the small ones, only on athena, not served by the Hub. The delete was tested on files, not yet live.

- Severity: medium
- Concern: Orion may ask "is that you?" several times in one long sitting when two faces are close.
- Mitigation: 20 minutes between asks. Each turn now stores the reason, and the design fixes beforehand what counts as too much.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5881
