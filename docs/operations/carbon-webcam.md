# Orion's laptop camera (carbon)

The webcam on Juniper's laptop, `carbon-x1`, as one of Orion's live cameras. Stream id: `carbon`.

**Starting, updating or stopping anything on the laptop needs Juniper's yes.** It is her personal machine. An agent on
athena can reach it with `ssh juniper@carbon-x1` (checked 2026-12-23; the August version of this page said SSH was refused,
and that is no longer true). So whoever deploys can also do the laptop steps below, after her yes. Closing the lid or the
shutter needs her hands.

## What it does

- Sends 2 pictures a second. Orion's detector looks about every 2.5 s, and Hub's live view refreshes every 1.5 s.
- Captions what the person in front of it is doing. The same scene is not captioned again for 5 minutes.
- Records visits: arrived, walked off, came back, how long. Labels say "in front of the laptop", never a room, because
  the laptop travels. It never proves she is home (`carbon` stays out of `WINDOW_SIGHTING_HOME_STREAMS`).
- Saves face and body vectors about every 5 s while someone is there, and a crop picture at most every 10 s. They are kept
  until someone deletes them by hand: there is no delete button and no expiry, for any camera. They live on athena, the
  pictures in `/mnt/telemetry/orion-vision-host/crop_thumbs`, the face and body vectors in the Postgres table
  `vision_crop_observation`. Whole pictures are not kept (see below).
- Notices someone it does not know, and opens **no** "Who is this?" card about them (`asks: false` in
  `config/vision_zones.yaml`).

With the name guess on (step 2 of the deploy order), one person alone at the laptop reads "Juniper (probably)". The faces of
the visit then check that guess against the pictures Juniper labelled (`services/orion-sql-writer/app/visit_faces.py`): they
fit -> "Juniper (from the face)"; they are clearly someone else's -> "someone I don't know"; not clear -> "(probably)" stays.
Chat says who is there from the last ten minutes only. The laptop's row for the whole visit is a record of the visit.
The office camera works the same way. Known limit: a person whose face is not seen well still reads "(probably)", and a wrong
visit cannot be corrected at the laptop (issue #5754): no card
opens, and the motion-story page shows only the walkway and the doorbell. Leaving `carbon` out of
`camera_priors.local.yaml` turns the guess off; then everyone there, Juniper too, reads "someone I don't know".

## Pause it

```bash
scripts/laptop_camera_switch.sh            # off; run it again for on
scripts/laptop_camera_switch.sh install    # adds an "Orion camera on/off" app icon, once
```

Or press **Turn laptop camera off** on the "Orion's Vision" card in Hub. It flips the same switch over the bus, and leaves
Orion a note ("The laptop camera was turned off with Juniper's button in Hub"). The note starts no chat. While the camera stays off, the camera
line of every chat turn says that, and when. The terminal command and the app icon leave no note: Orion
then reads only that no frames arrive. If the laptop is asleep or offline, Hub says that it got no answer, and that the
camera may still be on.

The switch is a file, `~/.orion-camera/paused`. While it exists the camera is let go, so a video call can use it, and it
stays off across restarts. It needs no network and nothing from athena.

The switch says OFF only after the camera program itself reports that it let go (it asks `127.0.0.1:8027`). If it says
**NOT CONFIRMED**, treat the camera as on, and run `docker stop orion-vision-retina`.

Paused, lid closed, asleep, offline, or in use by another program: the laptop sends no picture, and after 2 minutes Orion
reads "I can't see" (a chat may reuse a description up to 5 minutes old). Never "Juniper is gone". Orion also never
expects her at the laptop at a usual time (`rhythm: false`), so a closed laptop is not "no Juniper yet today".

## Set it up

The laptop needs outbound access to athena only: `100.92.216.81:6379` (the bus) and `100.92.216.81:8021` (the picture
store). Nothing reaches the laptop inbound.

In `services/orion-vision-retina/.env` on the laptop (`cp .env_example .env` if there is none):

```ini
ORION_BUS_URL=redis://100.92.216.81:6379/0
RETINA_SOURCE_TYPE=webcam
RETINA_SOURCE=/dev/video0
RETINA_VIDEO_DEVICE=/dev/video0
RETINA_CAMERA_ID=carbon-webcam
RETINA_STREAM_ID=carbon
RETINA_FRAME_MODE=percept_store
RETINA_PERCEPT_STORE_URL=http://100.92.216.81:8021/percepts
RETINA_FPS=2.0
JPEG_QUALITY=75
RETINA_CLIP_ENABLED=false
# Full paths: use the laptop's own home and repo folders.
RETINA_PAUSE_HOST_DIR=/home/juniper/.orion-camera
RETINA_HTTP_PORT=8027
ORION_HOST_REPO_ROOT=/home/juniper/Orion-Sapienform
```

Before the first start, on the laptop:

```bash
mkdir -p ~/.orion-camera                            # or Docker creates it owned by root and the switch cannot write to it
systemctl --user disable --now orion-retina         # the August version ran this way and ignores the switch; "not loaded" is fine
docker network inspect app-net >/dev/null 2>&1 || docker network create app-net
test -f .env || touch .env                          # the command below reads a root .env too
timedatectl show -p NTPSynchronized                 # must say yes: a clock 20 s slow drops every caption
```

**Order matters when this is first deployed.** athena first, laptop last:

1. Make sure no old camera program runs on the laptop. It would send black pictures, which read as "she left".
2. **Ask Juniper first: may the laptop guess a name?** Do not pick for her (issue #5754).
   - Yes: on athena, add `carbon` to `config/person_model/camera_priors.local.yaml` (copy the lines from the example file).
     One person alone reads "Juniper (probably)", a child leaning in too, and nothing can correct it yet.
   - No, or no answer yet: leave the file alone. Everyone alone at the laptop, Juniper too, reads "someone I don't know".
     She can say yes later; that needs a rebuild of `orion-sql-writer`.
3. Deploy `orion-sql-writer` before `orion-vision-host`. The old sql-writer would open cards about people at the laptop.
   Then check its log for `camera_cards quiet_streams=['carbon']`. If it says `camera_cards_blocked`, no camera can open a
   card: stop and fix that before going on.
4. Deploy the other athena and circe services, then update and start the laptop.

**Changing it later.** `config/vision_zones.yaml` (`asks`, `rhythm`) and `config/person_model/` are copied into the
`orion-sql-writer` image, so a change there needs a rebuild of that service, not only a restart. The router reads
`config/vision_frame_router.yaml` from the primary checkout: set `enabled: false` under `carbon` and recreate
`orion-vision-frame-router`, no rebuild. The fastest off switch is the one on the laptop.

Start it, from the repo root. **Always name the service**: a bare `up` on this file also starts the doorbell camera.

```bash
docker compose --env-file .env --env-file services/orion-vision-retina/.env -f services/orion-vision-retina/docker-compose.yml up -d --build orion-vision-retina
```

The compose file restarts it after a reboot (`restart: unless-stopped`). To stop it for good:
`docker stop orion-vision-retina`.

## Check it from athena

```bash
psql -h localhost -p 55432 -U postgres -d conjourney -c "SELECT stream_id, count(*) FROM vision_scene_inventory WHERE observed_at > now() - interval '10 min' GROUP BY 1;"
```

`carbon` should be in the list.

At the first start, before leaving it running:

1. Other cameras, once it has run for an hour. This gives rows per 10 minutes, averaged over the hour:

   ```bash
   psql -h localhost -p 55432 -U postgres -d conjourney -c "SELECT stream_id, round(count(*) / 6.0, 1) AS per_10_min FROM vision_scene_inventory WHERE observed_at > now() - interval '1 hour' GROUP BY 1;"
   ```

   Before the laptop it read about 68 for `cam0`, and
   no hour of the week before averaged under 63. If `cam0` averages under 60 for an hour, the laptop is taking its place
   (all cameras share 3 task slots, first come first served; the laptop already leaves one of them to the others,
   `leave_free_slots: 1`). The first week's readings go on issue #5785: the session that deploys checks after the first
   hour, then once a day. `walkway` reads about 90, but had an
   hour at 62 without the laptop, so it cannot be the trigger. The laptop is the one that should give way: in
   `config/vision_frame_router.yaml`, under `carbon`, set `min_seconds_between_tasks_per_camera` in both tiers and
   `crops_min_seconds_between` to 3.9, then recreate `orion-vision-frame-router`.
2. Captions: tasks per hour and seconds per caption on the Qwen lane, before and after.
3. Close the lid. Within about 2 minutes this must show a `carbon` row with `to_state` = `unknown` (the camera's name is in
   `presence_id`):

   ```bash
   psql -h localhost -p 55432 -U postgres -d conjourney -c "SELECT occurred_at, presence_id, from_state, to_state FROM vision_presence_transition WHERE presence_id = 'carbon' ORDER BY occurred_at DESC LIMIT 5;"
   ```

   If it is missed, "has been in front of the laptop since" can stand for up to 25 minutes.
4. Pause it, then open a video call: the call must get the camera.
5. Close the shutter: `eye_state` at `http://127.0.0.1:8027/health` on the laptop must say `covered`.
6. After one normal evening, on the laptop: `docker logs orion-vision-retina 2>&1 | grep eye_brightness`. There is a line
   every 10 minutes. `held_back_brightness` is the darkest and brightest of the pictures it dropped. With the shutter open,
   `held_back` must be 0. If it is not, set `RETINA_COVERED_MAX_BRIGHTNESS` between the brightness of the closed shutter
   (step 5's line) and the darkest picture of a real evening. 16 was picked by hand, not measured on this laptop. A high
   `state_changes` means the room hovers around the limit. The limit applies to any camera run as a webcam; today that is
   only this one.
7. One sit-down at the desk is seen by two cameras, so it is two rows, one per camera. This lists the overlaps:

   ```bash
   psql -h localhost -p 55432 -U postgres -d conjourney -c "SELECT o.session_id AS office, l.session_id AS laptop, o.started_at, l.started_at AS laptop_started, o.reached_out_at, l.reached_out_at AS laptop_reached_out FROM vision_office_session o JOIN vision_office_session l ON o.stream_id = 'cam0' AND l.stream_id = 'carbon' AND o.started_at < coalesce(l.ended_at, now()) AND l.started_at < coalesce(o.ended_at, now()) ORDER BY o.started_at DESC LIMIT 20;"
   ```

   `laptop_reached_out` must always be empty: only the office row can become a message or a want.

**Why it could not see is known only on the laptop.** Paused, covered or no picture is in `http://127.0.0.1:8027/health` and
the container's log there. Athena stores that the camera went dark (`unknown`), never why (issue #5755).

## On-demand affect clip capture (AffectGPT, 2026-08-22)

Port 8022 below matches carbon's own venv/systemd port above -- fine on a
dedicated laptop. **If deploying the Docker path on a shared host instead**
(e.g. athena, which can also run retina for the room camera), check
`.env_example`'s `RETINA_HTTP_PORT` comment first -- confirmed live
2026-08-22 that `orion-athena-cortex-gateway` already owns 8022 there;
the Docker compose default is 8027 for exactly that reason.

A second, separate HTTP surface on this same service:
`POST http://127.0.0.1:8022/capture/clip` records a few seconds of video
(v4l2) and audio (pulse/PipeWire mic) **concurrently**, uploads both to
`orion-percept-store` (now accepts `audio/wav`/`video/mp4`, not just
images), and returns their sha256 refs. See
`services/orion-vision-retina/README.md` for the full contract.

**Live-verified on carbon, 2026-08-22** -- the actual evidence, not just the
claim (CLAUDE.md's own "runtime truth beats config truth" bar, review
finding 2026-08-22: an earlier version of this note asserted "confirmed"
with no artifact attached):

```text
video_sha256=051a73480d23e38076188bf363b2a62dfe2cbff8f0c328810a25541db1d5e991
  video_bytes=115757  ffprobe: h264, 640x480, nb_frames=94, duration=7.966667s
audio_sha256=d7c4b1e48d81549b0eeca5b748c6833f30aad9027818bcabbc18506b45ec446b
  audio_bytes=256412  ffprobe: pcm_s16le, 16000Hz, mono, duration=8.010438s
```

Both blobs independently re-fetched from percept-store with `curl` and
re-hashed with `sha256sum` -- exact match against the sha256 the capture
response reported, both directions (chain-of-custody, not just "the API said
ok"). First real run also surfaced and fixed a genuine `/dev/video0`
contention bug against the continuous presence loop (`pause_device()`, see
the vision-retina README) -- not something a mock or fixture could have
caught. A same-session dark/quiet capture was checked frame-by-frame
(5 frames spanning the full clip, `cv2.imread(..., IMREAD_GRAYSCALE).mean()`)
and confirmed a real room condition (camera covered), not a pipeline bug.

**Bus-reachable twin, same day**: `orion:exec:request:RetinaClipCaptureService`
(reply on `orion:retina:clip:reply:<corr_id>`) does the identical capture
over the bus instead of HTTP, for a caller with no network path to carbon at
all -- which is every caller except one on this exact tailnet segment, since
"nothing needs to reach carbon inbound" (above) is the whole security
posture. This is how Hub's "Affect check" button reaches carbon: Hub calls
`orion-juniper-affective-state` (circe), which bus-RPCs retina, fetches the
resulting blobs from percept-store, and hands them to `orion-affectgpt-worker`
-- see that service's README for the full chain. **This IS now consumable
end-to-end** via that path; the HTTP route's sha256 refs alone are still not
(no local worker fetch-by-hash from a bare curl).

This is a materially different, more sensitive capability than the presence
frames above (see the amended "No facial affect" bullet below) — off by
default (`RETINA_CLIP_ENABLED=false`) and gated by a shared-secret token
(`RETINA_CLIP_TOKEN` / header `X-Orion-Retina-Token`) once enabled, because
unlike everything else on this service, a POST here triggers a live
recording. Extra setup beyond the base install above:

```bash
sudo apt install ffmpeg   # or your distro's equivalent -- not pulled in by
                           # requirements.txt, which is Python-only
pactl list sources short   # confirm the mic source name (RETINA_CLIP_AUDIO_INPUT)
ls /dev/video*             # confirm the camera device (RETINA_CLIP_VIDEO_DEVICE)
```

Add to `services/orion-vision-retina/.env` (see `.env_example` for the
full set): `RETINA_CLIP_ENABLED=true`, `RETINA_CLIP_TOKEN=<pick one>`, and
adjust `RETINA_CLIP_VIDEO_DEVICE`/`RETINA_CLIP_AUDIO_INPUT` if the defaults
above don't match. Verify:

```bash
curl -X POST "http://127.0.0.1:8022/capture/clip?target_stream_id=carbon" \
  -H "X-Orion-Retina-Token: <same value>"
# expect: {"ok": true, "video_sha256": "...", "audio_sha256": "...", ...}
# target_stream_id is REQUIRED and must equal this instance's own
# RETINA_STREAM_ID (2026-08-22, camera-identity guarantee) -- omitting it
# or getting it wrong returns {"ok": false, "error_code": "wrong_camera"}.
```

## What this does not do

- **Nothing is written to the laptop's disk.** Pictures are encoded in memory. If athena is unreachable the picture is
  dropped, not saved for later.
- **Whole pictures expire in an hour** on athena (`orion-percept-store`). Captions, visits, and face and body crops stay.
- **No video or sound recording.** `RETINA_CLIP_ENABLED=false`. The section above describes that path; turning it on needs
  Juniper's separate yes.
- **No emotion reading.** The stream says who is there and what they are doing, not how they feel.
- **Screens behind her are in the picture.** Blanking them is decided but not built.
