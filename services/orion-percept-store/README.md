# orion-percept-store

Short-lived, content-addressed storage for camera frames, and (since
2026-08-22) short audio/video clips for AffectGPT.

A percept exists so a model can look at (or listen to) it **once**. The
interpretation is the durable artifact; the picture or clip is not. This
service exists to make that true structurally instead of by intention.

## Why this is not Hub

Hub already serves a content-addressed store at `/api/chat/attachments/{sha256}`,
and `orion-llm-gateway` already knows how to fetch from it. Reusing it would
have been fewer moving parts, and it is the wrong call:

| | Hub chat attachments | percept store |
| :--- | :--- | :--- |
| content | files a person chose to upload | camera frames of a private home |
| retention | indefinite | **1 hour**, swept in-process (the car's pictures: up to 50 hours, see below) |
| served by | Hub, which holds the docker socket | its own process, no socket |

Three different answers, so: two stores. The separation is enforced by
`AttachmentRefV1.kind` (`"image"` vs `"percept"`), which the gateway reads to
pick a base URL. An unset `LLM_GATEWAY_PERCEPT_BASE_URL` **refuses** rather
than falling back to the chat base — silent reuse is the failure that would
matter.

## Contract

```
POST   /percepts            raw bytes  -> {"sha256", "mime", "bytes", "keep_seconds"}
GET    /percepts/{sha256}   -> the bytes, or 404 if absent/expired
DELETE /percepts/{sha256}   -> {"deleted": true|false}  (needs the keep key)
GET    /stats               count, bytes, oldest age, also for long-kept and
                            normal apart; retention  (never hashes)
GET    /healthz /readyz
```

`X-Orion-Percept-Token` gates POST, GET and DELETE of percepts if `PERCEPT_STORE_TOKEN` is set. Empty
disables the check, which is acceptable only on a closed tailnet.

Accepted content is an explicit allow-list (`PERCEPT_ALLOWED_MIMES`),
sniffed from the bytes themselves, never the caller-declared Content-Type
(`app/storage.py::sniff_mime`) -- anything else is refused with HTTP 415.
`image/jpeg`, `image/png`, `image/webp` from the original design;
`audio/wav`, `video/mp4` added 2026-08-22 for
`services/orion-vision-retina/app/clip_capture.py`'s AffectGPT clips
(live-verified round-trip both ways, see that service's README).

## The car's pictures may stay longer

A picture from Orion's car can stay for up to **50 hours** instead of one. At
night the day's drives are replayed, and a look that was unclear is looked at
again. 50 hours lets two nightly runs fit, so a night that fails can be tried
again. Juniper said yes to this on 2026-12-29. The design is
`docs/superpowers/specs/2026-12-29-body-house-map-design.md`, parts 1 and 8.

**Every other camera keeps one hour.** So do all sound and video, whoever sends
them.

- **Asking:** send `X-Orion-Percept-Keep-Token` on the POST. It must equal
  `PERCEPT_KEEP_LONG_TOKEN`, a key only the car's planner has. A wrong key, or no
  key configured, is not an error: the picture gets the normal time.
  `keep_seconds` in the answer says which it was.
- **The end is fixed at the first storing.** It is written beside the picture in
  `<sha>.keep`. Storing it again, with or without the key, never moves the end.
  Near its end, a picture that is stored again can be gone before it is read:
  check `keep_seconds`.
- **First storing** is the mtime of `<sha>.mime`. That file is written once, while
  the picture's own mtime is refreshed by every store. If plain stores kept a
  picture alive for so long that the 50 hours are nearly over, the key gives no
  more than the normal time, and never past 50 hours plus one normal retention.
- **The cap is in the code** (`KEEP_LONG_CAP_SECONDS`). A higher setting is cut to
  it, with a warning at start.
- **Turning it off** (`PERCEPT_KEEP_LONG_SECONDS=0` or an empty key) brings kept
  pictures back to one hour at the next sweep. A lower setting shortens them.
  A setting that is not longer than the normal retention counts as off.
- **A missing, broken or absurd `.keep`** means the normal retention.
- **Deleting:** `DELETE` needs the same key, and the shared token if one is set.
  Without the key, or with none configured, the answer is 403. This is how the
  pictures of a place that Orion forgets are removed.

## The properties that matter

- **Non-enumerable.** The only caller-supplied component of a read is a
  64-char hex digest. No directory to traverse, no name to guess: you can only
  ask for a hash you already hold. `/stats` reports size, never hashes.
- **Verified on read.** Bytes are re-hashed and refused on mismatch. A
  content-addressed store returning the wrong content is worse than one
  returning nothing.
- **Sniffed, not trusted.** The declared content-type is ignored; the mime is
  read from magic bytes, because that value ends up in a model prompt.
- **Expiring by default.** The sweep runs at boot and on a timer, so "we will
  add retention later" cannot happen. Age is mtime and a re-store refreshes it,
  so "old" means *not seen recently*, not *first seen long ago* — a frame still
  being requested is not swept out from under an in-flight interpretation.

## Operating

```bash
cd <worktree> && scripts/safe_docker_build.sh orion-percept-store up -d --build
curl localhost:8021/stats
```

`PERCEPT_STORE_DIR` must never point at `HUB_CHAT_ATTACHMENT_DIR`.

Raise `PERCEPT_RETENTION_SECONDS` only with a reason you would be happy to read
back in six months. The default is short on purpose.

## Not done yet

Capture agents still publish a local `image_path`; nothing writes to this store
automatically. The next patch adds `sha256` to `VisionFramePointerPayload` so a
node with no shared filesystem — carbon, or any future camera — can feed the
pipeline. See the seeing-Juniper design doc.
