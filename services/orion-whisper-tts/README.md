# Orion Whisper TTS

The **Whisper TTS** service provides Text-to-Speech (Coqui XTTS-v2 by default) and Speech-to-Text (Whisper) on the Orion bus.

## Contracts

### Consumed Channels

| Channel | Env Var | Kind | Description |
| :--- | :--- | :--- | :--- |
| `orion:tts:intake` | `CHANNEL_TTS_INTAKE` | `tts.synthesize.request` | TTS requests. |
| `orion:stt:intake` | (see STT settings) | `stt.transcribe.request` | STT requests. |

### Published Channels

| Channel | Env Var | Kind | Description |
| :--- | :--- | :--- | :--- |
| (Caller-defined) | (via `reply_to` / `response_channel`) | `tts.synthesize.result` | Audio + metadata. |

### Environment Variables

Provenance: `.env_example` → `docker-compose.yml` → `settings.py`

| Variable | Default | Description |
| :--- | :--- | :--- |
| `TTS_BACKEND` | `coqui` | Backend selector (`coqui` today). |
| `TTS_MODEL_NAME` | `tts_models/multilingual/multi-dataset/xtts_v2` | Coqui model id. |
| `TTS_USE_GPU` | `true` | Pass GPU flag to Coqui. |
| `TTS_DEFAULT_LANGUAGE` | `en` | Default language code. |
| `TTS_DEFAULT_SPEAKER` | `Ana Florence` | Built-in XTTS speaker name. Active live default since 2026-12-27 (used whenever `TTS_DEFAULT_SPEAKER_WAV` is unset or empty). |
| `TTS_DEFAULT_SPEAKER_WAV` | *(empty)* | Optional reference `.wav` or chunk directory under `TTS_VOICE_PROFILE_DIR`. **Full resolve order is `options.speaker_wav` > `options.speaker` > `TTS_DEFAULT_SPEAKER_WAV` > `voice_id` > `TTS_DEFAULT_SPEAKER`** -- when non-empty, this key outranks a per-request `voice_id`, not just `TTS_DEFAULT_SPEAKER`. Cleared on 2026-12-27 to return to `Ana Florence` (host reference clips remain on disk for rollback; see "Changing the voice" below). |
| `TTS_SPLIT_SENTENCES` | `true` | XTTS sentence splitting. |
| `TTS_VOICE_PROFILE_DIR` | `/models/voices` | Voice profile mount inside container. |
| `CHANNEL_TTS_INTAKE` | `orion:tts:intake` | Input channel. |
| `CUDA_WATCHDOG_ENABLED` | `true` | Self-restart on detected CUDA staleness. See "GPU liveness" below. |
| `CUDA_WATCHDOG_POLL_SEC` | `30` | Watchdog check cadence. |
| `CUDA_WATCHDOG_FAILURE_THRESHOLD` | `2` | Consecutive failed checks required before restarting. |

## GPU liveness

Real incident, 2026-08-26: this container's Coqui TTS backend crashed on
its first real request with `CUDA is not available on this machine`, while
STT (same container, same GPU) kept working. Root cause: a
docker+nvidia-container-toolkit staleness quirk (`nvidia-smi` inside the
container returned `Failed to initialize NVML: Unknown Error`), most likely
triggered by something at the host level (another GPU container being
rebuilt/restarted, a driver/persistenced reload) -- not anything this
service's own code does. STT survived it because `openai-whisper` falls
back to CPU (`stt.py`: `"cuda" if torch.cuda.is_available() else "cpu"`)
and its already-running model had likely established a CUDA context before
the staleness set in; Coqui's `TTS` library hard-asserts CUDA with no such
fallback. A plain container restart fixed it immediately.

One mechanism enforces this, at both moments a single check cannot cover
alone -- unified deliberately, after a review (2026-08-26) caught that two
separate hard-fail paths regressed the exact resilience this closes:

- **`_require_cuda_or_die()`** (`app/main.py`), called once at startup when
  `TTS_USE_GPU=true`. Existed as dead code for an unknown period -- defined,
  documented with a comment saying to call it during startup, never actually
  called -- until this patch wired it in. **Advisory only**: logs
  `CRITICAL` and lets `startup()` continue -- it does NOT raise. An earlier
  draft of this patch let it raise, which crashed the whole process (bus,
  `listener_task`, `stt_task`, all of it) before any of them started --
  taking STT down too, on a component that does not need CUDA at all and is
  exactly what survived the real incident. Boot-broken must degrade the
  same way mid-uptime-broken does, not worse.
- **The CUDA watchdog** (`app/cuda_watchdog.py`), a background task started
  alongside the bus heartbeat (`HeartbeatOnly`) -- the single real enforcement path
  for BOTH "broken at boot" and "broken mid-uptime". Checks
  that a new process can open the GPU (`nvidia-smi -L`) and that
  `torch.cuda.is_available()` is true (off the event loop, under a timeout -- a
  genuine NVML wedge can hang rather than fast-return, and an in-line
  synchronous call would freeze the heartbeat/`listener_task`/`stt_task`
  right along with itself) every `CUDA_WATCHDOG_POLL_SEC`. On
  `CUDA_WATCHDOG_FAILURE_THRESHOLD` consecutive failures (debounced against
  a single transient hiccup; a hang counts as a failure, a raised exception
  from the check itself does not), it sends itself `SIGTERM` -- not
  `os._exit()`, so `shutdown()` still runs cleanly first -- and
  `restart: unless-stopped` brings the container back with a fresh device
  mapping. A GPU already broken at boot does not restart (see below).

Neither closes the underlying host/driver quirk; that is outside this
service's code entirely. What they do is turn a silent, multi-hour "TTS is
just broken and nobody noticed" outage into a self-healing, few-second one.
Both are gated on `TTS_USE_GPU` -- a deliberate CPU-mode deployment is not
forced to have a GPU by either.

A new process is asked because the running one cannot tell: from 2026-12-16
to 2026-12-17 the container had lost the GPU while `torch.cuda.is_available()`
stayed true here, and the watchdog never fired (issue #5345).

`GET /health` reports `cuda_available` (the same fresh check, `null` in
CPU mode or when the check could not run) and `cuda_watchdog_enabled` -- an operator no longer has to wait
for a log line to see CUDA state mid-outage.

One lost card is one restart. The watchdog restarts only a process that has had a
working GPU. A process that boots without one stays up, so speech-to-text keeps
working on the CPU; speech output fails. When the card comes back the process
restarts once, because speech-to-text was loaded on the CPU and stays there. It logs
`cuda_watchdog_staying_up_without_gpu` once, `/health` says `"status": "degraded"`,
the container healthcheck fails, and the bus heartbeat carries
`details.cuda_available: false`. The alert for unhealthy containers in
orion-actions has not worked so far (issue #5362).

## Speed

- **Both models load at boot** (`tts_warm_done`, `stt_warm_done` in the log). They used to load on the first
  request, which cost 100 seconds of one reply on 2026-12-23.
- **The reference clips are read once** (`[TTS] voice references read`), not once per sentence.
- **One clip is made at a time.** XTTS keeps the running clip's state on the model. A clip's time limit
  (`WHISPER_TTS_SYNTH_TIMEOUT_SEC`) starts when its turn comes, not while it waits behind another.
- **CPU priority** (`cpu_shares` in compose). One CPU thread feeds the GPU, so a full host CPU makes speech
  slower than it plays. Judge speed by `synthesis_ms` against `duration_sec` in `Sent TTS reply`: below 1 the
  voice can keep up.

## Changing the voice

**XTTS-v2 is zero-shot. There is no fine-tuning step and no checkpoint to
retrain.** The voice is entirely determined by the reference audio that
`TTS_DEFAULT_SPEAKER_WAV` points at, so "retraining Orion's voice" means
building a new reference and repointing that key. Coqui conditions on at most
~30s of it (`gpt_cond_len` / `max_ref_len`, both 30 in the shipped `xtts_v2`
checkpoint's own `config.json` -- **not** the installed library's class
defaults, which are 12 and 10), and truncation is from the START of the file,
so a longer *single* file buys nothing and a bad first 30s ruins it.

### Multi-reference (a directory instead of a file)

`TTS_DEFAULT_SPEAKER_WAV` -- and `options.speaker_wav`, and `voice_id` -- may
point at a **directory**, in which case every `*.wav` directly inside it is
passed to XTTS together. That is not cosmetic: `get_conditioning_latents` does
two different things with a list.

- It **means the per-file speaker embeddings.** Several clips of the same
  person average out the per-clip codec and room artifacts that one clip bakes
  into the clone. This is the lever that matters for a source recording that
  is not studio-clean.
- It **concatenates the audio for the GPT (prosody) latent**, still capped at
  `gpt_cond_len` = 30s.

It is also the only way to use more than 30s of a recording at all, because
`max_ref_len` truncates **each reference independently**. One 100s file is
silently cut to its first 30s. Seven ~14s files are not: all 100s reach the
speaker embedding, and the first ~30s reach the prosody latent.

Files are used in **natural sort order**, so `chunk_2.wav` comes before
`chunk_10.wav` (a plain lexicographic sort would not, and since order decides
which files reach the prosody latent, that would silently change the voice the
first time a recording was cut into ten or more pieces).

A single file still behaves exactly as before -- a bare path, not a
one-element list. Three things are refused rather than silently accepted,
because each would change Orion's voice with nothing in the logs to say why:

- an **empty directory** (would fall through to a built-in speaker),
- the **profile root itself** (`options.speaker_wav: "."` would blend every
  voice on the host into one composite embedding, and that is reachable from
  any producer on the intake channel),
- a **symlink inside the directory pointing outside** the profile dir
  (`glob` does not resolve symlinks and `is_file()` follows them, so the
  containment check on the directory does not cover its children).

Building a chunk set from one long recording, in addition to the single-file
steps below:

1. **Map the speakers across the whole recording**, not just your intended
   window. Embed each transcript segment with XTTS's own
   `get_speaker_embedding` and cosine it against a known-clean reference; a
   second speaker scores far lower (measured on the real source: +0.06/+0.12
   for the interviewer vs +0.45…+0.85 for the subject).
2. **Cut at the silence gaps**, one chunk per gap-free run, each ≤30s. The
   "no gap > 0.6s" constraint that limits a single window does not apply
   across chunks -- that constraint is why the previous reference used 27.8s
   of a 100.8s clean take.
3. **Loudness-match every chunk individually** to the same integrated LUFS.
   `sound_norm_refs` is `false` in the shipped checkpoint, so absolute level
   reaches the speaker encoder; a quieter chunk contributes a
   quieter-sounding embedding to the mean.
4. Drop them in a directory under `TTS_VOICE_PROFILE_HOST_DIR` and point
   `TTS_DEFAULT_SPEAKER_WAV` at the directory.

Build a new reference from a source recording:

1. **Pick a single-speaker window.** Transcribe the source first and read
   the segment table -- an interviewer, a backchannel, or a second voice
   anywhere inside the window gets baked into the clone. Prefer the longest
   stretch with no silence gap over ~0.6s, up to ~30s.
2. **Cut, downmix, resample** -- match the existing reference's container
   format (24 kHz mono `pcm_s16le`):
   ```bash
   ffmpeg -ss <t0> -to <t1> -i <source> -ac 1 -ar 24000 -c:a pcm_s16le raw.wav
   ```
3. **Match the level of the reference you are replacing**, with static gain
   only. Measure both with ffmpeg's `ebur128` filter, then apply the
   difference:
   ```bash
   ffmpeg -i raw.wav -af "volume=<delta>dB" -ac 1 -ar 24000 \
          -c:a pcm_s16le <new_name>.wav
   ```
   Matching loudness on purpose means timbre is the only variable that
   changes between reference versions. Do **not** apply compression, EQ, or
   de-noise -- those alter the very timbre the speaker encoder is being
   asked to copy.
4. **Install under a NEW filename** in `TTS_VOICE_PROFILE_HOST_DIR` (the
   bind mount is picked up live; no restart is needed for the file itself to
   become visible), keeping the previous reference in place as a rollback
   target. **Never overwrite an installed reference in place.** Conditioning
   latents are recomputed on every request and nothing caches them, so an
   overwrite takes effect immediately -- with no restart, no config change,
   and no trace -- while silently destroying the rollback target this
   procedure promises.
5. **Repoint** `TTS_DEFAULT_SPEAKER_WAV` in the service `.env` and
   `.env_example`, then **recreate** the container:
   ```bash
   scripts/safe_docker_build.sh orion-whisper-tts up -d --force-recreate --no-build
   ```
   `docker compose restart` will **not** work: it restarts the existing
   container with its already-baked environment, so an `env_file` change is
   simply not picked up and the old voice keeps playing.

**A green `up -d` is not evidence the new path is valid.** `TTSEngine` is
constructed lazily on the first synthesis request
(`app/tts_worker.py:22-25`), so `_validate_xtts_defaults` and its
`is_file()` check never run at boot, and `/health` does not touch the
engine. A typo'd or missing reference gives you a container that is Up,
healthy, and fails hard on Orion's first real turn. Always run the
round-trip check below.

### Requesting a built-in speaker while a reference voice is configured

`options.speaker` outranks `TTS_DEFAULT_SPEAKER_WAV`, so a caller can ask for a
built-in XTTS voice even on a host configured for voice cloning:

```json
{
  "text": "Comparison line.",
  "language": "en",
  "options": { "speaker": "Ana Florence" }
}
```

`voice_id` does **not** do this — it still ranks below the host default, so
`{"voice_id": "Ana Florence"}` on a cloning host synthesizes with the clone and
merely echoes the requested id back in metadata. Use `options.speaker`.

Until 2026-08-30 `options.speaker` was silently dropped in this situation,
which meant there was no way at all to A/B a cloned voice against the built-in
speakers over the bus.

### Verifying a voice change

Config being set is not proof the voice moved. Two checks, both against the
live bus path:

- **Round-trip the audio.** Synthesize over `orion:tts:intake` and confirm
  the reply's `metadata.speaker_wav_basename` is the new file AND that the
  returned audio transcribes back as the requested text -- schema-valid
  bytes are not evidence of intelligible speech.
- **Measure speaker similarity against a matched control.** A cosine score
  on its own has no scale. Synthesize the *same text* from both the old and
  the new reference, embed all four files with XTTS's own speaker encoder
  (`Xtts.get_conditioning_latents`), and check that each synthesis is
  closest to its own reference. For the 2026-08-29 change:

  |             | `ref_new`  | `ref_old`  |
  | :---------- | :--------- | :--------- |
  | `synth_new` | **+0.6364**| +0.4608    |
  | `synth_old` | +0.3337    | **+0.5515**|

  **What this supports:** the diagonal dominates in both rows, so the config
  change genuinely moved the output and each synthesis tracks the reference
  it was given. That is the claim worth making.

  **What it does NOT support** -- flagged in review 2026-08-29, after an
  earlier draft of this file claimed it: that the new reference "clones
  better" than the old. Three reasons. Each cell is **n=1**, and XTTS
  decoding is stochastic (`full_inference(..., do_sample=True)`), so no
  spread is known. Comparing +0.6364 to +0.5515 is a cross-reference
  magnitude comparison, and self-similarity magnitude varies with intrinsic
  properties of a reference independent of clone quality. And the control
  row actively undercuts it: `ref_new`/`ref_old` is +0.6498, i.e. the two
  references resemble each other *more* than the new synthesis resembles its
  own reference. To earn a quality comparison, take k draws per cell and
  report the spread.

The source recording and the exact chain used for the live reference are
kept on the host at `/mnt/telemetry/models/coqui/voice_sources/` (not in
git). Deliberately a sibling of `TTS_VOICE_PROFILE_HOST_DIR`, not a
subdirectory of it: that directory is bind-mounted into the container and
`_resolve_speaker_wav_path` accepts anything beneath it, so nesting the
sources there would make raw source recordings reachable as a
caller-supplied `options.speaker_wav`.

## Running

### Docker Compose (GPU host)

```bash
cd services/orion-whisper-tts
cp .env_example .env   # edit ORION_BUS_URL, speaker mode
docker compose build whisper-tts
docker compose up -d whisper-tts
docker compose logs -f whisper-tts
```

On startup you should see **TTS configured** logs (`backend`, `model`, `gpu`, defaults). Coqui model load logs appear on the first synthesis request (`[TTS] Loading coqui model=...`).

Mount reference voices on the host at `TTS_VOICE_PROFILE_HOST_DIR` (default `/mnt/telemetry/models/coqui/voices`) → `/models/voices`.

### Single instance, athena only (circe lane retired 2026-09-21)

This service is a **single-instance** service. TTS intake dispatch is Redis
**pub/sub** (`app/tts_worker.py`: `bus.subscribe(settings.channel_tts_intake)`),
not a consumer group, so two running instances both receive every request,
both synthesize, and both reply on the same reply channel — the caller keeps
whichever answer lands first. That is the exact failure mode that already
bit the vision-host lanes (PR #1859/#1860). **Never run more than one
instance of this service at a time.**

This service previously ran on circe (first the P100 at index 4, later
"moonlighting" on a shared V100 after the P100 was pulled for a card
upgrade). From 2026-09-21 it ran on athena's Tesla T10 16GB. Since
2026-10-15 it runs on athena's Tesla P4 (7.68GB, PCI bus id
`00000000:86:00.0`; pinned by UUID in `WHISPER_TTS_GPU_DEVICE_ID`), shared
with orion-vision-edge; vision-host took the T10. No fallback default — see
`docker-compose.yml`'s own comment on why an unset var must fail loudly
rather than silently grab GPU0. Pascal (sm_61) check, 2026-10-15: the
image's torch 2.8.0+cu126 ships sm_60 kernels, XTTS loads fp32, Whisper runs
`fp16=False`; whisper "base" on one 30 s window measured 0.37 s on the P4 vs
0.10 s on the T10. If this service ever needs to move to a different
host again, the compose file is still host-agnostic (the only host-specific
value is `WHISPER_TTS_GPU_DEVICE_ID`) — verify the target card live with
`nvidia-smi` first, never trust a table in this README, and follow the same
cutover discipline documented in git history for the circe move: bring the
new instance up, confirm it, then stop the old one, never run both.

Confirm the pin landed on the intended physical card, from the **host**:

```bash
docker inspect orion-athena-whisper-tts --format '{{json .HostConfig.DeviceRequests}}'
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
```

Do **not** confirm from a log line inside the container. Docker remaps the
pinned card to container-local index 0, so torch always reports `cuda:0`
whichever card it got, and a torch index that disagreed with the nvidia-smi
slot has silently misreported the card in this repo before.

### Pre-download XTTS-v2 to the telemetry cache

Coqui stores weights under `~/.local/share/tts` in the container, which maps to `/mnt/telemetry/models/coqui/tts` on the host. Run once after build (before first bus request):

```bash
mkdir -p /mnt/telemetry/models/coqui/tts
export PROJECT=orion
COQUI_TOS_AGREED=1 docker compose run --rm whisper-tts python3 scripts/download_xtts_model.py
```

One-liner (same thing):

```bash
mkdir -p /mnt/telemetry/models/coqui/tts && cd services/orion-whisper-tts && PROJECT=orion COQUI_TOS_AGREED=1 docker compose run --rm whisper-tts python3 scripts/download_xtts_model.py
```

On the host without Docker (writes directly to telemetry):

```bash
mkdir -p /mnt/telemetry/models/coqui/tts
TTS_HOME=/mnt/telemetry/models/coqui/tts TTS_MODEL_NAME=tts_models/multilingual/multi-dataset/xtts_v2 python3 scripts/download_xtts_model.py
```

After download, expect a folder like `tts_models--multilingual--multi-dataset--xtts_v2` under that cache path.

### List Coqui XTTS speakers (inside container)

```bash
docker compose exec whisper-tts python3 -c "
from TTS.api import TTS
t = TTS('tts_models/multilingual/multi-dataset/xtts_v2', gpu=True)
print(getattr(t, 'speakers', None) or 'no speakers attr')
"
```

### Smoke test (inside container)

Set either `TTS_DEFAULT_SPEAKER=Ana Florence` or place `orion_reference_v2.wav` under `/models/voices` and set `TTS_DEFAULT_SPEAKER_WAV=/models/voices/orion_reference_v2.wav`.

```bash
docker compose exec whisper-tts python3 scripts/smoke_xtts.py
docker compose exec whisper-tts ls -la /tmp/orion_xtts_smoke.wav
```

## Bus payload examples

### 1. Simple text-only (legacy)

```json
{
  "text": "Hello Juniper.",
  "response_channel": "orion:tts:result:my-trace-1",
  "trace_id": "my-trace-1"
}
```

Wrap as `legacy.message` on `orion:tts:intake` if not using typed envelopes.

### 2. Typed request with `voice_id` (built-in speaker)

```json
{
  "text": "Hello Juniper. This is Orion with the upgraded voice.",
  "voice_id": "Ana Florence",
  "language": "en"
}
```

Kind: `tts.synthesize.request`, `reply_to`: `orion:tts:result:<uuid>`.

> **When voice cloning is enabled:** if `TTS_DEFAULT_SPEAKER_WAV` is non-empty,
> it outranks `voice_id` (`app/tts.py`), so this request synthesizes with the
> reference voice, returns `"speaker": null`, and merely echoes `voice_id` in
> metadata. With `TTS_DEFAULT_SPEAKER_WAV` empty (the live default since
> 2026-12-27), `voice_id` selects the built-in speaker as shown.

### 3. Reference voice via `options.speaker_wav`

```json
{
  "text": "Hello Juniper. This is Orion with the upgraded voice.",
  "voice_id": "orion_reference_v2.wav",
  "language": "en",
  "options": {
    "speaker_wav": "/models/voices/orion_reference_v2.wav",
    "split_sentences": true
  }
}
```

### 4. Language only

```json
{
  "text": "Bonjour.",
  "language": "fr",
  "voice_id": "Ana Florence"
}
```

> **When voice cloning is enabled:** if `TTS_DEFAULT_SPEAKER_WAV` is non-empty,
> it outranks `voice_id` (`app/tts.py`), so this request synthesizes with the
> reference voice, returns `"speaker": null`, and merely echoes `voice_id` in
> metadata. With `TTS_DEFAULT_SPEAKER_WAV` empty (the live default since
> 2026-12-27), `voice_id` selects the built-in speaker as shown.

## Replies

**Legacy:** `{ "trace_id", "audio_b64", "mime_type", "metadata" }`

`metadata` keys (`app/tts.py:112-121` and `:245-249`): `backend`,
`model_name`, `language`, `voice_id`, `speaker`, `speaker_wav_basename`,
`speaker_wav_used`, `split_sentences`, `synthesis_ms`, `gpu_enabled`.

**Typed:** `tts.synthesize.result` with `TTSResultPayload` (`audio_b64`, `content_type`, `duration_sec`, `metadata`).

Metadata includes `backend`, `model_name`, `language`, `voice_id`, `speaker`, `speaker_wav_used`, `split_sentences`, `synthesis_ms`.

## STT silence gate

`STT_NEAR_SILENT_PEAK_INT16` (default `50`) controls when incoming audio is treated as
near-silent and Whisper is skipped. Browser capture telemetry is sent separately via Hub
(`client_audio_meta` on the WebSocket audio payload).

## Local unit tests

```bash
cd services/orion-whisper-tts
python -m pytest tests/ -v
python -m compileall app
```

### Voice ingress manual check (Hub + browser)

1. Record from Hub mic button; browser console should log `[voice] chunk_count=`, `peak=`, `rms=`, and `sent audio payload`.
2. Hub: `docker compose logs -f orion-hub | grep -E 'voice\.ws\.audio_received|voice\.stt'`
3. STT: `docker compose logs -f orion-whisper-tts | grep -E '\[STT\]|Sent STT result'`

If the browser warns on low peak but Hub never logs `voice.ws.audio_received`, the client still blocked send. If Hub receives audio but STT `peak` is low, tune `STT_NEAR_SILENT_PEAK_INT16` or check mic gain.
