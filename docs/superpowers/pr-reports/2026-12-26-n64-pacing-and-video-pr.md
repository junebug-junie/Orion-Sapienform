## Why this exists

N64 games like Majora's Mask and GoldenEye 007 were running in slow motion (~46 fps live median, with stutters and occasional freezes) even though the container had plenty of unused CPU quota (`nr_throttled=0`, using 4 to 6 of 20 CPUs). Three software bottlenecks inside `services/orion-retro` and `orion/retro/probe.py` were wasting frame time and throwing away spare budget on uneven N64 frames.

## The broader arc

This continues the `orion-retro` playable service arc introduced in `docs/superpowers/specs/2026-10-18-retro-playable-authority-design.md`, keeping N64 playable at full speed in the hardened CPU-only container without adding a GPU or weakening container isolation.

## What came before

- PR #3520 added N64 support using Mupen64Plus-Next with Angrylion software rendering and analog sticks.
- PR #3765 raised Angrylion to 16 render threads under a 20-CPU container quota for GoldenEye's microcode.
- PR #3766 switched the RSP plugin from interpreted CXD4 to the jttl (`parallel`) JIT RSP to clear GoldenEye's single-threaded display-list wall.
- PR #3767 changed the frame loop to log transient hitches as `stutter` and only hard-pause after `DEADLINE_STALL_SECONDS` (2 s). This PR removes the remaining frame-pacer, Python video, and software VI-blur bottlenecks that still held live play around 42–47 fps.

## Related tickets

No open GitHub issues track N64 frame pacing or VI overlay performance (searched open issues for `n64`, `goldeneye`, `angrylion`, `stutter`, and `deadline_overrun`).

## What this changes

GoldenEye 007 and Majora's Mask run near full 60 fps instead of ~42–47 fps in the same hardened `orion-retro` container, with crisp native 320x237 pixels and without false stutters on uneven 20/30 Hz internal render cadences. Measured inside the `orion-retro-retro` image on real operator save states, paced wall-clock speed moved from 42.1 to 59.7 fps on GoldenEye 007 and from 43.5 to 59.2 fps on Majora's Mask, both with zero stutters and zero overruns. Live production play is not yet verified until the branch is merged and `orion-retro` is rebuilt.

## What this does not do

- Does not change CPU quota, thread count, memory limits, or Docker container isolation.
- Does not add GPU or Vulkan rendering (ParaLLEl-RDP remains out of scope for the GPU-less container).
- Switching Angrylion VI overlay from `Filtered` to `Unfiltered` removes N64's original software VI blur and dedithering in favor of sharper native pixels.

## Summary

- Allow up to `DEADLINE_SLIP_FRAMES` (3 frames, ~50 ms) of carryover in `services/orion-retro/app/worker.py` so uneven 20/30 Hz N64 frames (one heavy 3D render frame followed by 1–2 cheap frames) hold 60 fps average without sleeping away the cheap frames, while capping catch-up bursts after real stalls and still tripping `stutter` and `deadline_overrun` on sustained degraded uneven cadences.
- Defer SHA-256 frame hashing out of 60 Hz `retro_run` in `services/orion-retro/app/media.py` to `refresh_frame_hash()` on the 10 Hz status tick, use contiguous single-call video copies and `memoryview` decimation, and speed up `CoreProbe._video` hashing in `orion/retro/probe.py` with zero-copy buffers producing bit-identical digests.
- Set `mupen64plus-angrylion-vioverlay` to `Unfiltered` in `services/orion-retro/settings.py` so Angrylion renders native 320x237 directly instead of upscaling to 640x240 for software blur that `media.py` immediately decimated back down.
- Add regression tests covering uneven 60 fps N64 cadence, within-slip jitter, degraded uneven cadence stall/overrun detection, stall burst capping, `MediaProbe` deferred hashing, `restore()` dirty-flag clearing, odd-width and padded 16-bit decimation, and `worker.run(..., media=...)` status hashing.

## Outcome moved

- Paced real-worker FPS on operator save states inside `orion-retro-retro` (`--cpus 20`):
  - `goldeneye-007`: 42.1 fps -> 59.7 fps
  - `majoras-mask`: 43.5 fps -> 59.2 fps
- **Stutter and overrun counts cannot be compared across this change.** The old pacer counted any frame past its deadline and wrote `stutter` after three in a row. The new pacer counts a frame only when the loop is more than ~50 ms behind, and clears the count only when it has caught up. Part of "zero stutters" is that new definition. The hard pause changed too: it now needs 2 s behind and more than 25% of that time lost (below 45 fps). Compare `paced_fps` instead.
- Live fps before this change, for the after-deploy comparison. Source: the retained evidence journals from 2026-12-01 on, frames divided by seconds between `applied` rows 5 to 8 s apart, pauses excluded:

  | Game | Windows | p10 | p50 | p90 |
  |---|---|---|---|---|
  | `goldeneye-007-unlocked` | 1822 | 39.1 | 46.5 | 57.5 |
  | `goldeneye-007` | 100 | 42.5 | 46.0 | 54.1 |
  | `majoras-mask` | 1744 | 42.3 | 47.6 | 52.8 |

- The distribution of single-frame times was not recorded before or after. The benchmark kept only the mean, so that comparison is UNMEASURED.
- Input latency in the worker: new `input_age_ms` on each non-script `applied` evidence row, from receipt by the service to the end of the frame that used the input. On the simulated Majora's Mask cadence (38 + 4 + 4 ms) the worst case is 46.0 ms with the new pacer and 54.7 ms with the old one. The loop reads input right before each frame, so running behind removes sleep and queues nothing. On a real game this is UNVERIFIED until the deploy.

## Current architecture

`orion-retro` runs a spawned child worker (`services/orion-retro/app/worker.py`) hosting libretro cores through `orion/retro/probe.py` (`CoreProbe`) and `services/orion-retro/app/media.py` (`MediaProbe`). Previously, N64 ran Angrylion `Filtered` (640x240), `CoreProbe._video` hashed every 60 Hz frame row-by-row in Python (~2.0 ms), `MediaProbe._video` decimated every 60 Hz frame row-by-row (~1.9 ms), and `worker.py` reset `deadline = now` on every single late frame, causing cheap N64 frames to sleep away the budget needed by heavy 3D frames.

## Architecture touched

- `services/orion-retro/app/control.py` (`Arbiter.submit` keeps the receipt time of the oldest waiting input)
- `orion/retro/probe.py` (`CoreProbe._validate_video`, `CoreProbe._video`)
- `services/orion-retro/app/media.py` (`MediaProbe._video`, `MediaProbe.restore`, `MediaProbe.refresh_frame_hash`)
- `services/orion-retro/app/worker.py` (`DEADLINE_SLIP_FRAMES`, frame pacer loop, load/overrun resets, 10 Hz `refresh_frame_hash`)
- `services/orion-retro/settings.py` (`Settings.core_host('n64')` options)
- `services/orion-retro/README.md`
- `services/orion-retro/tests/test_worker.py`, `test_media.py`, `test_n64.py`

## Files changed

- `orion/retro/probe.py`: extract `_validate_video` and replace per-row `C.string_at` hashing with zero-copy contiguous / `memoryview` slices sized strictly to `(height - 1) * pitch + row_size`.
- `services/orion-retro/app/media.py`: defer `frame_hash` to `refresh_frame_hash()` (10 Hz), clear `_hash_dirty` on `restore()`, use single-call `C.string_at` for contiguous `sx == 1` frames and `memoryview` decimation for `sx > 1`.
- `services/orion-retro/app/worker.py`: add `DEADLINE_SLIP_FRAMES = 3` bounded slip window, track stall episodes across cheap frames until catch-up (`now <= deadline`), reset stall state on `load` and `deadline_overrun`, call `refresh_frame_hash()` on 10 Hz status ticks.
- `services/orion-retro/settings.py`: add `'mupen64plus-angrylion-vioverlay': 'Unfiltered'` to N64 options and document benchmark rationale.
- `services/orion-retro/README.md`: document `Unfiltered`, `DEADLINE_SLIP_FRAMES`, lazy 10 Hz hashing, and update stale 3-frame pause line.
- `services/orion-retro/tests/test_worker.py`: add pacing, streaming, input-age and stall-window regression tests.
- `services/orion-retro/tests/test_media.py`: add 4 hashing, restore, padded, odd-width, and 16-bit decimation tests.
- `services/orion-retro/tests/test_n64.py`: pin `mupen64plus-angrylion-vioverlay == 'Unfiltered'`.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Added to evidence journal rows only: `input_age_ms` on `applied` rows from a controller (not script rows, not the browser reply).
- Behavior changed: N64 video frames stream at native ~320x237 (`Unfiltered`) instead of decimated 320x240 (`Filtered`); `MediaProbe` updates `frame_hash` on 10 Hz status ticks rather than every 60 Hz `retro_run` callback.
- Compatibility notes: `orion/retro/frames.py` and Hub's `retro-panel.js` dynamically handle arbitrary `<= 512x512` dimensions; N64 save-state compatibility (`rom_sha256` + `core_sha256`) is unchanged and verified by restoring existing operator `.state` files.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no (no env keys changed)
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: yes (`sync_local_env_from_example.py --check` exits 0; 0 keys changed)
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=<wt>:<wt>/services/orion-retro .venv/bin/python -m pytest tests/retro services/orion-retro/tests -q
-> 319 passed in 7.01s (2026-12-27, with the input-age and stall-window tests)

PYTHONPATH=<wt>:<wt>/services/orion-hub .venv/bin/python -m pytest services/orion-hub/tests/test_retro_frames.py services/orion-hub/tests/retro -q
-> 291 passed in 6.00s

.venv/bin/python scripts/check_env_template_parity.py orion-retro
-> env template parity: PASS (1 service(s) compared)

.venv/bin/python scripts/sync_local_env_from_example.py --check
-> PASS (0 keys added/changed in .env_example)

git diff --check
-> PASS (clean)
```

## Evals run

```text
Native NES pad eval inside orion-retro-retro with modified orion/retro mounted read-only:
  python3 -m orion.retro.pad_lab /tmp/orion-pad-lab.nes
  python3 -m orion.retro.pad_eval --core /opt/retro/core.so ...
-> PASS

Native SNES pad eval inside orion-retro-retro with modified orion/retro mounted read-only:
  python3 -m orion.retro.snes_pad_lab /tmp/pad-lab.sfc
  python3 -m orion.retro.snes_pad_eval --core /opt/retro/snes9x.so ...
-> PASS

Real paced worker benchmark (5 s each, --cpus 20, --pids-limit 64, --read-only, --network none) on operator save states:
  BASELINE goldeneye-007 : paced_fps=42.1 | stutters=1 | overruns=0
  FINAL    goldeneye-007 : paced_fps=59.7 | stutters=0 | overruns=0
  BASELINE majoras-mask  : paced_fps=43.5 | stutters=0 | overruns=0
  FINAL    majoras-mask  : paced_fps=59.2 | stutters=0 | overruns=0
```

## Docker/build/smoke checks

Verified inside the existing `orion-retro-retro` image with `--network none --read-only --user 1000:1000 --cpus 20 --pids-limit 64` and modified `orion/retro`, `services/orion-retro/app`, and `services/orion-retro/settings.py` mounted read-only. Dockerfile and compiled libretro cores were not modified; CI `retro-preflight.yml` builds the full image and runs the container checks.

## Review findings fixed

- Finding (High, 2026-12-27): The stall count cleared only when the loop fully caught up. A scene at 50 to 58 fps never does, so it hard-paused about every 2 s. On `main` the same scene keeps playing. Two hitches 6 s apart could also pause a healthy game.
  - Fix: A stall window hard-pauses only if more than `DEADLINE_LOST_SHARE` (25%) of its time was lost. Otherwise the next window starts afresh. A game that runs steadily at 45 to 59 fps now also keeps playing; `main` paused it.
  - Evidence: `test_slow_but_playable_scene_never_hard_pauses` (58, 55.6, 52.6 fps), `test_two_separate_hitches_do_not_pause_a_healthy_game`, `test_heavy_stall_after_long_mild_slowness_still_pauses`. All five cases fail with the share check removed. The real-core benchmark was not rerun after this fix.
- Finding (Medium, 2026-12-27): With that share check alone, one 0.3 to 0.5 s hitch in a 50 to 58 fps scene still paused the game in most positions.
  - Fix: The window's largest single loss is left out, and a window is judged only after three drops.
  - Evidence: `test_one_hitch_in_a_slow_but_playable_scene_does_not_pause` (12 positions), `test_near_frozen_core_still_pauses`. Each fails when its check is removed.
- Finding (Material): Flat 1D `mv.cast(code)[::sx]` fast path in `services/orion-retro/app/media.py` corrupted odd rows and shortened `video_bytes` for odd `width > 512` with `sy == 1`.
  - Fix: Added `and width % sx == 0` guard so odd widths use per-row slicing.
  - Evidence: `services/orion-retro/tests/test_media.py::test_media_probe_handles_padded_and_odd_width_and_16bit_decimation`.
- Finding (Material): Skipping odd-frame decimation on `sx > 1` broke `GET_CAN_DUPE` cores on 30 Hz / 20 Hz phase-locked or post-`restore()` duplicate frames.
  - Fix: Removed `capture_video` skipping completely from `media.py` and `worker.py` (standard N64 runs `sx == 1` under `Unfiltered`, and `memoryview` decimation already handles `sx > 1`).
  - Evidence: `services/orion-retro/tests/test_media.py`, `298 passed`.
- Finding (Material): Resetting `misses = 0` whenever `now - deadline <= max_slip` let degraded uneven N64 cadences (e.g., 50 ms + 5 ms) reset `misses` on every cheap frame, disabling `stutter` and `DEADLINE_STALL_SECONDS`.
  - Fix: Increment `misses` on `dropped = now - deadline > max_slip`, clear `misses` / `stuttered` only when caught up to wall time (`now <= deadline`), require `misses >= 2` for `deadline_overrun` (now 3, see the first two findings), and reset `misses = 0; stuttered = False` on `load` and `deadline_overrun`.
  - Evidence: `services/orion-retro/tests/test_worker.py::test_degraded_uneven_n64_cadence_still_stutters_and_overruns` and real-worker benchmark (59.7 fps GoldenEye, 59.2 fps Majora's Mask, 0 stutters).
- Finding (Minor): Missing tests for `worker.run(..., media=...)` calling `refresh_frame_hash()`, `MediaProbe.restore()`, padded `sx == 1`, 16-bit decimation, and duplicate frames.
  - Fix: Added all missing tests in `test_worker.py` and `test_media.py`.
  - Evidence: `298 passed in 6.93s`.
- Finding (Minor): Ctypes array sized `height * pitch` spanned `pitch - row_size` bytes past the last row when `pitch > row_size`.
  - Fix: Sized views strictly to `(height - 1) * pitch + row_size` in `probe.py` and `media.py`.
  - Evidence: `test_core_probe_fast_hash_matches_padded_pitch_excluding_padding` and `test_media_probe_handles_padded_and_odd_width_and_16bit_decimation`.
- Finding (Minor/Nit): Undocumented `MediaProbe` hash divergence from `CoreProbe` and stale `"Three consecutive late frames pause"` line in `README.md`.
  - Fix: Added class docstring note on `MediaProbe` and updated `README.md`.
  - Evidence: `services/orion-retro/app/media.py`, `services/orion-retro/README.md`.

## Restart required

After Juniper merges the PR to `main`, rebuild and restart `orion-retro` from clean primary `main` (with Juniper's explicit deploy approval):

```bash
scripts/safe_docker_build.sh orion-retro up -d --build --force-recreate
```

## Risks / concerns

- Severity: Low
- Concern: `mupen64plus-angrylion-vioverlay: Unfiltered` produces sharper native 320x237 pixels without N64's original VI blur/dedithering; some players prefer the softer `Filtered` look on dithered scenes.
- Mitigation: Isolated to one option in `services/orion-retro/settings.py`; reverting that single option keeps the frame-pacer and Python video speedups intact (~83+ fps core speed).

- Severity: Low
- Concern: End-to-end controller-to-screen latency is UNVERIFIED. `input_age_ms` leaves out the browser legs, the every-other-frame video publish, and the game's own input lag. After a real stall, up to 3 catch-up frames still run without sleep.
- Mitigation: After the deploy, read `input_age_ms` from one real GoldenEye sitting.

- Severity: Low
- Concern: A stall that begins inside an already slow window can take up to about 5 s to pause, not 2 s. A core with one very heavy frame followed by many cheap ones catches up each cycle, so it never logs `stutter` or pauses; `main` behaves the same way.
- Mitigation: Accepted. Low fps still shows in the journal.

- Severity: Medium (exists before this PR)
- Concern: The evidence folder holds 1.83 GB of its 2.15 GB hard limit (85%, 2026-12-27). At the limit the service ends the session, and nothing evicts old journals. It grew about 0.32 GB in December so far. `input_age_ms` adds about 20 bytes to each controller row.
- Mitigation: None here. Juniper decides whether to archive old journals or raise the limit.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5989

## Orion's review 1/3

Orion approved PR #5989 with checks ([review 1/3 comment](https://github.com/junebug-junie/Orion-Sapienform/pull/5989#issuecomment-8107087810)); we measured `Filtered` vs `Unfiltered` on `orion/retro/frames.py`'s 32x28 `luma_grid`, fixed `MediaProbe._video` to clear `frame_hash = None` on each new frame so `step()` never returns a stale digest, and replied on thread `7e46863c3fea`.

## Orion's review 2/3

Orion approved again and asked about latency, comparable counts and the status-hash test. This added `input_age_ms`, the note on stutter counts and the live fps baseline above. The status-hash test already asserted the sent row's `frame_hash`; swapping send and refresh makes it fail.
