## Why this exists

Saving an N64 game from a controller required holding Select and pressing Z, even though N64 games have no Select button and a Retro-Bit Tribute64 does not label a Select button. On the Tribute64, the left grey button above Start sends `BTN_SELECT` (code 314, measured live on `carbon-x1`), and N64 games never receive it. Making a single tap of that button save removes the awkward chord while keeping load behind a two-button chord so an accidental press cannot overwrite unsaved progress.

## The broader arc

No broader arc found (searched `docs/superpowers/specs/` and open issues for `retro`, `n64`, and `tribute64`). This is a small quality-of-life improvement to Hub's browser Retro controller mapping.

## What came before

- PR #2936 added `selectChord` so holding Select + L2 saves and Select + R2 loads the newest save without leaking Select into NES/SNES games. This continues that path by reusing `selectChord` to save on a plain Select release when the running system is N64.
- PR #3812 added the opt-in Tribute64 layout for N64 C buttons and B after measuring the pad on `carbon-x1`. This continues that Tribute64 support using the live measurement of its left grey button (`BTN_SELECT`, code 314).

## Related tickets

No related issues (searched open issues for `retro`, `n64`, and `tribute64`; issue #3810 is unrelated and covers the standard-pad right face button on N64).

## What this changes

While playing an N64 game in Hub `/retro` with a standard gamepad, tapping **Select** alone (the left grey button above Start on a Retro-Bit Tribute64) saves the game state on release, using the same save action as F7. Holding **Select + R2** still loads the newest save without triggering a save on release, and **Select + L2** still saves once. NES and SNES controller behavior is unchanged.

## What this does not do

This does not change NES or SNES games, does not bind the right grey button (`BTN_MODE`, code 316), does not add single-button load, and does not change the native Retro service or any bus, schema, or env contract. Physical pad behavior in the browser is not verified on the running system until deploy.

## Summary

- `selectChord` in `services/orion-hub/static/js/retro-panel.js` now accepts `tapSaves=false`, derived in `mask()` from `!((SYSTEM_BUTTONS[activeSystem] ?? 509) & 4)` (true whenever the running console has no Select bit, i.e. N64). On N64, releasing Select without a chord fires `F7` (save) instead of pulsing libretro Select.
- `send()` now resets chord state when the picture is stale (`!live`), so a held Select across a picture stall cannot fire a stray save or tap on recovery.
- Updated controller help text in `services/orion-hub/templates/retro.html`, runbook docs in `docs/runbooks/retro-browser.md`, and bumped the static asset cache-buster to `retro-panel.js?v=23` across the template, eval, and tests.
- Added Node-backed unit tests covering N64 tap-to-save, `Select + R2` load without save, `Select + L2` single save, focus-loss reset, explicit `tapSaves=false` NES/SNES pulse, `send()` resetting the chord when `!live`, and a parity check tying `SYSTEM_BUTTONS` in `retro-panel.js` to `services/orion-retro/app/control.py`.

## Outcome moved

One-button saving on N64 from the Tribute64's unused left grey button above Start (and from Select on any standard pad). Operator-local evidence logs (`~/.local/share/orion/retro/service/evidence/*.jsonl`, 17 GoldenEye and Majora's Mask sessions from 2026-11-17 to 2026-12-28) confirm no Select bit ever reached those games (which `SYSTEM_BUTTONS.n64` and `N64_MASK` already exclude).

## Current architecture

`retro-panel.js` handles pad save/load shortcuts in `selectChord()`, which held Select back until release, fired `F7`/`F10` on `Select + L2`/`R2`, and otherwise pulsed libretro bit 4 (`Select`) for 150 ms. For N64, bit 4 is masked out by `SYSTEM_BUTTONS.n64` and refused by `N64_MASK` in `services/orion-retro/app/control.py`.

## Architecture touched

Hub Retro frontend static JS, template, runbook, eval asset check, and static tests only. No service, bus, schema, or env change.

## Files changed

- `services/orion-hub/static/js/retro-panel.js`: add `tapSaves` parameter to `selectChord()`, pass `activeSystem==='n64'` from `mask()`, and reset chord state in `send()` when `!live`.
- `services/orion-hub/templates/retro.html`: update controller help text and bump asset version to `retro-panel.js?v=23`.
- `services/orion-hub/evals/retro_play_panel.mjs`: update asset version check to `retro-panel.js?v=23`.
- `services/orion-hub/tests/retro/test_play_panel_static.py`: update asset version and `selectChord` signature regex; add `test_n64_select_tap_saves_without_breaking_chords_or_nes_snes`.
- `services/orion-hub/tests/retro/test_chat_box_static.py`: update asset version check to `retro-panel.js?v=23`.
- `docs/runbooks/retro-browser.md`: document N64 tap-Select-to-save behavior.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: on N64 sessions only, tapping gamepad Select (`buttons[8]`) alone saves (`F7`) on release instead of being discarded.
- Compatibility notes: NES and SNES keep their existing 150 ms Select tap and `Select + L2`/`R2` chords.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: not needed (no `.env_example` changed)
- skipped keys requiring operator action: none

## Tests run

```text
node --check services/orion-hub/static/js/retro-panel.js -> ok
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest services/orion-hub/tests/retro -q -> 281 passed
git diff --check -> ok
```

## Evals run

```text
CI runs services/orion-hub/evals/retro_play_panel.py in .github/workflows/retro-preflight.yml (service-container job), which verifies retro-panel.js?v=23 loads cleanly (passed). No automated eval drives the physical browser Gamepad API; the Node-backed tests exercise the shipped selectChord, resetChord, and send functions directly.
```

## Docker/build/smoke checks

```text
Not run locally (no live deploy before merge). Static file and template change served by orion-hub after merge and post-pull rebuild.
Post-deploy acceptance check on carbon-x1 (UNVERIFIED until deployed):
1. Open an N64 game on /retro (v=23); in browser DevTools verify the left and right grey buttons report standard indices 8 and 16 via `navigator.getGamepads()[0].buttons.map((b,i)=>b.pressed?i:null).filter(x=>x!==null)`.
2. Record `GET /api/retro/games/<game_id>/saves` count (or `#saves` dropdown count).
3. Tap the Tribute64 left grey button above Start once.
4. Confirm the toast shows "Saved · played … · frame N", `GET /api/retro/games/<game_id>/saves` count increases by 1 (up to the 20-save cap; `majoras-mask` and `goldeneye-007` are currently at 20/20), and the newest save's `frame` matches `N`.
5. Confirm `Select + right trigger` loads the newest save without triggering a save on release.
Rollback if needed: `git revert` of this PR restores v=22 across the template, eval, and tests.
```

## Review findings fixed

- Finding (minor, subagent review): `test_n64_select_tap_saves_without_breaking_chords_or_nes_snes` only called `selectChord` with `tapSaves=true`, leaving explicit `tapSaves=false` untested there.
  - Fix: added an explicit `tapSaves=false` Select tap step asserting bit 4 pulses and no save fires.
  - Evidence: `pytest services/orion-hub/tests/retro -q` -> 281 passed.
- Finding (minor, subagent review): `send()` skipped `mask()` when `!live` without calling `resetChord(chord)`, so a Select held into a >1 s picture stall could fire on recovery.
  - Fix: added `if(!live)resetChord(chord);` in `send()`.
  - Evidence: `test_send_resets_chord_when_picture_is_stale_and_system_masks_match_server` verifies `resetChord` is called on `!pictureReady` and >1 s stale picture.
- Finding (Orion review 1/3): `tapSaves` keyed off `activeSystem==='n64'` instead of bit 4, and `SYSTEM_BUTTONS` had no parity check against `control.py`; `send()` had no call-site test for `resetChord`; report overstated "non-destructive" saving and omitted the post-deploy acceptance check and CI eval.
  - Fix: derived `tapSaves` from `!((SYSTEM_BUTTONS[activeSystem] ?? 509) & 4)`, added `test_send_resets_chord_when_picture_is_stale_and_system_masks_match_server`, updated runbook for `chatOpen`, and corrected the PR report.
  - Evidence: `pytest services/orion-hub/tests/retro -q` -> 281 passed.
- Finding (Orion review 2/3): `mask()` -> `selectChord()` wiring was checked by a substring assert rather than calling `mask()` end-to-end; browser-level gamepad indices (8 and 16) were not in the post-deploy check.
  - Fix: replaced the substring assert with an end-to-end Node run of `mask()` -> `selectChord()` -> `runHotkey()` for both `n64` and `snes`, and added the browser `navigator.getGamepads()` index check to the post-deploy acceptance list. (Follow-up outside this frontend-only PR: tagging save source and logging evicted `save_id`s in `services/orion-retro/app/saves.py`.)
  - Evidence: `pytest services/orion-hub/tests/retro -q` -> 281 passed.

## Restart required

```bash
git pull   # after merge, from clean primary main (post-pull rebuilds orion-hub); then reload /retro (v=23)
```

## Risks / concerns

- Severity: low
- Concern: an accidental tap of Select on N64 (on a Tribute64, the unlabelled left grey button above Start) creates a new save state, moving the "newest" pointer that `F10` / `Select + R2` restores and evicting the oldest save once a game reaches `save_max_per_game` (default 20, no pinning).
- Mitigation: earlier saves remain selectable in the `#saves` dropdown (up to 20 per game), and load stays behind the two-button `Select + R2` chord. A quick tap (measured 80–130 ms on `carbon-x1`) is intentionally immediate rather than gated on a hold.
- Concern: live physical-pad verification on `carbon-x1` in the browser is UNVERIFIED until deploy.
- Mitigation: `BTN_SELECT` (code 314) and `BTN_MODE` (code 316) were measured live on `carbon-x1` `/dev/input/event15`; acceptance check above verifies one tap on `/retro` after merge.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6005
