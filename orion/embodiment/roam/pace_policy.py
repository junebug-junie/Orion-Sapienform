"""The pace table and the stillness threshold, with the receipts under each number.

Checked in, not computed at run time: the body reads a table and no model hands it a speed
(orion/embodiment/body_motion_table.py says why). What changed is *where the numbers come from*.
They are `orion.embodiment.roam.policy.policy_from_fit` applied to `BINS` below, which is the bins
column of one stored row of `body_roam_motion_model` (re-fitted with coasting ticks excluded from
the stopped bin's noise floor).

    fitted_at  2026-12-27T07:16:56Z   model_id  motion-e08a321558a1466f
    from       21 roam segments, 1,896 camera-and-motor samples (all under speed_ceiling=150)

One number moves, and one stays on the standing fallback:

* `fast` 200 -> 160. Nothing above a motor value of 160 has ever been recorded in a segment (all
  21 live windows ran under `speed_ceiling=150`), so the fit has no receipt for 200. The fastest
  speed bin the body has measured moving is `129-160` (1,145 samples, 4.03 px/tick). 160 is that
  bin's top edge. When future windows run above 160, new fits will endorse higher bins.
* `stall_shift_px` stays `0.5` (standing fallback, NOT raised to 1.42). Replaying the 21 live
  segments showed that 90% of the raw stopped bin's shift (30.2 of 33.6 px, including the 16.0 px
  spike and the 12.75 px/s p95) came from 5 coasting ticks immediately after motors dropped from
  132-150 to 0. On the 65 truly still ticks (`prev_speed == 0`), 62 of 65 read `0.0 px`
  (`p50 = 0.0`, `p95 = 0.0`, mean `0.055 px/tick`), so `0.5` is already well above camera stillness
  noise. Replaying all 21 segments at `1.42` flipped 245/1,593 moving ticks (15.4%, 229 non-stuck)
  and multiplied stall escapes 2.4x-2.6x (26-38 -> 63-99). Because the clean still floor is
  quantized zero (`0.0 px/tick`), `policy_from_fit()` sets no new stillness threshold (`fallback=True`)
  and `0.5` stands honestly.

`slow` 110 and `cruise` 150 are unchanged because the fit measured them and the car moved: 110 lands
in the 97-128 bin (565 samples), 150 in the 129-160 bin. They are no longer guesses; they are
the same numbers with receipts.

The 65-96 bin sets nothing. Its 34.8% stuck share rests on 23 samples and about 122 px of total
travel — a starting point nobody reached, quoted as tiny-n and refused by the derivation
(policy.MIN_BIN_SAMPLES).

Nothing here measures the free floor, so the free-floor cut lines in `kev.py` (BODY_ROAM_SLOW_FREE /
BODY_ROAM_FAST_FREE) and in `services/orion-body-runtime/app/roam.py` (STOP_LINE / CLEAR_LINE /
FULL_LINE) are still unverified constants. This file does not pretend to fit them.

`test_roam_policy.py` re-derives every number in this file from `BINS` and fails if they differ,
and `scripts/check_body_roam_pace_policy.py` re-derives from the newest row in the live database and
prints what has drifted. Re-fit after every roam, so this file is a snapshot that ages on purpose.
"""

from __future__ import annotations

from typing import Any, Mapping

FIT_ID = "motion-e08a321558a1466f"
FITTED_AT = "2026-12-27T07:16:56.385994+00:00"
SEGMENTS = 21
SAMPLES = 1896

# The reflex tick these numbers were derived at. A per-tick threshold is meaningless without it.
TICK_S = 0.25

# The bins of FIT_ID with coasting excluded from the stopped noise floor (65 truly still measured
# samples: p50=0.0, p95=0.0, shift_per_s=0.2178). Kept here so the derivation is reproducible with
# no database.
BINS: list[Mapping[str, Any]] = [
    {"samples": 158, "seconds": 15.614, "speed_hi": 0, "speed_lo": 0, "shift_per_s": 0.2178,
     "shift_p50_per_s": 0.0, "shift_p95_per_s": 0.0, "stuck_share": 0.0},
    {"samples": 23, "seconds": 5.046, "speed_hi": 96, "speed_lo": 65, "shift_per_s": 24.237,
     "shift_p50_per_s": 20.6612, "shift_p95_per_s": 77.2727, "stuck_share": 0.3478},
    {"samples": 565, "seconds": 126.289, "speed_hi": 128, "speed_lo": 97, "shift_per_s": 20.0342,
     "shift_p50_per_s": 12.5, "shift_p95_per_s": 75.0, "stuck_share": 0.0885},
    {"samples": 1145, "seconds": 256.08, "speed_hi": 160, "speed_lo": 129, "shift_per_s": 16.1375,
     "shift_p50_per_s": 9.9585, "shift_p95_per_s": 58.3333, "stuck_share": 0.1031},
]

FIT: Mapping[str, Any] = {"model_id": FIT_ID, "fitted_at": FITTED_AT, "segments": SEGMENTS,
                          "samples": SAMPLES, "bins": BINS}

# The starting speed of each pace word. The Pi raises a pace's floor when the camera shows the car did
# not move at it (app/roam.py learning), up to the window's ceiling; these are where it starts.
PACE_SPEEDS: dict[str, int] = {"slow": 110, "cruise": 150, "fast": 160}

# Camera shift per tick below which "the view did not move" is claimed. Stands at 0.5 (fallback):
# clean still camera p95 is 0.0 px/tick, and live replay at 1.42 flipped 15.4% of moving ticks.
STALL_SHIFT_PX: float = 0.5
