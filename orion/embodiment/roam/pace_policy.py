"""The pace table and the stillness threshold, with the receipts under each number.

Checked in, not computed at run time: the body reads a table and no model hands it a speed
(orion/embodiment/body_motion_table.py says why). What changed is *where the numbers come from*.
They are `orion.embodiment.roam.policy.policy_from_fit` applied to `BINS` below, which is the bins
column of one stored row of `body_roam_motion_model`, verbatim.

    fitted_at  2026-12-27T07:16:56Z   model_id  motion-e08a321558a1466f
    from       21 roam segments, 1,896 camera-and-motor samples

Two numbers move, and only those:

* `fast` 200 -> 160. Nothing above a motor value of 160 has ever been recorded in a segment, so the
  fit has no receipt for 200. The fastest speed the body has measured moving is the 129-160 bin
  (1,145 samples, 4.03 px of camera shift per 0.25 s tick). 160 is that bin's top edge.
* `stall_shift_px` 0.5 -> 1.42. The motors-off bin reads 1.99 px/s of camera shift on its own
  (0.498 px per tick): the old threshold sat *at* the noise floor, so a stopped car's own noise
  roughly half the time looked like motion and reset the stuck clock. 1.42 px/tick is 2.8x the noise
  floor and 2.8x under the slowest speed the fit endorses, so it is neither.

`slow` 110 and `cruise` 150 are unchanged because the fit measured them and the car moved: 110 lands
in the 97-128 bin (565 samples), 150 in the 129-160 bin. They are no longer guesses; they are
the same numbers with receipts.

The 65-96 bin sets nothing. Its 34.8% stuck share rests on 23 samples and about 122 px of total
travel — a starting point nobody reached, quoted as tiny-n and refused by the derivation
(policy.MIN_BIN_SAMPLES).

Nothing here measures the free floor, so the free-floor cut lines in `kev.py` (BODY_ROAM_SLOW_FREE /
BODY_ROAM_FAST_FREE) and in `services/orion-body-runtime/app/roam.py` (STOP_LINE / CLEAR_LINE /
FULL_LINE) are still unverified constants. This file does not pretend to fit them.

`test_roam_pace_policy.py` re-derives every number in this file from `BINS` and fails if they differ,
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

# The `bins` column of FIT_ID, verbatim. Kept here so the derivation is reproducible with no database.
BINS: list[Mapping[str, Any]] = [
    {"samples": 163, "seconds": 16.876, "speed_hi": 0, "speed_lo": 0, "shift_per_s": 1.991, "stuck_share": 0.0},
    {"samples": 23, "seconds": 5.046, "speed_hi": 96, "speed_lo": 65, "shift_per_s": 24.237, "stuck_share": 0.3478},
    {"samples": 565, "seconds": 126.289, "speed_hi": 128, "speed_lo": 97, "shift_per_s": 20.0342,
     "stuck_share": 0.0885},
    {"samples": 1145, "seconds": 256.08, "speed_hi": 160, "speed_lo": 129, "shift_per_s": 16.1375,
     "stuck_share": 0.1031},
]

FIT: Mapping[str, Any] = {"model_id": FIT_ID, "fitted_at": FITTED_AT, "segments": SEGMENTS,
                          "samples": SAMPLES, "bins": BINS}

# The starting speed of each pace word. The Pi raises a pace's floor when the camera shows the car did
# not move at it (app/roam.py learning), up to the window's ceiling; these are where it starts.
PACE_SPEEDS: dict[str, int] = {"slow": 110, "cruise": 150, "fast": 160}

# Camera shift per tick below which "the view did not move" is a claim the receipts support.
STALL_SHIFT_PX: float = 1.42
