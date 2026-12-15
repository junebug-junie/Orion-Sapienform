from __future__ import annotations

import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "run_continuity_self_echo_replay_eval", Path(__file__).with_name("run_continuity_self_echo_replay_eval.py")
)
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)


def test_replayed_week_stays_under_the_bound_and_keeps_juniper():
    res = _MOD.run()
    week = res["all"]
    # Live before the fix (scripts/measure_continuity_self_echo.py): 0.48 share, 32,610 reply chars.
    assert week["orion_reply_chars"] == 0
    assert week["orion_share_chars"] is not None and week["orion_share_chars"] <= 0.25
    # Only turns with no Juniper words left go over the cap, and only up to the floor.
    assert week["turns_over_cap_outside_floor"] == 0
    assert week["turns_latest_user_dropped"] == 0
    assert week["turns_out_of_time_order"] == 0
    assert res["window_2026_12_03_evening"]["orion_share_chars"] <= 0.25
