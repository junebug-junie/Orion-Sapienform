"""The roll-on worked by hand from one stored stop."""

from __future__ import annotations

import subprocess
import sys
import json
from pathlib import Path

EVAL = Path(__file__).resolve().parents[1] / "evals" / "stopping_distance.py"


def run(*segs: dict) -> str:
    return subprocess.run([sys.executable, str(EVAL)], input="\n".join(json.dumps(s) for s in segs), text=True,
                          capture_output=True, check=True).stdout


def test_the_roll_on_is_the_room_lost_after_forward_motion_ended():
    # Under 31 cm first at 1000 ms (30 cm), stopped at 1050 ms (28 cm read then), nearest after that 22 cm.
    seg = {"roam_id": "r1", "escapes": 1, "ended": "stuck", "events": [[1050, "near", 28], [1050, "avoid", "left"]],
           "trace": [[750, 150, 150, 100, 30, 1], [1050, -110, 110, 100, 30, 2], [1300, -110, 110, 100, 30, 2]],
           "sense_trace": [[900, 35], [1000, 30], [1050, 28], [1110, 25], [1200, 22], [1300, 23], [1900, 9]]}
    out = run(seg)
    assert "'seen_cm': 30, 'waited_ms': 50, 'stopped_cm': 28, 'least_cm': 22, 'roll_on_cm': 6" in out
    assert "escapes 1, ended {'stuck': 1}" in out


def test_a_roam_without_sensor_rows_says_so():
    out = run({"roam_id": "r0", "escapes": 0, "ended": "camera_blind", "events": [], "trace": [], "sense_trace": []})
    assert "with sensor rows 0" in out and "stops by the eyes 0" in out


def test_a_blur_the_eyes_do_not_agree_with_is_counted_apart():
    seg = {"roam_id": "r2", "escapes": 0, "ended": None, "trace": [],
           "events": [[1000, "close_up", None], [3000, "close_up", None], [5000, "close_up", None], [7000, "close_up", None]],
           "sense_trace": [[900, -1], [950, 120], [2900, -1], [2950, 12], [4900, 55], [6900, None]]}
    assert "close-ups by what the eyes read {'far': 1, 'near': 1, 'between': 1, 'no reading': 1}" in run(seg)
