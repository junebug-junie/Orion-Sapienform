"""The close-up replay prints numbers about looks, and counts a blurred one the car would have driven into."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

EVAL = Path(__file__).resolve().parents[1] / "evals" / "close_up_replay.py"


def test_it_counts_the_blurred_look_and_leaves_the_room_alone(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    y = np.mgrid[0:480, 0:640][0]
    soft = 1.0 / (1.0 + np.exp((y - 150) / 45.0))
    blur = np.stack([80 + 130 * soft, 12 + 90 * soft, 5 + 80 * soft], axis=2).astype(np.uint8)
    room = np.full((480, 640, 3), (150, 120, 90), dtype=np.uint8)
    room[:200] = (230, 230, 225)
    for name, img in (("a" * 64, blur), ("b" * 64, room)):
        Image.fromarray(img).save(tmp_path / f"{name}.bin", format="PNG")
    rows = "".join(f"{c * 64}|roam-1\n" for c in "abc")
    out = subprocess.run([sys.executable, str(EVAL), "--percepts", str(tmp_path)], input=rows, text=True,
                         capture_output=True, check=True).stdout
    assert "no longer stored 1" in out and "looks 2," in out
    assert "close-ups 1, of them the car would have driven on before 1" in out
