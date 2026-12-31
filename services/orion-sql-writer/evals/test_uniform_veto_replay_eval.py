"""The replay's pass mark (run_uniform_veto_replay_eval.py)."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_uniform_veto_replay_eval import gate  # noqa: E402


def _t(vy: int, vn: int, ky: int, kn: int) -> dict:
    return {"vetoed": Counter(yes=vy, no=vn), "kept": Counter(yes=ky, no=kn)}


def test_the_gate_needs_enough_drops_few_lost_and_better_than_luck() -> None:
    assert gate(_t(0, 20, 118, 266))["passed"] is True
    assert gate(_t(0, 9, 118, 277))["passed"] is False            # too few to say anything
    assert gate(_t(11, 29, 107, 257))["passed"] is False          # 9% of her yes answers lost
    assert gate(_t(0, 10, 3, 300))["passed"] is False             # almost no yes to lose: luck does this too
    assert gate(_t(0, 0, 118, 286))["passed"] is False


def test_chance_is_the_hand_worked_number() -> None:
    # 4 cards, 2 yes; 2 dropped, both no: 1 way out of 6.
    assert gate(_t(0, 2, 2, 0))["chance"] == 0.17
