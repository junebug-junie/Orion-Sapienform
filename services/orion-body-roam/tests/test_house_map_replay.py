"""The house-map test must be able to see a map, must not invent one, and must never look ahead."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[1] / "evals" / "house_map_replay.py"
_spec = importlib.util.spec_from_file_location("house_map_replay", _PATH)
replay = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(replay)

SIZE = np.array([0.5, 0.12, 0.1, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02])
K = replay.K_FIXED


def drive(seed, *, real_map, misread=0.1, looks=900):
    return replay.planted(SIZE, 0.7, [12], looks, misread, real_map, np.random.default_rng(seed))


def wins(**kw):
    won = 0
    for seed in range(10):
        moves = drive(seed, **kw)
        o = replay.score(moves, K)
        won += replay.spread(o[:, 3] - o[:, 0], [m[0] for m in moves], np.random.default_rng(seed), 300)[2] < 0
    return won


def test_a_planted_map_is_found():
    assert wins(real_map=True) >= 9


def test_no_map_is_not_found():
    assert wins(real_map=False, misread=0.0) <= 2


def test_misread_looks_blur_the_places_but_do_not_move_the_car():
    """At 100% misread the looks say nothing about where the car is, so there is nothing to find. It failed
    when counting gave every place the same chance to stay: a big place is seen twice in a row more often."""
    assert wins(real_map=True, misread=1.0) <= 2


def test_later_looks_never_change_an_earlier_score():
    moves = drive(1, real_map=True, looks=200)
    assert np.array_equal(replay.score(moves, K)[:80], replay.score(moves[:80], K))


def test_the_split_adds_up_to_the_whole_loss():
    o = replay.score(drive(2, real_map=True, looks=200), K)
    for j in (0, 3, 6):
        assert o[:, j] == pytest.approx(o[:, j + 1] + o[:, j + 2])


def test_a_new_place_is_learned_by_the_map_too():
    """Two places that always lead somewhere new: the map must learn that, as counting does."""
    moves = [("r", "hub", "S", f"p{i}") for i in range(30)]
    o = replay.score(moves, K)
    assert o[-1, 3] < o[0, 3]
