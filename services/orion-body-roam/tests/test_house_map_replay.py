"""The house-map test must be able to see a map, must not invent one, and must never look ahead."""
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pytest

from orion.schemas.prediction import HouseMapCheckV1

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


def test_the_gated_model_is_tested_with_real_ways():
    """The gate reads place + what the car did. The made-up drives once filed every step as straight, so its power
    was never measured. When the way tells where the car went, the gated model must beat place alone."""
    better = 0
    for seed in range(5):
        moves = replay.planted(SIZE, 0.7, [12], 900, 0.0, True, np.random.default_rng(seed), (57, 41, 42), 0.0)
        assert {m[2] for m in moves} == set(replay.WAYS)
        o = replay.score(moves, K)
        better += o[:, 3 * replay.GATE_MODEL].mean() < o[:, 3].mean()
    assert better == 5


@pytest.mark.parametrize("motors, did", [
    ([(100, 100)] * 4, "S"), ([(60, 140)] * 4, "L"), ([(140, 60)] * 4, "R"), ([(-100, -100)] * 4, "B"),
    ([(0, 0)] * 4, "N"), ([], "N"),
    ([(60, 100)] * 2 + [(0, 0)] * 6, "L"),  # standing still does not water the turn down
])
def test_the_way_is_what_the_motors_were_told(motors, did):
    assert replay.way(motors) == did


@pytest.mark.parametrize("roams, seconds, shift, said", [
    (12, 10.0, -0.1, "WON"), (12, 10.0, 0.1, "not won"), (11, 12.0, -0.1, "not enough"), (12, 1.0, -0.1, "not enough")])
def test_the_gate_needs_enough_new_driving(monkeypatch, capsys, roams, seconds, shift, said):
    steps = [dict(roam=r, place="a", did="S", next="b", seconds=seconds) for r in range(roams) for _ in range(15)]

    def fixed(moves, k):
        o = np.zeros((len(moves), 10))
        o[:, 6] = shift
        return o

    monkeypatch.setattr(replay, "score", fixed)
    result = replay.gate(steps, np.random.default_rng(0))
    assert said in capsys.readouterr().out
    if said == "not enough":
        assert result is None and "not stored" in replay.store(result, "http://x", opener=None)
        return
    HouseMapCheckV1.model_validate(result)  # what orion-prediction takes
    assert (result["ci_hi"] < 0) is (said == "WON")

    def opener(ask, timeout):
        assert ask.full_url == "http://x/house-map/results" and json.loads(ask.data) == result
        return io.BytesIO(b'{"stored": false, "summary": "first one"}')

    assert "already read once: first one" in replay.store(result, "http://x/", opener=opener)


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


def test_a_look_with_no_place_is_counted_and_never_scored(tmp_path):
    """A refused, forgotten or unread look names no place. It must not become a step, must not join the looks on
    either side of it, and must not vanish without a count."""
    def look(roam, second, place, **more):
        at = f"2026-12-30T00:00:{second:02d}+00:00"
        row = dict(roam_id=roam, decided_at=at, look_taken_at=at, place_id=place, options=[])
        return row | dict(place_refused=None, embedding_model=None) | more

    rows = [look("r1", 0, "a"), look("r1", 3, None, place_refused=True), look("r1", 6, "b"), look("r1", 9, "c"),
            look("r1", 12, None, embedding_model="m"), look("r1", 15, None), look("r2", 0, None, place_refused=True)]
    seg = [dict(roam_id=r, started_at="2026-12-30T00:00:00+00:00", ended_at="2026-12-30T00:00:18+00:00", trace=[], events=[])
           for r in ("r1", "r2")]
    (tmp_path / "dec.jsonl").write_text("\n".join(map(json.dumps, rows)))
    (tmp_path / "seg.jsonl").write_text("\n".join(map(json.dumps, seg)))
    steps = replay.load(tmp_path)
    assert [(s["place"], s["next"]) for s in steps] == [("a", None), ("b", "c"), ("c", None)]
    assert {s["roam"] for s in steps} == {"r1"}
    roams = replay.read_looks(tmp_path)
    assert replay.left_out(roams) == {"refused": 2, "forgotten": 1, "not read": 1}
    del roams["r2"][0]["place_refused"]  # an export made without the map's columns
    assert replay.left_out(roams)["reason not exported"] == 1
