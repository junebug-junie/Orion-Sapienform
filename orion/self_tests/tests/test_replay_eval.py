"""The replay eval on made-up runs. The real input is private and is not in the repo."""
from __future__ import annotations

import json
import random
from datetime import date, timedelta

import pytest

from orion.self_tests.evals import run_replay_eval as ev


def runs(n=640, seed=2):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        line = rng.choice(["investigate", "self_inquiry"])
        may = rng.choices([["feed", "notes"], ["feed"], []], [6, 3, 1])[0]
        out.append({"line": line, "date": (date(2026, 1, 1) + timedelta(days=i * 45 // n)).isoformat(),
                    "novelty": None if rng.random() < 0.03 else rng.gauss(0.4, 0.1), "eligible": may})
    return out


def test_a_big_effect_is_found_and_no_effect_is_not():
    got = {(r["section"], r["effect"]): r for r in ev.replay(runs(), 40, 400, workers=1, effects=(0.0, 0.8))}
    for section in ("notes", "feed"):
        assert got[section, 0.8]["held_up"] >= 0.95 and got[section, 0.0]["past_bar"] <= 0.125
        assert got[section, 0.0]["starts"] == round(640 * 56 / 45)
    assert got["feed", 0.0]["lost"] > got["notes", 0.0]["lost"]


def test_runs_that_may_lose_nothing_never_draw_in_the_replay():
    rows = runs()
    drawn = ev.draw_all(rows, random.Random(1))
    assert len(drawn) == sum(bool(r["eligible"]) for r in rows)
    assert all(s.lost in (None, *s.sections) for s in drawn)


def test_the_input_may_hold_no_other_field(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in runs(5)))
    assert len(ev.load(path)) == 5
    path.write_text(json.dumps({**runs(1)[0], "finding": "x"}))
    with pytest.raises(ValueError, match="must not hold"):
        ev.load(path)
    path.write_text("\n".join(json.dumps(r) for r in runs()[::-1]))
    with pytest.raises(ValueError, match="oldest first"):
        ev.load(path)
