"""The replay eval on made-up runs. The real input is private and is not in the repo."""
from __future__ import annotations

import json
import random
from datetime import date, timedelta

import pytest

from orion.self_tests.evals import run_replay_eval as ev


def runs(n=640, seed=2):
    rng = random.Random(seed)
    return [{"kind": rng.choice(["investigate", "self_inquiry"]), "date": (date(2026, 1, 1) + timedelta(days=i * 45 // n)).isoformat(),
             "novelty": None if rng.random() < 0.03 else rng.gauss(0.4, 0.1), "label": rng.choices(["operational", "philosophical", None], [0.7, 0.2, 0.1])[0], "eligible": rng.random() < 0.8} for i in range(n)]


@pytest.mark.parametrize("losses", [1, 2])
def test_a_big_effect_is_found_and_no_effect_is_not(losses):
    big, none, held, mixed, empty = ev.replay(runs(), losses, 40, 400, workers=1, sizes=(0.4,), cases=(
        (0.8, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0), (0.0, 0.8, 0.0, 0.0), (0.0, 0.0, 0.6, 0.0), (0.0, 0.0, 0.0, 0.3)))
    assert big["past_bar"] >= 0.95 and big["words"][0.4]["held_up"] >= 0.7 and none["past_bar"] <= 0.125 and held["past_bar"] <= 0.125
    assert none["starts"] == round(640 * 56 / 45) and none["after"] > 0 and none["range_holds"] >= 0.875
    assert mixed["labels_differ"] >= 0.8 and empty["no_finding_differs"] >= 0.9 and none["words"][0.4]["held_up"] <= 0.125


def test_a_run_no_test_may_touch_never_draws_in_the_replay():
    rows = runs()
    drawn = ev.draw_all(rows, 2, random.Random(1))
    assert len(drawn) == sum(r["eligible"] for r in rows) and [s.nth for s in drawn] == list(range(len(drawn)))


def test_the_input_may_hold_no_other_field(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in runs(5)))
    assert len(ev.load(path)) == 5
    path.write_text(json.dumps({**runs(1)[0], "finding": "x"}))
    with pytest.raises(ValueError, match="nothing else"):
        ev.load(path)
    path.write_text("\n".join(json.dumps(r) for r in runs()[::-1]))
    with pytest.raises(ValueError, match="oldest first"):
        ev.load(path)
