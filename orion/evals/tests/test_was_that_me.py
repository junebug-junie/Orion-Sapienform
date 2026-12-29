"""The shared scorer for 9c and wonders test 2. Hidden promise words never score."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from orion.evals import was_that_me as m

T0 = datetime(2026, 11, 1, 18, tzinfo=timezone.utc)
HIDDEN = "the words stay in my own thinking"
REPO = Path(__file__).resolve().parents[3]


def row(i, picked, options=("a", "b"), at=None, texts=None, **extra):
    texts = texts or {}
    all_ = {k: {"key": k, "text": texts.get(k, f"thing {k}")} for k in options}
    return {
        "choice_id": f"c{i}",
        "occurred_at": at or T0 + timedelta(days=i),
        "declined_all": picked is None,
        "chosen": all_.get(picked),
        "alternatives": [o for k, o in all_.items() if k != picked],
        **extra,
    }


def test_a_menu_with_hidden_promise_words_is_not_readable():
    hidden = m.read_choices([row(0, "a", texts={"a": f"Chat promise — {HIDDEN}"})])
    open_ = m.read_choices([row(1, "a")])
    assert hidden and not m.is_readable(hidden[0])
    assert open_ and m.is_readable(open_[0])
    assert [c.choice_id for c in m.readable_only(hidden + open_)] == ["c1"]


def test_none_of_these_is_readable_when_every_option_has_words():
    [c] = m.read_choices([row(0, None, texts={"a": "finish the town", "b": "paint"})])
    assert c.picked == m.NONE and m.is_readable(c)


def test_the_config_fixes_the_sample_before_any_score_is_opened():
    cfg = json.loads((REPO / "config" / "wonder_test.json").read_text())
    assert cfg["scores_opened"] is False
    assert cfg["min_counted"] == 150
    assert cfg["min_useful_gain_nats"] == 0.03
    assert cfg["skip_hidden_words"] is True
    assert cfg["readable_choices_at_fix"] == 104
    assert cfg["readable_days_at_fix"] == 28
    assert "fixed_at" in cfg and cfg["rivals"] == ["usual", "bare", "record", "notes"]


def test_sample_size_uses_the_readable_rate_and_the_floor():
    got = m.days_needed(readable=104, days=28, min_counted=150)
    assert got["per_day"] == 104 / 28
    assert got["days_for_min_counted"] == 41  # ceil(150 / (104/28)) = ceil(40.38) = 41
    assert got["window_days"] == [60, 90]
