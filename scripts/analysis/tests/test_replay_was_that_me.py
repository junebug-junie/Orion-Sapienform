"""W0 replay: count readable choices, do not open a score until the config says so."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import replay_was_that_me as m  # noqa: E402
from orion.evals.was_that_me import HIDDEN, read_choices

T0 = datetime(2026, 11, 1, 18, tzinfo=timezone.utc)


def row(i, picked, text="thing"):
    options = ("a", "b")
    all_ = {k: {"key": k, "text": f"{text} {k}"} for k in options}
    return {
        "choice_id": f"c{i}",
        "occurred_at": T0 + timedelta(days=i),
        "declined_all": picked is None,
        "chosen": all_.get(picked),
        "alternatives": [o for k, o in all_.items() if k != picked],
    }


def test_hidden_rows_are_left_out_of_the_count():
    rows = [row(0, "a"), row(1, "a", text=f"promise — {HIDDEN}")]
    words = [{"entry_id": "w1", "content": "I keep receipts.", "created_at": T0 - timedelta(days=1), "is_now": True, "is_story": False}]
    got = m.prepare_wonders(read_choices(rows), words)
    assert [c.choice_id for c in got] == ["c0"]


def test_no_model_prints_counts_and_never_a_score(capsys, monkeypatch, tmp_path):
    cfg = tmp_path / "wonder_test.json"
    cfg.write_text(json.dumps({"scores_opened": False, "min_counted": 150}))
    monkeypatch.setattr(m, "load_live", lambda: ([], []))
    monkeypatch.setattr(m, "CONFIG", cfg)
    assert m.main(["--no-model", "--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "asked_about" in out
    assert "verdict" not in out and '"loss"' not in out


def test_a_score_is_refused_while_the_config_says_it_is_closed(monkeypatch, tmp_path):
    cfg = tmp_path / "wonder_test.json"
    cfg.write_text(json.dumps({"scores_opened": False, "min_counted": 150}))
    monkeypatch.setattr(m, "CONFIG", cfg)
    try:
        m.main(["--config", str(cfg)])
    except SystemExit as exc:
        assert "score" in str(exc).lower() or exc.code == 2
    else:
        raise AssertionError("a closed test must not score")
