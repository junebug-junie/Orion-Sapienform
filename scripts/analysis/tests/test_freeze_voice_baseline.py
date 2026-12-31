"""freeze_voice_baseline.py: the frozen rule for one-word heads, the snapshot, never overwritten."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import freeze_voice_baseline as fvb  # noqa: E402

HIT = "That is a choice, not a rule. " * 10
HEAD = "No, not yet. " + "I will look at the logs again later today. " * 6
MISS = "The cache was cold after the restart today. " * 6
T = datetime(2026, 11, 20, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("No, not yet. I will check.", True),
        ("Recent, not present.", True),  # a real one-word contrast: why the count is an upper bound
        ("Fine. Recent, not present.", True),
        ("- Seat, not costume.", True),  # list marker dropped, as tone_dials does
        ("That is a choice, not a rule.", False),
        ("No, not yet. That is a choice, not a rule.", False),  # one longer head: a real yes
        ("Nothing to set against anything.", False),
        ("```\nNo, not here\n```\nPlain words only.", False),  # code is not voice
    ],
)
def test_one_word_head_only(text, expected) -> None:
    assert fvb.one_word_head_only(text) is expected


def _row(cid, text, model="flash", at=T, source="hub_orion"):
    return {"correlation_id": cid, "created_at": at, "source": source, "response": text, "served_model": model}


def test_snapshot_counts_the_readout_population_per_model() -> None:
    rows = [
        _row("a", HIT), _row("b", HEAD), _row("c", MISS), _row("d", HIT, model="old"),
        _row("e", "Short, not long.", model="flash"),  # not over 200 characters: outside
        _row("f", HIT, source="outreach"),  # not a Hub reply: outside
        _row("g", HIT, model=None), _row("h", HIT, model="<synthetic>"),
        # the same reply twice: the newest copy counts once
        _row("c", HIT, at=T + timedelta(hours=1)),
    ]
    snap = fvb.snapshot(rows)
    assert snap["models"]["flash"]["n"] == 3
    assert snap["models"]["flash"]["contrast_not"] == 3  # a, b, and c's newest copy
    assert snap["models"]["flash"]["one_word_head_only"] == 1  # b
    assert snap["models"]["old"]["n"] == 1
    assert snap["left_out"] == {"no_model": 1, "synthetic": 1}
    assert "choice" not in json.dumps(snap)


def test_the_committed_snapshot_is_never_overwritten(monkeypatch, tmp_path) -> None:
    out = tmp_path / "frozen.json"
    out.write_text("{}")
    monkeypatch.setattr(fvb, "OUT", out)
    monkeypatch.setenv("ORION_READONLY_PG_DSN", "postgresql://orion_readonly:x@localhost/db")
    monkeypatch.setattr(fvb, "_read", lambda dsn: [])
    with pytest.raises(SystemExit, match="frozen"):
        fvb.main([])
    assert out.read_text() == "{}"


def test_committed_snapshot_is_numbers_and_was_taken_before_any_rate_was_shown() -> None:
    rec = json.loads(fvb.OUT.read_text())
    assert rec["shown_to_orion_before"] is False
    assert rec["window"] == {"since": fvb.WINDOW[0], "until": fvb.WINDOW[1]}
    for m in rec["models"].values():
        assert set(m) == {"n", "contrast_not", "contrast_not_share", "one_word_head_only",
                          "words_per_reply", "questions_per_reply"}
