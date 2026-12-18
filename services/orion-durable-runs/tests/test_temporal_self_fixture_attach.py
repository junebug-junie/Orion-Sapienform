"""The day fixture replay keeps an attach hash and drops any caption that rode along."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "evals")]

from temporal_self_fixture_db import table_rows  # noqa: E402

SHA = "cd" * 32


def test_a_fixture_row_keeps_sha_and_state_and_drops_the_caption():
    rows = table_rows({"chat_turn": [{
        "id": "1", "correlation_id": "c", "session_id": "s", "source": "hub_orion",
        "created_at": "2026-10-09T12:00:00", "has_prompt": False, "unsolicited": True,
        "attach": {"sha256": SHA, "state": "live", "caption": "a private scene"},
    }]})
    meta = rows["chat_history_log"][0]["client_meta"]
    assert meta["unsolicited"] is True
    assert meta["attach"] == {"sha256": SHA, "state": "live"}
    assert rows["chat_history_log"][0]["prompt"] == ""


def test_a_fixture_row_with_no_attach_stays_the_old_client_meta():
    rows = table_rows({"chat_turn": [{
        "id": "1", "created_at": "2026-10-09T12:00:00", "has_prompt": True, "unsolicited": False,
    }]})
    assert rows["chat_history_log"][0]["client_meta"] == {"unsolicited": False}
    assert rows["chat_history_log"][0]["prompt"] == "x"


def test_a_prose_sha_or_state_does_not_land_in_the_replay_row():
    prose_sha = table_rows({"chat_turn": [{
        "id": "1", "created_at": "2026-10-09T12:00:00", "has_prompt": False, "unsolicited": True,
        "attach": {"sha256": "the sea at dusk", "state": "live"},
    }]})
    prose_state = table_rows({"chat_turn": [{
        "id": "1", "created_at": "2026-10-09T12:00:00", "has_prompt": False, "unsolicited": True,
        "attach": {"sha256": SHA, "state": "the_sea_at_dusk_private"},
    }]})
    assert "attach" not in prose_sha["chat_history_log"][0]["client_meta"]
    assert "attach" not in prose_state["chat_history_log"][0]["client_meta"]
    assert "sea" not in str(prose_sha["chat_history_log"][0]["client_meta"])
    assert "sea" not in str(prose_state["chat_history_log"][0]["client_meta"])


def test_the_day_export_emits_attach_as_sha_and_state_only():
    """Removing the filter from the SQL, or passing the whole object through, fails here."""
    sql_path = Path(__file__).resolve().parents[3] / "orion/temporal_self/evals/export_fixture_day.sql"
    sql = sql_path.read_text()
    assert "'attach',client_meta->'attach'" not in sql
    assert "'attach', client_meta->'attach'" not in sql
    start = sql.index("jsonb_typeof(client_meta->'attach'")
    end = sql.index("FROM chat_history_log")
    block = sql[start:end]
    assert "'sha256'" in block and "'state'" in block
    assert "caption" not in block
    states = ("live", "reposted", "repost_refused", "missing", "off")
    for state in states:
        assert f"'{state}'" in block
    assert block.count("json_build_object") >= 2
    # The adapter and the loader name the same five words. A sixth word in one
    # of them, or a missing word, is a drift.
    sources = (sql_path.parent.parent / "sources.py").read_text()
    adapter = sources[sources.index("ATTACH_STATES = frozenset("):]
    adapter = adapter[:adapter.index(")") + 1]
    loader = (Path(__file__).resolve().parents[1] / "evals" / "temporal_self_fixture_db.py").read_text()
    loader_set = loader[loader.index("_ATTACH_STATES = frozenset("):]
    loader_set = loader_set[:loader_set.index(")") + 1]
    for state in states:
        assert f'"{state}"' in adapter
        assert f'"{state}"' in loader_set
    assert adapter.count('"') == loader_set.count('"')
