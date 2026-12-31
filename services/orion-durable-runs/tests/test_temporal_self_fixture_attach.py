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
    states = ("live", "reposted", "repost_refused", "missing")
    for state in states:
        assert f"'{state}'" in block
    # One object: the attach key is joined on with ||, not a second copy of the row.
    assert block.count("'k','chat_turn'") == 0  # the row object starts before the attach check
    assert sql.count("'k','chat_turn'") == 1
    # The words have one owner. The SQL IN list is parsed as a set, so a sixth word,
    # a missing word, or all three drifting together against the owner fails here.
    import re

    from orion.temporal_self import sources
    from orion.temporal_self.attach_states import ATTACH_STATES
    import temporal_self_fixture_db as loader

    in_list = re.search(r"IN \(([^)]*)\)", block)
    assert in_list is not None
    assert set(re.findall(r"'([a-z_]+)'", in_list.group(1))) == set(ATTACH_STATES)
    assert sources.ATTACH_STATES is ATTACH_STATES
    assert loader._ATTACH_STATES is ATTACH_STATES
    assert ATTACH_STATES == frozenset(states)


def test_a_dropped_fixture_attach_is_logged_with_its_state_word_never_the_caption(caplog):
    """Orion's third review of PR #5395, question 4: the replay logs a drop the way the adapter does."""
    import logging

    with caplog.at_level(logging.WARNING, logger="temporal_self_fixture_db"):
        rows = table_rows({"chat_turn": [{
            "id": "1", "created_at": "2026-10-09T12:00:00", "has_prompt": False, "unsolicited": True,
            "attach": {"sha256": SHA, "state": "off", "caption": "a private scene"},
        }]})
        table_rows({"chat_turn": [{
            "id": "2", "created_at": "2026-10-09T12:00:00", "has_prompt": False, "unsolicited": True,
            "attach": {"sha256": SHA, "state": "a private scene"},
        }]})
    assert "attach" not in rows["chat_history_log"][0]["client_meta"]
    assert "unknown state word 'off'" in caplog.text
    assert "<not a word, 15 chars>" in caplog.text
    assert "private" not in caplog.text


def test_a_fixture_row_keeps_a_shown_painting_by_hash_only():
    rows = table_rows({"chat_turn": [{
        "id": "1", "created_at": "2026-10-09T12:00:00", "has_prompt": False, "unsolicited": True,
        "attachments": [{"origin": "daydream", "sha256": SHA, "caption": "a private scene"},
                        {"sha256": "ef" * 32, "filename": "me.png"}, {"origin": "daydream", "sha256": "a private scene"}],
    }]})
    assert rows["chat_history_log"][0]["client_meta"] == {
        "unsolicited": True, "attachments": [{"origin": "daydream", "sha256": SHA}]}
