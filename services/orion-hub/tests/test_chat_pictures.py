"""Which of Orion's pictures a chat message shows (scripts/chat_pictures.py)."""

from __future__ import annotations

import json

from scripts.chat_pictures import add_pictures, daydream_picture, pictures_from_meta

SHA = "ab" * 32
OLD = "cd" * 32


def test_only_a_real_hash_makes_a_picture() -> None:
    assert daydream_picture(SHA, " An orrery ") == {"origin": "daydream", "sha256": SHA, "caption": "An orrery"}
    for bad in ("", None, "abc", "../" + SHA, SHA + "0"):
        assert daydream_picture(bad) is None


def test_the_display_record_wins_and_an_old_row_falls_back_to_attach() -> None:
    new = {"attachments": [daydream_picture(SHA, "x")], "attach": {"sha256": OLD, "state": "missing"}}
    assert [p["sha256"] for p in pictures_from_meta(new)] == [SHA]
    old = {"attach": {"sha256": OLD, "state": "reposted"}}
    assert [p["sha256"] for p in pictures_from_meta(json.dumps(old))] == [OLD]


def test_uploads_and_junk_are_not_orions_pictures() -> None:
    for meta in (None, "not json", [], {}, {"attachments": [{"kind": "image", "sha256": SHA}]},
                 {"attachments": "x", "attach": "y"}):
        assert pictures_from_meta(meta) == []


def test_tray_messages_get_their_own_picture_by_correlation_id() -> None:
    asked = []

    def fetch(ids):
        asked.append(list(ids))
        return [{"correlation_id": "c1", "client_meta": {"attach": {"sha256": SHA, "state": "live"}}},
                {"correlation_id": "c2", "client_meta": {"unsolicited": True}}]

    rows = [{"message_id": "a", "correlation_id": "c1"}, {"message_id": "b", "correlation_id": "c2"},
            {"message_id": "c", "correlation_id": None}]
    out = add_pictures(rows, fetch=fetch)
    assert asked == [["c1", "c2"]]
    assert out[0]["attachments"][0]["sha256"] == SHA
    assert out[1:] == rows[1:]


def test_a_dark_database_does_not_hide_the_messages() -> None:
    def down(ids):
        raise RuntimeError("down")

    rows = [{"message_id": "a", "correlation_id": "c1"}]
    assert add_pictures(rows, fetch=down) == rows
    assert add_pictures([], fetch=down) == []
