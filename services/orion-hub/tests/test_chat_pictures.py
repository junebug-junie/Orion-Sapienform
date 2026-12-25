"""Which of Orion's pictures a chat message shows (scripts/chat_pictures.py)."""

from __future__ import annotations

import json

import pytest

from scripts.chat_pictures import add_pictures, daydream_picture, pictures_from_meta

SHA = "ab" * 32
OLD = "cd" * 32


def test_only_a_real_hash_makes_a_picture() -> None:
    assert daydream_picture(SHA, " An orrery ") == {"origin": "daydream", "sha256": SHA, "caption": "An orrery"}
    for bad in ("", None, "abc", "../" + SHA, SHA + "0"):
        assert daydream_picture(bad) is None


def test_only_the_display_record_counts_not_what_orion_was_shown() -> None:
    meta = {"attachments": [daydream_picture(SHA, "x")], "attach": {"sha256": OLD, "state": "missing"}}
    assert [p["sha256"] for p in pictures_from_meta(json.dumps(meta))] == [SHA]


def test_uploads_and_junk_are_not_orions_pictures() -> None:
    for meta in (None, "not json", [], {}, {"attachments": [{"kind": "image", "sha256": SHA}]},
                 {"attachments": "x", "attach": "y"}):
        assert pictures_from_meta(meta) == []


def test_tray_messages_get_their_own_picture_by_message_id() -> None:
    asked = []

    def fetch(ids):
        asked.append(list(ids))
        return [{"message_id": "a", "client_meta": {"attachments": [daydream_picture(SHA)]}},
                {"message_id": "b", "client_meta": {"unsolicited": True}}]

    rows = [{"message_id": "a"}, {"message_id": "b"}, {"message_id": None}]
    out = add_pictures(rows, fetch=fetch)
    assert asked == [["a", "b"]]
    assert out[0]["attachments"][0]["sha256"] == SHA
    assert out[1:] == rows[1:]


def test_a_dark_database_does_not_hide_the_messages() -> None:
    def down(ids):
        raise RuntimeError("down")

    rows = [{"message_id": "a"}]
    assert add_pictures(rows, fetch=down) == rows
    assert add_pictures([], fetch=down) == []


def test_a_hung_database_cannot_hold_the_tray(monkeypatch) -> None:
    """A server that accepts the connection and never answers: the real read must give up."""
    import socket
    import time

    from scripts import chat_pictures

    with socket.socket() as hung:
        hung.bind(("127.0.0.1", 0))
        hung.listen()
        monkeypatch.setenv("POSTGRES_URI", f"postgresql://u:p@127.0.0.1:{hung.getsockname()[1]}/db")
        chat_pictures._engine.cache_clear()
        started = time.monotonic()
        try:
            with pytest.raises(Exception, match="timeout"):
                chat_pictures._fetch_meta(["a"])
            assert add_pictures([{"message_id": "a"}]) == [{"message_id": "a"}]
        finally:
            chat_pictures._engine.cache_clear()
        assert time.monotonic() - started < 10


def test_every_kind_keeps_its_origin_and_an_unknown_one_is_dropped() -> None:
    from orion.schemas.introspect import PICTURE_ORIGINS

    stored = [{"origin": o, "sha256": SHA, "caption": "x"} for o in (*PICTURE_ORIGINS, "somewhere", None)]
    assert [p["origin"] for p in pictures_from_meta({"attachments": stored})] == list(PICTURE_ORIGINS)
    assert daydream_picture(SHA, origin="somewhere") is None
