"""Untold with-you events go whole into the next full turn's prompt."""
from __future__ import annotations

from datetime import datetime, timezone

from orion.with_you.prompt import format_untold

T = datetime(2026, 12, 31, 12, 0, tzinfo=timezone.utc)


def test_her_reply_is_whole_with_both_ids():
    text = format_untold([{
        "event_id": "withev_aaaaaaaaaaaa",
        "ask_id": "with_bbbbbbbbbbbb",
        "act": "replied",
        "decision": None,
        "words": "after dinner, and I want the hard mode",
        "at": T,
        "want_id": "want_9b6f1ddff16a",
        "try_event_id": "wantev_cccccccccccc",
        "status": "waiting",
        "reply_text": "after dinner, and I want the hard mode",
    }])
    assert "with_bbbbbbbbbbbb" in text and "withev_aaaaaaaaaaaa" in text
    assert "after dinner, and I want the hard mode" in text
    assert "want_9b6f1ddff16a" in text
    assert "Reply is not Yes" in text


def test_empty_untold_is_no_block():
    assert format_untold([]) == ""
