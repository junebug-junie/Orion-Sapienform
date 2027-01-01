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


def test_withdraw_and_pin_lines_do_not_print_a_turn_id_as_words():
    text = format_untold([
        {"event_id": "withev_withdrawn0001", "ask_id": "with_bbbbbbbbbbbb", "act": "withdrawn",
         "words": None, "at": T},
        {"event_id": "withev_pinlost000001", "ask_id": "with_bbbbbbbbbbbb", "act": "pin_lost",
         "words": "the pin moved to another waiting ask", "at": T},
        {"event_id": "withev_pinstale00001", "ask_id": "with_bbbbbbbbbbbb", "act": "pin_stale",
         "words": "seven days passed and this is still the only waiting ask", "at": T},
    ])
    assert "withdrawn with_bbbbbbbbbbbb" in text
    assert "the pin moved to another waiting ask" in text
    assert "seven days passed and this is still the only waiting ask" in text
    assert "turn-" not in text


def test_a_later_event_does_not_reprint_her_reply_as_its_words():
    text = format_untold([
        {"event_id": "withev_replied000001", "ask_id": "with_bbbbbbbbbbbb", "act": "replied",
         "words": "after dinner", "reply_text": "after dinner", "at": T},
        {"event_id": "withev_answered00001", "ask_id": "with_bbbbbbbbbbbb", "act": "answered",
         "decision": "yes", "words": None, "reply_text": "after dinner", "at": T},
        {"event_id": "withev_withdrawn0001", "ask_id": "with_bbbbbbbbbbbb", "act": "withdrawn",
         "words": None, "reply_text": "after dinner", "at": T},
    ])
    answered = [ln for ln in text.splitlines() if "answered with_bbbbbbbbbbbb" in ln][0]
    withdrawn = [ln for ln in text.splitlines() if "withdrawn with_bbbbbbbbbbbb" in ln][0]
    assert "after dinner" not in answered
    assert "after dinner" not in withdrawn
    assert "yes" in answered


def test_untold_rows_from_the_store_do_not_reprint_her_reply_on_later_acts():
    from datetime import timedelta

    from orion.with_you.store import MemoryStore

    clock = {"t": T}

    s = MemoryStore(
        sources={("chat", "chat:corr-1"): None},
        clock=lambda: clock["t"],
    )
    row = s.open(
        words="play the guessing game", why_juniper="it needs you",
        source_kind="chat", source_ref="chat:corr-1", opened_corr="corr-1",
    )
    clock["t"] = T + timedelta(minutes=1)
    s.reply(row["ask_id"], "after dinner")
    clock["t"] = T + timedelta(minutes=2)
    s.decide(row["ask_id"], decision="yes", reason=None)
    text = format_untold(s.untold())
    answered = [ln for ln in text.splitlines() if f"answered {row['ask_id']}" in ln][0]
    assert "after dinner" not in answered
    assert "yes" in answered
