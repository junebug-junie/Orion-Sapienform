"""The named try is open only when open_try() still returns that same event id."""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from with_you_store import try_open_now, try_state_now, want_state_now  # noqa: E402

T = datetime(2026, 12, 31, 12, 0, tzinfo=timezone.utc)
WANT = "want_9b6f1ddff16a"
TRY = "wantev_aaaaaaaaaaaa"


def test_trying_then_still_open_is_not_open():
    events = [
        {"event_id": TRY, "action": "trying", "status": "active", "at": T, "stored_at": T},
        {"event_id": "wantev_c64d9c724797", "action": "still_open", "status": "active",
         "at": T + timedelta(hours=1), "stored_at": T + timedelta(hours=1)},
    ]
    assert try_open_now(WANT, events, unread=False, try_event_id=TRY) is False


def test_trying_then_waiting_is_open_when_it_is_the_named_try():
    events = [
        {"event_id": TRY, "action": "trying", "status": "active", "at": T, "stored_at": T},
        {"event_id": "wantev_bbbbbbbbbbbb", "action": "waiting", "status": "active",
         "at": T + timedelta(hours=1), "stored_at": T + timedelta(hours=1)},
    ]
    assert try_open_now(WANT, events, unread=False, try_event_id=TRY) is True
    assert try_open_now(WANT, events, unread=False, try_event_id="wantev_other") is False


def test_unread_events_are_neither_open_nor_closed():
    assert try_open_now(WANT, [], unread=True, try_event_id=TRY) is None


def test_a_newer_try_is_replaced_not_answered():
    events = [
        {"event_id": TRY, "action": "trying", "status": "active", "at": T, "stored_at": T},
        {"event_id": "wantev_newertry00", "action": "trying", "status": "active",
         "at": T + timedelta(hours=1), "stored_at": T + timedelta(hours=1)},
    ]
    assert try_open_now(WANT, events, unread=False, try_event_id=TRY) is False
    assert try_state_now(WANT, events, unread=False, try_event_id=TRY) == "replaced"
    answered = events + [
        {"event_id": "wantev_c64d9c724797", "action": "still_open", "status": "active",
         "at": T + timedelta(hours=2), "stored_at": T + timedelta(hours=2)},
    ]
    assert try_state_now(WANT, answered, unread=False, try_event_id=TRY) == "answered"


def test_the_card_names_a_want_that_was_met_dropped_or_changed():
    met = [
        {"event_id": "wantev_spoke000000", "action": "spoke", "status": "active", "at": T, "stored_at": T},
        {"event_id": "wantev_met00000000", "action": "met", "status": "met",
         "at": T + timedelta(hours=1), "stored_at": T + timedelta(hours=1)},
    ]
    assert want_state_now(met) == "met"
    dropped = [
        {"event_id": "wantev_spoke000000", "action": "spoke", "status": "active", "at": T, "stored_at": T},
        {"event_id": "wantev_drop0000000", "action": "dropped", "status": "dropped",
         "at": T + timedelta(hours=1), "stored_at": T + timedelta(hours=1)},
    ]
    assert want_state_now(dropped) == "dropped"
    changed = [
        {"event_id": "wantev_spoke000000", "action": "spoke", "status": "active", "at": T, "stored_at": T},
        {"event_id": "wantev_chg00000000", "action": "changed", "status": "active",
         "at": T + timedelta(hours=1), "stored_at": T + timedelta(hours=1)},
    ]
    assert want_state_now(changed) == "changed"
    still = changed + [
        {"event_id": TRY, "action": "trying", "status": "active",
         "at": T + timedelta(hours=2), "stored_at": T + timedelta(hours=2)},
    ]
    assert want_state_now(still) is None
