"""The ledger of outside threads (docs/superpowers/specs/2026-12-31-callsyne-threads-design.md, acceptance checks 1 to 3, 7)."""
from __future__ import annotations

import sys
from pathlib import Path

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
for module_name in [name for name in sys.modules if name == "app" or name.startswith("app.")]:
    sys.modules.pop(module_name)
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SERVICE_ROOT))

from app.ledger import Ledger
from orion.schemas.social_bridge import CallSyneRoomMessageV1


def _message(message_id: str, thread: str | None = "t1", text: str = "hello") -> CallSyneRoomMessageV1:
    return CallSyneRoomMessageV1(room_id="world", thread_id=thread, message_id=message_id, sender_id="p1", sender_name="Ada",
                                 text=text, created_at="2026-12-31T00:00:00+00:00")


def _row(direction: str, message_id: str, thread: str = "t1", minute: int = 0, **more) -> dict:
    return {"platform": "callsyne", "room_id": "world", "thread_id": thread, "direction": direction,
            "transport_message_id": message_id, "sender_id": "p1", "sender_name": "Ada", "sender_kind": "human",
            "text": f"text {message_id}", "created_at": f"2026-12-31T00:{minute:02d}:00+00:00", **more}


def test_two_lanes_never_hold_the_same_thread_and_the_longest_wait_goes_first() -> None:
    ledger = Ledger()
    for i in (3, 1, 5, 2, 6, 4):
        ledger.add_inbound(_message(f"m{i}", f"t{i}"), now=float(i), owed=True)
    assert ledger.claim(4, "chat", now=10) == [f"callsyne:world:t{i}" for i in (1, 2, 3, 4)]
    assert ledger.claim(1, "deep", now=10) == ["callsyne:world:t5"]
    assert ledger.claim(4, "chat", now=10) == ["callsyne:world:t6"]
    assert ledger.claim(4, "deep", now=10) == []


def test_a_message_before_the_turn_starts_is_folded_in_and_one_during_it_waits() -> None:
    ledger = Ledger()
    ledger.add_inbound(_message("m1"), now=1, owed=True)
    (key,) = ledger.claim(4, "chat", now=2)
    ledger.add_inbound(_message("m2"), now=3, owed=True)
    taken = ledger.take(key)
    assert taken.ids == ["m1", "m2"] and taken.history == []
    ledger.add_inbound(_message("m3"), now=4, owed=True)
    assert ledger.claim(4, "deep", now=5) == []
    ledger.settle(key, taken.ids, reply="hi both", at="2026-12-31T00:01:00+00:00", message_id="o1")
    assert ledger.claim(4, "chat", now=6) == [key]
    again = ledger.take(key)
    assert again.ids == ["m3"]
    assert [(line.message_id, line.by_orion) for line in again.history] == [("m1", False), ("m2", False), ("o1", True)]


def test_a_failed_turn_gets_two_tries_and_a_released_one_is_not_counted() -> None:
    ledger = Ledger()
    ledger.add_inbound(_message("m1"), now=1, owed=True)
    (key,) = ledger.claim(1, "deep", now=1)
    ledger.release(key)
    ledger.claim(1, "chat", now=1)
    assert ledger.failed(key, ["m1"], not_before=60) == []
    assert ledger.claim(1, "chat", now=59) == []
    assert ledger.claim(1, "chat", now=60) == [key]
    assert [o.message.message_id for o in ledger.failed(key, ["m1"], not_before=0)] == ["m1"]
    assert ledger.claim(1, "chat", now=99) == []


def test_the_same_id_counts_once_until_taking_it_in_failed() -> None:
    ledger = Ledger(keep_sec=100)
    assert ledger.first_sight(_message("m1"), now=0)
    assert not ledger.first_sight(_message("m1"), now=100)
    ledger.forget(_message("m1"))
    assert ledger.first_sight(_message("m1"), now=100)


def test_a_restart_owes_only_what_nothing_delivered_or_skipped_names() -> None:
    ledger = Ledger()
    live = _message("m7", "t1")
    assert ledger.first_sight(live, now=1.0)
    ledger.add_inbound(live, now=9e9, owed=True)    # came in while the rows were being read
    rows = [
        _row("inbound", "m1", minute=1), _row("inbound", "m2", minute=2),
        _row("outbound", "o1", minute=3, delivery_ok=True, reply_to_message_id="m2", answers=["m1", "m2"]),
        _row("inbound", "m3", "t2", minute=4), _row("skipped", "m3", "t2", minute=5),
        _row("inbound", "m4", "t3", minute=6), _row("outbound", "o2", "t3", minute=7, delivery_ok=False, answers=["m4"]),
        _row("inbound", "m5", "t4", minute=8), _row("inbound", "m7", minute=9),
    ]
    assert ledger.restore(rows, now=9e9) == 2
    assert ledger.claim(9, "chat", now=9e9) == [f"callsyne:world:{t}" for t in ("t3", "t4", "t1")]
    taken = ledger.take("callsyne:world:t1")
    assert taken.ids == ["m7"]
    assert [line.message_id for line in taken.history] == ["m1", "m2", "o1"]
    assert not ledger.first_sight(_message("m4", "t3"), now=9e9)


def test_the_snapshot_shows_who_waits_and_no_words() -> None:
    ledger = Ledger()
    ledger.add_inbound(_message("m1", None, "something said"), now=5, owed=True)
    ledger.claim(1, "deep", now=6)
    (row,) = ledger.snapshot()
    assert row == {"thread": "callsyne:world:room", "lines": 1, "owed": 1, "waiting_since": 5, "waiting_on": ["Ada"], "lane": "deep"}
    assert "something said" not in str(row)


def test_an_answered_message_sent_again_before_the_rebuild_is_not_owed() -> None:
    ledger = Ledger()
    for one in ("m1", "m2", "m3"):
        assert ledger.first_sight(_message(one), now=1.0)
        ledger.add_inbound(_message(one, text=f"text {one}"), now=1.0, owed=True)
    rows = [_row("inbound", "m1", minute=1),
            _row("outbound", "o1", minute=2, delivery_ok=True, answers=["m1"]),
            _row("inbound", "m2", minute=3), _row("skipped", "m2", minute=4)]
    ledger.restore(rows, now=2.0)
    taken = ledger.take("callsyne:world:t1")
    assert taken.ids == ["m3"]                                                     # only the one that is really new
    assert [line.message_id for line in taken.history] == ["m1", "o1", "m2"]       # each once, where it was first said


def test_a_message_still_being_taken_in_during_the_rebuild_is_not_owed_twice_nor_shown_twice() -> None:
    ledger = Ledger()
    done, new = _message("m1", text="text m1"), _message("m2", text="text m2")
    assert ledger.first_sight(done, now=1.0) and ledger.first_sight(new, now=1.0)
    ledger.restore([_row("inbound", "m1", minute=1), _row("outbound", "o1", minute=2, delivery_ok=True, answers=["m1"]),
                    _row("inbound", "m2", minute=3)], now=2.0)
    ledger.add_inbound(done, now=3.0, owed=True)
    ledger.add_inbound(new, now=3.0, owed=True)
    taken = ledger.take("callsyne:world:t1")
    assert taken.ids == ["m2"] and [line.message_id for line in taken.history] == ["m1", "o1"]


def test_a_row_that_cannot_be_read_stops_neither_the_rebuild_nor_the_live_lines() -> None:
    ledger = Ledger()
    ledger.add_inbound(_message("m9", text="live"), now=1.0, owed=True)
    assert ledger.restore([_row("inbound", "m1", minute=1, sender_kind="toaster"), _row("inbound", "m2", minute=2)], now=2.0) == 1
    assert ledger.take("callsyne:world:t1").ids == ["m9", "m2"]
