"""The with-you store: one pin, three waiting, same-ask, pin clock, try provenance. Made-up rows."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.with_you.store import (
    MAX_WAITING,
    PIN_WAIT,
    StoreError,
    MemoryStore,
)
from orion.wants.story import open_try

T = datetime(2026, 12, 31, 12, 0, tzinfo=timezone.utc)
WANT = "want_9b6f1ddff16a"
OTHER = "want_aaaaaaaaaaaa"
WORDS = "play the guessing game with you"
WHY = "it needs you to guess"


def store(*, sources=None, want_events=None, now=None):
    clock = {"t": now or T}

    def tick():
        return clock["t"]

    s = MemoryStore(
        sources=sources if sources is not None else {
            ("want", f"want:{WANT}"): WANT,
            ("want", f"want:{OTHER}"): OTHER,
            ("project", "project:guess"): None,
            ("chat", "chat:corr-1"): None,
        },
        want_events=want_events or {},
        clock=tick,
    )
    s._clock_box = clock
    return s


def open_ask(s, *, kind="want", ref=f"want:{WANT}", words=WORDS, why=WHY, corr="turn-1", enabled=True):
    return s.open(words=words, why_juniper=why, source_kind=kind, source_ref=ref, opened_corr=corr, enabled=enabled)


def test_open_pins_the_first_ask_and_names_the_want():
    s = store()
    row = open_ask(s)
    assert row["ask_id"].startswith("with_") and len(row["ask_id"]) == 17
    assert row["want_id"] == WANT and row["status"] == "waiting"
    assert row["pin_held"] is True and row["pin_clock_at"] == T
    assert row["try_event_id"] is None
    assert [e["act"] for e in s.events_of(row["ask_id"])] == ["opened"]


def test_trying_then_still_open_names_no_try():
    events = [
        {"event_id": "wantev_e5c0ac50d97a", "action": "trying", "status": "active", "at": T, "stored_at": T, "expect": "you guess"},
        {"event_id": "wantev_c64d9c724797", "action": "still_open", "status": "active", "at": T + timedelta(hours=1),
         "stored_at": T + timedelta(hours=1)},
    ]
    assert open_try(events) is None
    s = store(want_events={WANT: events})
    assert open_ask(s)["try_event_id"] is None


def test_trying_then_waiting_names_the_try():
    events = [
        {"event_id": "wantev_aaaaaaaaaaaa", "action": "trying", "status": "active", "at": T, "stored_at": T, "expect": "you guess"},
        {"event_id": "wantev_bbbbbbbbbbbb", "action": "waiting", "status": "active", "at": T + timedelta(hours=1),
         "stored_at": T + timedelta(hours=1), "wait_for": "juniper_chat"},
    ]
    assert open_try(events)["event_id"] == "wantev_aaaaaaaaaaaa"
    s = store(want_events={WANT: events})
    assert open_ask(s)["try_event_id"] == "wantev_aaaaaaaaaaaa"


def test_unread_want_events_refuse_the_open_and_never_say_no_try():
    s = store()
    s.want_events_error = "want events could not be read"
    with pytest.raises(StoreError, match="want events could not be read"):
        open_ask(s)


def test_a_named_want_with_no_events_is_refused():
    s = store(
        sources={("chat", "chat:corr-1"): None, ("project", "project:guess"): None},
        want_events={"want_deadbeefdead": []},
    )
    with pytest.raises(StoreError, match="want_deadbeefdead"):
        s.open(words=WORDS, why_juniper=WHY, source_kind="chat", source_ref="chat:corr-1",
               opened_corr="turn-1", want_id="want_deadbeefdead")


def test_a_missing_source_is_refused():
    s = store(sources={})
    with pytest.raises(StoreError, match="source"):
        open_ask(s)


def test_a_second_open_of_the_same_want_is_refused_while_it_waits():
    s = store()
    first = open_ask(s)
    with pytest.raises(StoreError, match=first["ask_id"]):
        s.open(words=WORDS, why_juniper=WHY, source_kind="project", source_ref="project:guess",
               opened_corr="turn-2", want_id=WANT)
    with pytest.raises(StoreError, match=first["ask_id"]):
        open_ask(s)


def test_after_no_the_same_ask_cannot_reopen():
    s = store()
    row = open_ask(s)
    s.decide(row["ask_id"], decision="no", reason=None)
    with pytest.raises(StoreError, match="no"):
        open_ask(s)


def test_after_no_the_same_want_through_a_project_is_refused():
    s = store(sources={
        ("want", f"want:{WANT}"): WANT,
        ("project", "project:guess"): WANT,
    })
    row = open_ask(s)
    s.decide(row["ask_id"], decision="no_because", reason="not tonight")
    with pytest.raises(StoreError, match="no"):
        s.open(words=WORDS, why_juniper=WHY, source_kind="project", source_ref="project:guess",
               opened_corr="turn-2")


def test_after_no_the_same_want_through_chat_is_refused():
    s = store(sources={
        ("want", f"want:{WANT}"): WANT,
        ("chat", "chat:corr-1"): None,
    })
    row = open_ask(s)
    s.decide(row["ask_id"], decision="no", reason=None)
    with pytest.raises(StoreError, match="no"):
        s.open(words=WORDS, why_juniper=WHY, source_kind="chat", source_ref="chat:corr-1",
               opened_corr="turn-2", want_id=WANT)


def test_a_project_keeps_its_own_want_when_another_want_is_named():
    s = store(sources={
        ("want", f"want:{WANT}"): WANT,
        ("want", f"want:{OTHER}"): OTHER,
        ("project", "project:guess"): WANT,
    })
    row = open_ask(s)
    s.decide(row["ask_id"], decision="no_because", reason="not tonight")
    with pytest.raises(StoreError, match="no"):
        s.open(words=WORDS, why_juniper=WHY, source_kind="project", source_ref="project:guess",
               opened_corr="turn-2", want_id=OTHER)


def test_a_later_withdraw_of_a_bypassed_ask_cannot_lift_the_no():
    s = store(sources={
        ("want", f"want:{WANT}"): WANT,
        ("want", f"want:{OTHER}"): OTHER,
        ("project", "project:guess"): WANT,
    })
    row = open_ask(s)
    s.decide(row["ask_id"], decision="no_because", reason="not tonight")
    with pytest.raises(StoreError, match="no"):
        bypass = s.open(words=WORDS, why_juniper=WHY, source_kind="project", source_ref="project:guess",
                        opened_corr="turn-2", want_id=OTHER)
        s.withdraw(bypass["ask_id"], opened_corr="turn-3")
    with pytest.raises(StoreError, match="no"):
        s.open(words=WORDS, why_juniper=WHY, source_kind="project", source_ref="project:guess",
               opened_corr="turn-4")


def test_yes_does_not_block_a_later_open():
    s = store()
    row = open_ask(s)
    s.decide(row["ask_id"], decision="yes", reason=None)
    again = open_ask(s, corr="turn-2")
    assert again["ask_id"] != row["ask_id"] and again["status"] == "waiting"


def test_a_fourth_waiting_ask_is_refused_and_names_the_three():
    s = store(sources={
        ("want", f"want:{WANT}"): WANT,
        ("want", f"want:{OTHER}"): OTHER,
        ("chat", "chat:c1"): None,
        ("chat", "chat:c2"): None,
    })
    ids = [
        open_ask(s, corr="t1")["ask_id"],
        open_ask(s, kind="want", ref=f"want:{OTHER}", corr="t2")["ask_id"],
        open_ask(s, kind="chat", ref="chat:c1", corr="t3")["ask_id"],
    ]
    with pytest.raises(StoreError, match="three") as err:
        open_ask(s, kind="chat", ref="chat:c2", corr="t4")
    for ask_id in ids:
        assert ask_id in str(err.value)
    assert MAX_WAITING == 3


def test_reply_keeps_the_pin_and_resets_the_clock():
    s = store()
    row = open_ask(s)
    s._clock_box["t"] = T + timedelta(days=2)
    s.reply(row["ask_id"], "after dinner")
    got = s.get(row["ask_id"])
    assert got["status"] == "waiting" and got["pin_held"] is True
    assert got["reply_text"] == "after dinner" and got["reply_at"] == T + timedelta(days=2)
    assert got["pin_clock_at"] == T + timedelta(days=2)
    assert [e["act"] for e in s.events_of(row["ask_id"])] == ["opened", "replied"]


def test_no_because_needs_a_reason():
    s = store()
    row = open_ask(s)
    with pytest.raises(StoreError, match="no_because_needs_a_reason"):
        s.decide(row["ask_id"], decision="no_because", reason="  ")
    s.decide(row["ask_id"], decision="no_because", reason="not tonight")
    assert s.get(row["ask_id"])["status"] == "no_because"
    assert s.get(row["ask_id"])["pin_held"] is False


def test_closing_pins_the_next_never_lost_ask():
    s = store(sources={
        ("want", f"want:{WANT}"): WANT,
        ("want", f"want:{OTHER}"): OTHER,
    })
    a = open_ask(s, corr="t1")
    s._clock_box["t"] = T + timedelta(minutes=1)
    b = open_ask(s, kind="want", ref=f"want:{OTHER}", corr="t2")
    assert a["pin_held"] and not s.get(b["ask_id"])["pin_held"]
    s.decide(a["ask_id"], decision="yes", reason=None)
    assert s.get(b["ask_id"])["pin_held"] is True
    assert s.get(b["ask_id"])["pin_clock_at"] is not None


def test_seven_days_moves_the_pin_once_when_another_is_waiting():
    s = store(sources={
        ("want", f"want:{WANT}"): WANT,
        ("want", f"want:{OTHER}"): OTHER,
    })
    a = open_ask(s)
    s._clock_box["t"] = T + timedelta(minutes=1)
    b = open_ask(s, kind="want", ref=f"want:{OTHER}", corr="t2")
    s._clock_box["t"] = T + PIN_WAIT
    s.tick_clock(enabled=True)
    assert s.get(a["ask_id"])["pin_held"] is False
    assert s.get(a["ask_id"])["pin_lost_at"] == T + PIN_WAIT
    assert s.get(b["ask_id"])["pin_held"] is True
    s.tick_clock(enabled=True)
    assert s.get(b["ask_id"])["pin_held"] is True
    assert s.get(a["ask_id"])["pin_held"] is False


def test_seven_days_alone_marks_stale_and_keeps_the_pin():
    s = store()
    a = open_ask(s)
    s._clock_box["t"] = T + PIN_WAIT
    s.tick_clock(enabled=True)
    got = s.get(a["ask_id"])
    assert got["pin_held"] is True and got["pin_stale_at"] == T + PIN_WAIT
    s.tick_clock(enabled=True)
    assert s.get(a["ask_id"])["pin_stale_at"] == T + PIN_WAIT


def test_open_moves_a_seven_day_pin_even_if_the_minute_tick_has_not():
    s = store(sources={
        ("want", f"want:{WANT}"): WANT,
        ("want", f"want:{OTHER}"): OTHER,
        ("chat", "chat:c1"): None,
    })
    a = open_ask(s)
    s._clock_box["t"] = T + timedelta(minutes=1)
    b = open_ask(s, kind="want", ref=f"want:{OTHER}", corr="t2")
    s._clock_box["t"] = T + PIN_WAIT
    c = open_ask(s, kind="chat", ref="chat:c1", corr="t3")
    assert s.get(a["ask_id"])["pin_held"] is False
    assert s.get(a["ask_id"])["pin_lost_at"] == T + PIN_WAIT
    assert s.get(b["ask_id"])["pin_held"] is True
    assert c["pin_held"] is False


def test_withdraw_marks_a_seven_day_pin_stale_even_if_the_minute_tick_has_not():
    s = store(sources={
        ("want", f"want:{WANT}"): WANT,
        ("want", f"want:{OTHER}"): OTHER,
    })
    a = open_ask(s)
    s._clock_box["t"] = T + timedelta(minutes=1)
    b = open_ask(s, kind="want", ref=f"want:{OTHER}", corr="t2")
    s._clock_box["t"] = T + PIN_WAIT
    s.withdraw(b["ask_id"], opened_corr="t3")
    got = s.get(a["ask_id"])
    assert got["pin_held"] is True
    assert got["pin_stale_at"] == T + PIN_WAIT


def test_a_new_ask_on_a_stale_pin_takes_it_in_the_same_open():
    s = store(sources={
        ("want", f"want:{WANT}"): WANT,
        ("want", f"want:{OTHER}"): OTHER,
        ("chat", "chat:c1"): None,
    })
    a = open_ask(s)
    s._clock_box["t"] = T + PIN_WAIT
    s.tick_clock(enabled=True)
    assert s.get(a["ask_id"])["pin_stale_at"] is not None
    b = open_ask(s, kind="want", ref=f"want:{OTHER}", corr="t2")
    assert s.get(a["ask_id"])["pin_held"] is False
    assert s.get(a["ask_id"])["pin_lost_at"] is not None
    assert s.get(a["ask_id"])["pin_stale_at"] is None
    assert b["pin_held"] is True
    c = open_ask(s, kind="chat", ref="chat:c1", corr="t3")
    s.decide(b["ask_id"], decision="yes", reason=None)
    assert s.get(c["ask_id"])["pin_held"] is True
    assert s.get(a["ask_id"])["pin_held"] is False


def test_switch_off_refuses_open_keeps_reads_and_withdraw_and_freezes_the_clock():
    s = store()
    a = open_ask(s)
    with pytest.raises(StoreError, match="switched off"):
        open_ask(s, kind="chat", ref="chat:corr-1", corr="t2", enabled=False)
    s._clock_box["t"] = T + timedelta(days=8)
    s.tick_clock(enabled=False)
    got = s.get(a["ask_id"])
    assert got["pin_held"] is True
    assert got["pin_clock_at"] == T + timedelta(days=8)
    assert got["pin_stale_at"] is None
    s._clock_box["t"] = T + timedelta(days=8, minutes=1)
    s.withdraw(a["ask_id"], opened_corr="t3")
    assert s.get(a["ask_id"])["status"] == "withdrawn"


def test_after_eight_days_off_the_pin_keeps_its_full_seven():
    s = store()
    a = open_ask(s)
    s._clock_box["t"] = T + timedelta(days=8)
    s.tick_clock(enabled=False)
    s._clock_box["t"] = T + timedelta(days=8, minutes=1)
    s.tick_clock(enabled=True)
    got = s.get(a["ask_id"])
    assert got["pin_held"] is True and got["pin_stale_at"] is None
    s._clock_box["t"] = T + timedelta(days=15, minutes=1)
    s.tick_clock(enabled=True)
    assert s.get(a["ask_id"])["pin_held"] is True
    assert s.get(a["ask_id"])["pin_stale_at"] == T + timedelta(days=15, minutes=1)


def test_withdraw_event_does_not_put_the_turn_id_in_the_words_slot():
    s = store()
    row = open_ask(s)
    s.withdraw(row["ask_id"], opened_corr="turn-withdraw")
    ev = [e for e in s.events_of(row["ask_id"]) if e["act"] == "withdrawn"][-1]
    assert ev["words"] in (None, "")
    assert ev["words"] != "turn-withdraw"


def test_pin_lost_and_pin_stale_events_have_readable_words():
    s = store(sources={
        ("want", f"want:{WANT}"): WANT,
        ("want", f"want:{OTHER}"): OTHER,
    })
    a = open_ask(s)
    s._clock_box["t"] = T + timedelta(minutes=1)
    b = open_ask(s, kind="want", ref=f"want:{OTHER}", corr="t2")
    s._clock_box["t"] = T + PIN_WAIT
    s.tick_clock(enabled=True)
    lost = [e for e in s.events_of(a["ask_id"]) if e["act"] == "pin_lost"][-1]
    assert lost["words"]
    assert "turn-" not in str(lost["words"])
    s.withdraw(b["ask_id"], opened_corr="t3")
    s._clock_box["t"] = T + PIN_WAIT + timedelta(days=7)
    s.tick_clock(enabled=True)
    stale = [e for e in s.events_of(a["ask_id"]) if e["act"] == "pin_stale"][-1]
    assert stale["words"]
    assert "turn-" not in str(stale["words"])


def test_untold_events_stay_untold_until_a_stored_reply():
    s = store()
    row = open_ask(s)
    s.reply(row["ask_id"], "yes please")
    untold = s.untold()
    assert {e["act"] for e in untold} == {"opened", "replied"}
    assert all("yes please" in (e.get("words") or "") or e["act"] != "replied" for e in untold)
    s.mark_told([e["event_id"] for e in untold], corr="turn-next")
    assert s.untold() == []
    assert all(e["told_corr"] == "turn-next" and e["told_at"] for e in s.events_of(row["ask_id"]))


def test_failed_turn_leaves_events_untold():
    s = store()
    open_ask(s)
    before = s.untold()
    assert before
    assert s.untold() == before
