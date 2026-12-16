"""Presence and activation, worked out from what the loop knows (orion/prime/presence.py, issue #5156)."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from orion.prime import presence as pres
from orion.prime.state import PrimeConcernV1, PrimeStateV1
from orion.schemas.presence import (RECENT_MAX, STALE_TICKS, PrimePresenceSwitchV1, parse_presence, presence_now,
                                    switched_off)

T0 = datetime(2026, 12, 16, 12, tzinfo=timezone.utc)
TICK = 15.0


def at(sec):
    return T0 + timedelta(seconds=sec)


def go(s, sec, *, off=False, thought=None, body="idle"):
    return pres.step(s, at(sec), off=off, thought=thought, body=body)


def test_a_thought_opening_and_closing_leaves_presence_at_present():
    s = pres.first(T0, TICK)
    s = go(s, 15, thought="prime_thought:a")
    assert (s.presence, s.activation, s.cause_ref) == ("present", "wake", "prime_thought:a")
    s = go(s, 30)
    assert (s.presence, s.activation, s.reason) == ("present", "low_activity", "thought_ended")
    assert [e.seq for e in s.recent] == [1, 2, 3] and {e.presence for e in s.recent} == {"present"}


def test_an_event_gathers_until_the_record_behind_it_was_read_after_it_came():
    s = go(pres.arrived(pres.first(T0, TICK), "experience:1", at(5)), 5)
    assert (s.activation, s.reason, s.cause_ref) == ("gathering", "event_arrived", "experience:1")
    s = go(pres.read(s, "experience:", at(4)), 6)          # that read began before the event came
    assert s.activation == "gathering"
    s = go(pres.read(s, "orion_turn:", at(10)), 10)        # another kind of record
    assert s.activation == "gathering"
    s = go(pres.read(s, "experience:", at(12)), 12)
    assert (s.activation, s.reason) == ("low_activity", "events_read")


def test_a_strained_or_unread_body_holds_all_but_a_thought_down():
    s = pres.arrived(pres.first(T0, TICK), "experience:1", at(1))
    for body in ("strained", "unknown"):
        assert go(s, 2, body=body).activation == "low_activity"
        assert go(s, 2, body=body, thought="prime_thought:a").activation == "wake"
    up = go(s, 2)
    down = go(up, 3, body="strained")
    assert (down.activation, down.reason) == ("low_activity", "body_holds_down")
    assert (go(down, 4).activation, go(down, 4).reason) == ("gathering", "body_clear")


def test_off_holds_during_a_thought_and_comes_back():
    s = go(pres.first(T0, TICK), 15, thought="prime_thought:a")
    s = go(s, 20, off=True, thought="prime_thought:a")
    assert (s.presence, s.activation, s.reason) == ("off", "low_activity", "switched_off")
    assert go(s, 35, off=True).seq == s.seq                # nothing new: no row
    s = go(s, 60)
    assert (s.presence, s.reason) == ("present", "switched_on")


def test_no_reading_of_the_body_is_not_written_as_a_strained_body():
    for body, why in (("unknown", "body_unread"), ("strained", "body_holds_down")):
        s = pres.step(pres.arrived(pres.first(T0, TICK), "experience:1", at(1)), at(2), off=False, thought=None, body="idle")
        s = pres.step(s, at(3), off=False, thought=None, body=body)
        assert (s.activation, s.reason, s.recent[-1].body) == ("low_activity", why, body)
        s = pres.step(s, at(4), off=False, thought=None, body="idle")
        assert (s.activation, s.reason) == ("gathering", "body_clear")


def test_a_body_reading_that_stops_or_comes_back_is_a_row_even_when_prime_rests():
    s = pres.first(T0, TICK)
    for sec, body in ((1, "idle"), (2, "strained"), (3, "unknown"), (4, "unknown"), (5, "idle"), (6, "engaged")):
        s = go(s, sec, body=body)
    assert [(e.reason, e.at, e.body) for e in s.recent[1:]] == [("body_unread", at(3), "unknown"), ("body_read", at(5), "idle")]
    assert s.body == "engaged" and len({e.epoch for e in s.recent}) == 1 and pres.first(T0, TICK).epoch != s.epoch


def test_the_row_of_a_switch_says_what_wrote_it_and_why():
    sw = PrimePresenceSwitchV1(off=True, at=T0, by="hub_page", why="a quiet evening")
    s = pres.step(pres.first(T0, TICK), at(1), off=True, thought=None, body="idle", switch=sw)
    assert (s.recent[-1].switched_by, s.recent[-1].switched_why, s.recent[-1].switched_at) == ("hub_page", "a quiet evening", T0)
    assert switched_off(None, s) and not switched_off(sw.model_copy(update={"off": False}), s)
    back, _ = pres.back_after_gap(pres.first(T0, TICK), at(9000))
    assert not switched_off(None, back) and not switched_off(None, None)   # a crash is never a switch


def test_both_services_ship_the_same_flag():
    root = Path(__file__).resolve().parents[3] / "services"
    for service in ("orion-mind", "orion-durable-runs"):
        assert "\nPRIME_PRESENCE_ENABLED=true\n" in (root / service / ".env_example").read_text()
        assert re.search(r"(?i)prime_presence_enabled: bool = Field\((default=)?True", (root / service / "app/settings.py").read_text())
        assert "${PRIME_PRESENCE_ENABLED:-true}" in (root / service / "docker-compose.yml").read_text()


def test_three_ticks_without_a_save_read_as_off():
    s = go(pres.first(T0, TICK), 0)
    assert presence_now(s, at(STALE_TICKS * TICK))[0] == "present"
    assert presence_now(s, at(STALE_TICKS * TICK + 1)) == ("off", "low_activity", "stale")
    assert presence_now(None, T0)[0] == "off"
    assert parse_presence(s.model_dump_json()) == s and parse_presence("{broken") is None


def test_coming_back_writes_both_ends_of_the_silence():
    s = go(pres.first(T0, TICK), 0)
    same, silent = pres.back_after_gap(s, at(40))
    assert same == s and not silent
    back, silent = pres.back_after_gap(s, at(645))
    assert silent == timedelta(seconds=600)
    assert [(e.reason, e.at) for e in back.recent[-2:]] == [("stopped_saving", at(45)), ("saving_again", at(645))]
    off = go(s, 10, off=True)                              # switched off, then the service restarts
    assert pres.back_after_gap(off, at(9000)) == (off, timedelta(0))


def test_clocks_stop_while_off():
    c = PrimeConcernV1(concern_id="c1", text="x", opened_at=at(-7200), last_evidence_at=at(-3600), act_opened_at=None)
    heard = c.model_copy(update={"concern_id": "c2", "opened_at": at(1800), "last_evidence_at": at(1800)})
    out = pres.stop_clocks(PrimeStateV1(concerns=[c, heard], waiting=[c]), T0, at(86400))
    a, b = out.concerns
    assert at(86400) - a.last_evidence_at == timedelta(hours=1) and at(86400) - a.opened_at == timedelta(hours=2)
    assert a.act_opened_at is None and out.waiting[0] == a
    assert b.last_evidence_at == at(86400)                  # heard during the pause: its clock starts now


def test_the_saved_value_stays_small():
    s = pres.first(T0, TICK)
    for i in range(RECENT_MAX):
        s = go(go(s, 2 * i, thought="prime_thought:a"), 2 * i + 1)
    assert len(s.recent) == RECENT_MAX and s.seq == 2 * RECENT_MAX + 1
