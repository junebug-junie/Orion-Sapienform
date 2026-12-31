from datetime import datetime, timedelta, timezone

from scripts.analysis.replay_life_of_a_want import control, same_fact, sittings, wakes

T0 = datetime(2026, 12, 20, tzinfo=timezone.utc)


def at(h):
    return T0 + timedelta(hours=h)


def test_one_wake_a_day_however_many_touches():
    assert wakes([at(5), at(1), at(2), at(24.9), at(25), at(26)]) == [at(1), at(25)]
    assert wakes([]) == []


def test_a_repeated_status_is_the_same_fact():
    first = "faculty_status_changed:x:2026-12-22T13:52:42+00:00:miscalibrated"
    assert same_fact(first + ":at:2026-12-23T01:58:36+00:00") == first
    assert same_fact("office_session:carbon-1") == "office_session:carbon-1"


def test_back_to_back_camera_sessions_are_one_visit():
    assert sittings([(at(0.9), "b"), (at(0), "a"), (at(1.8), "c"), (at(5), "d")]) == [(at(0), "a"), (at(5), "d")]


def test_control_counts_a_conversation_once_and_only_after_the_want():
    links = {"a": [(at(-1), "old"), (at(1), "m")], "b": [(at(-1), "old"), (at(1), "m")],
             "c": [(at(-5), "x")], "person:orion": [(at(-5), "x"), (at(2), "y")]}
    got = control(links, ["a", "b"], at(0), at(10), draws=50)
    assert got == {"caught": 1, "random_mean": 0.0, "at_least_as_many": 0.0}  # the hub is never drawn


def test_the_conversation_the_want_was_said_in_is_not_a_catch():
    links = {"a": [(at(-9), "x"), (at(1), "same")], "b": [(at(-1), "same")], "c": [(at(-9), "x")]}
    assert control(links, ["a"], at(0), at(10), draws=20)["caught"] == 0


def test_no_known_anchor_has_no_control():
    assert control({"c": [(at(-5), "x")]}, ["nope"], at(0), at(1)) is None
