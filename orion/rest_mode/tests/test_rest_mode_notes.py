"""When Orion is owed a chat message about a rest. Walks whole rests, not single states."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.rest_mode.notes import notes_due, refused_text
from orion.rest_mode.state import SETTLE, observe_heartbeats, request_wake, set_status
from orion.schemas.rest_mode import RestModeStateV1

T = datetime(2026, 12, 16, 4, 0, tzinfo=timezone.utc)
MIN = timedelta(minutes=1)


def rest(state, host, at):
    return set_status(state, host, "resting", now=at, by="juniper")


def ids(state, now):
    return [(n.host, n.id.split(":")[1]) for n in notes_due(state, now)]


def test_a_whole_circe_rest_owes_one_message_before_and_one_after():
    s = rest(RestModeStateV1(), "circe", T)
    (before,) = notes_due(s, T)
    assert before.after is None and "circe to rest" in before.text and "no model" in before.text
    assert before.id == s.transitions[0].transition_id
    s = observe_heartbeats(s, {"circe": T}, now=T + 5 * MIN)  # it shut down: no model to answer with
    assert notes_due(s, T + 5 * MIN) == []
    s = request_wake(s, "circe", now=T + 150 * MIN, by="juniper")
    assert notes_due(s, T + 151 * MIN) == []
    back = T + 153 * MIN
    s = observe_heartbeats(s, {"circe": back}, now=back)
    assert notes_due(s, back) == [], "its services are still starting"
    (after,) = notes_due(s, back + SETTLE)
    assert after.after is None and after.rested == (T, back)
    assert "2 h 33 min" in after.text and "you had no model" in after.text
    assert all(n.text.startswith("(Sent by the Rest button, not typed.)") for n in (before, after))
    assert after.id == s.transitions[-1].transition_id
    assert notes_due(s, back + timedelta(hours=25)) == []


def test_the_wake_message_carries_counts_or_says_it_has_none():
    assert "2 agent-deep" in refused_text({"agent-deep": 2})
    assert "refused no model request" in refused_text({})
    assert "could not read" in refused_text(None)


def test_hecate_back_on_by_hand_owes_the_second_message_too():
    s = observe_heartbeats(rest(RestModeStateV1(), "hecate", T), {}, now=T + 3 * MIN)
    s = observe_heartbeats(s, {"hecate": T + 60 * MIN}, now=T + 60 * MIN)
    assert ids(s, T + 75 * MIN) == [("hecate", "awake")]


def test_nothing_is_owed_while_orion_has_no_model():
    s = observe_heartbeats(rest(RestModeStateV1(), "circe", T), {}, now=T + 3 * MIN)
    s = rest(s, "hecate", T + 4 * MIN)
    assert notes_due(s, T + 4 * MIN) == []


def test_a_rest_that_never_happened_says_so():
    s = rest(RestModeStateV1(), "hecate", T)
    assert notes_due(s, T + 11 * MIN) == [], "too late to say it is about to rest"
    lapsed = observe_heartbeats(s, {"hecate": T + 31 * MIN}, now=T + 31 * MIN)
    woken = request_wake(s, "hecate", now=T + 2 * MIN, by="juniper")
    woken = observe_heartbeats(woken, {"hecate": T + 3 * MIN}, now=T + 3 * MIN)
    for state, at in ((lapsed, T + 32 * MIN), (woken, T + 4 * MIN)):
        (note,) = notes_due(state, at)
        assert "did not go to rest" in note.text and note.after == s.transitions[0].transition_id


def test_a_circe_that_never_woke_cannot_answer():
    s = observe_heartbeats(rest(RestModeStateV1(), "circe", T), {}, now=T + 3 * MIN)
    s = observe_heartbeats(rest(s, "hecate", T), {}, now=T + 3 * MIN)
    s = request_wake(s, "circe", now=T + 10 * MIN, by="juniper")
    s = observe_heartbeats(s, {"hecate": T + 31 * MIN}, now=T + 31 * MIN)
    assert (s.hosts["circe"].by, s.hosts["hecate"].status) == ("timeout", "awake")
    assert notes_due(s, T + 50 * MIN) == []
