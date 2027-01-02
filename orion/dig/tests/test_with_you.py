"""dig with-you: Hub writes, a missing grant names the GRANT, reads print the chain."""
from __future__ import annotations

import pytest

from orion.dig import look as lk
from orion.dig import with_you as W


@pytest.fixture(autouse=True)
def _no_live_act_bus(monkeypatch):
    monkeypatch.setattr(lk, "_publish_bus", lambda events: None)


class FakeHub:
    def __init__(self, status=200, payload=None):
        self.status = status
        self.payload = payload or {}
        self.posts = []

    def __call__(self, url, body):
        self.posts.append((url, body))
        return self.status, self.payload


class FakePsql:
    def __init__(self, rows=None, error=None, want_events=None):
        self.rows = rows or []
        self.error = error
        self.want_events = want_events or []
        self.sql = []

    def __call__(self, sql):
        self.sql.append(sql)
        if self.error:
            raise RuntimeError(self.error)
        if "orion_want_event" in sql:
            return list(self.want_events)
        return list(self.rows)


def test_open_posts_hub_with_the_turn_id():
    hub = FakeHub(payload={"ok": True, "ask": {"ask_id": "with_aaaaaaaaaaaa", "want_id": "want_9b6f1ddff16a",
                                               "try_event_id": "wantev_bbbbbbbbbbbb", "status": "waiting"}})
    lines, full = W.run_with_you(
        ["open", "play the guessing game", "--why", "it needs you", "--source", "want:want_9b6f1ddff16a"],
        runner=FakePsql(), post=hub, environ={"ORION_TURN_CORRELATION_ID": "turn-1", "ORION_DIG_HUB_URL": "http://hub"})
    assert hub.posts[0][0] == "http://hub/api/with-you"
    assert hub.posts[0][1]["turn_id"] == "turn-1"
    assert hub.posts[0][1]["want_id"] == "want_9b6f1ddff16a"
    assert "with_aaaaaaaaaaaa" in "\n".join(lines)
    assert full["ask"]["try_event_id"] == "wantev_bbbbbbbbbbbb"
    assert "the try could not be read" not in "\n".join(lines)


def test_open_from_a_project_sends_want_when_named():
    hub = FakeHub(payload={"ok": True, "ask": {"ask_id": "with_bbbbbbbbbbbb", "want_id": "want_9b6f1ddff16a",
                                               "status": "waiting"}})
    W.run_with_you(
        ["open", "play", "--why", "needs you", "--source", "project:guess", "--want", "want_9b6f1ddff16a"],
        runner=FakePsql(), post=hub, environ={"ORION_TURN_CORRELATION_ID": "turn-1", "ORION_DIG_HUB_URL": "http://hub"})
    assert hub.posts[0][1]["want_id"] == "want_9b6f1ddff16a"
    assert hub.posts[0][1]["source_ref"] == "project:guess"


def test_open_outside_a_turn_is_refused():
    with pytest.raises(W.WithYouError, match="turn"):
        W.run_with_you(["open", "x", "--why", "y", "--source", "want:want_9b6f1ddff16a"],
                       runner=FakePsql(), post=FakeHub(), environ={})


def test_read_prints_pin_lost_and_the_want():
    rows = [{
        "ask_id": "with_aaaaaaaaaaaa", "words": "play", "why_juniper": "needs you",
        "source_kind": "want", "source_ref": "want:want_9b6f1ddff16a", "want_id": "want_9b6f1ddff16a",
        "try_event_id": None, "status": "waiting", "pin_held": False,
        "pin_lost_at": "2026-12-31T12:00:00+00:00", "pin_stale_at": None,
        "reply_text": None, "decision_reason": None, "opened_corr": "t",
    }]
    lines, _ = W.run_with_you(["with_aaaaaaaaaaaa"], runner=FakePsql(rows=rows), post=FakeHub(),
                              environ={}, want_events=[])
    text = "\n".join(lines)
    assert "pin lost" in text and "want_9b6f1ddff16a" in text


def test_a_malformed_ask_id_is_refused_before_sql():
    psql = FakePsql()
    with pytest.raises(W.WithYouError, match="ask id"):
        W.run_with_you(["with_'; DROP TABLE orion_with_you; --"], runner=psql, post=FakeHub(), environ={})
    assert psql.sql == []


def test_a_malformed_want_id_on_an_ask_is_refused_before_want_sql():
    rows = [{
        "ask_id": "with_aaaaaaaaaaaa", "words": "play", "why_juniper": "needs you",
        "source_kind": "want", "source_ref": "want:want_9b6f1ddff16a", "want_id": "want_'; DROP TABLE orion_want_event; --",
        "try_event_id": "wantev_aaaaaaaaaaaa", "status": "waiting", "pin_held": True,
        "pin_lost_at": None, "pin_stale_at": None, "reply_text": None, "decision_reason": None,
        "opened_corr": "t",
    }]
    psql = FakePsql(rows=rows)
    lines, _ = W.run_with_you(["with_aaaaaaaaaaaa"], runner=psql, post=FakeHub(), environ={})
    text = "\n".join(lines)
    assert "the try could not be read" in text
    assert all("orion_want_event" not in sql for sql in psql.sql)


def test_a_missing_grant_names_the_grant_never_an_empty_answer():
    with pytest.raises(W.WithYouError, match="2026-12-31_grant_orion_readonly_with_you"):
        W.run_with_you(["list"], runner=FakePsql(error="permission denied"), post=FakeHub(), environ={})


def test_list_loads_the_named_try_instead_of_saying_it_could_not_be_read():
    rows = [{
        "ask_id": "with_aaaaaaaaaaaa", "words": "play", "why_juniper": "needs you",
        "source_kind": "want", "source_ref": "want:want_9b6f1ddff16a", "want_id": "want_9b6f1ddff16a",
        "try_event_id": "wantev_aaaaaaaaaaaa", "status": "waiting", "pin_held": True,
        "pin_lost_at": None, "pin_stale_at": None, "reply_text": None, "decision_reason": None,
        "opened_corr": "t", "opened_at": "2026-12-31T12:00:00+00:00",
    }]
    events = [
        {"event_id": "wantev_aaaaaaaaaaaa", "action": "trying", "status": "active",
         "at": "2026-12-31T12:00:00+00:00", "stored_at": "2026-12-31T12:00:00+00:00"},
        {"event_id": "wantev_bbbbbbbbbbbb", "action": "waiting", "status": "active",
         "at": "2026-12-31T13:00:00+00:00", "stored_at": "2026-12-31T13:00:00+00:00"},
    ]
    lines, _ = W.run_with_you(["list"], runner=FakePsql(rows=rows, want_events=events), post=FakeHub(), environ={})
    text = "\n".join(lines)
    assert "try wantev_aaaaaaaaaaaa is open" in text
    assert "could not be read" not in text


def test_open_files_a_produced_with_you_act(monkeypatch):
    sent = []
    from orion.dig import look as lk

    monkeypatch.setattr(lk, "_publish_bus", lambda events: sent.extend(events))
    hub = FakeHub(payload={"ok": True, "ask": {"ask_id": "with_aaaaaaaaaaaa", "status": "waiting"}})
    W.run_with_you(
        ["open", "play", "--why", "needs you", "--source", "want:want_9b6f1ddff16a"],
        runner=FakePsql(), post=hub,
        environ={"ORION_TURN_CORRELATION_ID": "turn-1", "ORION_DIG_HUB_URL": "http://hub"})
    assert [e.event_kind for e in sent] == ["act_opened", "act_closed"]
    closed = sent[1].act
    assert (closed.actor, closed.verb, closed.object_ref) == ("orion.with_you", "infer", "with-you:with_aaaaaaaaaaaa")
    assert closed.outcome.value == 1.0
    assert closed.outcome.ran is not False


def test_withdraw_posts_hub_with_the_turn_id():
    hub = FakeHub(payload={"ok": True, "ask": {"ask_id": "with_aaaaaaaaaaaa", "status": "withdrawn",
                                               "words": "play", "why_juniper": "needs you",
                                               "source_kind": "want", "source_ref": "want:want_9b6f1ddff16a"}})
    lines, _ = W.run_with_you(
        ["withdraw", "with_aaaaaaaaaaaa"],
        runner=FakePsql(), post=hub,
        environ={"ORION_TURN_CORRELATION_ID": "turn-1", "ORION_DIG_HUB_URL": "http://hub"})
    assert hub.posts[0][0] == "http://hub/api/with-you/with_aaaaaaaaaaaa/withdraw"
    assert hub.posts[0][1]["turn_id"] == "turn-1"
    assert "with_aaaaaaaaaaaa" in "\n".join(lines)


def test_withdraw_with_a_malformed_id_is_refused_before_hub():
    hub = FakeHub()
    with pytest.raises(W.WithYouError, match="ask id"):
        W.run_with_you(
            ["withdraw", "with_'; DROP TABLE orion_with_you; --"],
            runner=FakePsql(), post=hub,
            environ={"ORION_TURN_CORRELATION_ID": "turn-1", "ORION_DIG_HUB_URL": "http://hub"})
    assert hub.posts == []


def test_reply_is_refused_because_the_words_are_junipers():
    hub = FakeHub(payload={"ok": True, "ask": {"ask_id": "with_aaaaaaaaaaaa", "status": "waiting",
                                               "reply_text": "after dinner"}})
    with pytest.raises(W.WithYouError, match="Hub card"):
        W.run_with_you(
            ["reply", "with_aaaaaaaaaaaa", "after dinner"],
            runner=FakePsql(), post=hub,
            environ={"ORION_TURN_CORRELATION_ID": "turn-1", "ORION_DIG_HUB_URL": "http://hub"})
    assert hub.posts == []


def test_the_always_on_brief_names_with_you():
    from orion.dig.brief import DIG_BRIEF_LINE, MAX_BRIEF_CHARS

    assert "ref with-you" in DIG_BRIEF_LINE
    assert "`orion.dig with-you" in DIG_BRIEF_LINE
    assert len(DIG_BRIEF_LINE) <= MAX_BRIEF_CHARS
    assert MAX_BRIEF_CHARS == len(DIG_BRIEF_LINE)


def test_open_prints_standing_noes_not_a_no_that_a_later_yes_replaced():
    hub = FakeHub(payload={"ok": True, "ask": {"ask_id": "with_cccccccccccc", "words": "walk",
                                               "status": "waiting", "source_kind": "chat",
                                               "source_ref": "chat:c3"}})
    rows = [
        {"ask_id": "with_oldno", "status": "no", "want_id": "want_9b6f1ddff16a",
         "source_kind": "want", "source_ref": "want:want_9b6f1ddff16a",
         "decision_reason": None, "answered_at": "2026-12-30T12:00:00+00:00",
         "opened_at": "2026-12-30T11:00:00+00:00"},
        {"ask_id": "with_lateryes", "status": "yes", "want_id": "want_9b6f1ddff16a",
         "source_kind": "want", "source_ref": "want:want_9b6f1ddff16a",
         "decision_reason": None, "answered_at": "2026-12-31T12:00:00+00:00",
         "opened_at": "2026-12-31T11:00:00+00:00"},
        {"ask_id": "with_stand", "status": "no_because", "want_id": None,
         "source_kind": "chat", "source_ref": "chat:c1",
         "decision_reason": "not tonight", "answered_at": "2026-12-31T13:00:00+00:00",
         "opened_at": "2026-12-31T12:30:00+00:00"},
    ]
    lines, full = W.run_with_you(
        ["open", "walk", "--why", "together", "--source", "chat:c3"],
        runner=FakePsql(rows=rows), post=hub,
        environ={"ORION_TURN_CORRELATION_ID": "turn-1", "ORION_DIG_HUB_URL": "http://hub"})
    text = "\n".join(lines)
    assert "with_stand" in text and "not tonight" in text
    assert "with_oldno" not in text
    assert {r["ask_id"] for r in full["standing_noes"]} == {"with_stand"}
