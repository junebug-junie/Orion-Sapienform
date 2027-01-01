"""Want met/drop/change wait on a with-you ask. Hub down lets the write through."""
from __future__ import annotations

import pytest

from orion.dig import wants as W
from orion.dig.tests.test_wants import Store, _kw
from orion.dig.tests.test_wants_life import say


class Hub:
    def __init__(self, ask=None, fail=False, status=200, enabled=True):
        self.ask = ask
        self.fail = fail
        self.status = status
        self.enabled = enabled

    def get(self, url):
        if self.fail:
            raise RuntimeError("hub down")
        if self.status != 200:
            return self.status, {"detail": "unread"}
        if self.ask is None:
            return 200, {"ask": None, "enabled": self.enabled}
        return 200, {"ask": self.ask, "enabled": self.enabled}


def test_met_is_refused_while_a_with_you_ask_waits(monkeypatch):
    s = Store()
    wid = say(s)
    monkeypatch.setattr(W, "_with_you_hub", Hub({"ask_id": "with_aaaaaaaaaaaa", "status": "waiting", "want_id": wid}))
    with pytest.raises(W.WantError, match="dig with-you withdraw with_aaaaaaaaaaaa"):
        W.cmd_life("met", {"want_id": wid, "because": "it came true"}, s, **_kw(s))


def test_hub_down_lets_met_through(monkeypatch):
    s = Store()
    wid = say(s)
    monkeypatch.setattr(W, "_with_you_hub", Hub(fail=True))
    lines, body = W.cmd_life("met", {"want_id": wid, "because": "it came true"}, s, **_kw(s))
    assert body["action"] == "met"
    assert any("Hub could not" in line and "went through" in line for line in lines)


def test_unread_ask_table_lets_drop_through_and_says_so(monkeypatch):
    s = Store()
    wid = say(s)
    monkeypatch.setattr(W, "_with_you_hub", Hub(status=503))
    lines, body = W.cmd_drop(wid, "enough", s, **_kw(s))
    assert body["action"] == "dropped"
    assert any("Hub could not" in line and "went through" in line for line in lines)


def test_switch_off_still_refuses_met_while_the_ask_waits(monkeypatch):
    s = Store()
    wid = say(s)
    monkeypatch.setattr(W, "_with_you_hub", Hub(
        {"ask_id": "with_aaaaaaaaaaaa", "status": "waiting", "want_id": wid}, enabled=False))
    with pytest.raises(W.WantError, match="dig with-you withdraw with_aaaaaaaaaaaa"):
        W.cmd_life("met", {"want_id": wid, "because": "it came true"}, s, **_kw(s))


def test_switch_off_still_refuses_drop_and_change_while_the_ask_waits(monkeypatch):
    s = Store()
    wid = say(s)
    monkeypatch.setattr(W, "_with_you_hub", Hub(
        {"ask_id": "with_aaaaaaaaaaaa", "status": "waiting", "want_id": wid}, enabled=False))
    with pytest.raises(W.WantError, match="dig with-you withdraw with_aaaaaaaaaaaa"):
        W.cmd_drop(wid, "enough", s, **_kw(s))
    with pytest.raises(W.WantError, match="dig with-you withdraw with_aaaaaaaaaaaa"):
        W.cmd_change(wid, "a town with two streets", "clearer", s, **_kw(s))


def test_switch_off_lets_met_through_after_withdraw(monkeypatch):
    s = Store()
    wid = say(s)
    monkeypatch.setattr(W, "_with_you_hub", Hub(ask=None, enabled=False))
    lines, body = W.cmd_life("met", {"want_id": wid, "because": "it came true"}, s, **_kw(s))
    assert body["action"] == "met"
    assert not any("withdraw" in line for line in lines)


def test_want_met_does_not_depend_on_live_hub(monkeypatch):
    def boom(*_a, **_k):
        raise OSError("no network")

    monkeypatch.setattr(W.urllib.request, "urlopen", boom)
    s = Store()
    wid = say(s)
    lines, body = W.cmd_life("met", {"want_id": wid, "because": "it came true"}, s, **_kw(s))
    assert body["action"] == "met"
    assert not any("Hub could not" in line for line in lines)


def test_show_names_the_waiting_with_you_ask(monkeypatch):
    s = Store()
    wid = say(s)
    s.with_you = [{"ask_id": "with_aaaaaaaaaaaa", "want_id": wid, "status": "waiting",
                   "try_event_id": None, "words": "play with you"}]
    lines, _full = W.cmd_show(wid, s)
    text = "\n".join(lines)
    assert "with_aaaaaaaaaaaa" in text
    assert "dig with-you with_aaaaaaaaaaaa" in text


def test_show_says_when_the_with_you_ask_could_not_be_read():
    s = Store()
    wid = say(s)
    s.denied.add("orion_with_you")
    lines, _full = W.cmd_show(wid, s)
    assert any("with-you ask could not be read" in line for line in lines)
    assert any("2026-12-31_grant_orion_readonly_with_you" in line for line in lines)


def test_a_second_try_is_refused_while_one_is_open(monkeypatch):
    s = Store()
    wid = say(s)
    W.cmd_life("try", {"want_id": wid, "because": "now", "expect": "two streets"}, s, **_kw(s))
    monkeypatch.setattr(W, "_with_you_hub", Hub({"ask_id": "with_aaaaaaaaaaaa", "status": "waiting", "want_id": wid}))
    with pytest.raises(W.WantError, match="try"):
        W.cmd_life("try", {"want_id": wid, "because": "again", "expect": "three"}, s, **_kw(s))


def test_hub_down_lets_a_second_try_through(monkeypatch):
    s = Store()
    wid = say(s)
    W.cmd_life("try", {"want_id": wid, "because": "now", "expect": "two streets"}, s, **_kw(s))
    monkeypatch.setattr(W, "_with_you_hub", Hub(fail=True))
    lines, body = W.cmd_life("try", {"want_id": wid, "because": "again", "expect": "three"}, s, **_kw(s))
    assert body["action"] == "trying"
    assert any("Hub could not" in line and "went through" in line for line in lines)


def test_drop_and_change_are_refused_while_a_with_you_ask_waits(monkeypatch):
    s = Store()
    wid = say(s)
    monkeypatch.setattr(W, "_with_you_hub", Hub({"ask_id": "with_aaaaaaaaaaaa", "status": "waiting", "want_id": wid}))
    with pytest.raises(W.WantError, match="dig with-you withdraw with_aaaaaaaaaaaa"):
        W.cmd_drop(wid, "enough", s, **_kw(s))
    with pytest.raises(W.WantError, match="dig with-you withdraw with_aaaaaaaaaaaa"):
        W.cmd_change(wid, "a town with two streets", "clearer", s, **_kw(s))


def test_still_open_goes_through_while_a_with_you_ask_waits(monkeypatch):
    s = Store()
    wid = say(s)
    W.cmd_life("try", {"want_id": wid, "because": "now", "expect": "two streets"}, s, **_kw(s))
    monkeypatch.setattr(W, "_with_you_hub", Hub({"ask_id": "with_aaaaaaaaaaaa", "status": "waiting", "want_id": wid}))
    lines, body = W.cmd_life("still-open", {"want_id": wid, "because": "one street, not two"}, s, **_kw(s))
    assert body["action"] == "still_open"
