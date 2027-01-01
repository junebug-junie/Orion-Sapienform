"""Want met/drop/change wait on a with-you ask. Hub down lets the write through."""
from __future__ import annotations

import pytest

from orion.dig import wants as W
from orion.dig.tests.test_wants import Store, _kw
from orion.dig.tests.test_wants_life import say


class Hub:
    def __init__(self, ask=None, fail=False):
        self.ask = ask
        self.fail = fail

    def get(self, url):
        if self.fail:
            raise RuntimeError("hub down")
        if self.ask is None:
            return 200, {"ask": None}
        return 200, {"ask": self.ask}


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
