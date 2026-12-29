"""The car's house map: a check and the end are stored once, and Orion hears the win (app/house_map.py)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.schemas.temporal_self import LABEL_MAX
from orion.temporal_self.sources import experiment_result

FIRST = datetime(2027, 1, 2, 9, 0, tzinfo=timezone.utc)
END = {"what": "end", "why": "minutes", "first_look_at": FIRST.isoformat(), "minutes_used": 30.4, "minutes_allowed": 30, "days": 60}
CHECK = {"what": "check", "roams": 14, "minutes": 26.0, "effect": -0.1, "ci_lo": -0.2, "ci_hi": -0.05}


class Store:
    def __init__(self):
        self.rows = []

    def effects_of(self, action):
        return [r for r in self.rows if r["action"] == action]

    def insert_effect(self, row):
        self.rows.append(row)
        return row


@pytest.fixture
def world(monkeypatch):
    from fastapi.testclient import TestClient

    import app.main as main
    store = Store()
    monkeypatch.setattr(main, "_store", store)
    return TestClient(main.app), store


def post(c, body, code=200):
    r = c.post("/house-map/results", json=body)
    assert r.status_code == code, r.text
    return r.json()


def heard(store):
    return [e for e in (experiment_result(r) for r in store.rows) if e is not None]


def test_a_win_and_the_end_are_told_as_won_and_time_up(world):
    c, store = world
    assert post(c, CHECK)["verdict"] == "won"
    got = post(c, END)
    assert (got["stored"], got["verdict"], got["asked"]) == (True, "won_and_time_up", False)
    again = post(c, {**END, "minutes_used": 31.0, "why": "days"})
    assert (again["stored"], again["result_id"], again["summary"]) == (False, got["result_id"], got["summary"])
    won, end = heard(store)
    assert "won its check after 26 minutes" in won.label and won.payload["effect"] == -0.1
    assert end.verdict == "won_and_time_up" and "It had won its check" in end.label and "no verdict" not in end.label
    assert end.event_id.startswith("experiment_result:") and len(end.label) < LABEL_MAX


def test_an_end_with_no_check_and_after_a_miss_has_no_verdict(world):
    c, store = world
    assert "Nobody has checked" in post(c, END)["summary"]
    # The car drove too little: that is the true sentence, not that the map failed.
    idle = post(c, {**END, "why": "days", "minutes_used": 7.8, "first_look_at": "2026-10-20T00:00:00+00:00"})
    assert "60 days are over since its first look, with 8 of 30 minutes driven" in idle["summary"]
    assert "drove too little to check it: a check needs 25 minutes" in idle["summary"] and idle["verdict"] == "no_verdict"
    assert post(c, {**CHECK, "ci_hi": 0.01})["verdict"] == "not_won"
    got = post(c, {**END, "minutes_allowed": 90, "why": "days"})
    assert got["stored"] and got["verdict"] == "no_verdict" and "not a clear win" in got["summary"]
    assert all(not e.label.endswith("…") for e in heard(store)) and len(heard(store)) == 4


def test_the_first_reading_of_each_check_counts_and_too_little_driving_is_refused(world):
    c, store = world
    post(c, {**CHECK, "roams": 11}, 409)
    post(c, {**CHECK, "minutes": 24.9}, 409)
    post(c, {**CHECK, "ci_hi": -0.3}, 422)
    assert store.rows == []
    post(c, {**CHECK, "ci_hi": 0.2})
    second = post(c, {**CHECK, "minutes": 40.0})
    assert second["stored"] is False and second["verdict"] == "not_won"
    assert post(c, {**CHECK, "minutes": 95.0})["verdict"] == "won"


def test_that_juniper_was_asked_is_remembered_and_is_no_experience(world):
    c, store = world
    end = post(c, END)
    assert post(c, {"what": "asked", "end_id": end["result_id"]})["stored"] is True
    assert post(c, END)["asked"] is True and len(heard(store)) == 1
    check = post(c, CHECK)
    for unknown in (check["result_id"], "00000000-0000-0000-0000-000000000000"):
        post(c, {"what": "asked", "end_id": unknown}, 404)
