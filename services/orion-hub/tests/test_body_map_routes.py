"""GET /api/embodiment/map, the house map of the panel (spec 2026-12-29-body-house-map-design.md)."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from scripts import body_map_routes as mod
from scripts import embodiment_panel_routes as panel_mod

NOW = datetime.now(timezone.utc)
SECRET_VECTOR = [0.123456, 0.654321]
HEALTH = {"ok": True, "map": {"state": "writing", "minutes_used": 12.5, "minutes_allowed": 30, "minutes_left": 17.5,
                              "ends_at": "2027-02-27T00:00:00Z", "why_unknown": None}}


class FakeHttp:
    def __init__(self, answer=HEALTH, code=200):
        self.answer, self.code, self.asked = answer, code, []

    async def get(self, url):
        self.asked.append(url)
        if isinstance(self.answer, Exception):
            raise self.answer
        return SimpleNamespace(status_code=self.code, json=lambda: self.answer)


@pytest.fixture
def rig(monkeypatch, tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'map.db'}")
    cache, http = panel_mod.RoamPanelCache(), FakeHttp()
    monkeypatch.setattr(panel_mod, "roam_panel_cache", cache)
    monkeypatch.setattr(panel_mod, "_engine", lambda: engine)
    monkeypatch.setattr(panel_mod, "_http", lambda: http)
    monkeypatch.setattr(mod, "_planner_url", lambda: "http://planner.test:8134")
    panel_mod._reset_for_tests()
    app = FastAPI()
    app.include_router(mod.router)
    client = TestClient(app)
    return SimpleNamespace(engine=engine, cache=cache, http=http, get=lambda: client.get("/api/embodiment/map").json())


def tables(engine, *, migrated=True):
    new = ", look_embedding text, embedding_model text, belief text, place_sure boolean, place_refused boolean, map_state text"
    ddl = ["CREATE TABLE body_place (place_id text PRIMARY KEY, first_seen_at timestamp, last_seen_at timestamp,"
           " visits int, caption text, sample_look_sha256 text, embedding text)",
           f"CREATE TABLE body_roam_decision (decision_id text PRIMARY KEY, roam_id text, decided_at timestamp, place_id text"
           f"{new if migrated else ''})"]
    if migrated:
        ddl += ["CREATE TABLE body_place_route (map_version text, from_place text, did text, did_from text, to_place text,"
                " tries int, troubles int, seconds_p50 float, last_at timestamp)",
                "CREATE TABLE body_place_refused (refusal_id text, refused_at timestamp, embedding text, embedding_model text)"]
    run(engine, *ddl)


def run(engine, *statements, **params):
    with engine.begin() as conn:
        for s in statements:
            conn.execute(text(s), params)


def place(engine, place_id, visits=3):
    run(engine, "INSERT INTO body_place VALUES (:p, :t, :t, :v, 'a corner', 'ab', :e)", p=place_id, t=NOW, v=visits,
        e=json.dumps(SECRET_VECTOR))


def look(engine, decision_id, *, ago, roam="r1", belief=None, sure=None, place_id=None, refused=None, state="writing"):
    run(engine, "INSERT INTO body_roam_decision VALUES (:d, :r, :t, :p, :e, 'siglip-test', :b, :s, :x, :m)", d=decision_id,
        r=roam, t=NOW - timedelta(seconds=ago), p=place_id, e=json.dumps(SECRET_VECTOR), s=sure, x=refused, m=state,
        b=None if belief is None else json.dumps(belief))


def running(cache, roam="r1", phase="cruising"):
    assert cache.ingest_status({"event_id": "e", "observed_at": NOW.isoformat(), "phase": phase, "roam_id": roam})


def live_decision(decision_id, roam="r1", **over):
    out = {"decision_id": decision_id, "roam_id": roam, "correlation_id": "c", "intent": "explore",
           "decided_at": NOW.isoformat(), "options": [{"option_id": "hold", "summary": "stay"}],
           "chosen_by": "reflex_only", "outcome": "kev_down", "look_embedding": SECRET_VECTOR,
           "embedding_model": "siglip-test", "belief": {"a": 0.9, "b": 0.1}, "place_id": "a", "place_sure": True}
    return {**out, **over}


def test_the_map_with_places_routes_and_a_belief(rig):
    tables(rig.engine)
    place(rig.engine, "a", 9)
    place(rig.engine, "b", 2)
    route = "INSERT INTO body_place_route VALUES (:v, 'a', 'left', 'motors', 'b', 3, 1, 4.2, NULL)"
    run(rig.engine, route, v="live")
    run(rig.engine, route, v="night-1")  # another version of the map is not mixed in
    run(rig.engine, "INSERT INTO body_place_refused VALUES ('refusal-secret', NULL, '[1]', 'siglip-test')")
    look(rig.engine, "d1", ago=9, belief={"b": 0.3, "a": 0.7}, sure=True, place_id="a")
    look(rig.engine, "d2", ago=3, belief={"a": 0.4, "b": 0.45}, sure=False, place_id="b")
    out = rig.get()
    assert [(p["place_id"], p["visits"]) for p in out["places"]["places"]] == [("a", 9), ("b", 2)]
    assert out["places"]["count"] == 2
    assert [(r["from_place"], r["did"], r["to_place"], r["tries"], r["troubles"]) for r in out["routes"]["routes"]] == [("a", "left", "b", 3, 1)]
    assert out["refused"] == {"state": "ok", "n": 1}
    assert out["where"]["look"]["belief"] == {"b": 0.45, "a": 0.4} and list(out["where"]["look"]["belief"]) == ["b", "a"]
    assert out["where"]["look"]["place_sure"] is False and out["where"]["map_state"] == "writing"
    assert out["where"]["running"] is False and out["where"]["look"]["age_s"] >= 3
    assert out["minutes"] == {"state": "writing", "used": 12.5, "allowed": 30.0, "left": 17.5,
                              "ends_at": "2027-02-27T00:00:00+00:00", "reason": None}
    assert rig.http.asked == ["http://planner.test:8134/health"]
    raw = json.dumps(out)
    assert "embedding" not in raw and "0.123456" not in raw and "refusal-secret" not in raw and "siglip" not in raw


def test_before_the_migration_the_places_show_and_the_rest_says_not_there_yet(rig):
    tables(rig.engine, migrated=False)
    place(rig.engine, "a")
    out = rig.get()
    assert out["places"]["state"] == "ok" and len(out["places"]["places"]) == 1
    assert [out[k]["state"] for k in ("routes", "refused", "where")] == ["not_there_yet"] * 3
    assert out["refused"]["n"] is None and out["where"]["look"] is None


def test_an_empty_map_and_a_missing_database_are_not_the_same(rig, monkeypatch):
    tables(rig.engine)
    out = rig.get()
    assert out["places"] == {"state": "ok", "count": 0, "places": []} and out["where"]["state"] == "ok"
    assert out["where"]["look"] is None and out["where"]["map_state"] is None

    def broken():
        raise ConnectionError("down")

    monkeypatch.setattr(panel_mod, "_engine", broken)
    out = rig.get()
    assert [out[k]["state"] for k in ("places", "routes", "refused", "where")] == ["unreadable"] * 4
    assert out["places"]["count"] is None and out["minutes"]["state"] == "writing"
    monkeypatch.setattr(panel_mod, "_engine", lambda: None)
    assert rig.get()["places"]["state"] == "no_database"


def test_the_running_roam_wins_over_a_newer_row_of_another_and_uses_what_the_hub_just_heard(rig):
    tables(rig.engine)
    look(rig.engine, "old", ago=30, roam="r1", belief={"b": 1.0}, sure=True, place_id="b")
    look(rig.engine, "other", ago=1, roam="r0", belief={"z": 1.0}, sure=True, place_id="z")
    assert rig.get()["where"]["roam_id"] == "r0"
    assert rig.cache.ingest_decision(live_decision("live"))
    running(rig.cache)
    where = rig.get()["where"]
    assert (where["roam_id"], where["running"], where["look"]["belief"]) == ("r1", True, {"a": 0.9, "b": 0.1})


def test_after_the_roam_a_belief_the_hub_still_holds_does_not_bring_a_forgotten_place_back(rig):
    tables(rig.engine)
    look(rig.engine, "live", ago=0, belief=None)  # the stored row, blanked when Orion forgot the place
    assert rig.cache.ingest_decision(live_decision("live"))
    assert rig.cache.ingest_status({"event_id": "e", "observed_at": NOW.isoformat(), "phase": "ended", "roam_id": "r1",
                                    "ended_reason": "time_up"})
    where = rig.get()["where"]
    assert where["running"] is False and where["look"] is None


def test_a_refused_place_is_said_and_not_named(rig):
    tables(rig.engine)
    look(rig.engine, "d1", ago=9, belief={"a": 1.0}, sure=True, place_id="a")
    look(rig.engine, "d2", ago=5, refused=True)
    look(rig.engine, "d3", ago=1)  # no frame: says nothing about where
    where = rig.get()["where"]
    assert where["last_look_refused"] is True and where["look"]["place_id"] == "a"
    look(rig.engine, "d4", ago=0, belief={"a": 1.0}, sure=True, place_id="a")
    assert rig.get()["where"]["last_look_refused"] is False


@pytest.mark.parametrize("answer, code, why", [
    (ConnectionError("no"), 200, "did not answer"), ({}, 503, "HTTP 503"), ({"ok": True}, 200, "before the map"),
    ([], 200, "before the map"), ({"map": {"state": "sideways"}}, 200, "before the map")])
def test_minutes_nobody_knows_are_unknown_and_never_zero(rig, answer, code, why):
    rig.http.answer, rig.http.code = answer, code
    minutes = rig.get()["minutes"]
    assert minutes["state"] == "unknown" and minutes["used"] is None and minutes["left"] is None and why in minutes["reason"]


def test_no_planner_address_is_said(rig, monkeypatch):
    monkeypatch.setattr(mod, "_planner_url", lambda: "")
    assert "HUB_BODY_ROAM_URL" in rig.get()["minutes"]["reason"] and rig.http.asked == []


def test_the_live_decision_never_carries_what_the_look_was(rig):
    assert rig.cache.ingest_decision(live_decision("d1"))
    for shown in (rig.cache.decisions(), rig.cache.snapshot(), panel_mod.read_decisions(limit=5)):
        raw = json.dumps(shown, default=str)
        assert "d1" in raw and "embedding" not in raw and "0.123456" not in raw


def test_a_decision_the_hub_refuses_is_logged_without_its_embedding(rig, caplog):
    with caplog.at_level(logging.WARNING):
        assert not rig.cache.ingest_decision(live_decision("d1", look_embedding=[0.123456, "x"], belief="0.123456"))
    assert "embodiment_panel_decision_invalid" in caplog.text and "look_embedding" in caplog.text
    assert "0.123456" not in caplog.text


@pytest.mark.parametrize("reply, left", [
    ({"op": "forget", "ok": True, "done": True}, 0), ({"op": "refuse", "ok": True, "done": True}, 0),
    ({"op": "forget", "ok": True, "code": "abc123"}, 1), ({"op": "forget", "ok": False, "reason": "not_finished"}, 1),
    ({"op": "unrefuse", "ok": True, "done": True}, 1)])
def test_the_live_looks_go_when_orion_forgets_a_place(rig, reply, left):
    from types import SimpleNamespace as NS

    rig.cache.ingest_decision(live_decision("d1"))
    env = NS(kind="body_place.reply.v1", payload={"request_id": "q", "target_id": "a", **reply})
    rig.cache._bus = NS(codec=NS(decode=lambda _: NS(ok=True, envelope=env)))
    rig.cache._handle_message({"channel": b"orion:body_place:reply", "data": b""})
    assert len(rig.cache.decisions()) == left and rig.cache.invalid_count == 0


def test_the_hub_serves_the_route_and_loads_the_script_before_the_panel():
    hub = panel_mod.__file__.rsplit("/scripts/", 1)[0]
    main = open(f"{hub}/scripts/main.py", encoding="utf-8").read()
    assert "app.include_router(body_map_router)" in main
    html = open(f"{hub}/templates/index.html", encoding="utf-8").read()
    assert html.count("/static/js/embodiment-map.js?v=") == 1
    assert html.index("/static/js/embodiment-map.js?v=") < html.index("/static/js/embodiment-panel.js?v=")
