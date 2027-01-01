"""The Hub embodiment panel routes (spec 2026-12-25-body-car-free-roam-and-operator-panel-spec.md, "Hub")."""
from __future__ import annotations

import asyncio
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from orion.hub import live_turns
from orion.schemas.physical_body_roam import PhysicalBodyOperatorRequestV1, PhysicalBodyRoamRequestV1
from scripts import body_roam_routes as roam_mod
from scripts import embodiment_panel_routes as mod
from scripts import physical_body_presence as pbp
from scripts.embodiment_request_log import RequestLog

HUB = Path(__file__).resolve().parents[1]
PAGE = {"X-Requested-With": "orion-hub"}
NOW = datetime.now(timezone.utc)


def caller(app, ip):
    """A client with a chosen address (CI's Starlette has no TestClient(client=...))."""
    async def from_ip(scope, receive, send):
        await app({**scope, "client": (ip, 5000)} if scope["type"] == "http" else scope, receive, send)

    return TestClient(from_ip)


def _leaf(availability, at):
    return {"availability": availability, "observed_at": at.isoformat() if availability == "observed" else None,
            "source": "test", "reason": None if availability == "observed" else availability}


def car_state(at=None, session=None):
    at = at or datetime.now(timezone.utc)
    out = {"kind": "physical_body.state.v1", "event_id": f"evt-{at.timestamp()}", "observed_at": at.isoformat(),
           "control_mode": "SAFE_IDLE", "command_owner": "none",
           "pi": _leaf("observed", at), "uno": _leaf("observed", at), "serial": _leaf("observed", at),
           "motor_driver": _leaf("observed", at), "battery": _leaf("not_fitted", at), "e_stop": _leaf("not_fitted", at)}
    if session:
        out["orion_session"] = session
    return out


def window(at=None, lease_id="window:juniper:w1", minutes=30):
    at = at or datetime.now(timezone.utc)
    return {"lease_id": lease_id, "who": "juniper", "status": "live", "armed_at": at.isoformat(),
            "live_at": at.isoformat(), "expires_at": (at + timedelta(minutes=minutes)).isoformat(), "moves_max": 20}


def status(phase="idle", **over):
    out = {"event_id": f"rs-{phase}-{len(over)}", "observed_at": datetime.now(timezone.utc).isoformat(), "phase": phase}
    out.update(over)
    return out


def decision(decision_id="d1", **over):
    out = {"decision_id": decision_id, "roam_id": "roam-1", "correlation_id": "c1", "intent": "explore",
           "caption": "a hallway with a door on the left",
           "options": [{"option_id": "left", "summary": "the door", "free": 0.8, "novelty": 0.6, "things": ["door"]},
                       {"option_id": "ahead", "summary": "the hall", "free": 0.4, "novelty": 0.1}],
           "chosen_by": "kev", "chosen": "left", "probabilities": {"left": 0.7, "ahead": 0.3},
           "bias": -0.5, "pace": "cruise", "outcome": "chose", "timings_ms": {"kev": 310.0}}
    out.update(over)
    return out


class FakeBus:
    """Publishes into a list. answer(channel, payload) says what the car sends back, if anything."""

    enabled = True

    def __init__(self):
        self.sent = []
        self.answer = None
        self.fail = None

    async def publish(self, channel, envelope):
        if self.fail:
            raise self.fail
        self.sent.append((channel, envelope))
        back = self.answer(channel, envelope.payload) if self.answer else None
        if back is not None:
            kind, payload = back
            getattr(mod.roam_panel_cache, f"ingest_{kind}")(payload)


@pytest.fixture
def panel(monkeypatch, tmp_path):
    cache = mod.RoamPanelCache()
    presence = pbp.PhysicalBodyPresenceCache()
    bus = FakeBus()
    # A file, so each thread has its own connection, as on Postgres. With one shared connection a read that ended while the
    # request log was writing rolled that write back, and a press lost its row (CI, 2026-12-25 and 26).
    engine = create_engine(f"sqlite:///{tmp_path / 'panel.db'}")
    monkeypatch.setattr(mod, "roam_panel_cache", cache)
    monkeypatch.setattr(mod, "physical_body_presence", presence)
    monkeypatch.setattr(mod, "_bus", lambda: bus)
    monkeypatch.setattr(mod, "_engine", lambda: engine)
    monkeypatch.setattr(mod, "_retina_url", lambda: "http://car.test:8733")
    monkeypatch.setattr(mod, "REPLY_WAIT_S", 0.2)
    monkeypatch.setattr(mod, "STOP_WAIT_S", 0.3)
    monkeypatch.setattr(mod, "STOP_RESEND_S", 0.05)

    async def no_room():
        raise ConnectionError("room reader not wired in this test")

    monkeypatch.setattr(mod, "ROOM_READERS", {"cabinet": no_room, "office": no_room})
    log = RequestLog(engine=lambda: engine)
    monkeypatch.setattr(mod, "request_log", log)
    monkeypatch.setattr(mod, "_stop_row", None)
    cache.on_stop_change = mod._record_stop_change
    mod._reset_for_tests()
    app = FastAPI()
    app.include_router(mod.router)
    return SimpleNamespace(client=caller(app, "192.168.1.20"), app=app, cache=cache, presence=presence, bus=bus,
                           engine=engine, log=log)


def make_tables(engine, *, segments=True, mind=True):
    ddl = ["""CREATE TABLE embodied_action (action_id text PRIMARY KEY, source text, who text, status text, reason text,
              requested text, applied text, motion_observed boolean, witness_reason text, why text, human_label text,
              demo_kind text, started_at timestamp, ended_at timestamp, stored_at timestamp)"""]
    if segments:
        ddl.append("""CREATE TABLE embodied_roam_segment (segment_id text PRIMARY KEY, roam_id text, seq_no int,
              started_by text, intent text, why text, started_at timestamp, ended_at timestamp, speed_ceiling int,
              trace text, driven_share float, shift_px_total float, stuck_count int, escapes int,
              roam_ended_reason text)""")
    if mind:
        ddl.append("""CREATE TABLE body_roam_decision (decision_id text PRIMARY KEY, roam_id text, decided_at timestamp,
              intent text, look_sha256 text, look_taken_at timestamp, caption text, place_id text, place_is_new boolean,
              options text, chosen_by text, chosen text, probabilities text, kev_latency_ms float, bias float, pace text,
              outcome text, timings_ms text)""")
        ddl.append("""CREATE TABLE body_place (place_id text PRIMARY KEY, first_seen_at timestamp, last_seen_at timestamp,
              visits int, caption text, sample_look_sha256 text)""")
    with engine.begin() as conn:
        for statement in ddl:
            conn.execute(text(statement))


def add_action(engine, action_id, ended, **over):
    row = {"action_id": action_id, "source": "orion", "who": "orion", "status": "completed", "reason": "ttl",
           "requested": '{"left": 110, "right": 110, "ttl_ms": 700}', "applied": '{"left": 110, "right": 110}',
           "motion_observed": None, "witness_reason": "uncalibrated", "why": "to see the door", "human_label": None,
           "demo_kind": None, "started_at": ended - timedelta(milliseconds=700), "ended_at": ended, "stored_at": ended}
    row.update(over)
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO embodied_action VALUES (:action_id, :source, :who, :status, :reason, :requested,"
                          " :applied, :motion_observed, :witness_reason, :why, :human_label, :demo_kind, :started_at,"
                          " :ended_at, :stored_at)"), row)


def add_segment(engine, segment_id, ended, **over):
    row = {"segment_id": segment_id, "roam_id": "roam-1", "seq_no": 0, "started_by": "juniper", "intent": "explore",
           "why": "panel", "started_at": ended - timedelta(seconds=20), "ended_at": ended, "speed_ceiling": 180,
           "trace": "[[0, 120, 130, 80, 14, 0], [250, -90, 150, 60, 9, 1]]", "driven_share": 0.9,
           "shift_px_total": 41.5, "stuck_count": 1, "escapes": 1, "roam_ended_reason": None}
    row.update(over)
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO embodied_roam_segment VALUES (:segment_id, :roam_id, :seq_no, :started_by, :intent,"
                          " :why, :started_at, :ended_at, :speed_ceiling, :trace, :driven_share, :shift_px_total,"
                          " :stuck_count, :escapes, :roam_ended_reason)"), row)


# --- overview ---------------------------------------------------------------------------------


def test_with_nothing_heard_every_part_says_it_is_missing_and_none_is_zero(panel):
    out = panel.client.get("/api/embodiment/overview").json()
    assert out["car"]["status"] == "never_published" and out["car"]["state"] is None
    assert out["lease"] == {"state": "not_known", "reason": "the car has not been heard from"}
    assert out["roam"]["state"] == "never_heard" and out["roam"]["status"] is None and out["roam"]["age_s"] is None
    assert out["decision"]["state"] == "never_heard" and out["decision"]["decision"] is None
    assert out["last_move"] == {"parts": {"single_moves": {"state": "not_there_yet", "reason": "the table embodied_action does not exist yet"},
                                          "roam_segments": {"state": "not_there_yet", "reason": "the table embodied_roam_segment does not exist yet"}},
                                "move": None, "age_s": None}
    assert out["counts"]["decisions"] == {"state": "not_there_yet", "reason": "the table body_roam_decision does not exist yet", "n": None,
                                          "refused": None}
    assert out["last_roam_end"]["state"] == "not_known" and out["orion_stopped_last_roam"] is False
    assert out["rooms"]["office"] == {"state": "unreachable", "reason": "could not read it (ConnectionError)", "reading": None}


def test_todays_system_car_state_only_still_gives_a_useful_overview(panel):
    make_tables(panel.engine, segments=False, mind=False)
    ended = datetime.now(timezone.utc) - timedelta(minutes=4)
    add_action(panel.engine, "orion-a1", ended)
    panel.presence.ingest_state(car_state())
    out = panel.client.get("/api/embodiment/overview").json()
    assert out["car"]["status"] == "live" and out["car"]["state"]["battery"]["availability"] == "not_fitted"
    assert out["lease"]["state"] == "none"
    assert out["last_move"]["move"]["id"] == "orion-a1" and 230 < out["last_move"]["age_s"] < 250
    assert out["last_move"]["parts"]["roam_segments"]["state"] == "not_there_yet"
    assert out["counts"]["single_moves"] == {"state": "ok", "n": 1}
    assert out["pace_speeds"]["marks"], "the slider always has the speeds the table knows"


def test_window_roam_and_decision_show_with_their_ages(panel):
    at = datetime.now(timezone.utc)
    panel.presence.ingest_state(car_state(at, session=window(at)))
    panel.cache.ingest_status(status("cruising", lease_id="window:juniper:w1", roam_id="roam-1", started_by="orion",
                                     intent="find the door", left=120, right=140, speed_ceiling=180,
                                     free=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], shift_px=3.2, frame_age_ms=90))
    panel.cache.ingest_decision(decision())
    out = panel.client.get("/api/embodiment/overview").json()
    lease = out["lease"]
    assert (lease["kind"], lease["status"], lease["speed_ceiling"]) == ("window", "live", 180)
    assert 1790 < lease["seconds_left"] <= 1800
    assert out["roam"]["state"] == "live" and out["roam"]["age_s"] < 2
    assert out["roam"]["status"]["left"] == 120 and out["roam"]["status"]["free"][8] == 0.9
    assert out["decision"]["decision"]["chosen"] == "left" and out["decision"]["age_s"] < 2


def test_the_overview_and_a_new_roam_still_work_after_a_planner_choice_on_python_3_10(panel, monkeypatch):
    """Live 2026-12-27: Hub runs Python 3.10, whose fromisoformat refuses "...Z". One planner choice then broke the
    overview and every roam start. CI runs 3.12, which takes the Z, so the 3.10 rule is put in here."""
    class Like310(type(datetime)):
        def __instancecheck__(cls, value):
            return isinstance(value, datetime)

    class Strict(datetime, metaclass=Like310):
        @classmethod
        def fromisoformat(cls, text):
            if text.endswith("Z"):
                raise ValueError(f"Invalid isoformat string: {text!r}")
            return datetime.fromisoformat(text)

    at = datetime.now(timezone.utc)
    panel.presence.ingest_state(car_state(at, session=window(at)))
    panel.cache.ingest_decision(decision(decided_at=at.isoformat()))
    monkeypatch.setattr(mod, "datetime", Strict)
    assert panel.cache.snapshot()["decision"]["decision"]["decided_at"].endswith("Z")
    assert panel.client.get("/api/embodiment/overview").json()["decision"]["age_s"] < 5
    start = panel.client.post("/api/embodiment/roam", json={"op": "start", "confirm_orion_stopped": True}, headers=PAGE)
    assert start.status_code == 200 and start.json()["sent"] is True


def test_stop_still_reaches_the_car_while_the_overview_is_broken(panel, monkeypatch):
    """Live 2026-12-27 the overview and every roam start answered 500. STOP must not share that path."""
    def broken(**_):
        raise ValueError("Invalid isoformat string")

    monkeypatch.setattr(panel.cache, "snapshot", broken)
    with pytest.raises(ValueError):
        panel.client.get("/api/embodiment/overview")
    panel.bus.answer = reply_ok()
    out = panel.client.post("/api/embodiment/operator", json={"op": "stop"}, headers=PAGE).json()
    assert out["sent"] is True and out["answered"] is True and out["ok"] is True
    assert [envelope.payload["op"] for _, envelope in panel.bus.sent] == ["stop"]


def test_a_roam_status_that_stopped_coming_reads_quiet_not_live(panel):
    panel.cache.ingest_status(status("cruising", roam_id="roam-1"), received_at=datetime.now(timezone.utc) - timedelta(seconds=30))
    out = panel.client.get("/api/embodiment/overview").json()
    assert out["roam"]["state"] == "quiet" and 29 < out["roam"]["age_s"] < 32


def test_a_session_armed_at_the_car_is_not_a_window(panel):
    at = datetime.now(timezone.utc)
    panel.presence.ingest_state(car_state(at, session=window(at, lease_id="session:juniper:s1")))
    out = panel.client.get("/api/embodiment/overview").json()
    assert out["lease"]["kind"] == "session"
    refused = panel.client.post("/api/embodiment/roam", json={"op": "start"}, headers=PAGE)
    assert refused.status_code == 409 and refused.json()["detail"]["code"] == "no_window"
    assert panel.bus.sent == []


def test_invalid_messages_are_counted_and_never_cached(panel):
    assert panel.cache.ingest_status({"phase": "ended"}) is False  # ended needs a reason
    assert panel.cache.ingest_decision({"decision_id": "x"}) is False
    snap = panel.cache.snapshot()
    assert snap["invalid_count"] == 2 and snap["roam"]["state"] == "never_heard"


# --- the Pi proxies --------------------------------------------------------------------------


def pi(monkeypatch, handler):
    monkeypatch.setattr(mod, "_http_client", httpx.AsyncClient(transport=httpx.MockTransport(handler)))


def test_camera_passes_the_frame_and_its_time_through(panel, monkeypatch):
    asked = []

    def handler(request):
        asked.append(str(request.url))
        return httpx.Response(200, content=b"\xff\xd8jpeg", headers={"content-type": "image/jpeg", "X-Frame-Ts": "1798190000.5"})

    pi(monkeypatch, handler)
    got = panel.client.get("/api/embodiment/camera.jpg")
    assert got.status_code == 200 and got.content == b"\xff\xd8jpeg"
    assert got.headers["x-frame-ts"] == "1798190000.5" and got.headers["cache-control"] == "no-store"
    assert asked == ["http://car.test:8733/frame.jpg"]


def test_camera_down_is_said_plainly(panel, monkeypatch):
    def handler(request):
        raise httpx.ConnectTimeout("no route", request=request)

    pi(monkeypatch, handler)
    got = panel.client.get("/api/embodiment/camera.jpg")
    assert got.status_code == 503
    assert got.json() == {"state": "unreachable", "reason": "camera not reachable (ConnectTimeout)"}
    assert panel.client.get("/api/embodiment/nav").json() == {"state": "unreachable", "reason": "camera not reachable (ConnectTimeout)"}
    pi(monkeypatch, lambda request: httpx.Response(503))
    assert panel.client.get("/api/embodiment/camera.jpg").status_code == 502
    assert panel.client.get("/api/embodiment/nav").json()["state"] == "no_answer"


def test_nav_is_passed_through(panel, monkeypatch):
    nav = {"ts": 1798190000.5, "frame_age_ms": 80, "free": [0.5] * 9, "shift_px": 2.5, "floor_seen": True}
    pi(monkeypatch, lambda request: httpx.Response(200, json=nav))
    assert panel.client.get("/api/embodiment/nav").json() == {"state": "ok", "nav": nav}


def test_a_car_answer_that_is_too_big_or_too_slow_is_cut_off(panel, monkeypatch):
    monkeypatch.setattr(mod, "PI_FRAME_MAX_BYTES", 64)
    monkeypatch.setattr(mod, "PI_NAV_MAX_BYTES", 64)
    pi(monkeypatch, lambda request: httpx.Response(200, content=b"x" * 65, headers={"content-type": "image/jpeg"}))
    big = panel.client.get("/api/embodiment/camera.jpg")
    assert big.status_code == 502 and big.json()["state"] == "no_frame" and "over 64 bytes" in big.json()["reason"]
    assert panel.client.get("/api/embodiment/nav").json() == {"state": "unreadable", "reason": "the car's answer was over 64 bytes"}

    async def slow(request):
        await asyncio.sleep(2.0)
        return httpx.Response(200, content=b"late")

    # Each read could be inside httpx's own per-read timeout; the whole call still has one deadline.
    monkeypatch.setattr(mod, "PI_TOTAL_TIMEOUT_S", 0.05)
    pi(monkeypatch, slow)
    late = panel.client.get("/api/embodiment/camera.jpg")
    assert late.status_code == 503 and late.json() == {"state": "unreachable", "reason": "camera not reachable (TimeoutError)"}
    assert panel.client.get("/api/embodiment/nav").json()["state"] == "unreachable"


def test_the_cars_frame_is_only_ever_served_as_a_picture(panel, monkeypatch):
    pi(monkeypatch, lambda request: httpx.Response(200, content=b"<script>1</script>", headers={"content-type": "text/html"}))
    got = panel.client.get("/api/embodiment/camera.jpg")
    assert got.status_code == 200 and got.headers["content-type"] == "image/jpeg"
    assert got.headers["x-content-type-options"] == "nosniff"
    pi(monkeypatch, lambda request: httpx.Response(200, content=b"png", headers={"content-type": "image/png"}))
    assert panel.client.get("/api/embodiment/camera.jpg").headers["content-type"] == "image/png"


def test_stored_parts_are_read_by_one_caller_at_a_time(panel, monkeypatch):
    import threading
    import time as clock

    reads = []
    real = mod.read_moves

    def slow_moves(**kw):
        reads.append(1)
        clock.sleep(0.1)
        return real(**kw)

    monkeypatch.setattr(mod, "read_moves", slow_moves)
    threads = [threading.Thread(target=mod.read_db_parts, kwargs={"now": datetime.now(timezone.utc)}) for _ in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert len(reads) == 1, "four callers at once: one read, the rest took its answer"


# --- history ---------------------------------------------------------------------------------


def test_moves_merge_single_moves_and_roam_segments_newest_first(panel):
    make_tables(panel.engine)
    t = datetime.now(timezone.utc)
    add_action(panel.engine, "orion-old", t - timedelta(minutes=30))
    add_action(panel.engine, "rc-demo", t - timedelta(minutes=10), source="rc", who="juniper", demo_kind="drive",
               motion_observed=True, witness_reason="witnessed", human_label="moved", why=None)
    add_segment(panel.engine, "seg-1", t - timedelta(minutes=20))
    out = panel.client.get("/api/embodiment/moves").json()
    assert [m["id"] for m in out["moves"]] == ["rc-demo", "seg-1", "orion-old"]
    assert out["parts"] == {"single_moves": {"state": "ok"}, "roam_segments": {"state": "ok"}}
    demo, seg, old = out["moves"]
    assert (demo["chooser"], demo["camera_saw_motion"], demo["label"]) == ("remote", True, "moved")
    assert (old["chooser"], old["why"], old["left"], old["asked_ms"], old["duration_ms"]) == ("orion", "to see the door", 110, 700, 700)
    assert old["camera_saw_motion"] is None and old["witness_reason"] == "uncalibrated", "no verdict is not 'did not move'"
    assert (seg["kind"], seg["chooser"], seg["speed_peak"], seg["camera_saw_motion"], seg["duration_ms"]) == ("roam", "juniper", 150, None, 20000)
    assert seg["witness_reason"] == "uncalibrated" and seg["shift_px_total"] > 0, "the number shows; it is not a verdict"
    assert "trace" not in seg


def test_moves_page_back_with_before_and_limit(panel):
    make_tables(panel.engine)
    t = datetime.now(timezone.utc)
    for i in range(5):
        add_action(panel.engine, f"a{i}", t - timedelta(minutes=i))
    first = panel.client.get("/api/embodiment/moves", params={"limit": 2}).json()
    assert [m["id"] for m in first["moves"]] == ["a0", "a1"] and first["next_before"] == first["moves"][-1]["at"]
    second = panel.client.get("/api/embodiment/moves", params={"limit": 2, "before": first["next_before"]}).json()
    assert [m["id"] for m in second["moves"]] == ["a2", "a3"]
    assert panel.client.get("/api/embodiment/moves", params={"before": "yesterday"}).status_code == 422


def test_tables_that_do_not_exist_yet_answer_cleanly(panel):
    for path in ("moves", "decisions", "places", "overview"):
        assert panel.client.get(f"/api/embodiment/{path}").status_code == 200, path
    assert panel.client.get("/api/embodiment/moves").json()["parts"]["roam_segments"]["state"] == "not_there_yet"
    places = panel.client.get("/api/embodiment/places").json()
    assert (places["state"], places["count"], places["places"]) == ("not_there_yet", None, [])
    panel.cache.ingest_decision(decision("live-1"))
    decisions = panel.client.get("/api/embodiment/decisions").json()
    assert decisions["parts"]["stored"]["state"] == "not_there_yet"
    assert [d["decision_id"] for d in decisions["decisions"]] == ["live-1"], "what the Hub heard live still shows"


def test_a_table_created_later_is_seen_without_a_restart(panel):
    assert panel.client.get("/api/embodiment/places").json()["state"] == "not_there_yet"
    make_tables(panel.engine)
    t = datetime.now(timezone.utc)
    with panel.engine.begin() as conn:
        conn.execute(text("INSERT INTO body_place VALUES ('p1', :a, :b, 3, 'the hallway', 'abc')"), {"a": t, "b": t})
        conn.execute(text("INSERT INTO body_roam_decision (decision_id, roam_id, decided_at, intent, options, chosen_by,"
                          " chosen, probabilities, outcome, timings_ms) VALUES ('d-stored', 'roam-1', :t, 'explore',"
                          " :options, 'reflex_only', NULL, '{}', 'kev_down', '{}')"),
                     {"t": t - timedelta(minutes=1), "options": '[{"option_id": "hold", "summary": "wait"}]'})
    places = panel.client.get("/api/embodiment/places").json()
    assert (places["state"], places["count"], places["places"][0]["visits"]) == ("ok", 1, 3)
    panel.cache.ingest_decision(decision("d-live"))
    decisions = panel.client.get("/api/embodiment/decisions").json()["decisions"]
    assert [d["decision_id"] for d in decisions] == ["d-live", "d-stored"]
    assert all(d["decided_at"].endswith("+00:00") for d in decisions), "stored and live times have one form"
    assert decisions[1]["chosen_by"] == "reflex_only" and decisions[1]["options"][0]["option_id"] == "hold"


def test_a_look_at_a_refused_place_says_so_and_a_database_without_the_column_still_reads(panel):
    make_tables(panel.engine)
    t = datetime.now(timezone.utc)

    def look(name, **over):
        with panel.engine.begin() as conn:
            conn.execute(text(f"INSERT INTO body_roam_decision (decision_id, roam_id, decided_at, intent, options, chosen_by,"
                              f" outcome, timings_ms{''.join(', ' + k for k in over)}) VALUES (:id, 'roam-1', :t, 'explore',"
                              f" '[]', 'kev', 'chose', '{{}}'{''.join(', :' + k for k in over)})"),
                         {"id": name, "t": t - timedelta(minutes=2), **over})

    look("old")
    assert panel.client.get("/api/embodiment/decisions").json()["decisions"][0]["place_refused"] is None
    counted = panel.client.get("/api/embodiment/overview").json()["counts"]["decisions"]
    assert (counted["state"], counted["n"], counted["refused"]) == ("ok", 1, None), "no column is not 'none refused'"
    with panel.engine.begin() as conn:
        conn.execute(text("ALTER TABLE body_roam_decision ADD COLUMN place_refused boolean"))
    look("refused", place_refused=True)
    mod._db_parts.update(at=0.0, value=None)
    rows = {d["decision_id"]: d["place_refused"] for d in panel.client.get("/api/embodiment/decisions").json()["decisions"]}
    assert bool(rows["refused"]) is True and rows["old"] is None
    counted = panel.client.get("/api/embodiment/overview").json()["counts"]["decisions"]
    assert (counted["n"], counted["refused"]) == (2, 1)


def test_a_database_that_cannot_be_read_is_shown_not_raised(panel, monkeypatch):
    def broken():
        raise RuntimeError("down")

    monkeypatch.setattr(mod, "_engine", broken)
    out = panel.client.get("/api/embodiment/moves").json()
    assert out["moves"] == [] and out["parts"]["single_moves"]["state"] == "unreadable"
    monkeypatch.setattr(mod, "_engine", lambda: None)
    assert panel.client.get("/api/embodiment/moves").json()["parts"]["single_moves"]["state"] == "no_database"


# --- her buttons -----------------------------------------------------------------------------


def reply_ok(**extra):
    def answer(channel, payload):
        return "reply", {"request_id": payload["request_id"], "op": payload["op"], "ok": True, **extra}

    return answer


def test_open_window_publishes_the_contract_shape_and_returns_the_cars_answer(panel):
    panel.bus.answer = reply_ok(lease_id="window:juniper:w9")
    out = panel.client.post("/api/embodiment/operator", json={"op": "open_window", "minutes": 30, "speed_ceiling": 180},
                            headers=PAGE).json()
    (channel, env), = panel.bus.sent
    sent = PhysicalBodyOperatorRequestV1.model_validate(env.payload)
    assert channel == "orion:physical_body:operator_request" and env.kind == "physical_body.operator_request.v1"
    assert (sent.op, sent.minutes, sent.speed_ceiling, sent.who, sent.source_controller) == ("open_window", 30, 180, "juniper", "orion-hub")
    assert str(UUID(str(env.correlation_id))) == str(env.correlation_id)
    assert out["answered"] is True and out["ok"] is True and out["lease_id"] == "window:juniper:w9"
    assert out["request_id"] == sent.request_id


# Room for three sends when the machine is busy: in the fixture's 0.3 s CI got two (PR #6072, twice on 2026-12-30). Live it is 10 s.
SLOW_MACHINE_STOP_WAIT_S = 2.0


def test_stop_with_no_answer_is_no_answer_not_failure(panel, monkeypatch):
    monkeypatch.setattr(mod, "STOP_WAIT_S", SLOW_MACHINE_STOP_WAIT_S)
    got = panel.client.post("/api/embodiment/operator", json={"op": "stop"}, headers=PAGE)
    assert got.status_code == 200
    out = got.json()
    assert out["sent"] is True and out["answered"] is False and "ok" not in out
    assert out["message"] == "No answer from the car. It may still be moving. Use the remote."
    asks = [envelope.payload for _, envelope in panel.bus.sent]
    assert len(asks) >= 3, "STOP goes out again until the car answers"
    assert {a["request_id"] for a in asks} == {out["request_id"]} and {a["op"] for a in asks} == {"stop"}
    held = panel.client.get("/api/embodiment/overview").json()["stop"]
    assert held["state"] == "unanswered" and held["sends"] == len(asks)


def test_stop_stops_sending_when_the_car_answers(panel, monkeypatch):
    monkeypatch.setattr(mod, "STOP_WAIT_S", SLOW_MACHINE_STOP_WAIT_S)
    def third_time(channel, payload):
        return ("reply", {"request_id": payload["request_id"], "op": "stop", "ok": True}) if len(panel.bus.sent) == 3 else None

    panel.bus.answer = third_time
    out = panel.client.post("/api/embodiment/operator", json={"op": "stop"}, headers=PAGE).json()
    assert out["answered"] is True and out["ok"] is True and len(panel.bus.sent) == 3


def test_a_stop_whose_first_publish_fails_is_sent_again(panel):
    real, tries = panel.bus.publish, []

    async def flaky(channel, envelope):
        tries.append(channel)
        if len(tries) == 1:
            raise ConnectionError("bus blinked")
        await real(channel, envelope)

    panel.bus.publish = flaky
    panel.bus.answer = reply_ok()
    assert panel.client.post("/api/embodiment/operator", json={"op": "stop"}, headers=PAGE).json()["answered"] is True


def test_the_car_may_still_be_moving_until_it_reports_zero_after_the_stop(panel):
    def held():
        return panel.client.get("/api/embodiment/overview").json()["stop"]

    assert held()["state"] == "none"
    panel.client.post("/api/embodiment/operator", json={"op": "stop"}, headers=PAGE)
    # A zero line before the car took the STOP proves nothing: a jog also reports zero.
    panel.cache.ingest_status(status())
    assert held()["state"] == "unanswered"
    # The car's yes can arrive after the wait. It still counts.
    panel.cache.ingest_reply({"request_id": held()["request_id"], "op": "stop", "ok": True})
    assert held()["state"] == "taken"
    panel.cache.ingest_status(status("cruising", roam_id="roam-1", left=120, right=120))
    assert held()["state"] == "taken" and held()["power_after"] is True
    panel.cache.ingest_status(status("ended", roam_id="roam-1", ended_reason="stopped_by_juniper"))
    assert held()["state"] == "stopped"


def test_a_car_that_refuses_the_stop_has_not_taken_it(panel):
    panel.bus.answer = lambda channel, payload: ("reply", {"request_id": payload["request_id"], "op": "stop", "ok": False,
                                                          "reason": "request_invalid"})
    panel.client.post("/api/embodiment/operator", json={"op": "stop"}, headers=PAGE)
    assert panel.client.get("/api/embodiment/overview").json()["stop"]["state"] == "unanswered"


def test_an_answer_for_another_request_does_not_count(panel):
    panel.bus.answer = lambda channel, payload: ("reply", {"request_id": "someone-else", "op": "stop", "ok": True})
    assert panel.client.post("/api/embodiment/operator", json={"op": "stop"}, headers=PAGE).json()["answered"] is False


def test_the_pace_speeds_the_car_says_it_uses_are_kept_with_their_age(panel):
    assert panel.client.get("/api/embodiment/overview").json()["paces_in_use"]["state"] == "never_heard"
    panel.bus.answer = reply_ok(lease_id="window:juniper:w9", detail={"speed_ceiling": 180, "paces": {"slow": 130, "cruise": 150, "fast": 180}})
    panel.client.post("/api/embodiment/operator", json={"op": "open_window", "minutes": 30}, headers=PAGE)
    panel.bus.answer = reply_ok()
    panel.client.post("/api/embodiment/operator", json={"op": "stop"}, headers=PAGE)  # a later answer without them
    in_use = panel.client.get("/api/embodiment/overview").json()["paces_in_use"]
    assert in_use["paces"] == {"slow": 130, "cruise": 150, "fast": 180} and in_use["age_s"] < 2


def test_the_car_refusing_is_shown_with_its_reason(panel):
    panel.bus.answer = lambda channel, payload: ("reply", {"request_id": payload["request_id"], "op": "jog", "ok": False,
                                                           "reason": "no_window"})
    out = panel.client.post("/api/embodiment/operator", json={"op": "jog", "left": 90, "right": 90, "duration_ms": 700},
                            headers=PAGE).json()
    assert (out["answered"], out["ok"], out["reason"]) == (True, False, "no_window")


def test_jog_and_label_carry_their_fields_and_bad_ones_send_nothing(panel):
    panel.bus.answer = reply_ok(action_id="hub-j1")
    jog = panel.client.post("/api/embodiment/operator", json={"op": "jog", "left": 120, "right": -120, "duration_ms": 700},
                            headers=PAGE).json()
    assert jog["action_id"] == "hub-j1"
    panel.client.post("/api/embodiment/operator", json={"op": "label", "action_id": "hub-j1", "label": "wheels_up"}, headers=PAGE)
    payloads = [env.payload for _, env in panel.bus.sent]
    assert (payloads[0]["left"], payloads[0]["right"], payloads[0]["duration_ms"]) == (120, -120, 700)
    assert (payloads[1]["action_id"], payloads[1]["label"]) == ("hub-j1", "wheels_up")
    for bad in ({"op": "jog", "left": 120}, {"op": "label", "action_id": "x", "label": "it flew"},
                {"op": "jog", "left": 400, "right": 0, "duration_ms": 700}, {"op": "open_window", "minutes": 999}):
        got = panel.client.post("/api/embodiment/operator", json=bad, headers=PAGE)
        assert got.status_code == 422 and "Nothing was sent" in got.json()["detail"], bad
    assert len(panel.bus.sent) == 2


def test_a_roam_ask_with_no_verb_in_the_build_is_refused_and_not_sent(monkeypatch):
    from orion.cognition import __path__ as roots

    has_it = any((Path(r) / "verbs" / f"{roam_mod.ROAM_VERB}.yaml").is_file() for r in roots)
    assert roam_mod._verb_in_this_build() is has_it
    turn = SimpleNamespace(browser_turn_outside_docker=True, at_the_car=False, origin=None)
    monkeypatch.setattr(roam_mod, "_verb_in_this_build", lambda: False)
    monkeypatch.setattr(roam_mod, "is_docker_network_caller", lambda host: True)
    monkeypatch.setattr(roam_mod.live_turns, "lookup", lambda turn_id: turn)
    got = asyncio.run(roam_mod.body_roam(roam_mod.BodyRoamRequest(turn_id="t1", op="start"), SimpleNamespace(client=None)))
    assert (got["status"], got["reason"], got["sent"]) == ("refused", "verb_not_deployed", False)


def test_no_bus_means_nothing_was_sent_and_says_so(panel, monkeypatch):
    monkeypatch.setattr(mod, "_bus", lambda: None)
    got = panel.client.post("/api/embodiment/operator", json={"op": "stop"}, headers=PAGE)
    assert got.status_code == 503 and "Nothing was sent" in got.json()["detail"]
    monkeypatch.setattr(mod, "_bus", lambda: panel.bus)
    panel.bus.fail = ConnectionError("redis gone")
    got = panel.client.post("/api/embodiment/operator", json={"op": "stop"}, headers=PAGE)
    assert got.status_code == 503 and "may not have been sent" in got.json()["detail"]


def test_orions_own_sandbox_cannot_press_her_buttons(panel):
    inside = caller(panel.app, "172.18.0.9")
    assert inside.post("/api/embodiment/operator", json={"op": "stop"}, headers=PAGE).status_code == 403
    assert inside.post("/api/embodiment/roam", json={"op": "start"}, headers=PAGE).status_code == 403
    assert panel.client.post("/api/embodiment/operator", json={"op": "stop"}).status_code == 403, "another page"
    assert panel.client.post("/api/embodiment/roam", json={"op": "start"}).status_code == 403
    assert panel.bus.sent == []
    assert inside.get("/api/embodiment/overview").status_code == 200, "reading stays open to Orion"


def open_window(panel):
    at = datetime.now(timezone.utc)
    panel.presence.ingest_state(car_state(at, session=window(at)))


def accept(roam_id="roam-7"):
    def answer(channel, payload):
        return "status", status("cruising", roam_id=roam_id, lease_id=payload.get("lease_id"), started_by="juniper",
                                intent=payload.get("intent"), request_id=payload["request_id"], accepted=True)

    return answer


def test_start_roam_as_juniper_in_the_open_window(panel):
    make_tables(panel.engine)
    open_window(panel)
    panel.bus.answer = accept()
    out = panel.client.post("/api/embodiment/roam", json={"op": "start", "intent": "find the door"}, headers=PAGE).json()
    (channel, env), = panel.bus.sent
    sent = PhysicalBodyRoamRequestV1.model_validate(env.payload)
    assert channel == "orion:physical_body:roam:request" and env.kind == "physical_body.roam_request.v1"
    assert (sent.op, sent.chooser, sent.source_controller, sent.lease_id, sent.intent) == (
        "start", "juniper", "orion-hub", "window:juniper:w1", "find the door")
    assert sent.why and str(env.correlation_id) == sent.correlation_id
    assert (out["answered"], out["accepted"], out["roam_id"]) == (True, True, "roam-7")


def test_start_defaults_the_intent_to_explore_and_a_refusal_keeps_its_reason(panel):
    make_tables(panel.engine)
    open_window(panel)
    panel.bus.answer = lambda channel, payload: ("status", status("idle", request_id=payload["request_id"], accepted=False,
                                                                  refuse_reason="camera_blind"))
    out = panel.client.post("/api/embodiment/roam", json={"op": "start"}, headers=PAGE).json()
    assert panel.bus.sent[0][1].payload["intent"] == "explore"
    assert (out["accepted"], out["refuse_reason"]) == (False, "camera_blind")


def test_no_window_means_no_roam_request_leaves_the_hub(panel):
    panel.presence.ingest_state(car_state())
    got = panel.client.post("/api/embodiment/roam", json={"op": "start"}, headers=PAGE)
    assert got.status_code == 409 and got.json()["detail"]["code"] == "no_window" and panel.bus.sent == []


def test_a_roam_orion_stopped_is_not_restarted_without_her_confirm(panel):
    open_window(panel)
    panel.bus.answer = accept()
    panel.cache.ingest_status(status("ended", roam_id="roam-6", started_by="juniper", ended_reason="stopped_by_orion"))
    assert panel.client.get("/api/embodiment/overview").json()["orion_stopped_last_roam"] is True
    got = panel.client.post("/api/embodiment/roam", json={"op": "start"}, headers=PAGE)
    assert got.status_code == 409
    assert got.json()["detail"] == {"code": "orion_stopped_last_roam", "sent": False,
                                    "message": "Orion stopped the last roam. Nothing was sent. Start again only if you mean to."}
    assert panel.bus.sent == []
    ok = panel.client.post("/api/embodiment/roam", json={"op": "start", "confirm_orion_stopped": True}, headers=PAGE)
    assert ok.status_code == 200 and ok.json()["accepted"] is True and len(panel.bus.sent) == 1


def test_orions_stop_is_remembered_from_the_stored_rows_after_a_hub_restart(panel):
    make_tables(panel.engine)
    t = datetime.now(timezone.utc)
    add_segment(panel.engine, "seg-old", t - timedelta(hours=2), roam_ended_reason="stopped_by_juniper")
    add_segment(panel.engine, "seg-last", t - timedelta(minutes=5), roam_id="roam-5", roam_ended_reason="stopped_by_orion")
    open_window(panel)
    got = panel.client.post("/api/embodiment/roam", json={"op": "start"}, headers=PAGE)
    assert got.status_code == 409 and got.json()["detail"]["code"] == "orion_stopped_last_roam"


def test_a_later_roam_that_ended_another_way_clears_orions_stop(panel):
    open_window(panel)
    panel.bus.answer = accept()
    t = datetime.now(timezone.utc)
    panel.cache.ingest_status(status("ended", roam_id="r1", ended_reason="stopped_by_orion", observed_at=(t - timedelta(minutes=9)).isoformat()))
    panel.cache.ingest_status(status("ended", roam_id="r2", ended_reason="time_up", observed_at=(t - timedelta(minutes=1)).isoformat()))
    assert panel.client.post("/api/embodiment/roam", json={"op": "start"}, headers=PAGE).status_code == 200


def test_orions_stop_stays_the_newest_end_when_the_car_names_its_time_in_another_zone(panel):
    from datetime import timezone as tz

    open_window(panel)
    panel.bus.answer = accept()
    t = datetime.now(timezone.utc)
    panel.cache.ingest_status(status("ended", roam_id="r1", ended_reason="time_up", observed_at=(t - timedelta(minutes=9)).isoformat()))
    # One minute ago, written five hours behind UTC: as text it sorts before the older UTC time.
    newest = (t - timedelta(minutes=1)).astimezone(tz(timedelta(hours=-5))).isoformat()
    panel.cache.ingest_status(status("ended", roam_id="r2", ended_reason="stopped_by_orion", observed_at=newest))
    got = panel.client.post("/api/embodiment/roam", json={"op": "start"}, headers=PAGE)
    assert got.status_code == 409 and got.json()["detail"]["code"] == "orion_stopped_last_roam"
    assert panel.bus.sent == []


def test_when_the_last_end_cannot_be_read_a_start_needs_her_confirm(panel, monkeypatch):
    def broken():
        raise RuntimeError("down")

    monkeypatch.setattr(mod, "_engine", broken)
    open_window(panel)
    panel.bus.answer = accept()
    overview = panel.client.get("/api/embodiment/overview").json()
    assert overview["last_roam_end_unreadable"] is True and overview["orion_stopped_last_roam"] is False
    got = panel.client.post("/api/embodiment/roam", json={"op": "start"}, headers=PAGE)
    assert got.status_code == 409 and got.json()["detail"]["code"] == "last_roam_end_unreadable"
    assert got.json()["detail"]["sent"] is False and panel.bus.sent == []
    ok = panel.client.post("/api/embodiment/roam", json={"op": "start", "confirm_orion_stopped": True}, headers=PAGE)
    assert ok.status_code == 200 and len(panel.bus.sent) == 1


def test_a_missing_table_does_not_read_as_no_roam_ever_ended(panel):
    open_window(panel)
    panel.bus.answer = accept()
    assert panel.client.get("/api/embodiment/overview").json()["last_roam_end_unreadable"] is True
    got = panel.client.post("/api/embodiment/roam", json={"op": "start"}, headers=PAGE)
    assert got.status_code == 409 and got.json()["detail"]["code"] == "last_roam_end_unreadable" and panel.bus.sent == []


def test_an_empty_table_means_no_roam_has_ended(panel):
    make_tables(panel.engine)
    open_window(panel)
    panel.bus.answer = accept()
    assert panel.client.get("/api/embodiment/overview").json()["last_roam_end_unreadable"] is False
    assert panel.client.post("/api/embodiment/roam", json={"op": "start"}, headers=PAGE).status_code == 200


def test_reaim_and_stop_name_the_running_roam(panel):
    open_window(panel)
    assert panel.client.post("/api/embodiment/roam", json={"op": "stop"}, headers=PAGE).json()["detail"]["code"] == "no_roam"
    panel.cache.ingest_status(status("cruising", roam_id="roam-3", lease_id="window:juniper:w1"))
    panel.client.post("/api/embodiment/roam", json={"op": "set_intent", "intent": "go back to the kitchen"}, headers=PAGE)
    panel.client.post("/api/embodiment/roam", json={"op": "stop"}, headers=PAGE)
    sent = [env.payload for _, env in panel.bus.sent]
    assert [(p["op"], p["roam_id"], p.get("intent")) for p in sent] == [
        ("set_intent", "roam-3", "go back to the kitchen"), ("stop", "roam-3", None)]
    assert panel.client.post("/api/embodiment/roam", json={"op": "set_intent"}, headers=PAGE).status_code == 422


def test_the_bus_handler_routes_each_channel_to_its_cache(panel):
    cache = panel.cache
    payloads = {mod.ROAM_STATUS_CHANNEL: status("holding", roam_id="r"), mod.DECISION_CHANNEL: decision("d9"),
                mod.OPERATOR_REPLY_CHANNEL: {"request_id": "q", "op": "stop", "ok": True}}
    cache._bus = SimpleNamespace(codec=SimpleNamespace(decode=lambda data: SimpleNamespace(
        ok=True, envelope=SimpleNamespace(kind=None, payload=payloads[data]))))
    for channel in payloads:
        cache._handle_message({"channel": channel.encode(), "data": channel})
    snap = cache.snapshot()
    assert snap["roam"]["status"]["phase"] == "holding" and snap["decision"]["decision"]["decision_id"] == "d9"
    assert snap["last_car_answer"]["reply"]["op"] == "stop" and snap["invalid_count"] == 0


# --- POST /api/body/roam: Orion's chat turn ---------------------------------------------------


class FakeCortex:
    def __init__(self):
        self.asked, self.error, self.result = [], None, {"status": "started", "roam_id": "roam-o1", "sent": True}

    async def chat(self, request, correlation_id=None, *, rpc_timeout_sec=None):
        self.asked.append((request, correlation_id))
        if self.error:
            raise self.error
        step = SimpleNamespace(order=0, result={request.verb: {"metadata": {"skill_result": self.result}}})
        return SimpleNamespace(cortex_result=SimpleNamespace(steps=[step] if self.result else []))


@pytest.fixture
def orion(monkeypatch):
    live_turns._reset_for_tests()
    cortex = FakeCortex()
    monkeypatch.setattr(roam_mod, "_cortex_client", lambda: cortex)
    monkeypatch.setattr(roam_mod, "_verb_in_this_build", lambda: True)  # it comes with the mind-side build
    app = FastAPI()
    app.include_router(roam_mod.router)
    yield SimpleNamespace(inside=caller(app, "172.18.0.9"), outside=caller(app, "192.168.1.20"), cortex=cortex)
    live_turns._reset_for_tests()


ASK = {"turn_id": "turn-1", "op": "start", "intent": "find the door", "why": "I want to see the hallway"}


def test_orions_live_chat_turn_reaches_the_roam_verb(orion):
    with live_turns.opened("turn-1", browser_turn_outside_docker=True, origin="juniper"):
        out = orion.inside.post("/api/body/roam", json=ASK).json()
    (request, corr), = orion.cortex.asked
    assert request.verb == "skills.body.roam.v1" and str(UUID(corr)) == corr
    assert request.metadata["skill_args"] == {"op": "start", "intent": "find the door", "why": "I want to see the hallway"}
    assert (out["status"], out["roam_id"], out["roam_corr"]) == ("started", "roam-o1", corr)


def test_body_roam_refuses_callers_and_turns_that_are_not_orions_chat(orion):
    assert orion.inside.post("/api/body/roam", json=ASK).json()["why_code"] == "not_live"
    with live_turns.opened("turn-1", browser_turn_outside_docker=True, origin="juniper"):
        assert orion.outside.post("/api/body/roam", json=ASK).json()["why_code"] == "caller"
    with live_turns.opened("turn-1", browser_turn_outside_docker=False, origin="background"):
        assert orion.inside.post("/api/body/roam", json=ASK).json()["why_code"] == "not_orions_turn"
    with live_turns.opened("turn-1", browser_turn_outside_docker=False, origin=""):
        assert orion.inside.post("/api/body/roam", json=ASK).json()["why_code"] == "not_orions_turn"
    assert orion.cortex.asked == []


def test_the_origin_mark_says_which_kind_of_turn_asked(orion):
    with live_turns.opened("turn-1", browser_turn_outside_docker=True, origin="juniper"):
        orion.inside.post("/api/body/roam", json=ASK)
    with live_turns.opened("run-9", browser_turn_outside_docker=False, origin="orion"):
        out = orion.inside.post("/api/body/roam", json={**ASK, "turn_id": "run-9"}).json()
    assert [request.metadata["utterance_origin"] for request, _ in orion.cortex.asked] == ["juniper", "orion"]
    assert out["status"] == "started"


def test_dig_sends_no_why_for_a_bare_stop_or_a_reaim(orion):
    with live_turns.opened("turn-1", browser_turn_outside_docker=True, origin="juniper"):
        assert orion.inside.post("/api/body/roam", json={"turn_id": "turn-1", "op": "stop"}).status_code == 200
        assert orion.inside.post("/api/body/roam", json={"turn_id": "turn-1", "op": "set_intent", "intent": "go back"}).status_code == 200
    args = [request.metadata["skill_args"] for request, _ in orion.cortex.asked]
    assert args == [{"op": "stop"}, {"op": "set_intent", "intent": "go back"}]


def test_body_roam_timeout_is_outcome_unknown_and_a_stop_is_never_held_by_the_budget(orion):
    stop_ask = {"turn_id": "turn-1", "op": "stop", "why": "enough"}
    with live_turns.opened("turn-1", browser_turn_outside_docker=True, origin="juniper"):
        orion.cortex.error = asyncio.TimeoutError()
        out = orion.inside.post("/api/body/roam", json=ASK).json()
        assert (out["status"], out["reason"], out["sent"]) == ("outcome_unknown", "cortex_timeout", True)
        orion.cortex.error = None
        for _ in range(live_turns.MAX_MOVES_PER_TURN):
            orion.inside.post("/api/body/roam", json=ASK)
        spent = orion.inside.post("/api/body/roam", json=ASK).json()
        assert spent["status"] == "refused" and spent["sent"] is False, "the turn's budget is spent"
        asked = len(orion.cortex.asked)
        orion.cortex.result = {"status": "stopped", "sent": True}
        assert orion.inside.post("/api/body/roam", json=stop_ask).json()["status"] == "stopped"
        assert len(orion.cortex.asked) == asked + 1, "the stop reached cortex past the spent budget"
        orion.cortex.result = None
        assert orion.inside.post("/api/body/roam", json=stop_ask).json()["reason"] == "no_skill_result"


def test_routes_are_registered_and_the_cache_starts_with_the_hub():
    main = (HUB / "scripts" / "main.py").read_text(encoding="utf-8")
    for line in ("app.include_router(embodiment_panel_router)", "app.include_router(body_roam_router)",
                 "await roam_panel_cache.start(bus)", "await roam_panel_cache.stop()"):
        assert line in main, line


def test_the_button_sits_next_to_rest_mode_and_the_page_loads_the_panel():
    import re

    html = (HUB / "templates" / "index.html").read_text(encoding="utf-8")
    bar = html.split('id="operatorToolsBar"', 1)[1].split('id="runtimeDebugPanel"', 1)[0]
    buttons = re.findall(r'<button[^>]*?id="([A-Za-z]+)"', bar, flags=re.S)
    assert buttons[buttons.index("restModeOpenBtn") + 1] == "embodimentOpenBtn", buttons
    assert ">Embodiment <span id=\"embodimentPill\"" in bar
    ids = re.findall(r'\bid="(embodiment[A-Za-z]+)"', html)
    assert sorted(ids) == sorted(set(ids)), "an embodiment id is used twice"
    assert set(ids) == {"embodimentOpenBtn", "embodimentPill", "embodimentModalRoot", "embodimentModalBackdrop",
                        "embodimentModalDialog", "embodimentModalTitle", "embodimentModalClose", "embodimentPanelBody"}
    tag = '<script src="/static/js/embodiment-panel.js?v={{HUB_UI_ASSET_VERSION}}" defer></script>'
    assert html.count(tag) == 1
    assert html.index(tag) < html.index('/static/js/app.js?v={{HUB_UI_ASSET_VERSION}}'), "app.js loads last"
    panel_js = (HUB / "static" / "js" / "embodiment-panel.js").read_text(encoding="utf-8")
    # Everything the script looks up by id is in the page, and it adds only its own style tag.
    for wanted in re.findall(r"byId\('([A-Za-z]+)'\)", panel_js):
        assert wanted == "embodimentPanelStyle" or html.count(f'id="{wanted}"') == 1, wanted
    app_js = (HUB / "static" / "js" / "app.js").read_text(encoding="utf-8")
    assert "new CustomEvent('orion-hub-chat-message'" in app_js and "CHAT_EVENT = 'orion-hub-chat-message'" in panel_js
    assert "startTalking: (surface) => startRecording(surface)" in app_js and "stopTalking: () => stopRecording()" in app_js
    assert "new WebSocket" not in panel_js, "the panel uses the Hub chat's socket, never its own"


# --- the stored row of each press ------------------------------------------------------------


def request_table(engine):
    ddl = (HUB.parents[1] / "services/orion-sql-db/manual_migration_body_operator_request_v1.sql").read_text()
    create = ddl[ddl.index("CREATE TABLE"):ddl.index("CREATE INDEX")]
    with engine.begin() as conn:
        conn.execute(text(create))


def rows(panel):
    panel.log.drain()
    with panel.engine.connect() as conn:
        return [dict(r) for r in conn.execute(text("SELECT * FROM body_operator_request ORDER BY asked_at")).mappings()]


def press_stop(panel):
    return panel.client.post("/api/embodiment/operator", json={"op": "stop"}, headers=PAGE)


def test_an_unanswered_stop_is_stored_and_closes_when_the_car_stands_still(panel, monkeypatch):
    monkeypatch.setattr(mod, "STOP_WAIT_S", SLOW_MACHINE_STOP_WAIT_S)
    request_table(panel.engine)
    press_stop(panel)
    (row,) = rows(panel)
    assert (row["op"], row["state"], row["caller_addr"], row["ok"]) == ("stop", "no_answer", "192.168.1.20", None)
    assert row["sends"] >= 3 and row["taken_at"] is None and row["stopped_at"] is None
    panel.cache.ingest_reply({"request_id": row["request_id"], "op": "stop", "ok": True})
    panel.cache.ingest_status(status())
    (row,) = rows(panel)
    assert row["state"] == "no_answer" and row["taken_at"] and row["stopped_at"]


def test_a_stop_that_never_left_the_hub_is_stored_and_still_open_after_a_restart(panel):
    request_table(panel.engine)
    panel.bus.fail = ConnectionError("no bus")
    assert press_stop(panel).status_code == 503
    (row,) = rows(panel)
    assert row["state"] == "send_failed" and row["sends"] == 0
    fresh = mod.RoamPanelCache()
    fresh.on_stop_change = mod._record_stop_change
    mod._stop_row = None
    asyncio.run(mod._restore_open_stop(fresh))
    assert fresh.snapshot()["stop"]["state"] == "unanswered" and fresh.snapshot()["stop"]["request_id"] == row["request_id"]
    # What the car says after the restart lands in the same row, and the next restart finds nothing open.
    fresh.ingest_reply({"request_id": row["request_id"], "op": "stop", "ok": True})
    fresh.ingest_status(status())
    assert rows(panel)[0]["stopped_at"]
    again = mod.RoamPanelCache()
    asyncio.run(mod._restore_open_stop(again))
    assert again.snapshot()["stop"] == {"state": "none"}


def test_a_stop_with_no_bus_at_all_is_held_and_stored(panel, monkeypatch):
    request_table(panel.engine)
    monkeypatch.setattr(mod, "_bus", lambda: None)
    assert press_stop(panel).status_code == 503
    assert rows(panel)[0]["state"] == "send_failed"
    assert panel.client.get("/api/embodiment/overview").json()["stop"]["state"] == "unanswered"


def test_a_stop_older_than_the_longest_window_is_not_brought_back(panel):
    request_table(panel.engine)
    press_stop(panel)
    rows(panel)
    with panel.engine.begin() as conn:
        conn.execute(text("UPDATE body_operator_request SET asked_at = :t"), {"t": "2026-12-20 00:00:00.000000"})
    fresh = mod.RoamPanelCache()
    asyncio.run(mod._restore_open_stop(fresh))
    assert fresh.snapshot()["stop"] == {"state": "none"}


def test_a_stop_pressed_after_the_restart_wins_over_the_stored_one(panel):
    request_table(panel.engine)
    press_stop(panel)
    rows(panel)
    fresh = mod.RoamPanelCache()
    fresh.stop_pressed("new-one")
    asyncio.run(mod._restore_open_stop(fresh))
    assert fresh.snapshot()["stop"]["request_id"] == "new-one"


def test_a_jog_a_label_and_a_roam_keep_what_was_asked_and_what_the_car_said(panel):
    request_table(panel.engine)
    panel.bus.answer = reply_ok(action_id="hub-j1")
    panel.client.post("/api/embodiment/operator", json={"op": "jog", "left": 120, "right": -120, "duration_ms": 700}, headers=PAGE)
    panel.bus.answer = None
    open_window(panel)
    panel.client.post("/api/embodiment/roam", json={"op": "start", "intent": "find the window", "confirm_orion_stopped": True},
                      headers=PAGE)
    jog, roam = rows(panel)
    import json

    asked = json.loads(jog["detail"])
    assert (asked["left"], asked["right"], jog["state"], bool(jog["ok"]), jog["sends"]) == (120, -120, "answered", True, 1)
    assert (roam["route"], roam["op"], roam["state"]) == ("roam", "start", "no_answer")
    assert json.loads(roam["detail"])["intent"] == "find the window"


def test_a_read_that_ends_during_a_write_does_not_drop_the_row(panel):
    request_table(panel.engine)
    with panel.engine.connect() as writing:
        writing.execute(text("INSERT INTO body_operator_request (request_id, route, op, who, asked_at, detail, state, sends) "
                             "VALUES ('r1', 'operator', 'jog', 'juniper', '2026-12-26', '{}', 'sending', 0)"))
        with panel.engine.connect() as reading:
            reading.execute(text("SELECT 1"))
        writing.commit()
    assert [r["request_id"] for r in rows(panel)] == ["r1"]


def test_a_press_works_when_no_row_can_be_written(panel):
    panel.bus.answer = reply_ok()  # no table was made
    assert press_stop(panel).json()["ok"] is True
    panel.log.drain()
    assert panel.log.failed_count >= 1


def test_a_stop_goes_out_when_the_log_has_no_thread(panel, monkeypatch):
    def no_thread(*_a, **_k):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(panel.log._pool, "submit", no_thread)
    panel.bus.answer = reply_ok()
    assert press_stop(panel).json()["ok"] is True
    assert panel.log.failed_count >= 1 and panel.log._pending == 0


def test_two_stops_at_once_each_keep_their_own_row(panel):
    request_table(panel.engine)

    async def both():
        one = asyncio.create_task(mod.embodiment_operator(mod.OperatorBody(op="stop"), ask, "orion-hub"))
        await asyncio.sleep(0.06)
        two = asyncio.create_task(mod.embodiment_operator(mod.OperatorBody(op="stop"), ask, "orion-hub"))
        await asyncio.sleep(0.06)
        first = panel.bus.sent[0][1].payload["request_id"]
        panel.cache.ingest_reply({"request_id": first, "op": "stop", "ok": True})
        await asyncio.gather(one, two)

    ask = SimpleNamespace(client=SimpleNamespace(host="192.168.1.20"), headers={"content-type": "application/json"})
    asyncio.run(both())
    first, second = rows(panel)
    assert (first["state"], bool(first["ok"])) == ("answered", True) and first["sends"] >= 1 and first["taken_at"]
    assert second["state"] == "no_answer" and second["sends"] >= 1 and second["taken_at"] is None


def test_an_unreadable_table_is_said_and_read_again(panel, monkeypatch):
    request_table(panel.engine)
    press_stop(panel)
    rows(panel)
    fresh, real, seen = mod.RoamPanelCache(), panel.log.open_stop, []

    def down_once(**kw):
        seen.append(fresh.snapshot()["stop"]["state"])
        if len(seen) == 1:
            raise ConnectionError("database is starting")
        return real(**kw)

    monkeypatch.setattr(panel.log, "open_stop", down_once)
    monkeypatch.setattr(mod, "RESTORE_RETRY_S", (0.01,))
    asyncio.run(mod._restore_open_stop(fresh))
    assert seen == ["none", "could_not_read"]
    stop = fresh.snapshot()["stop"]
    assert stop["state"] == "unanswered" and stop["restored"] is True


# ---- who is at the car (car_door.py) -----------------------------------------------------------------------------------

@pytest.fixture
def at_the_car(monkeypatch):
    door = mod.car_door
    world = SimpleNamespace(on=True, lease="lease-1", saved={})

    class Redis:
        async def get(self, key):
            return world.saved.get(key)

        async def set(self, key, value, **_kw):
            world.saved[key] = value

    for name in ("_drives", "_shown"):
        monkeypatch.setattr(door, name, {})
    monkeypatch.setattr(door, "_unsaid", deque())
    monkeypatch.setattr(door, "_save_lock", asyncio.Lock())
    monkeypatch.setattr(door, "_redis", lambda: Redis())
    monkeypatch.setattr(door, "on", lambda: world.on)
    monkeypatch.setattr(door, "_lease", lambda: world.lease)
    app = FastAPI()
    app.include_router(mod.router)
    world.app = app
    world.hers, world.sandbox = caller(app, "192.168.1.5"), caller(app, "172.18.0.9")
    world.press = lambda body, client=None, headers=PAGE: (client or world.hers).post("/api/embodiment/car-door", json={"drive": world.lease or "lease-1", **body}, headers=headers)
    return world


def test_the_panel_says_who_is_at_the_car(at_the_car):
    first = at_the_car.hers.get("/api/embodiment/car-door").json()
    assert (first["on"], first["live"], first["who"], first["keep"], first["lines"]) == (True, True, "unknown", True, [])
    assert at_the_car.press({"who": "just_me"}).json()["who"] == "just_me"
    named = at_the_car.press({"who": "name", "name": "Sam", "keep": False}).json()
    assert (named["who"], named["name"], named["keep"], named["saved"]) == ("name", "Sam", False, True)
    assert at_the_car.hers.get("/api/embodiment/car-door").json()["name"] == "Sam"


@pytest.mark.parametrize("body,code", [({"who": "name"}, 422), ({"who": "name", "name": "  "}, 422), ({"who": "everybody"}, 422),
                                       ({"who": "just_me", "listener": "juniper"}, 422)])
def test_the_panel_takes_only_its_own_choices(at_the_car, body, code):
    assert at_the_car.press(body).status_code == code and at_the_car.saved == {}


def test_only_her_page_says_who_is_there(at_the_car):
    """Orion's sandbox can open neither: it could make a guest Juniper, or read what people said."""
    assert at_the_car.press({"who": "just_me"}, client=at_the_car.sandbox).status_code == 403
    assert at_the_car.press({"who": "just_me"}, headers={}).status_code == 403
    assert at_the_car.sandbox.get("/api/embodiment/car-door").status_code == 403
    assert at_the_car.saved == {}


def test_a_stale_page_does_not_choose_for_the_next_drive(at_the_car):
    """"Just me", pressed on a page that still shows the drive before, would open the new one to whoever is there."""
    shown = at_the_car.hers.get("/api/embodiment/car-door").json()["drive"]
    at_the_car.lease = "lease-2"
    refused = at_the_car.press({"drive": shown, "who": "just_me"})
    assert refused.status_code == 409 and refused.json()["detail"]["code"] == "other_drive"
    assert at_the_car.hers.get("/api/embodiment/car-door").json()["who"] == "unknown" and at_the_car.saved == {}
    assert at_the_car.hers.post("/api/embodiment/car-door", json={"who": "just_me"}, headers=PAGE).status_code == 422, "a page from before this names none"


def test_the_cars_own_computer_is_not_her_page(at_the_car, monkeypatch):
    from scripts.settings import settings

    monkeypatch.setattr(settings, "HUB_EXPLORE_TALK_CAR_IPS", "192.168.1.77, 100.64.0.9", raising=False)
    for host in ("192.168.1.77", "100.64.0.9"):
        car = caller(at_the_car.app, host)
        assert at_the_car.press({"who": "just_me"}, client=car).status_code == 403
        assert car.get("/api/embodiment/car-door").status_code == 403
    assert at_the_car.saved == {} and at_the_car.press({"who": "just_me"}).status_code == 200


def test_no_drive_and_the_switch_off_have_their_own_answers(at_the_car):
    at_the_car.lease = None
    assert at_the_car.press({"who": "just_me"}).status_code == 409 and at_the_car.press({"who": "just_me"}).json()["detail"]["code"] == "no_drive"
    at_the_car.on = False
    assert at_the_car.press({"who": "just_me"}).json()["detail"]["code"] == "off"
    assert at_the_car.hers.get("/api/embodiment/car-door").json() == {"on": False}
