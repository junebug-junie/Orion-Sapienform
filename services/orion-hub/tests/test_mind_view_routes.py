"""The Mind view's feed (scripts/mind_view_routes.py): rows in, statuses and exchanges out, nothing invented."""
from __future__ import annotations

import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[3]
HUB_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(HUB_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from orion.integration import mind_map as mm  # noqa: E402
from scripts import mind_view_routes as mr  # noqa: E402

T = datetime(2026, 12, 25, 3, 0, tzinfo=timezone.utc)
NOW = T.timestamp()


@pytest.fixture()
def client():
    app = FastAPI()
    app.include_router(mr.router)
    return TestClient(app)


def _row(kind, corr, **over):
    return {"source_kind": kind, "correlation_id": corr, "occurred_at": T, "label": "x", "verdict": None, "payload_json": {}, **over}


def test_the_image_gets_every_file_the_map_reads():
    docker = (HUB_ROOT / "Dockerfile").read_text(encoding="utf-8")
    for path in (mm.MAP, mm.ORGANS, mm.WRITERS):
        assert f"COPY {path} /app/{path}" in docker


def test_the_page_gets_boxes_and_words_from_the_file(client):
    got = client.get("/api/mind-view/map").json()
    parts = {p["id"]: p for p in got["parts"]}
    assert len(parts) == 20 and [s["id"] for s in parts["turn"]["steps"]] == [f"t{i}" for i in range(1, 11)]
    assert "proposal" not in parts["expecting"] and "expectation_result" in {f["key"] for f in parts["expecting"]["feeds"]}
    assert {"from": "prime", "to": "t3", "what": "a head start", "state": "not_built", "built": False, "proof": None} in got["joins"]
    assert all(bool(j["proof"]) is j["built"] for j in got["joins"])


def test_one_silent_feed_shows_beside_a_busy_one():
    base = {k: {"n": 500, "gap": 60.0, "delay": 0.0, "cites": {}} for k in ("prime_thought", "orion_want")}
    out = mr.shape_state(mm.load_map(), now=NOW, lights={"prime_thought": [NOW - 5]}, seen={"durable-runs": NOW - 7200},
                         newest={"prime_thought": (NOW - 5, NOW), "orion_want": (NOW - 900, NOW - 900)}, base=base, graph_error=None)
    assert out["feeds"]["prime_thought"]["status"] == "running" and out["feeds"]["prime_thought"]["lights"] == [NOW - 5]
    assert out["feeds"]["orion_want"]["status"] == "writer_not_seen"
    broken = mr.shape_state(mm.load_map(), now=NOW, lights={}, seen={}, newest={"orion_want": (NOW - 900, None)}, base=base, graph_error="down")
    assert broken["feeds"]["orion_want"]["status"] == "not_known" and broken["bus_error"] == "down"


def test_in_shadow_needs_no_declared_reader_and_no_cite():
    cited = {"consolidation_window_close": {"n": 50, "gap": 1.0, "delay": 0.0, "cites": {"prime": 2}}}
    args = dict(now=NOW, lights={}, newest={}, seen={}, graph_error=None)
    assert "sleep" in mr.shape_state(mm.load_map(), base={}, **args)["in_shadow"]
    assert "sleep" not in mr.shape_state(mm.load_map(), base=cited, **args)["in_shadow"]
    assert "replicants" in mr.shape_state(mm.load_map(), base={}, **args)["in_shadow"]  # that the code lists it is not a row
    shown = {"replica_thought": {"n": 12, "gap": 1.0, "delay": 0.0, "cites": {}, "shown": {"n": 2, "last": NOW}}}
    assert "replicants" not in mr.shape_state(mm.load_map(), base=shown, **args)["in_shadow"]


def test_an_exchange_is_chat_when_any_of_its_rows_is_a_turn_and_no_path_is_not_zero_steps():
    got = mr.shape_exchanges([_row("attention_row", "a"), _row("chat_turn", "a"), _row("gpu_wait", "b")],
                             {"a": {"steps": 7, "cut": True, "began": 10, "ended": 14}}, {"attention_row": "thought", "chat_turn": "turn"})
    by = {i["corr"]: i for i in got}
    assert (by["a"]["lane"], by["a"]["steps"], by["a"]["cut"], by["a"]["seconds"], by["a"]["parts"]) == ("chat", 7, True, 4.0, ["thought", "turn"])
    assert (by["b"]["lane"], by["b"]["steps"], by["b"]["cut"]) == ("background", None, False)


def test_a_light_without_an_id_says_so_and_offers_near_ones(client, monkeypatch):
    def rows(sql, params):
        return [_row("gpu_wait", "near-1")] if "BETWEEN" in sql else [_row("vision_percept", None)]
    monkeypatch.setattr(mr, "_rows", rows)
    got = client.get("/api/mind-view/replay/experience:vision_percept:1").json()
    assert got["correlation_id"] is None and got["why_no_path"].startswith("no id") and got["beats"] == []
    assert [n["corr"] for n in got["near"]] == ["near-1"]


def test_an_id_with_no_path_is_a_different_reason_and_an_unknown_id_is_404(client, monkeypatch):
    monkeypatch.setattr(mr, "_rows", lambda sql, params: [dict(_row("gpu_wait", "c"), event_id="e")] if "FROM temporal_self_event" in sql else [])
    got = client.get("/api/mind-view/replay/c").json()
    assert got["why_no_path"].startswith("no stored path") and got["beats"] == []
    monkeypatch.setattr(mr, "_rows", lambda sql, params: [])
    assert client.get("/api/mind-view/replay/nope").status_code == 404
    assert client.get("/api/mind-view/part/nope").status_code == 404


def test_tokens_not_read_yet_are_not_zero():
    unread = mr._work([{"calls": None, "gpu": None}])
    assert unread["tokens"] is None and unread["partial"] is True
    none = mr._work([{"calls": [], "gpu": []}])  # read, and there was none: most background work
    assert (none["tokens"], none["gpu_sec"], none["partial"]) == (0, 0, False)
    assert mr._work([{"calls": [], "gpu": []}, {"calls": None, "gpu": None}])["partial"] is True
    got = mr._work([{"calls": [{"holder": "orion-mind", "prompt_tokens": 5, "completion_tokens": 2}, {"holder": "http:anthropic", "prompt_tokens": 1}], "gpu": None}])
    assert got["tokens"] == 8 and got["gpu_sec"] is None and got["by"]["mind"]["tokens"] == 7 and got["by"]["model gateway"]["tokens"] == 1


def test_coverage_never_makes_the_page_wait_and_keeps_its_last_value_on_an_error():
    gate, done = threading.Event(), threading.Event()

    def work():
        gate.wait(5)
        done.set()
        return ["first"]
    kept = mr.Kept(work, ttl=3600)
    assert kept.peek() is None and kept.as_of is None
    gate.set()
    assert done.wait(5)
    for _ in range(200):
        if kept.value:
            break
        threading.Event().wait(0.01)
    assert kept.peek() == ["first"]

    def fails():
        raise RuntimeError("down")
    kept._work, kept._ttl = fails, 0
    assert kept.peek() == ["first"]  # the old value now, the new try on a thread
    for _ in range(200):
        if kept.error and not kept._busy:
            break
        threading.Event().wait(0.01)
    assert kept.peek() == ["first"] and kept.error == "down"
    assert kept._busy is False and kept._stale() is False  # not again before RETRY_SEC, whatever the page asks
    kept._failed_at -= mr.RETRY_SEC + 1
    assert kept._stale() is True


def test_the_page_opens_before_the_slow_facts_are_read_and_one_bad_table_costs_one_feed(client, monkeypatch):
    """After a restart nothing may wait for the 28-day reads, and a column that is missing live must not take the page down."""
    def rows(sql, params, *_a):
        if "FROM person_fact" in sql:
            raise mr.HTTPException(503, "mind_atlas_read_failed")
        if "max(" in sql and "GROUP BY source_kind" in sql:
            return [{"key": "orion_want", "at": NOW - 5, "arrived": NOW}]
        return [{"at": NOW - 5}] if "AS at" in sql else []
    monkeypatch.setattr(mr, "_rows", rows)
    monkeypatch.setattr(mr, "_writers_seen", lambda now: ({}, None))
    monkeypatch.setattr(mr, "BASELINES", mr.Kept(lambda: threading.Event().wait(5), 3600))
    monkeypatch.setattr(mr, "JOINS", mr.Kept(lambda: threading.Event().wait(5), 3600))
    got = client.get("/api/mind-view/state")
    assert got.status_code == 200
    got = got.json()
    assert (got["feeds"]["person_fact"]["status"], got["feeds"]["person_fact"]["not_read"]) == ("not_read", "failed")
    assert (got["feeds"]["orion_want"]["status"], got["feeds"]["orion_want"]["not_read"]) == ("not_read", "waiting")
    assert got["in_shadow"] == [] and got["joins"] is None


def test_a_table_whose_usual_gap_cannot_be_read_is_not_read_and_not_rare(monkeypatch):
    def rows(sql, _params, *_a):
        if "FROM person_fact" in sql:
            raise mr.HTTPException(503, "x")
        return [{"n": 100, "gap": 40.0, "delay": 1.0}] if "FROM (SELECT extract" in sql else []
    monkeypatch.setattr(mr, "_rows", rows)
    base = mr._baselines()
    assert base["person_fact"] == {"failed": True} and base["person_link"]["n"] == 100
    out = mr.shape_state(mm.load_map(), now=NOW, lights={}, seen={}, newest={"person_fact": (NOW, None)}, base=base, graph_error=None)
    assert out["feeds"]["person_fact"]["status"] == "not_read"


def test_a_part_lists_what_it_can_and_names_the_table_it_could_not_read(client, monkeypatch):
    def rows(sql, params, *_a):
        if "FROM person_link" in sql:
            raise mr.HTTPException(503, "x")
        if "FROM temporal_self_event" in sql:
            assert params["kinds"] == ["someone_moment"]      # what Orion said about somebody they opened
            return []
        return [{"t": T, "label": "a fact"}]
    monkeypatch.setattr(mr, "_rows", rows)
    got = client.get("/api/mind-view/part/people").json()
    assert [r["feed"] for r in got["rows"]] == ["person_fact", "orion_someone_event"] and got["failed"] == ["person_link"]


def test_each_built_join_is_counted_from_rows_and_a_failed_read_is_not_zero(monkeypatch):
    asked = {}

    def rows(sql, params, *_a):
        asked[sql] = params
        if "parent_act_id" in sql:
            raise mr.HTTPException(503, "x")
        if "to_regclass" in sql:
            return [{"name": n, "there": n != "grammar_acts", "may": False} for n in params["tables"]]
        return [{"n": 3, "total": 9, "last": T}]
    monkeypatch.setattr(mr, "_rows", rows)
    got = mr._proofs()
    built = {f"{j[0]}>{j[1]}" for j in mm.load_map().raw["joins"] if j[3] == "built"}
    assert set(got) == built and got["t10>acting"] == {"n": 3, "total": 9, "last": NOW, "since": None}
    assert got["prime>acting"] == {"n": None, "total": None, "last": None, "since": None, "why": "table grammar_acts is not in this database"}
    cited = asked[mm.PROOFS["place_row_cited_by_organ"][2]]
    assert "presence_transition" in cited["kinds"] and "curiosity" in cited["organs"]


def test_an_answer_with_one_failed_read_is_worked_out_again_in_minutes_not_an_hour():
    """One timeout used to leave an arrow without its count for an hour."""
    for hole, whole in (({"a>b": {"n": None}, "b>c": {"n": 2}}, {"a>b": {"n": 0}}), ({"t": {"failed": True}}, {"t": {"n": 0}, mr.NOTES: {"acts": 1}})):
        kept = mr.Kept(lambda: None, 3600)
        kept.value, kept.as_of = hole, mr.time.time() - mr.PARTIAL_TTL_SEC - 1
        assert kept._stale() is True
        kept.value = whole
        assert kept._stale() is False


def test_steps_that_stop_landing_in_a_box_are_counted(monkeypatch):
    monkeypatch.setattr(mr, "_rows", lambda sql, params, *_a: [{"paths": 7, "steps": 12}] if "sum(step_count)" in sql else [
        {"organ": "stranger", "channel": "orion:new:thing", "n": 1, "first": 9.0}])
    got = mr._paths_on_map()
    assert (got["paths"], got["counts"]["unmapped"], got["counts"]["missing"]) == (7, 1, 11)
    assert got["unmapped"] == [{"what": "stranger on orion:new:thing", "n": 1, "first": 9.0}]


def test_a_feed_that_cannot_be_read_says_why_and_the_notes_are_counted():
    base = {mr.NOTES: {"acts": 782, "marked": 234, "parsed": 230}}
    out = mr.shape_state(mm.load_map(), now=NOW, lights={}, seen={}, newest={}, base=base, graph_error=None, failed={"mind_expectation"},
                         unreadable={"mind_expectation": "table mind_expectation is not in this database"})
    assert out["feeds"]["mind_expectation"]["why_not"] == "table mind_expectation is not in this database"
    assert out["feeds"]["person_fact"]["why_not"] is None and out["prime_notes"]["parsed"] == 230


def test_the_now_allows_for_rows_that_arrive_late(monkeypatch):
    """Seen on the page 2026-12-25: "Orion's now" read quiet, because its window held the gaps and not the delay."""
    asked = []

    def rows(sql, _params):
        asked.append(sql)
        if "outcome_note ~" in sql:
            return []
        return [{"n": 100, "gap": 40.0, "delay": 600.0}] if "GROUP BY" not in sql.replace("WITHIN GROUP", "") else []

    monkeypatch.setattr(mr, "_rows", rows)
    base = mr._baselines()
    assert base["temporal_self_event"]["delay"] == 600.0
    assert base["grammar_acts"]["delay"] is None
    assert sum("ingested_at - occurred_at" in s and "FROM temporal_self_event\n" in s for s in asked) >= 1


def test_a_stopped_bus_graph_is_not_a_set_of_dead_writers(monkeypatch):
    monkeypatch.setattr(mr.sky, "_graph_client", lambda: None)
    monkeypatch.setattr(mr.sky, "read_body", lambda _c, _n: {"services": [{"id": "orion-hub", "last": NOW - 7200}, {"id": "x", "last": None}]})
    seen, error = mr._writers_seen(NOW)
    assert "has not changed for 120 min" in error
    out = mr.shape_state(mm.load_map(), now=NOW, lights={}, seen=seen, newest={"orion_want": (NOW - 900, None)}, graph_error=error,
                         base={"orion_want": {"n": 500, "gap": 60.0, "delay": 0.0, "cites": {}}})
    assert out["feeds"]["orion_want"]["status"] == "not_known"
    monkeypatch.setattr(mr.sky, "read_body", lambda _c, _n: {"services": [{"id": "orion-hub", "last": NOW - 5}]})
    assert mr._writers_seen(NOW)[1] is None


def test_primes_catch_up_reads_only_some_curiosity_runs():
    out = mr.shape_state(mm.load_map(), now=NOW, lights={}, seen={}, newest={}, base={}, graph_error=None)
    assert out["feeds"]["curiosity_run"]["prime_lists"] == "some rows" and out["feeds"]["curiosity_run"]["prime_shown_28d"] is None
    assert out["feeds"]["replica_thought"]["prime_lists"] == "each row"


def _exchange_db(n, with_path):
    """``n`` ids, newest first (id 0 at NOW). ``with_path(i)`` says whether id i has a stored path."""
    def rows(sql, params, *_a):
        if "AS corr" in sql:
            return [{"corr": str(i), "last": NOW - i} for i in range(n)][:params["cap"]]
        if "AS run" in sql:
            return []
        if "FROM bus_tract" in sql:
            return [{"correlation_id": c, "steps": 3, "cut": False, "began": 1, "ended": 2} for c in params["ids"] if with_path(int(c))]
        return [_row("gpu_wait", c, occurred_at=datetime.fromtimestamp(NOW - int(c), tz=timezone.utc)) for c in params["ids"]]
    return rows


def test_the_list_looks_past_exchanges_that_cannot_be_followed(client, monkeypatch):
    monkeypatch.setattr(mr, "_rows", _exchange_db(1500, lambda i: i >= 1200))
    got = client.get("/api/mind-view/exchanges?limit=200").json()
    can = [e for e in got["exchanges"] if e["steps"]]
    assert len(can) == 200 and can[0]["corr"] == "1200" and len(got["exchanges"]) == 1400
    assert got["cut"] is True and got["back_to"] == NOW - 1399


def test_the_list_is_whole_or_says_how_far_back_it_goes(client, monkeypatch):
    monkeypatch.setattr(mr, "_rows", _exchange_db(500, lambda i: i % 2 == 0))
    got = client.get("/api/mind-view/exchanges?limit=200&hours=24").json()
    assert got["cut"] is True and got["back_to"] == got["exchanges"][-1]["t"]
    monkeypatch.setattr(mr, "_rows", _exchange_db(300, lambda i: i % 2 == 0))
    got = client.get("/api/mind-view/exchanges?limit=200").json()
    assert (got["cut"], got["back_to"], len(got["exchanges"])) == (False, None, 300)
    monkeypatch.setattr(mr, "SCAN_MAX_IDS", 400)
    monkeypatch.setattr(mr, "_rows", _exchange_db(900, lambda i: False))
    got = client.get("/api/mind-view/exchanges").json()
    assert got["cut"] is True and got["back_to"] == NOW - 399


def test_every_read_has_a_time_limit(monkeypatch):
    asked = []
    monkeypatch.setattr(mr, "_atlas_rows", lambda sql, params, timeout_ms=None: asked.append(timeout_ms) or (
        [{"paths": 0, "steps": 0}] if "sum(step_count)" in sql else []))
    mr._rows("SELECT 1", {})
    mr._coverage()
    assert asked == [mr.READ_MS, mr.COVERAGE_MS, mr.COVERAGE_MS, mr.COVERAGE_MS]
