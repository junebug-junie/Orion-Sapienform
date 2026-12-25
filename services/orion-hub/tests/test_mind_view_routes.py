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
    assert len(parts) == 19 and [s["id"] for s in parts["turn"]["steps"]] == [f"t{i}" for i in range(1, 11)]
    assert parts["expecting"]["feeds"] == [] and parts["expecting"]["proposal"].endswith(".md")
    assert {"from": "prime", "to": "t3", "what": "a head start", "built": False} in got["joins"]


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
    assert "replicants" not in mr.shape_state(mm.load_map(), base={}, **args)["in_shadow"]  # Prime's catch-up reads each row
    assert "expecting" not in mr.shape_state(mm.load_map(), base={}, **args)["in_shadow"]  # a proposal, not a shadow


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
    monkeypatch.setattr(mr, "_rows", lambda sql, params: [] if "bus_tract" in sql else [dict(_row("gpu_wait", "c"), event_id="e")])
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
    assert kept.get() == ["first"]  # the old value now, the new try on a thread
    for _ in range(200):
        if kept.error:
            break
        threading.Event().wait(0.01)
    assert kept.get() == ["first"] and kept.error == "down"


def test_the_now_allows_for_rows_that_arrive_late(monkeypatch):
    """Seen on the page 2026-12-25: "Orion's now" read quiet, because its window held the gaps and not the delay."""
    asked = []

    def rows(sql, _params):
        asked.append(sql)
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
    assert out["feeds"]["curiosity_run"]["prime_catchup"] == "some rows"
    assert out["feeds"]["replica_thought"]["prime_catchup"] == "each row"


def _exchange_db(n, with_path):
    """``n`` ids, newest first (id 0 at NOW). ``with_path(i)`` says whether id i has a stored path."""
    def rows(sql, params, *_a):
        if "AS corr" in sql:
            return [{"corr": str(i), "last": NOW - i} for i in range(n)][:params["cap"]]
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
    monkeypatch.setattr(mr, "_atlas_rows", lambda sql, params, timeout_ms=None: asked.append(timeout_ms) or [])
    mr._rows("SELECT 1", {})
    mr._coverage()
    assert asked == [mr.READ_MS, mr.COVERAGE_MS]
