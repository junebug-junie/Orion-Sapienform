"""Tests for Swing 2 emergence locked-door routes, Asking UI integration, and Juniper's page of moments."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

HUB_DIR = Path(__file__).resolve().parents[1]
if str(HUB_DIR) not in sys.path:
    sys.path.insert(0, str(HUB_DIR))

from scripts import ask_routes, emergence_routes  # noqa: E402
from scripts.rest_mode_routes import CSRF_HEADER_VALUE  # noqa: E402


class _Tx:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *args: object) -> None:
        return None


class _FakeConn:
    def __init__(self, store: dict[str, Any]) -> None:
        self.s = store

    def transaction(self, **_kw: Any) -> _Tx:
        return _Tx()

    async def execute(self, sql: str, *args: Any) -> str:
        low = " ".join(sql.lower().split())
        if low.startswith("update emergence_unlock set status = 'expired'"):
            now = args[0]
            for u in self.s["unlocks"].values():
                if u["status"] == "open" and u["expires_at"] <= now:
                    u["status"] = "expired"
                    u["closed_at"] = now
                    u["closed_reason"] = "ttl_elapsed"
            return "UPDATE"
        if low.startswith("update emergence_unlock u set status = 'closed'"):
            now, ended = args[0], set(args[1])
            for u in self.s["unlocks"].values():
                pid = u.get("pursuit_id")
                if u["status"] == "open" and pid and self.s["pursuits"].get(pid) in ended:
                    u["status"] = "closed"
                    u["closed_at"] = now
                    u["closed_reason"] = "pursuit_ended"
            return "UPDATE"
        if low.startswith("update emergence_invitation set status = 'expired'"):
            now = args[0]
            for inv in self.s["invitations"].values():
                if inv["status"] == "open" and inv["expires_at"] <= now:
                    inv["status"] = "expired"
                    inv["closed_at"] = now
            return "UPDATE"
        if low.startswith("insert into orion_ask"):
            ask_id, question, ev_json, created_at, expires_at, source_kind, source_ref, detail_json = args
            self.s["asks"][ask_id] = {
                "ask_id": ask_id,
                "asked_of": "juniper",
                "question": question,
                "evidence_refs": ev_json,
                "image_ref": None,
                "image_refs": "[]",
                "status": "open",
                "answer": None,
                "answered_at": None,
                "created_at": created_at,
                "expires_at": expires_at,
                "source_kind": source_kind,
                "source_ref": source_ref,
                "answer_detail": json.loads(detail_json),
            }
            return "INSERT 0 1"
        if low.startswith("update emergence_invitation set status = 'knocked'"):
            inv_id, ask_id, now = args
            inv = self.s["invitations"].get(inv_id)
            if inv and inv["status"] == "open":
                inv["status"] = "knocked"
                inv["ask_id"] = ask_id
                inv["closed_at"] = now
            return "UPDATE 1"
        if low.startswith("insert into emergence_unlock"):
            uid, ask_id, seed_ref, max_hops, because, pursuit_id, scount, snap_json, now, exp = args
            self.s["unlocks"][uid] = {
                "unlock_id": uid,
                "ask_id": ask_id,
                "seed_ref": seed_ref,
                "max_hops": max_hops,
                "because": because,
                "pursuit_id": pursuit_id,
                "status": "open",
                "sighting_count": scount,
                "sanitized_snapshot": json.loads(snap_json),
                "approved_by": "juniper",
                "approved_at": now,
                "expires_at": exp,
                "closed_at": None,
                "closed_reason": None,
            }
            return "INSERT 0 1"
        if low.startswith("insert into emergence_moment_hidden"):
            self.s["hidden"].update(dict.fromkeys(args[0], True))
            return "INSERT 0 1"
        if low.startswith("update emergence_moment_hidden"):
            self.s["hidden"].update(dict.fromkeys(args[0], False))
            return "UPDATE 1"
        if low.startswith("insert into emergence_invitation"):
            inv_id, seed, sid, note, now, exp = args
            self.s["invitations"][inv_id] = {
                "invitation_id": inv_id,
                "seed_ref": seed,
                "sighting_id": sid,
                "note": note,
                "status": "open",
                "ask_id": None,
                "created_at": now,
                "expires_at": exp,
                "closed_at": None,
            }
            return "INSERT 0 1"
        return "OK"

    async def fetchrow(self, sql: str, *args: Any) -> Any:
        low = " ".join(sql.lower().split())
        if "from orion_ask where source_kind = $1 and source_ref = $2" in low:
            kind, ref, now = args
            for a in self.s["asks"].values():
                if a["source_kind"] == kind and a["source_ref"] == ref and a["status"] == "open":
                    if a["expires_at"] is None or a["expires_at"] > now:
                        return a
            return None
        if "from orion_ask where ask_id = $1 for update" in low:
            return self.s["asks"].get(args[0])
        if low.startswith("update orion_ask set status = 'answered'"):
            ask_id, now, detail_json = args
            a = self.s["asks"].get(ask_id)
            if a and a["status"] == "open":
                a["status"] = "answered"
                a["answer"] = "approved"
                a["answered_at"] = now
                a["answer_detail"] = json.loads(detail_json)
                return a
            return None
        if low.startswith("update orion_ask set status = 'dismissed'"):
            ask_id, now, detail_json = args
            a = self.s["asks"].get(ask_id)
            if a and a["status"] == "open":
                a["status"] = "dismissed"
                a["answer"] = None
                a["answered_at"] = now
                a["answer_detail"] = json.loads(detail_json)
                return a
            return None
        if "from emergence_unlock where unlock_id = $1" in low:
            return self.s["unlocks"].get(args[0])
        if low.startswith("update emergence_invitation set status = 'declined'"):
            inv_id, now = args
            inv = self.s["invitations"].get(inv_id)
            if inv and inv["status"] == "open":
                inv["status"] = "declined"
                inv["closed_at"] = now
                return inv
            return None
        if low.startswith("update emergence_unlock set status = 'revoked'"):
            uid, now, reason = args
            u = self.s["unlocks"].get(uid)
            if u and u["status"] == "open":
                u["status"] = "revoked"
                u["closed_at"] = now
                u["closed_reason"] = reason
                return u
            return None
        if "from emergence_projector_run" in low:
            return self.s["latest_run"]
        return None

    async def fetchval(self, sql: str, *args: Any) -> Any:
        assert "to_regclass('emergence_moment_hidden')" in sql and sql.count("has_table_privilege") == 3
        return "hidden" in self.s

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        low = " ".join(sql.lower().split())
        if "from emergence_moment_hidden" in low:
            return [{"story_key": k} for k, on in self.s["hidden"].items() if on]
        if "from emergence_projector_run where stored_at >=" in low:
            return [self.s["latest_run"]]
        if "from emergence_sighting where (seed_ref = any($1" in low:
            frontier, have, lim = set(args[0]), set(args[1]), int(args[2])
            rows = [
                r
                for r in self.s["sightings"]
                if ({r["seed_ref"], *(r.get("path_refs") or ())} & frontier) and r["sighting_id"] not in have
            ]
            return rows[:lim]
        if "from emergence_sighting" in low:
            lim = args[-1] if args and isinstance(args[-1], int) else None
            rows = list(self.s["sightings"])
            return rows[:lim] if lim is not None else rows
        if "from emergence_projector_run where run_id = any" in low:
            wanted = set(args[0])
            lr = self.s.get("latest_run")
            return [lr] if lr and lr["run_id"] in wanted else []
        if "from emergence_unlock where status = 'open'" in low:
            now = args[0]
            return [u for u in self.s["unlocks"].values() if u["status"] == "open" and u["expires_at"] > now]
        if "from emergence_unlock where status in ('closed'" in low:
            return [u for u in self.s["unlocks"].values() if u["status"] in ("closed", "expired", "revoked")]
        if "from emergence_unlock order by" in low:
            return list(self.s["unlocks"].values())
        if "from emergence_invitation where status = 'open'" in low:
            now = args[0]
            return [i for i in self.s["invitations"].values() if i["status"] == "open" and i["expires_at"] > now]
        if "from emergence_invitation where status in ('declined'" in low:
            return [i for i in self.s["invitations"].values() if i["status"] in ("declined", "expired", "knocked")]
        if "from emergence_invitation order by" in low:
            return list(self.s["invitations"].values())
        if "from orion_ask where source_kind = $1 and status = 'open'" in low:
            kind, now = args
            return [a for a in self.s["asks"].values() if a["source_kind"] == kind and a["status"] == "open" and (a["expires_at"] is None or a["expires_at"] > now)]
        if "from orion_ask where source_kind = $1 and (status in ('dismissed'" in low:
            kind, now = args
            return [
                a
                for a in self.s["asks"].values()
                if a["source_kind"] == kind
                and (a["status"] in ("dismissed", "expired") or (a["status"] == "open" and a["expires_at"] and a["expires_at"] <= now))
            ]
        if "from orion_ask where status = $1" in low:
            st = args[0]
            return [a for a in self.s["asks"].values() if a["status"] == st]
        if "select ask_id, answer_detail from orion_ask" in low:
            ids = set(args[0])
            return [a for a in self.s["asks"].values() if a["ask_id"] in ids]
        return []


class _Acquire:
    def __init__(self, conn: _FakeConn) -> None:
        self._conn = conn

    async def __aenter__(self) -> _FakeConn:
        return self._conn

    async def __aexit__(self, *args: object) -> None:
        return None


class _FakePool:
    def __init__(self, store: dict[str, Any]) -> None:
        self.store = store

    def acquire(self) -> _Acquire:
        return _Acquire(_FakeConn(self.store))


def _make_app(store: dict[str, Any]) -> FastAPI:
    app = FastAPI()
    app.state.memory_pg_pool = _FakePool(store)
    app.include_router(ask_routes.router)
    app.include_router(emergence_routes.router)
    return app


def _seed_store() -> dict[str, Any]:
    return {
        "asks": {},
        "unlocks": {},
        "invitations": {},
        "pursuits": {"pursuit_aaaaaaaaaaaa": "waiting"},
        "latest_run": {
            "run_id": "emg_20261229T175320Z_07828668",
            "window_days": 30,
            "turn_window_days": 2,
            "node_count": 32475,
            "edge_count": 28432,
            "designed_edge_count": 18000,
            "observed_edge_count": 10432,
            "total_episodes": 17230,
            "routine_zero_episodes": 16759,
            "routine_zero_ratio": 0.9727,
            "sightings_by_invariant": {"unprompted_drilldown": 26, "self_modeling_cycle": 10},
            "elapsed_sec": 24.089,
            "status": "ok",
            "error": None,
            "read_back_to": {"turns": "2026-12-27T18:26:55Z"},
            "stored_at": datetime(2026, 12, 29, 17, 53, 20, tzinfo=timezone.utc),
        },
        "sightings": [
            {
                "sighting_id": "ems_good_0001",
                "run_id": "emg_20261229T175320Z_07828668",
                "invariant": "unprompted_drilldown",
                "domain_kind": "cognitive",
                "seed_ref": "turn:77b632d8",
                "surfaces": ["chat", "roam"],
                "path_refs": ["turn:77b632d8", "table:body_roam_decision"],
                "observed_at": datetime(2026, 12, 28, 2, 35, tzinfo=timezone.utc),
                "scaffolding_account": "designed envelope: TRIGGERED_BY(trigger:chat:77b6). Assigned to the control arm.",
                "surplus_summary": "unprompted primary-source inspection turn:77b632d8 -> table:body_roam_decision",
                "epistemic_verified": False,
                "metrics": {"query_count": 2, "holdback_flag": True},
                "first_seen_at": datetime(2026, 12, 29, 17, 53, 20, tzinfo=timezone.utc),
                "last_seen_at": datetime(2026, 12, 29, 17, 53, 20, tzinfo=timezone.utc),
            },
            {
                "sighting_id": "ems_blind_0002",
                "run_id": "emg_20261229T175320Z_07828668",
                "invariant": "topology_divergence",
                "domain_kind": "cognitive",
                "seed_ref": "turn:77b632d8",
                "surfaces": ["chat", "replicant"],
                "path_refs": ["turn:77b632d8", "curiosity_replica_plan:secret"],
                "observed_at": datetime(2026, 12, 28, 2, 36, tzinfo=timezone.utc),
                "scaffolding_account": "none",
                "surplus_summary": "blind plan leak",
                "epistemic_verified": None,
                "metrics": {},
                "first_seen_at": datetime(2026, 12, 29, 17, 53, 20, tzinfo=timezone.utc),
                "last_seen_at": datetime(2026, 12, 29, 17, 53, 20, tzinfo=timezone.utc),
            },
        ],
    }


def test_full_locked_door_flow_knock_approve_read_and_pursuit_close(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _seed_store()
    client = TestClient(_make_app(store))

    async def _noop_pub(_ev: Any) -> bool:
        return True

    monkeypatch.setattr(ask_routes, "_publish_answered", _noop_pub)
    monkeypatch.setattr(emergence_routes, "_turn_mark", lambda req, tid: ("hub_chat", None))
    monkeypatch.setattr(emergence_routes, "_live_reader", lambda req, tid: None)
    monkeypatch.setattr(emergence_routes, "_her_page_only", lambda req: None)

    # 1. Orion knocks on the locked door from a live turn.
    knock = client.post(
        "/api/orion/emergence/ask",
        json={
            "turn_id": "turn-live-1",
            "seed_ref": "turn:77b632d8",
            "because": "I want to inspect my roam drilldown receipts",
            "max_hops": 2,
            "pursuit_id": "pursuit_aaaaaaaaaaaa",
        },
    )
    assert knock.status_code == 200
    kdata = knock.json()
    assert kdata["status"] == "asked"
    ask_id = kdata["ask_id"]
    unlock_id = kdata["unlock_id"]

    # Duplicate open knock for same seed_ref is idempotent.
    knock2 = client.post(
        "/api/orion/emergence/ask",
        json={"turn_id": "turn-live-1", "seed_ref": "turn:77b632d8", "because": "again"},
    )
    assert knock2.status_code == 200 and knock2.json()["status"] == "already_open"
    assert knock2.json()["ask_id"] == ask_id

    # 2. Card shows up in GET /api/asks with emergence_unlock metadata; generic /answer refuses (409).
    asks_res = client.get("/api/asks?status=open")
    assert asks_res.status_code == 200
    card = asks_res.json()["asks"][0]
    assert card["source_kind"] == "emergence_unlock"
    assert card["emergence_unlock"]["unlock_id"] == unlock_id

    # 3. Juniper approves without CSRF header -> 403; with header -> 200 and sanitized snapshot stored.
    assert client.post(f"/api/asks/{ask_id}/emergence-approve", json={}).status_code == 403
    app_res = client.post(
        f"/api/asks/{ask_id}/emergence-approve",
        headers={"X-Requested-With": CSRF_HEADER_VALUE},
        json={},
    )
    assert app_res.status_code == 200
    adata = app_res.json()
    assert adata["unlock_id"] == unlock_id
    assert adata["sighting_count"] == 1
    assert adata["dropped_blind_count"] == 1

    # 4. Orion reads the approved unlock: blind sighting dropped, blind sentence unblinded, provenance attached.
    read_res = client.get(f"/api/orion/emergence/unlocks/{unlock_id}?turn_id=turn-live-1")
    assert read_res.status_code == 200
    snap = read_res.json()["unlock"]["sanitized_snapshot"]
    assert "dropped_blind_count" not in snap
    assert snap["redacted_sighting_count"] == 1
    assert snap["projector_run_id"] == "emg_20261229T175320Z_07828668"
    assert snap["sighting_run_ids"] == ["emg_20261229T175320Z_07828668"]
    assert len(snap["runs_used"]) == 1 and snap["runs_used"][0]["run_id"] == "emg_20261229T175320Z_07828668"
    assert snap["window_days"] == 30 and snap["turn_window_days"] == 2
    assert snap["read_back_to"] == {"turns": "2026-12-27T18:26:55Z"}
    assert snap["sighting_scan_truncated"] is False
    assert "dropped_blind_count" not in store["asks"][ask_id]["answer_detail"]
    assert "sighting_count" not in store["asks"][ask_id]["answer_detail"]
    assert len(snap["matched_sightings"]) == 1
    s0 = snap["matched_sightings"][0]
    assert "control arm" not in s0["scaffolding_account"].lower()
    assert "curiosity_replica_plan" not in json.dumps(snap)

    # 5. Once the linked pursuit ends, the unlock automatically closes (410) and shows up in closed_unlocks with reason only.
    store["pursuits"]["pursuit_aaaaaaaaaaaa"] = "finished"
    closed_res = client.get(f"/api/orion/emergence/unlocks/{unlock_id}?turn_id=turn-live-1")
    assert closed_res.status_code == 410
    assert closed_res.json()["detail"] == "unlock_closed"

    listed = client.get("/api/orion/emergence/unlocks?turn_id=turn-live-1")
    assert listed.status_code == 200
    ldata = listed.json()
    assert ldata["unlocks"] == []
    assert len(ldata["closed_unlocks"]) == 1
    cu = ldata["closed_unlocks"][0]
    assert cu["unlock_id"] == unlock_id and cu["status"] == "closed" and cu["closed_reason"] == "pursuit_ended"
    assert "sighting_count" not in cu and "sanitized_snapshot" not in cu and "because" not in cu


@pytest.mark.parametrize("seed, runs", [("turn:77b632d8", 1), ("turn:nobody-saw", 0)])
def test_an_unlock_says_why_the_run_behind_it_was_partial(monkeypatch: pytest.MonkeyPatch, seed: str, runs: int) -> None:
    """With sightings, the reason of the run they came from. Without, the reason of the newest run."""
    store = _seed_store()
    store["latest_run"].update(status="partial", error="scratch wiki not found")
    client = TestClient(_make_app(store))

    async def _noop_pub(_ev: Any) -> bool:
        return True

    monkeypatch.setattr(ask_routes, "_publish_answered", _noop_pub)
    monkeypatch.setattr(emergence_routes, "_turn_mark", lambda req, tid: ("hub_chat", None))
    monkeypatch.setattr(emergence_routes, "_live_reader", lambda req, tid: None)
    monkeypatch.setattr(emergence_routes, "_her_page_only", lambda req: None)
    knock = client.post("/api/orion/emergence/ask", json={"turn_id": "turn-live-1", "seed_ref": seed, "because": "to look"}).json()
    client.post(f"/api/asks/{knock['ask_id']}/emergence-approve", headers={"X-Requested-With": CSRF_HEADER_VALUE}, json={})
    snap = client.get(f"/api/orion/emergence/unlocks/{knock['unlock_id']}?turn_id=turn-live-1").json()["unlock"]["sanitized_snapshot"]
    assert "scratch wiki not found" in snap["note"]
    assert [r["problem"] for r in snap["runs_used"]] == ["scratch wiki not found"] * runs


def test_door_kill_switch_decline_invitation_and_docker_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _seed_store()
    client = TestClient(_make_app(store))

    monkeypatch.setattr(emergence_routes, "_her_page_only", lambda req: None)
    monkeypatch.setattr(emergence_routes, "_live_reader", lambda req, tid: None)

    # Juniper asks Orion about a story and loads her page.
    inv = client.post(
        "/api/emergence/invitations",
        headers={"X-Requested-With": CSRF_HEADER_VALUE},
        json={"seed_ref": "turn:77b632d8", "note": "Check this if you want"},
    )
    assert inv.status_code == 200
    inv_id = inv.json()["invitation_id"]

    feed = client.get("/api/emergence/moments")
    assert feed.status_code == 200
    body = feed.json()
    assert body["run"]["run_id"] == "emg_20261229T175320Z_07828668"
    assert [i["note"] for i in body["invitations"]] == ["Check this if you want"]
    # The blind row is left out, and the words of the other went through the unblinding.
    assert [s["key"] for s in body["stories"]] == ["turn:77b632d8"] and body["blind_left_out"] == 1
    assert "control arm" not in feed.text and "curiosity_replica_plan" not in feed.text
    # No raw count of the closed tables is on the page's feed.
    assert "sightings_by_invariant" not in feed.text and "routine_zero" not in feed.text

    # Orion declines the invitation — their no is respected.
    dec = client.post(f"/api/orion/emergence/invitations/{inv_id}/decline", json={"turn_id": "turn-live-1"})
    assert dec.status_code == 200 and dec.json()["status"] == "declined"

    # Kill switch disables knocking cleanly.
    monkeypatch.setattr(emergence_routes, "_door_enabled", lambda: False)
    blocked = client.post(
        "/api/orion/emergence/ask",
        json={"turn_id": "turn-live-1", "seed_ref": "turn:77b632d8", "because": "test"},
    )
    assert blocked.status_code == 503 and blocked.json()["detail"] == "emergence_door_disabled"


def test_not_interesting_hides_one_story_and_can_be_undone(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _seed_store()
    client = TestClient(_with_client_ip(_make_app(store), "127.0.0.1"))
    csrf = {"X-Requested-With": CSRF_HEADER_VALUE}
    hide = "/api/emergence/moments/hide"

    # Before the database update: the page loads and says it can not hide.
    before = client.get("/api/emergence/moments").json()
    assert before["hide_ready"] is False and [s["hidden"] for s in before["stories"]] == [False]
    missing = client.post(hide, headers=csrf, json={"keys": ["turn:77b632d8"]})
    assert missing.status_code == 503 and missing.json()["detail"] == "emergence_moment_hidden_missing"

    store["hidden"] = {}
    sightings = json.dumps(store["sightings"], default=str)
    assert client.post(hide, headers=csrf, json={"keys": ["turn:77b632d8"]}).json() == {"ok": True, "keys": ["turn:77b632d8"], "hidden": True}
    after = client.get("/api/emergence/moments").json()
    assert [s["hidden"] for s in after["stories"]] == [True]
    assert json.dumps(store["sightings"], default=str) == sightings and after["routine"] == before["routine"]
    # Orion's side never carries it.
    monkeypatch.setattr(emergence_routes, "_live_reader", lambda req, tid: None)
    assert "hidden" not in client.get("/api/orion/emergence/unlocks?turn_id=t").text

    client.post(hide, headers=csrf, json={"keys": ["turn:77b632d8"], "hidden": False})
    assert [s["hidden"] for s in client.get("/api/emergence/moments").json()["stories"]] == [False]
    assert client.post(hide, headers=csrf, json={"keys": ["table:chat_history_log"]}).status_code == 422


def _with_client_ip(app: FastAPI, host: str) -> Any:
    async def _asgi(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http":
            scope = dict(scope)
            scope["client"] = (host, 54321)
        await app(scope, receive, send)

    return _asgi


def test_real_guards_enforce_docker_isolation_live_turn_and_hub_csrf() -> None:
    """Exercise the REAL _her_page_only, _turn_mark, _live_reader, and _require_hub_csrf guards (zero monkeypatching)."""
    store = _seed_store()
    app = _make_app(store)

    docker_client = TestClient(_with_client_ip(app, "172.18.0.5"))
    host_client = TestClient(_with_client_ip(app, "127.0.0.1"))

    # 1. Docker caller (Orion's sandbox) is refused (403) on EVERY Juniper route, even WITH the Hub CSRF header.
    csrf = {"X-Requested-With": CSRF_HEADER_VALUE}
    assert docker_client.get("/api/emergence/moments").status_code == 403
    assert docker_client.post("/api/emergence/moments/hide", headers=csrf, json={"keys": ["turn:x"]}).status_code == 403
    assert host_client.post("/api/emergence/moments/hide", json={"keys": ["turn:x"]}).status_code == 403
    assert docker_client.get("/emergence").status_code == 403
    assert docker_client.post("/api/asks/emgask_1/emergence-approve", headers=csrf, json={}).status_code == 403
    assert docker_client.post("/api/asks/emgask_1/emergence-decline", headers=csrf, json={}).status_code == 403
    assert docker_client.post(
        "/api/emergence/invitations",
        headers=csrf,
        json={"seed_ref": "turn:77b632d8", "note": "hi"},
    ).status_code == 403
    assert docker_client.post(
        "/api/emergence/unlocks/eun_abcdef123456/revoke",
        headers=csrf,
        json={"reason": "x"},
    ).status_code == 403

    # 2. Non-Docker caller (host browser) is refused (403) on EVERY Orion route.
    assert host_client.post(
        "/api/orion/emergence/ask",
        json={"turn_id": "turn-live-1", "seed_ref": "turn:77b632d8", "because": "test"},
    ).status_code == 403
    assert host_client.get("/api/orion/emergence/unlocks?turn_id=turn-live-1").status_code == 403
    assert host_client.get("/api/orion/emergence/unlocks/eun_abcdef123456?turn_id=turn-live-1").status_code == 403
    assert host_client.post(
        "/api/orion/emergence/invitations/eiv_abcdef123456/decline",
        json={"turn_id": "turn-live-1"},
    ).status_code == 403

    # 3. Docker caller with a non-live turn_id is refused (403) on Orion routes by real _turn_mark / _live_reader.
    r_not_live = docker_client.get("/api/orion/emergence/unlocks?turn_id=not-a-live-turn")
    assert r_not_live.status_code == 403
    assert "not running" in r_not_live.json()["detail"]

    # 4. Host caller WITHOUT X-Requested-With: orion-hub is refused (403) on EVERY mutating Juniper POST.
    assert host_client.post("/api/asks/emgask_1/emergence-approve", json={}).status_code == 403
    assert host_client.post("/api/asks/emgask_1/emergence-decline", json={}).status_code == 403
    assert host_client.post(
        "/api/emergence/invitations",
        json={"seed_ref": "turn:77b632d8", "note": "hi"},
    ).status_code == 403
    assert host_client.post(
        "/api/emergence/unlocks/eun_abcdef123456/revoke",
        json={"reason": "x"},
    ).status_code == 403

    # 5. REAL ALLOW PATH through _from_docker + live_turns.lookup + turn_origin + _her_page_only + _require_hub_csrf.
    from orion.hub import live_turns

    # 5a. Juniper Hub chat turn from Docker IP -> ALLOWED (200) to knock and list.
    with live_turns.opened("real-chat-turn-1", browser_turn_outside_docker=True, origin="juniper"):
        k_chat = docker_client.post(
            "/api/orion/emergence/ask",
            json={"turn_id": "real-chat-turn-1", "seed_ref": "turn:77b632d8", "because": "chat knock"},
        )
        assert k_chat.status_code == 200 and k_chat.json()["status"] == "asked"
        ask_id = k_chat.json()["ask_id"]
        uid = k_chat.json()["unlock_id"]

    # 5b. Host browser caller WITH Hub CSRF header -> ALLOWED (200) to approve through real _her_page_only.
    a_host = host_client.post(f"/api/asks/{ask_id}/emergence-approve", headers=csrf, json={})
    assert a_host.status_code == 200 and a_host.json()["unlock_id"] == uid

    # 5c. Orion's own unasked self-run (origin='orion', browser_turn_outside_docker=False) from Docker IP -> ALLOWED (200).
    with live_turns.opened("real-self-run-1", browser_turn_outside_docker=False, origin="orion"):
        r_self = docker_client.get(f"/api/orion/emergence/unlocks/{uid}?turn_id=real-self-run-1")
        assert r_self.status_code == 200 and r_self.json()["unlock"]["unlock_id"] == uid

    # 5d. Car turn and API turn are REFUSED (403) by real _turn_mark.
    with live_turns.opened("real-car-turn-1", browser_turn_outside_docker=False, origin="juniper", at_the_car=True):
        assert docker_client.get("/api/orion/emergence/unlocks?turn_id=real-car-turn-1").status_code == 403
    with live_turns.opened("real-api-turn-1", browser_turn_outside_docker=False, origin="api"):
        assert docker_client.get("/api/orion/emergence/unlocks?turn_id=real-api-turn-1").status_code == 403


def test_vision_asks_js_renders_emergence_unlock_card_with_approve_and_decline() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    js = HUB_DIR / "static" / "js" / "vision-asks.js"
    script = f"""
    const api = require({json.dumps(str(js))});
    function makeNode(tag) {{
      return {{
        tag, className: "", textContent: "", attrs: {{}}, children: [], style: {{}}, listeners: {{}}, disabled: false,
        setAttribute(k, v) {{ this.attrs[k] = String(v); }},
        getAttribute(k) {{ return this.attrs[k]; }},
        appendChild(c) {{ this.children.push(c); return c; }},
        addEventListener(ev, fn) {{ this.listeners[ev] = fn; }},
        classList: {{ remove() {{}}, add() {{}} }},
      }};
    }}
    const doc = {{ createElement: makeNode }};
    const calls = [];
    const card = api.renderAsk(doc, {{
      ask_id: "emgask_1",
      source_kind: "emergence_unlock",
      source_ref: "turn:77b632d8",
      question: "Unlock emergence sightings around turn:77b632d8?",
      emergence_unlock: {{ unlock_id: "eun_abcdef123456", seed_ref: "turn:77b632d8", max_hops: 2 }},
    }}, (id, action) => calls.push([id, action]));
    const buttons = [];
    (function walk(n) {{
      if (n.tag === "button") buttons.push(n);
      (n.children || []).forEach(walk);
    }})(card);
    buttons[0].listeners.click();
    buttons[1].listeners.click();
    const fetchCalls = [];
    api.submitAction(async (url, init) => {{ fetchCalls.push([url, init]); return {{ ok: true, status: 200, json: async () => ({{ ok: true }}) }}; }},
      "emgask_1", "emergence-approve", "", undefined, undefined).then(() => {{
        process.stdout.write(JSON.stringify({{
          kind: card.attrs["data-ask-kind"],
          labels: buttons.map(b => b.textContent),
          calls,
          fetchUrl: fetchCalls[0][0],
          csrf: fetchCalls[0][1].headers["X-Requested-With"],
        }}));
      }});
    """
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=20, check=False)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["kind"] == "emergence-unlock"
    assert out["labels"] == ["Approve & unlock", "Decline"]
    assert out["calls"] == [["emgask_1", "emergence-approve"], ["emgask_1", "emergence-decline"]]
    assert out["fetchUrl"] == "/api/asks/emgask_1/emergence-approve"
    assert out["csrf"] == "orion-hub"


def test_a_question_marks_only_the_story_it_was_about() -> None:
    """A story's trail can run into another story. Asking about that one must not mark this one as asked."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    js = Path(__file__).resolve().parents[1] / "static" / "js" / "emergence.js"
    script = f"""
      const m = require({json.dumps(str(js))});
      const story = {{ seed_ref: "pursuit:p", names: ["pursuit:p", "want:w"], details: [{{ refs: ["pursuit:p", "turn:t", "want:other"] }}] }};
      const about = (ref) => !!m.askedAbout(story, [{{ seed_ref: ref }}]);
      console.log(JSON.stringify([about("pursuit:p"), about("want:w"), about("want:other"), about("turn:t")]));
    """
    out = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == [True, True, False, False]


def test_a_page_limit_names_itself_and_drops_the_oldest(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    from scripts import emergence_moments

    class Conn:
        async def fetch(self, _sql: str, *_args: Any) -> list[dict[str, Any]]:
            return [{"n": n} for n in range(3)]

    monkeypatch.setattr(emergence_moments, "MAX_IDS", 2)
    reads = emergence_moments._Reads(Conn())
    assert reads.some(["z", "a"]) == ["z", "a"] and len(asyncio.run(reads.fetch("SELECT", limit=3))) == 3 and reads.cut_by == []
    assert reads.some(["z", "a", "m"]) == ["z", "a"] == reads.some(["z", "a", "m"])
    assert len(asyncio.run(reads.fetch("SELECT", limit=2, of="links from the check"))) == 2
    assert reads.cut_by == ["2 records of one kind", "2 links from the check"]
