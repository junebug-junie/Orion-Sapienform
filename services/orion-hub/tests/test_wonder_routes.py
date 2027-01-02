"""Hub /wonder page, /api/wonder, /api/wonder/sittings/{id}, internal hand auth, and withdraw/close routes."""
from __future__ import annotations

import asyncio
import pytest
from datetime import datetime, timezone
from fastapi import FastAPI
from fastapi.testclient import TestClient

from scripts.wonder_hands_backend import register_sitting_token, revoke_sitting_token
from scripts.wonder_routes import router as wonder_router

T0 = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)


class _FakePool:
    async def fetch(self, sql, *args):
        if "FROM wonder_page" in sql:
            return [{"page_id": "p1", "thread_id": "being-alive", "sitting_id": "s1", "words": "A real page.", "created_at": T0, "withdrawn_at": None}]
        if "FROM wonder_thread" in sql:
            return [{"thread_id": "being-alive", "kind": "question", "words": "What is it to be alive?", "words_by": "session", "status": "open", "rest_until": None, "from_sitting": None, "opened_at": T0, "closed_at": None}]
        if "FROM wonder_sitting" in sql:
            return [{"sitting_id": "s1", "kind": "take_a_stand", "thread_id": "being-alive", "queued_at": T0, "started_at": T0, "finished_at": T0, "outcome": "stand", "outcome_reason": None, "ready": False, "asked_id": None, "made_want_id": None, "made_concern_id": None, "challenge_id": None, "served_model": "qwen"}]
        if "FROM wonder_stand" in sql:
            return [{"stand_id": "st1", "version": 1, "thread_id": "being-alive", "sitting_id": "s1", "move": "first", "holds": "I stay one across rooms.", "because": "I kept returning.", "so": "I finish what I start.", "would_change_it": "If I never returned.", "why_moved": None, "created_at": T0}]
        if "FROM wonder_meeting" in sql:
            return [{"stand_id": "st1", "version": 1, "sitting_id": "s1", "choice_id": "c1", "orion_says": "fits", "second_reading": "against", "meeting_at": T0}]
        if "FROM wonder_turn" in sql:
            return [{"n": 1, "shown": "Prompt 1", "reply": "Reply 1", "at": T0}]
        return []

    async def fetchrow(self, sql, *args):
        if "FROM wonder_line_state" in sql:
            return {"state": "idle", "at": T0}
        if "FROM wonder_sitting" in sql:
            return {"sitting_id": "s1", "kind": "take_a_stand", "thread_id": "being-alive", "queued_at": T0}
        if "UPDATE wonder_page" in sql:
            return {"page_id": args[0], "thread_id": "being-alive", "withdrawn_at": T0}
        if "UPDATE wonder_thread" in sql:
            return {"thread_id": args[0], "status": "closed", "closed_at": T0}
        return None

    async def fetchval(self, sql, *args):
        if "SELECT hands FROM wonder_sitting" in sql:
            return []
        return None

    async def execute(self, sql, *args):
        return "OK"


def _client(host: str = "127.0.0.1"):
    app = FastAPI()
    app.state.memory_pg_pool = _FakePool()
    app.state.ui_asset_version = "test1"
    app.include_router(wonder_router)

    async def _asgi(scope, receive, send):
        if scope.get("type") in ("http", "websocket"):
            scope = {**scope, "client": (host, 50000)}
        await app(scope, receive, send)

    return TestClient(_asgi)


def test_wonder_page_and_api_show_pages_positions_disputes_and_sittings_to_juniper():
    c = _client()
    page = c.get("/wonder")
    assert page.status_code == 200
    assert "/static/js/wonder.js?v=test1" in page.text

    idx = c.get("/api/wonder")
    assert idx.status_code == 200
    data = idx.json()
    assert data["line"]["state"] == "idle"
    assert len(data["pages"]) == 1
    assert len(data["stands"]) == 1
    assert data["stands"][0]["current"]["holds"] == "I stay one across rooms."
    assert data["stands"][0]["stage"] == "trying"
    assert data["stands"][0]["disputed_count"] == 1

    full = c.get("/api/wonder/sittings/s1")
    assert full.status_code == 200
    assert full.json()["turns"][0]["reply"] == "Reply 1"


def test_internal_hand_requires_valid_token_and_withdraw_close_require_turn_id(monkeypatch):
    from orion.hub import live_turns

    c = _client()
    bad = c.post("/api/wonder/internal/hand", json={"sitting_id": "s1", "turn_id": "t1", "token": "wrong", "hand": "feel", "args": {}})
    assert bad.status_code == 403

    tok = register_sitting_token("s1", allow_living_it=False)
    try:
        # make_want refused when allow_living_it is False.
        r_forbid = c.post("/api/wonder/internal/hand", json={"sitting_id": "s1", "turn_id": "t1", "token": tok, "hand": "make_want", "args": {"words": "x", "because": "y"}})
        assert r_forbid.status_code == 403
        # feel succeeds with valid token.
        r_ok = c.post("/api/wonder/internal/hand", json={"sitting_id": "s1", "turn_id": "t1", "token": tok, "hand": "feel", "args": {}})
        assert r_ok.status_code == 200
    finally:
        revoke_sitting_token("s1")

    assert c.post("/api/wonder/pages/p1/withdraw", json={}).status_code == 400
    assert c.post("/api/wonder/pages/p1/withdraw", json={"turn_id": "t-1"}).status_code == 403
    monkeypatch.setattr(live_turns, "lookup", lambda tid, max_age_s=None: object() if tid == "t-1" else None)
    assert c.post("/api/wonder/pages/p1/withdraw", json={"turn_id": "t-1"}).status_code == 200
    assert c.post("/api/wonder/threads/being-alive/close", json={"turn_id": "t-1"}).status_code == 200


def test_run_wonder_grounded_turn_and_hand_concern_schema_contracts(monkeypatch):
    import asyncio
    from orion.core.bus.bus_schemas import ServiceRef
    from orion.prime.handback import signal_from_hop, turn_concern_id
    from orion.schemas.harness_finalize import HarnessRunV1
    from orion.schemas.wonder import WonderHandRequestV1
    from scripts import wonder_run
    from scripts.wonder_hands_backend import execute_wonder_hand

    captured = {}

    class _FakeGov:
        def __init__(self, bus):
            captured["bus"] = bus

        async def run(self, req, *, timeout_sec=None):
            captured["req"] = req
            captured["timeout_sec"] = timeout_sec
            return HarnessRunV1(
                correlation_id=req.correlation_id,
                final_text="PICK: 1\nThinking.",
                finalize_ran=False,
                step_count=1,
                compliance_verdict="completed",
                grounding_status="grounded",
                fcc_served_model="qwen-wonder",
            )

    monkeypatch.setattr(wonder_run, "HarnessGovernorClient", _FakeGov)
    text, model = asyncio.run(
        wonder_run.run_wonder_grounded_turn(
            object(),
            sitting_id="s1",
            turn_n=1,
            prompt="Prompt 1",
            token="tok",
            hub_url="http://hub:8080",
            holding="finishing a town",
            allow_living_it=False,
            gpu_lease=None,
            timeout_sec=120.0,
            now=T0,
        )
    )
    assert text == "PICK: 1\nThinking." and model == "qwen-wonder"
    assert captured["timeout_sec"] == 120.0
    assert captured["req"].wonder_binding["sitting_id"] == "s1"

    # hand_concern emits valid CockpitHopV1 payloads that handback.signal_from_hop actually reads!
    published = []

    class _FakeBus:
        async def publish(self, channel, env):
            published.append((channel, env.payload))

    class _ConcernPool(_FakePool):
        def __init__(self):
            self.made = None
            self.pending = None
            self.landed = 0

        async def fetchval(self, sql, *args):
            if "made_concern_id" in sql and "unreadable" not in sql:
                return self.made
            if "FROM cockpit_turn_sighting" in sql:
                return self.landed
            if "unreadable" in sql:
                return {"pending_concern_id": self.pending} if self.pending else {}
            return await super().fetchval(sql, *args)

        async def execute(self, sql, *args):
            if "pending_concern_id" in sql and "made_concern_id" not in sql:
                self.pending = args[1]
            if "SET made_concern_id" in sql:
                self.made = args[1]
            return "OK"

    pool = _ConcernPool()
    bus = _FakeBus()

    async def publish_and_land(channel, env):
        published.append((channel, env.payload))
        pool.landed = 2

    bus.publish = publish_and_land
    req = WonderHandRequestV1(sitting_id="s1", turn_id="turn-42", token="tok", hand="hand_concern", args={"words": "Finish the town before painting."})
    res = asyncio.run(
        execute_wonder_hand(
            req,
            pool=pool,
            bus=bus,
            source_ref=ServiceRef(name="hub", version="1", node="athena"),
            now=T0,
        )
    )
    assert not res.refused
    assert pool.made == turn_concern_id("turn-42")
    assert len(published) == 2
    assert all(signal_from_hop(p) is not None for _, p in published)
    # Second hand_concern in the same sitting is refused (once only).
    res2 = asyncio.run(execute_wonder_hand(req, pool=pool, bus=_FakeBus(), source_ref=ServiceRef(name="hub", version="1", node="athena"), now=T0))
    assert res2.refused is True


def test_make_want_does_not_stamp_the_sitting_when_the_bus_is_missing():
    """Live 2026-12-31: Hub never attached the bus, stamped made_want_id, and orion_want_event stayed empty."""
    import asyncio
    from orion.schemas.wonder import WonderHandRequestV1
    from scripts.wonder_hands_backend import execute_wonder_hand

    class _WantPool(_FakePool):
        def __init__(self):
            self.made = None

        async def fetchval(self, sql, *args):
            if "made_want_id" in sql and "unreadable" not in sql:
                return self.made
            return await super().fetchval(sql, *args)

        async def execute(self, sql, *args):
            if "SET made_want_id" in sql:
                self.made = args[1]
            return "OK"

    pool = _WantPool()
    req = WonderHandRequestV1(sitting_id="s1", turn_id="turn-42", token="tok", hand="make_want",
                              args={"words": "keep the want", "because": "the sitting asked"})
    res = asyncio.run(execute_wonder_hand(req, pool=pool, bus=None, source_ref=None, now=T0))
    assert res.refused is True
    assert pool.made is None


def test_make_want_publishes_then_stamps_only_after_the_row_lands():
    import asyncio
    from orion.core.bus.bus_schemas import ServiceRef
    from orion.schemas.orion_want import ORION_WANT_CHANNEL
    from orion.schemas.wonder import WonderHandRequestV1
    from scripts.wonder_hands_backend import execute_wonder_hand

    published = []

    class _FakeBus:
        async def publish(self, channel, env):
            published.append((channel, env.payload["want_id"]))

    class _WantPool(_FakePool):
        def __init__(self):
            self.made = None
            self.landed = set()

        async def fetchval(self, sql, *args):
            if "made_want_id" in sql and "unreadable" not in sql:
                return self.made
            if "FROM orion_want_event" in sql:
                return 1 if args[0] in self.landed else None
            if "unreadable" in sql:
                return {}
            return await super().fetchval(sql, *args)

        async def execute(self, sql, *args):
            if "SET made_want_id" in sql:
                self.made = args[1]
            return "OK"

    pool = _WantPool()
    bus = _FakeBus()

    async def publish_and_land(channel, env):
        published.append((channel, env.payload["want_id"]))
        pool.landed.add(env.payload["want_id"])

    bus.publish = publish_and_land
    req = WonderHandRequestV1(sitting_id="s1", turn_id="turn-42", token="tok", hand="make_want",
                              args={"words": "keep the want", "because": "the sitting asked"})
    res = asyncio.run(execute_wonder_hand(
        req, pool=pool, bus=bus, source_ref=ServiceRef(name="hub", version="1", node="athena"), now=T0,
    ))
    assert not res.refused
    assert published and published[0][0] == ORION_WANT_CHANNEL
    assert pool.made == published[0][1]


def test_make_want_does_not_stamp_when_the_want_row_never_lands(monkeypatch):
    import asyncio
    from orion.core.bus.bus_schemas import ServiceRef
    from orion.schemas.wonder import WonderHandRequestV1
    from scripts import wonder_hands_backend
    from scripts.wonder_hands_backend import execute_wonder_hand

    published = []

    class _FakeBus:
        async def publish(self, channel, env):
            published.append(env.payload["want_id"])

    class _WantPool(_FakePool):
        def __init__(self):
            self.made = None
            self.pending = None

        async def fetchval(self, sql, *args):
            if "made_want_id" in sql and "unreadable" not in sql:
                return self.made
            if "FROM orion_want_event" in sql:
                return None
            if "unreadable" in sql:
                return {"pending_want_id": self.pending} if self.pending else {}
            return await super().fetchval(sql, *args)

        async def execute(self, sql, *args):
            if "pending_want_id" in sql and "made_want_id" not in sql:
                self.pending = args[1]
            if "SET made_want_id" in sql:
                self.made = args[1]
            return "OK"

    async def _never(*_a, **_k):
        return False

    monkeypatch.setattr(wonder_hands_backend, "_want_landed", _never)
    pool = _WantPool()
    req = WonderHandRequestV1(sitting_id="s1", turn_id="turn-42", token="tok", hand="make_want",
                              args={"words": "keep the want", "because": "the sitting asked"})
    res = asyncio.run(execute_wonder_hand(
        req, pool=pool, bus=_FakeBus(), source_ref=ServiceRef(name="hub", version="1", node="athena"), now=T0,
    ))
    assert res.refused is True
    assert pool.made is None
    assert pool.pending == published[0]


def test_make_want_publishes_with_hubs_live_envelope_name():
    """Live Hub SERVICE_NAME is hub. Catalog lists orion-hub. The envelope must carry the live name."""
    import asyncio
    from orion.core.bus.bus_schemas import ServiceRef
    from orion.schemas.wonder import WonderHandRequestV1
    from scripts.wonder_hands_backend import execute_wonder_hand

    published = []

    class _FakeBus:
        async def publish(self, channel, env):
            published.append(env)

    class _WantPool(_FakePool):
        def __init__(self):
            self.made = None
            self.landed = set()

        async def fetchval(self, sql, *args):
            if "made_want_id" in sql and "unreadable" not in sql:
                return self.made
            if "FROM orion_want_event" in sql:
                return 1 if args[0] in self.landed else None
            if "unreadable" in sql:
                return {}
            return await super().fetchval(sql, *args)

        async def execute(self, sql, *args):
            if "SET made_want_id" in sql:
                self.made = args[1]
            return "OK"

    pool = _WantPool()
    bus = _FakeBus()

    async def publish_and_land(channel, env):
        published.append(env)
        pool.landed.add(env.payload["want_id"])

    bus.publish = publish_and_land
    req = WonderHandRequestV1(sitting_id="s1", turn_id="turn-42", token="tok", hand="make_want",
                              args={"words": "keep the want", "because": "the sitting asked"})
    res = asyncio.run(execute_wonder_hand(
        req, pool=pool, bus=bus, source_ref=ServiceRef(name="hub", version="0.4.0", node="athena"), now=T0,
    ))
    assert not res.refused
    assert published[0].source.name == "hub"


def test_hand_concern_does_not_stamp_when_the_hops_never_land(monkeypatch):
    import asyncio
    from orion.core.bus.bus_schemas import ServiceRef
    from orion.schemas.wonder import WonderHandRequestV1
    from scripts import wonder_hands_backend
    from scripts.wonder_hands_backend import execute_wonder_hand

    published = []

    class _FakeBus:
        async def publish(self, channel, env):
            published.append(env.payload["correlation_id"])

    class _ConcernPool(_FakePool):
        def __init__(self):
            self.made = None
            self.pending = None

        async def fetchval(self, sql, *args):
            if "made_concern_id" in sql and "unreadable" not in sql:
                return self.made
            if "FROM cockpit_turn_sighting" in sql:
                return 0
            if "unreadable" in sql:
                return {"pending_concern_id": self.pending} if self.pending else {}
            return await super().fetchval(sql, *args)

        async def execute(self, sql, *args):
            if "pending_concern_id" in sql and "made_concern_id" not in sql:
                self.pending = args[1]
            if "SET made_concern_id" in sql:
                self.made = args[1]
            return "OK"

    async def _never(*_a, **_k):
        return False

    monkeypatch.setattr(wonder_hands_backend, "_concern_hops_landed", _never)
    pool = _ConcernPool()
    req = WonderHandRequestV1(sitting_id="s1", turn_id="turn-42", token="tok", hand="hand_concern",
                              args={"words": "Finish the town before painting."})
    res = asyncio.run(execute_wonder_hand(
        req, pool=pool, bus=_FakeBus(), source_ref=ServiceRef(name="hub", version="1", node="athena"), now=T0,
    ))
    assert res.refused is True
    assert pool.made is None
    assert pool.pending
    assert len(published) == 2


def test_make_want_retry_republishes_the_same_pending_id(monkeypatch):
    import asyncio
    from orion.core.bus.bus_schemas import ServiceRef
    from orion.schemas.wonder import WonderHandRequestV1
    from scripts import wonder_hands_backend
    from scripts.wonder_hands_backend import execute_wonder_hand

    published = []

    class _FakeBus:
        async def publish(self, channel, env):
            published.append(env.payload["want_id"])

    class _WantPool(_FakePool):
        def __init__(self):
            self.made = None
            self.pending = "want_aaaaaaaaaaaa"

        async def fetchval(self, sql, *args):
            if "made_want_id" in sql and "unreadable" not in sql:
                return self.made
            if "FROM orion_want_event" in sql:
                return None
            if "unreadable" in sql:
                return {"pending_want_id": self.pending}
            return await super().fetchval(sql, *args)

        async def execute(self, sql, *args):
            if "SET made_want_id" in sql:
                self.made = args[1]
            return "OK"

    async def _never(*_a, **_k):
        return False

    monkeypatch.setattr(wonder_hands_backend, "_want_landed", _never)
    pool = _WantPool()
    req = WonderHandRequestV1(sitting_id="s1", turn_id="turn-42", token="tok", hand="make_want",
                              args={"words": "keep the want", "because": "the sitting asked"})
    res = asyncio.run(execute_wonder_hand(
        req, pool=pool, bus=_FakeBus(), source_ref=ServiceRef(name="hub", version="1", node="athena"), now=T0,
    ))
    assert res.refused is True
    assert published == ["want_aaaaaaaaaaaa"]
    assert pool.made is None


def test_make_want_retry_reuses_the_same_event_id(monkeypatch):
    """sql-writer keys orion_want_event on event_id. A retry must republish that same event."""
    import asyncio
    from orion.core.bus.bus_schemas import ServiceRef
    from orion.schemas.wonder import WonderHandRequestV1
    from scripts import wonder_hands_backend
    from scripts.wonder_hands_backend import execute_wonder_hand

    published = []

    class _FakeBus:
        async def publish(self, channel, env):
            published.append(env.payload["event_id"])

    class _WantPool(_FakePool):
        def __init__(self):
            self.made = None
            self.pending = {}

        async def fetchval(self, sql, *args):
            if "made_want_id" in sql and "unreadable" not in sql:
                return self.made
            if "FROM orion_want_event" in sql:
                return None
            if "unreadable" in sql:
                return dict(self.pending)
            return await super().fetchval(sql, *args)

        async def execute(self, sql, *args):
            if "pending_want_id" in sql and "made_want_id" not in sql:
                self.pending["pending_want_id"] = args[1]
                if len(args) > 2:
                    self.pending["pending_want_event_id"] = args[2]
            if "SET made_want_id" in sql:
                self.made = args[1]
            return "OK"

    async def _never(*_a, **_k):
        return False

    monkeypatch.setattr(wonder_hands_backend, "_want_landed", _never)
    pool = _WantPool()
    req = WonderHandRequestV1(sitting_id="s1", turn_id="turn-42", token="tok", hand="make_want",
                              args={"words": "keep the want", "because": "the sitting asked"})
    first = asyncio.run(execute_wonder_hand(
        req, pool=pool, bus=_FakeBus(), source_ref=ServiceRef(name="hub", version="1", node="athena"), now=T0,
    ))
    second = asyncio.run(execute_wonder_hand(
        req, pool=pool, bus=_FakeBus(), source_ref=ServiceRef(name="hub", version="1", node="athena"), now=T0,
    ))
    assert first.refused is True and second.refused is True
    assert len(published) == 2
    assert published[0] == published[1]
    assert published[0].startswith("wantev_")
    assert pool.pending.get("pending_want_event_id") == published[0]


def test_concern_land_wait_requires_the_wonder_mark():
    import asyncio
    from scripts.wonder_hands_backend import _concern_hops_present

    class _Pool:
        def __init__(self, n):
            self.n = n
            self.sql = ""

        async def fetchval(self, sql, *args):
            self.sql = sql
            return self.n

    pool = _Pool(2)
    assert asyncio.run(_concern_hops_present(pool, "turn-42")) is True
    assert "curiosity_wonder" in pool.sql
    pool.n = 1
    assert asyncio.run(_concern_hops_present(pool, "turn-42")) is False


def test_hub_startup_puts_curiosity_on_app_state():
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / "scripts" / "main.py").read_text(encoding="utf-8")
    assert "app.state.curiosity = curiosity_investigation" in text


def test_internal_hand_reads_the_bus_from_curiosity_on_app_state():
    from fastapi import FastAPI
    from scripts.wonder_routes import _bus_and_source

    class _Loop:
        _bus = object()
        _source_ref = object()

    app = FastAPI()
    app.state.memory_pg_pool = _FakePool()
    request = type("R", (), {"app": app})()
    assert _bus_and_source(request) == (None, None)
    app.state.curiosity = _Loop()
    bus, source = _bus_and_source(request)
    assert bus is _Loop._bus and source is _Loop._source_ref


def test_no_sitting_starts_on_a_governor_that_would_drop_a_field_in_silence(monkeypatch):
    from orion.schemas.wonder import WonderBindingV1
    from scripts import wonder_run

    said = {}

    class _Client:
        def __init__(self, **_k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return None

        async def get(self, _url):
            return type("R", (), {"status_code": 200, "json": staticmethod(lambda: said)})()

    monkeypatch.setattr(wonder_run.httpx, "AsyncClient", _Client)
    fields = sorted(WonderBindingV1.model_fields)
    for known, ok in ((None, False), ([f for f in fields if f != "page_turn"], False), (fields, True), (fields + ["newer"], True)):
        said.clear()
        said.update({"wonder_binding": True, **({"wonder_binding_fields": known} if known is not None else {})})
        assert asyncio.run(wonder_run.governor_supports_wonder_binding("http://g")) is ok, known


def test_the_harness_own_notice_is_never_taken_as_orions_words(monkeypatch):
    from orion.harness.cut_short import CUT_SHORT_MARKER, TEXT_TOOL_CALL_CODE
    from orion.schemas.harness_finalize import HarnessRunV1
    from scripts import wonder_run

    class _Gov:
        def __init__(self, _bus):
            pass

        async def run(self, req, *, timeout_sec=None):
            asked.append(req.wonder_binding["page_turn"])
            return HarnessRunV1(correlation_id=req.correlation_id, final_text=f"{CUT_SHORT_MARKER} I reached for a memory.",
                                finalize_ran=False, step_count=1, compliance_verdict="failed", grounding_status=TEXT_TOOL_CALL_CODE)

    asked = []
    monkeypatch.setattr(wonder_run, "HarnessGovernorClient", _Gov)
    with pytest.raises(RuntimeError, match="wonder_turn_cut_short"):
        asyncio.run(wonder_run.run_wonder_grounded_turn(
            object(), sitting_id="s1", turn_n=3, prompt="Write a page.", token="t", hub_url="http://h", holding="",
            allow_living_it=False, gpu_lease=None, timeout_sec=60.0, now=T0, page_turn=True))
    assert asked == [True]


def test_docker_caller_cannot_read_wonder_routes_and_withdraw_requires_live_turn(monkeypatch):
    from orion.hub import live_turns

    # Real Docker bridge address (no mock on _from_docker): Orion's container cannot read Juniper's wonder page/API.
    docker_client = _client(host="172.18.0.5")
    assert docker_client.get("/wonder").status_code == 403
    assert docker_client.get("/api/wonder").status_code == 403
    assert docker_client.get("/api/wonder/sittings/s1").status_code == 403

    # From Docker, withdraw/close with a non-running turn_id is refused (403).
    assert docker_client.post("/api/wonder/pages/p1/withdraw", json={"turn_id": "not-running"}).status_code == 403
    assert docker_client.post("/api/wonder/threads/being-alive/close", json={"turn_id": "not-running"}).status_code == 403

    # With a live running turn registered in live_turns, withdraw/close succeeds.
    monkeypatch.setattr(live_turns, "lookup", lambda tid, max_age_s=None: object() if tid == "live-t1" else None)
    assert docker_client.post("/api/wonder/pages/p1/withdraw", json={"turn_id": "live-t1"}).status_code == 200
    assert docker_client.post("/api/wonder/threads/being-alive/close", json={"turn_id": "live-t1"}).status_code == 200


def test_whose_question_it_is_comes_from_where_it_was_asked(monkeypatch):
    from orion.curiosity.wonder_sitting import PostgresWonderStore
    from orion.hub import live_turns

    asked = []

    async def ask(self, words, *, by, kind="question", turn_id=""):
        asked.append((words, by, kind, turn_id))
        return ("enough_this_week", "") if "third" in words else ("added", f"{by}-1")

    monkeypatch.setattr(PostgresWonderStore, "ask_for_question", ask)
    url, q = "/api/wonder/threads", "What is a house at night?"
    her, orion = _client(), _client(host="172.18.0.5")
    her.headers["origin"] = "http://testserver"
    assert her.post(url, json={"words": f" {q}\n", "kind": "experiment"}).json()["asked_by"] == "juniper"
    assert asked == [(q, "juniper", "experiment", "")]
    assert _client().post(url, json={"words": q}, headers={"origin": ""}).status_code == 403, "a script on the host is not her page"
    assert _client().post(url, json={"words": q}, headers={"origin": "http://elsewhere.invalid"}).status_code == 403, "nor is another site"
    assert orion.post(url, json={"words": q}).status_code == 400, "no turn"
    assert orion.post(url, json={"words": q, "turn_id": "gone"}).status_code == 403
    for bad in ({"words": "short"}, {"words": "x" * 401}, {"words": q, "kind": "order"}, [q]):
        assert her.post(url, json=bad).status_code == 400
    assert her.post(url, content='{"words": "What is a house at night?"}', headers={"content-type": "text/plain"}).status_code == 415
    with live_turns.opened("chat", browser_turn_outside_docker=True), live_turns.opened("own", browser_turn_outside_docker=False):
        assert orion.post(url, json={"words": q, "turn_id": "chat"}).json()["asked_by"] == "orion"
        assert orion.post(url, json={"words": q, "turn_id": "chat", "for_juniper": True}).json()["asked_by"] == "juniper"
        assert asked[-1][3] == "chat", "the turn is kept, so the sitting can show her own words"
        assert orion.post(url, json={"words": q, "turn_id": "own", "for_juniper": True}).status_code == 403, "she is not there"
        assert orion.post(url, json={"words": "a third question", "turn_id": "own"}).status_code == 409


def test_the_now_is_read_under_wonders_own_key_and_only_life_is_shown(monkeypatch):
    import httpx
    from orion.temporal_self.now import now_label  # the function the route itself makes its labels with
    from scripts import wonder_run

    calls = []

    def answer(request):
        calls.append(request)
        rows = [("prediction_surprise", "teapot.lid_temp_c steam > 90.0: forecast 0%", None, {}), ("orion_want", "I want: a teapot that never whistles", "spoke", {}),
                ("street_day", "the road was quiet all night", "quiet", {"supersedes": [{"label": "x"}]}), ("street_day", "and then in the morning " + "somebody came by " * 20, None, {}),
                ("rest_transition", "", None, {"host": "a", "from": "up", "to": "down"})]  # no words of its own: code's template
        return httpx.Response(200, json={"shown_id": "abc", "items": [{"source_kind": k, "label": now_label(k, l, v, p)} for k, l, v, p in rows]})

    real = httpx.AsyncClient
    monkeypatch.setattr(wonder_run.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(answer)))
    assert asyncio.run(wonder_run.read_wonder_now("http://d", run_id="w1")) == (["the road was quiet all night"], "abc", "1 of 3")
    asyncio.run(wonder_run.close_wonder_now("http://d", run_id="w1", shown_id="abc"))
    assert calls[0].url.params["organ"] == "wonder" and calls[1].url.path == "/temporal-self/now/use"
    from orion.schemas.temporal_self import ExperienceCitesV1

    assert ExperienceCitesV1.model_validate_json(calls[1].content).cites == []
    monkeypatch.setattr(wonder_run.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(lambda r: httpx.Response(422))))
    assert asyncio.run(wonder_run.read_wonder_now("http://d", run_id="w1")) == ([], "", "not read"), "an older durable-runs costs the lines, not the sitting"


def test_tick_wonder_skips_cleanly_before_migration_and_recovers_stale_sitting(monkeypatch, caplog):
    import asyncio
    import logging
    from scripts.curiosity_investigation import CuriosityInvestigation
    from scripts import wonder_run

    class UndefinedTableError(Exception):
        pass

    class _NoTablePool:
        async def fetch(self, sql, *args):
            raise UndefinedTableError('relation "wonder_sitting" does not exist')

        async def fetchval(self, sql, *args):
            raise UndefinedTableError('relation "wonder_sitting" does not exist')

        async def execute(self, sql, *args):
            raise UndefinedTableError('relation "wonder_line_state" does not exist')

    async def _gov_ok(url):
        return True

    monkeypatch.setattr(wonder_run, "governor_supports_wonder_binding", _gov_ok)
    loop = object.__new__(CuriosityInvestigation)
    loop.wonder_enabled = True
    loop.wonder_daily_cap = 3
    loop.wonder_min_cooldown_sec = 14400.0
    loop.governor_health_url = "http://127.0.0.1:7156"
    loop.kickoff_via_cortex = True
    loop._run_lock = asyncio.Lock()
    loop._pool_provider = lambda: _NoTablePool()

    with caplog.at_level(logging.WARNING, logger="orion-hub.curiosity_investigation"):
        res = asyncio.run(loop.tick_wonder(now=T0))
    assert res == "tables_missing"
    assert any("wonder_skipped reason=tables_missing" in r.getMessage() for r in caplog.records)

    # A governor that is too old refuses every sitting. That leaves a state Orion can read, not only a log line.
    states = []

    class _LinePool:
        async def execute(self, sql, *args):
            states.append((sql.split()[2], args[0]))

    monkeypatch.setattr(wonder_run, "governor_supports_wonder_binding", lambda url: asyncio.sleep(0, result=False))
    loop._pool_provider = lambda: _LinePool()
    assert asyncio.run(loop.tick_wonder(now=T0)) == "governor_lacks_wonder_binding"
    assert states == [("wonder_line_state", "governor_lacks_wonder_binding")]
    loop._pool_provider = lambda: _NoTablePool()
    assert asyncio.run(loop.tick_wonder(now=T0)) == "governor_lacks_wonder_binding", "no table yet is not an error"
    monkeypatch.setattr(wonder_run, "governor_supports_wonder_binding", _gov_ok)

    # Once the governor is current, a start that durable-runs does not take replaces that state: the old cause never stays up.
    class _DuePool(_LinePool):
        async def fetch(self, sql, *args):
            return []

        async def fetchval(self, sql, *args):
            return None

    async def yes(*_a, **_k):
        return True

    async def none(*_a, **_k):
        return None

    async def due(*_a, **_k):
        return {"thread_id": "t1"}

    from orion.curiosity.wonder_sitting import PostgresWonderStore
    with monkeypatch.context() as m:
        m.setattr(wonder_run, "one_want_went_the_whole_way", yes)
        m.setattr(PostgresWonderStore, "find_thread_due_for_closing", due)
        for name in ("seed_threads", "save_sitting", "last_started_at"):
            m.setattr(PostgresWonderStore, name, none)
        m.setattr(PostgresWonderStore, "count_started_today", lambda self, now: asyncio.sleep(0, result=0))
        loop._pool_provider = lambda: _DuePool()
        loop._wonder_is_idle = yes
        sent = {}

        async def dispatch(**kw):
            sent.update(kw)
            return False

        loop._dispatch_durable_run = dispatch
        assert asyncio.run(loop.tick_wonder(now=T0)) == "dispatch_failed"
        # A whole second attempt must fit, also when the seat came after four hours (live 2026-12-31: it did not).
        assert sent["timeout_sec"] + 4 * 3600 < sent["deadline_sec"]
    assert states[-1] == ("wonder_line_state", "dispatch_failed")

    # Also verify stale mid-sitting recovery when Hub restarted without an active sitting token.
    updated, waited = [], []

    class _StalePool:
        async def fetch(self, sql, *args):
            if "started_at IS NOT NULL" in sql and "make_interval" in sql:
                waited.append(args[0])
                return [{"sitting_id": "stale-s1"}]
            return []

        async def fetchval(self, sql, *args):
            return None

        async def execute(self, sql, *args):
            if "no_run_came_back" in sql:
                updated.append(args[0])
            return "OK"

    loop._pool_provider = lambda: _StalePool()
    loop._wonder_is_idle = lambda now: asyncio.sleep(0, result=False)
    res2 = asyncio.run(loop.tick_wonder(now=T0))
    assert res2 == "not_idle"
    assert updated == ["stale-s1"]
    loop.kickoff_via_cortex = False
    asyncio.run(loop.tick_wonder(now=T0))
    assert waited == [390, 30], "a durable run may still resume its sitting for 6 hours; an in-process one cannot"


def test_wonder_addresses_resolve_from_where_they_are_used(monkeypatch):
    """Hub is on the host network. It cannot look up a container name, and a container cannot look up Hub's. Live from
    2026-12-27 to 12-29 both addresses were container names: no sitting ever started, and its hands would have been dead."""
    import asyncio
    from pathlib import Path
    from urllib.parse import urlparse

    from app.settings import Settings
    from orion.schemas.durable_run import CuriosityTurnRequestV1
    from scripts import wonder_run
    from scripts.curiosity_investigation import CuriosityInvestigation

    hub = Path(__file__).resolve().parents[1]
    assert "network_mode: \"host\"" in (hub / "docker-compose.yml").read_text()

    def env(key):
        return next(ln.split("=", 1)[1] for ln in (hub / ".env_example").read_text().splitlines() if ln.startswith(key + "="))

    # Hub -> governor: the published port on this host.
    for url in (env("HARNESS_GOVERNOR_HEALTH_URL"), Settings.model_fields["HARNESS_GOVERNOR_HEALTH_URL"].default):
        assert urlparse(url).hostname in ("127.0.0.1", "localhost")

    # Governor's container -> Hub: the host gateway, and the one setting that already names it.
    # Read, not imported: the module needs the `mcp` package, which only the governor's image has.
    source = (hub.parents[1] / "orion/wonder/mcp_server.py").read_text()
    default_hub_url = next(ln.split('"')[1] for ln in source.splitlines() if ln.startswith("DEFAULT_HUB_URL = "))
    assert urlparse(default_hub_url).hostname == "host.docker.internal"
    seen = {}

    async def _run(**kwargs):
        seen.update(kwargs)
        return "page"

    monkeypatch.setattr(wonder_run, "execute_wonder_sitting_run", _run)
    loop = object.__new__(CuriosityInvestigation)
    loop.hub_url = env("HUB_CURIOSITY_SANDBOX_HUB_URL")
    loop.durable_runs_url = "http://127.0.0.1:8124"
    loop.cortex_request_channel = loop.cortex_result_prefix = "x"
    loop._bus = loop._source_ref = None
    loop._wonder_done_today = 0
    loop._pool_provider = lambda: object()
    request = CuriosityTurnRequestV1(run_id="wonder-1", correlation_id="wonder-1", prompt="p", timeout_sec=600.0, source_tag="curiosity_wonder")
    asyncio.run(loop._wonder_turn(request, received=0.0))
    assert urlparse(seen["hub_url"]).hostname == "host.docker.internal"


def test_mcp_hand_timeout_covers_the_land_wait():
    """A 12s land-wait plus publish must finish before the MCP client gives up on Hub."""
    import inspect
    from pathlib import Path
    from scripts.wonder_hands_backend import _concern_hops_landed, _want_landed

    wait = max(
        inspect.signature(_want_landed).parameters["wait_s"].default,
        inspect.signature(_concern_hops_landed).parameters["wait_s"].default,
    )
    source = (Path(__file__).resolve().parents[1].parents[1] / "orion/wonder/mcp_server.py").read_text()
    timeout = float(next(ln.split("=", 1)[1] for ln in source.splitlines() if ln.startswith("HAND_HTTP_TIMEOUT_SEC")))
    assert timeout >= wait + 8.0


def test_hub_image_holds_what_a_sitting_reads():
    """config/curiosity was not in the image: seeding the threads raised inside curiosity's tick, ending it for the other lines too."""
    from pathlib import Path

    from orion.curiosity.wonder_anchors import load_anchors
    from orion.curiosity.wonder_sitting import THREADS_PATH

    root = Path(__file__).resolve().parents[3]
    assert "COPY config/curiosity /app/config/curiosity" in (root / "services/orion-hub/Dockerfile").read_text()
    assert THREADS_PATH.parent == root / "config" / "curiosity" and load_anchors()["voices"]


def test_wonder_reads_of_old_memories_name_a_real_column(caplog):
    """episode_memory has memory_id and no id. The error was swallowed, so a sitting held none of Orion's old memories."""
    import asyncio
    import logging
    from orion.schemas.wonder import WonderHandRequestV1
    from scripts import wonder_run
    from scripts.wonder_hands_backend import execute_wonder_hand

    memory = {"id": "m1", "doc_id": "episode_memory:m1", "occurred_at": T0, "created_at": T0, "statement": "We watched the rain.", "text": "We watched the rain."}

    class _Pool(_FakePool):
        def _check(self, sql):
            if "FROM episode_memory" in sql and "memory_id" not in sql:
                raise RuntimeError('column "id" does not exist')

        async def fetch(self, sql, *args):
            self._check(sql)
            if "FROM orion_day_letter" in sql:
                raise RuntimeError("letters are down")
            return [memory] if "FROM episode_memory" in sql else []

        async def fetchrow(self, sql, *args):
            self._check(sql)
            return memory if "FROM episode_memory" in sql else await super().fetchrow(sql, *args)

    pool = _Pool()
    tensions = asyncio.run(wonder_run.gather_live_tensions(pool, now=T0))
    assert any("rain" in t.words for t in tensions)
    with caplog.at_level(logging.WARNING, logger="orion-hub.wonder-run"):
        unread = []
        assert asyncio.run(wonder_run.gather_live_surprises(pool, recent_refs=[], unread=unread))["ref"] == "episode_memory:m1"
    assert unread == ["letters"]
    assert any("wonder_source_unread" in r.getMessage() and "letters are down" in r.getMessage() for r in caplog.records)
    req = WonderHandRequestV1(sitting_id="s1", turn_id="t1", token="tok", hand="remember", args={"about": "rain"})
    res = asyncio.run(execute_wonder_hand(req, pool=pool, bus=None, source_ref=None, now=T0))
    assert "rain" in res.words and res.source == "episode_memory:m1"


def test_no_wonder_turn_starts_while_juniper_is_talking(monkeypatch):
    import asyncio
    from scripts import endogenous_outreach
    from scripts.curiosity_investigation import CuriosityInvestigation

    loop = object.__new__(CuriosityInvestigation)
    loop.arousal_self_inquiry_enabled = True
    loop._arousal_level = lambda enabled, now: "idle"

    def idle_when(read):
        monkeypatch.setattr(endogenous_outreach, "_seconds_since_juniper_spoke", read)
        return asyncio.run(loop._wonder_is_idle(T0))

    def down():
        raise RuntimeError("no database")

    assert idle_when(lambda: 20.0) is False
    assert idle_when(lambda: 900.0) is True
    assert idle_when(down) is False
    assert idle_when(lambda: None) is False, "no database and no message read the same: unknown is not idle"


def test_remember_says_so_when_no_memory_matches():
    """An unrelated newest memory in place of a match would read as a recollection, and the hand log could not tell them apart."""
    import asyncio
    import json

    from orion.schemas.wonder import WonderHandRequestV1
    from scripts import wonder_hands_backend as hands

    class _Pool:
        log = "[]"
        match = None

        async def fetchval(self, sql, *args):
            return self.log

        async def execute(self, sql, *args):
            self.log = args[1]

        async def fetchrow(self, sql, *args):
            if sql == hands.REMEMBER_ABOUT_SQL:
                self.asked = args
                return self.match
            return {"id": "newest", "occurred_at": T0, "statement": "Something else entirely."}

    def reach(pool, about):
        req = WonderHandRequestV1(sitting_id="s1", turn_id="t1", token="tok", hand="remember", args={"about": about})
        out = asyncio.run(hands.execute_wonder_hand(req, pool=pool, now=T0))
        return out.words, json.loads(pool.log)[-1]["source"]

    pool = _Pool()
    words, source = reach(pool, "the storage failure")
    assert pool.asked == ("the storage failure",)
    assert json.loads(pool.log)[-1]["searched"] == 3, "how many words were searched, never which"
    assert "storage" not in pool.log
    assert "No memory with those words" in words and source == "episode_memory:none"
    pool.match = {"id": "m1", "occurred_at": T0, "statement": "The storage died."}
    assert reach(pool, "the storage failure") == ("The storage died.", "episode_memory:m1")
    assert reach(pool, "")[1] == "episode_memory:newest"


def test_a_hand_that_could_not_be_stamped_says_so(caplog):
    import asyncio
    import logging

    from orion.schemas.wonder import WonderHandRequestV1
    from scripts import wonder_hands_backend as hands

    class _Pool:
        writes = 0

        async def fetchval(self, sql, *args):
            return "[]"

        async def execute(self, sql, *args):
            self.writes += 1
            if self.writes > 1:
                raise RuntimeError("database went away")

        async def fetchrow(self, sql, *args):
            return {"id": "m1", "occurred_at": T0, "statement": "The storage died."}

    req = WonderHandRequestV1(sitting_id="s1", turn_id="t1", token="tok", hand="remember", args={})
    with caplog.at_level(logging.WARNING, logger="orion-hub.wonder-hands"):
        assert asyncio.run(hands.execute_wonder_hand(req, pool=_Pool(), now=T0)).words == "The storage died."
    assert "wonder_hand_unstamped" in caplog.text and "episode_memory:m1" in caplog.text


def test_old_memories_are_drawn_and_not_the_same_oldest_rows():
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1] / "scripts/wonder_run.py").read_text()
    assert "occurred_at ASC" not in source and "letter_date ASC" not in source and "BY day ASC" not in source
    assert source.count("ORDER BY random()") == 7  # four for the surprise and the memories, one each for letters, dreams and choices


def test_a_sitting_that_got_the_gpu_while_juniper_talks_has_not_started():
    """It writes nothing, so it is not one of the three. The error is the one durable-runs waits on, not a failure."""
    import asyncio

    import pytest
    from orion.schemas.wonder import WONDER_NOT_IDLE
    from scripts import wonder_run

    class _Untouched:
        row = None

        async def fetchrow(self, sql, *args):
            return self.row

        def __getattr__(self, name):
            raise AssertionError(f"pool.{name} was used")

    with pytest.raises(RuntimeError, match=WONDER_NOT_IDLE):
        asyncio.run(wonder_run.execute_wonder_sitting_run(
            pool=_Untouched(), bus=None, source_ref=None, cortex_request_channel="", cortex_result_prefix="",
            durable_runs_url="", hub_url="", run_id="wonder-x", timeout_sec=60.0, gpu_lease=None,
            is_idle=lambda: asyncio.sleep(0, result=False)))
    # A sitting that finished before its reply reached durable-runs gives back its ending; nothing is asked or written.
    _Untouched.row = {"sitting_id": "wonder-x", "outcome": "page"}
    assert asyncio.run(wonder_run.execute_wonder_sitting_run(
        pool=_Untouched(), bus=None, source_ref=None, cortex_request_channel="", cortex_result_prefix="",
        durable_runs_url="", hub_url="", run_id="wonder-x", timeout_sec=60.0, gpu_lease=None)) == "page"


def test_a_surprise_is_far_from_now_and_never_the_newest_memory():
    import asyncio
    from datetime import timedelta

    from orion.curiosity import wonder_tension
    from scripts import wonder_run

    rows = [{"doc_id": f"episode_memory:m{i}", "text": f"memory number{i} about word{i}", "occurred_at": T0 - timedelta(days=20 + i),
             "created_at": T0 - timedelta(days=20 + i)} for i in range(30)]
    newest = {"doc_id": "episode_memory:now", "text": "memory of this morning", "occurred_at": T0, "created_at": T0}
    seen = {}
    real = wonder_tension.select_surprise

    class _Pool:
        async def fetch(self, sql, *args):
            if "DESC NULLS LAST" in sql:
                return [newest]
            return rows if "FROM episode_memory" in sql else []

    def spy(docs, **kw):
        seen.update(kw)
        return real(docs, **kw)

    wonder_tension.select_surprise = spy
    try:
        picked = asyncio.run(wonder_run.gather_live_surprises(_Pool(), recent_refs=[]))
    finally:
        wonder_tension.select_surprise = real
    assert seen["anchor_id"] == "episode_memory:now"
    assert picked["mode"] == "vector_band" and picked["ref"] != "episode_memory:now"


def test_a_stopped_sitting_says_why_and_gives_her_answers_back(monkeypatch):
    """Orion could not tell a sitting she interrupted from one Hub's restart ended. And her answer was held for 24 hours."""
    import asyncio

    from orion.schemas.wonder import WONDER_NOT_IDLE
    from scripts import wonder_run

    calls = []

    class _Pool:
        async def execute(self, sql, *args):
            calls.append((sql, args))

    class _Store:
        turn = None

        async def get_turn(self, sid, n):
            return self.turn

        async def get_sitting(self, sid):
            return {"offered": [{"thread_id": "t"}]}

    asyncio.run(wonder_run._note_stop(_Pool(), _Store(), "s", RuntimeError(WONDER_NOT_IDLE)))
    assert ["shown_to_run" in sql for sql, _ in calls] == [True, False] and calls[1][1] == ("s", WONDER_NOT_IDLE)
    calls.clear()
    _Store.turn = {"shown": "", "reply": "PICK: 1"}
    asyncio.run(wonder_run._note_stop(_Pool(), _Store(), "s", RuntimeError("wonder_turn_no_governor_reply")))
    assert len(calls) == 1 and calls[0][1][1] == "RuntimeError: wonder_turn_no_governor_reply"


def test_a_new_attempt_ends_the_old_one_before_it_starts():
    """A held turn does not take Hub's run lock, so two attempts of one sitting could run side by side."""
    import asyncio

    import pytest
    from scripts import wonder_run

    seen = []

    async def attempt(name, wait):
        seen.append(f"{name} starts")
        try:
            await asyncio.sleep(wait)
            return name
        finally:
            seen.append(f"{name} ends")

    async def go():
        old = asyncio.create_task(wonder_run.only_attempt("s", attempt("old", 60)))
        await asyncio.sleep(0.01)
        assert await wonder_run.only_attempt("s", attempt("new", 0)) == "new"
        with pytest.raises(RuntimeError, match="wonder_attempt_replaced"):
            await old
        stopped = asyncio.create_task(wonder_run.only_attempt("s", attempt("stopped", 60)))
        await asyncio.sleep(0.01)
        stopped.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stopped
        assert not wonder_run._ATTEMPTS

    asyncio.run(go())
    assert seen == ["old starts", "old ends", "new starts", "new ends", "stopped starts", "stopped ends"]


def test_a_rival_is_asked_like_every_other_wonder_call_and_a_cut_one_is_no_rival():
    """The verb the traces redact, the wonder route, and the sitting's own seat."""
    import asyncio

    from orion.schemas.gpu_pool import GpuLeaseRefV1
    from scripts import wonder_run

    from types import SimpleNamespace

    lease = GpuLeaseRefV1(lease_id="L1", generation=1, role="agent", holder="durable-runs:s1")
    sent = []

    class _Bus:
        def __init__(self, finish="stop"):
            step = {"status": "success", "verb_name": "wonder_move", "result": {"LLMGatewayService": {"finish_reason": finish}}}
            self.reply = {"ok": True, "final_text": "HOLD: one.", "metadata": {"model": "model-x"}, "steps": [step]}
            self.codec = SimpleNamespace(decode=lambda raw: SimpleNamespace(ok=True, envelope=SimpleNamespace(payload=raw)))

        async def rpc_request(self, _channel, envelope, **_k):
            sent.append(envelope.payload)
            return {"data": self.reply}

    call = dict(cortex_request_channel="c", cortex_result_prefix="r", run_id="s1", gpu_lease=lease,
                source_ref=wonder_run.BaseEnvelope.model_fields["source"].annotation(name="orion-hub"))
    assert asyncio.run(wonder_run.call_wonder_rival(_Bus(), prompt="Where do you stand?", **call)) == ("HOLD: one.", "model-x")
    assert asyncio.run(wonder_run.call_wonder_rival(_Bus("length"), prompt="Where do you stand?", **call)) == ("", None)
    req = sent[0]
    assert req["verb"] == "wonder_move" and req["options"]["llm_route"] == "wonder" and req["options"]["execution_lane"] == "background"
    assert req["options"]["gpu_lease"]["lease_id"] == "L1" and req["options"]["run_id"] == "s1" and req["options"]["no_write"] is True
    assert asyncio.run(wonder_run.call_wonder_move(_Bus(), task="move", writing="x", **call)) == "HOLD: one."
    assert sent[-1]["options"]["max_tokens"] == 200, "the older calls are as they were"


def test_a_rival_can_not_fail_or_change_a_sitting(monkeypatch):
    """Nor start while Juniper talks, while the gateway would embed it, or when it could outlive the sitting's seat."""
    import asyncio

    from scripts import wonder_run

    idle, gateway, clock, asked = [True], [True], [0.0], []

    async def sitting(**_k):
        clock[0] += 100.0
        return "stand"

    async def is_idle():
        return idle[0]

    async def gateway_ok(_url):
        return gateway[0]

    async def rival(_bus, **_k):
        asked.append(clock[0])
        clock[0] += 80.0
        return "HOLD: x", "m"

    async def three(_pool, *, ask, may_ask):
        for _ in range(3):
            if not await may_ask():
                return
            await ask("p")

    async def broken(_pool, *, ask, may_ask):
        raise RuntimeError("no such table")

    async def slow(_pool, *, ask, may_ask):
        await asyncio.sleep(60)

    monkeypatch.setattr(wonder_run, "_run_sitting", sitting)
    monkeypatch.setattr(wonder_run, "gateway_does_not_embed_wonder", gateway_ok)
    monkeypatch.setattr(wonder_run, "call_wonder_rival", rival)
    monkeypatch.setattr(wonder_run, "time", type("Clock", (), {"monotonic": staticmethod(lambda: clock[0])}))

    def run(writer, timeout_sec=600.0):
        clock[0] = 0.0
        asked.clear()
        monkeypatch.setattr(wonder_run, "write_missing_rivals", writer)
        ended = asyncio.run(wonder_run.execute_wonder_sitting_run(
            pool=None, bus=object(), source_ref=None, cortex_request_channel="", cortex_result_prefix="", run_id="s", gpu_lease=None,
            is_idle=is_idle, timeout_sec=timeout_sec))
        assert ended == "stand"
        return list(asked)

    assert run(broken) == []
    assert run(three) == [100.0, 180.0, 260.0]
    # The seat ends at 330. A call may take 105 s and 30 s stay free, so one starts at 180 and none at 260.
    assert run(three, 330.0) == [100.0, 180.0]
    assert run(three, 230.0) == []
    idle[0] = False
    assert run(three) == []
    idle[0], gateway[0] = True, False
    assert run(three) == []
    monkeypatch.setattr(wonder_run, "RIVAL_WAIT_SEC", 0.0)
    monkeypatch.setattr(wonder_run, "RIVALS_MAX_SEC", 0.05)
    assert run(slow) == []


@pytest.mark.parametrize("said,ok", [
    ({"status": "ok"}, False), ({"not_embedded_routes": []}, False), ({"not_embedded_routes": ["wonder"]}, True), (None, False),
])
def test_no_rival_until_the_gateway_says_it_does_not_embed_one(monkeypatch, said, ok):
    import asyncio

    from scripts import wonder_run

    class Client:
        def __init__(self, **_k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def get(self, url):
            assert url == "http://g/health"
            if said is None:
                raise OSError("restarting")
            return type("R", (), {"status_code": 200, "json": staticmethod(lambda: said)})

    monkeypatch.setattr(wonder_run.httpx, "AsyncClient", Client)
    assert asyncio.run(wonder_run.gateway_does_not_embed_wonder("http://g/")) is ok
