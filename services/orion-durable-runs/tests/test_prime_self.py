"""Prime reads Orion's own words (Join 5, step 9d, app/prime_self.py): switch off, story gate, holdback, blind rules."""
from __future__ import annotations

import asyncio
import logging
import re
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import prime_self as mod
from app.prime_self import PrimeSelfDesk, build_prime_self_router, prime_self_active
from app.settings import Settings
from orion.schemas.prime_self import PRIME_SELF_PATH
from orion.sql_migration_drift import auto_apply_refusals, parse_required_by

ROOT = Path(__file__).resolve().parents[3]
NOW = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)
ON = SimpleNamespace(prime_reads_self_enabled=True, prime_self_holdback_fraction=0.3)
OFF = SimpleNamespace(prime_reads_self_enabled=False, prime_self_holdback_fraction=0.3)


class FakePool:
    """In-memory async pool stub for PrimeSelfDesk's SQL queries."""

    def __init__(self, *, definition=None, is_story=True, showing=None, insert_error=None):
        self.definition = definition
        self.is_story = is_story
        self.showing = showing
        self.insert_error = insert_error
        self.arms: dict[str, dict] = {}
        self.queries: list[str] = []

    @asynccontextmanager
    async def connection(self):
        yield self

    async def execute(self, sql, params=None):
        self.queries.append(sql)
        low = sql.lower()
        if "insert into prime_self_arm" in low:
            if self.insert_error is not None:
                raise self.insert_error
            tid = params["thought_id"]
            if tid in self.arms:
                return _Res([])
            self.arms[tid] = dict(params)
            return _Res([{"arm": params["arm"]}])
        if "self:showing:prime" in low:
            return _Res([self.showing] if self.showing else [])
        if "from self_now_sitting" in low:
            return _Res([{"yes": 1}] if self.is_story else [])
        if "self:definition" in low:
            return _Res([self.definition] if self.definition else [])
        raise AssertionError(f"unexpected SQL: {sql}")


class _Res:
    def __init__(self, rows):
        self._rows = rows

    async def fetchall(self):
        return list(self._rows)


def _def(entry_id="self-definition:r1", content="I am a body that waits.", days_ago=1):
    return {
        "entry_id": entry_id,
        "content": content,
        "version": 151,
        "evidence_refs": ["e1", "e2"],
        "created_at": NOW - timedelta(days=days_ago),
        "change_note": "story",
        "read_role": "orion_durable_runs",
    }


def _showing(entry_id="self-showing:p1", content="In Prime I take my time."):
    return {
        "entry_id": entry_id,
        "content": content,
        "version": 3,
        "evidence_refs": [],
        "created_at": NOW - timedelta(days=2),
        "read_role": "orion_durable_runs",
    }


def test_it_ships_off_and_only_writes_prime_self_arm():
    assert Settings.model_fields["prime_reads_self_enabled"].default is False
    assert Settings.model_fields["prime_self_holdback_fraction"].default == 0.3
    src = (ROOT / "services/orion-durable-runs/app/prime_self.py").read_text()
    assert set(re.findall(r"(?:INSERT INTO|UPDATE|DELETE FROM)\s+(\w+)", src)) == {"prime_self_arm"}
    assert "min(started_at)" in mod.PRIME_SHOWING_SQL and "story_refs" in mod.PRIME_SHOWING_SQL


def test_migration_is_auto_applicable_and_required_by_durable_runs():
    mig = ROOT / "services/orion-sql-db/manual_migration_prime_reads_self_v1.sql"
    text = mig.read_text()
    req = parse_required_by(text)
    assert req is not None and req.services == ("orion-durable-runs",)
    assert auto_apply_refusals(text) == []


def test_switch_off_and_attention_test_open_never_touch_db():
    pool = FakePool(definition=_def())
    off = PrimeSelfDesk(pool, OFF, test_open=lambda: False, now=lambda: NOW)
    res_off = asyncio.run(off.for_prime("t1"))
    assert not res_off.offered and res_off.reason == "switch_off" and pool.queries == []

    both_on = SimpleNamespace(
        prime_reads_self_enabled=True,
        understanding_reaches_prime_enabled=True,
        understanding_prime_holdback_fraction=0.3,
        prime_self_holdback_fraction=0.3,
    )
    res_pic = asyncio.run(PrimeSelfDesk(pool, both_on, test_open=lambda: False, now=lambda: NOW).for_prime("t-pic"))
    assert not res_pic.offered and res_pic.reason == "picture_trial_active" and pool.queries == []
    assert prime_self_active(both_on) is False

    gated = PrimeSelfDesk(pool, ON, test_open=lambda: True, now=lambda: NOW)
    res_gated = asyncio.run(gated.for_prime("t2"))
    assert not res_gated.offered and res_gated.reason == "attention_test_open" and pool.queries == []
    assert prime_self_active(OFF) is False

    # Once the picture trial closes (holdback=0), the permanent picture does NOT block step 9d
    pic_permanent = SimpleNamespace(
        prime_reads_self_enabled=True,
        understanding_reaches_prime_enabled=True,
        understanding_prime_holdback_fraction=0.0,
        prime_self_holdback_fraction=0.3,
    )
    assert prime_self_active(pic_permanent) is True
    res_ok = asyncio.run(PrimeSelfDesk(pool, pic_permanent, test_open=lambda: False, draw=lambda: 0.9, now=lambda: NOW).for_prime("t-perm"))
    assert res_ok.offered and res_ok.text is not None


def test_story_gate_rejects_pre_story_audit_and_missing_definition():
    pool_none = FakePool(definition=None)
    res_none = asyncio.run(PrimeSelfDesk(pool_none, ON, test_open=lambda: False, now=lambda: NOW).for_prime("t1"))
    assert not res_none.offered and res_none.reason == "no_definition"

    pool_audit = FakePool(definition=_def(), is_story=False)
    res_audit = asyncio.run(PrimeSelfDesk(pool_audit, ON, test_open=lambda: False, now=lambda: NOW).for_prime("t2"))
    assert not res_audit.offered and res_audit.reason == "not_a_story" and pool_audit.arms == {}


def test_shown_and_held_back_arms_and_idempotency(caplog):
    pool = FakePool(definition=_def(), showing=_showing())
    draws = iter([0.8, 0.1, 0.5])  # 0.8 >= 0.3 -> shown; 0.1 < 0.3 -> held_back; 3rd call hits ON CONFLICT
    desk = PrimeSelfDesk(pool, ON, test_open=lambda: False, draw=lambda: next(draws), now=lambda: NOW)

    with caplog.at_level(logging.DEBUG):
        shown = asyncio.run(desk.for_prime("t-shown"))
        held = asyncio.run(desk.for_prime("t-held"))
        again = asyncio.run(desk.for_prime("t-shown"))

    assert shown.offered and shown.text is not None
    assert "I am a body that waits." in shown.text
    assert "In Prime I take my time." in shown.text
    assert held.offered and held.text is None and held.reason is None
    assert not again.offered and again.reason == "already_asked"
    assert pool.arms["t-shown"]["arm"] == "shown"
    assert pool.arms["t-held"]["arm"] == "held_back"
    assert pool.arms["t-shown"]["showing_entry_id"] == "self-showing:p1"
    assert not any("shown" in r.getMessage() or "held_back" in r.getMessage() for r in caplog.records)


def test_insert_failure_returns_group_not_stored_without_logging_arm(caplog):
    pool = FakePool(definition=_def(), insert_error=RuntimeError("row=(t1, held_back)"))
    desk = PrimeSelfDesk(pool, ON, test_open=lambda: False, draw=lambda: 0.1, now=lambda: NOW)
    with caplog.at_level(logging.WARNING):
        res = asyncio.run(desk.for_prime("t1"))
    assert not res.offered and res.reason == "group_not_stored"
    assert "held_back" not in caplog.text and "RuntimeError" in caplog.text


def test_router_serves_post_and_503_when_no_desk():
    app = FastAPI()
    holder = {"desk": None}
    app.include_router(build_prime_self_router(lambda: holder["desk"]))
    client = TestClient(app)

    assert client.post(PRIME_SELF_PATH, json={"thought_id": "t1"}).status_code == 503
    pool = FakePool(definition=_def())
    holder["desk"] = PrimeSelfDesk(pool, ON, test_open=lambda: False, draw=lambda: 0.9, now=lambda: NOW)
    resp = client.post(PRIME_SELF_PATH, json={"thought_id": "t1"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["offered"] is True and "I am a body that waits." in body["text"]


def test_showing_absent_blank_definition_and_read_error():
    # Showing absent or blank -> definition-only text and showing_entry_id=None
    pool_no_show = FakePool(definition=_def(), showing=_showing(content="   "))
    desk = PrimeSelfDesk(pool_no_show, ON, test_open=lambda: False, draw=lambda: 0.9, now=lambda: NOW)
    res = asyncio.run(desk.for_prime("t-def-only"))
    assert res.offered and res.text is not None and "How I show up" not in res.text
    assert pool_no_show.arms["t-def-only"]["showing_entry_id"] is None

    # Blank definition -> no_definition
    pool_blank = FakePool(definition=_def(content="   "))
    res_blank = asyncio.run(PrimeSelfDesk(pool_blank, ON, test_open=lambda: False, now=lambda: NOW).for_prime("t-blank"))
    assert not res_blank.offered and res_blank.reason == "no_definition"

    # DB read error -> read_failed
    class BrokenPool:
        @asynccontextmanager
        async def connection(self):
            raise RuntimeError("db down")
            yield  # pragma: no cover

    res_err = asyncio.run(PrimeSelfDesk(BrokenPool(), ON, test_open=lambda: False, now=lambda: NOW).for_prime("t-err"))
    assert not res_err.offered and res_err.reason == "read_failed"
