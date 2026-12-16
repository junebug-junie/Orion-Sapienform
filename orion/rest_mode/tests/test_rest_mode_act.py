"""skills.mesh.rest.v1 logic, and who may write the rest record."""

from __future__ import annotations

import asyncio
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.rest_mode import act
from orion.rest_mode.state import set_status
from orion.rest_mode.store import parse
from orion.rest_mode.tests.test_rest_mode_store import FakeRedis
from orion.schemas.rest_mode import RestModeStateV1

ROOT = Path(__file__).resolve().parents[3]
T = datetime(2026, 12, 16, 4, 0, tzinfo=timezone.utc)
JUNIPER = {"utterance_origin": "juniper", "policy_dispatch_only": False, "options_source": None,
           "capability_bridge": False, "workflow_subverb": False, "trigger_source": "cortex-orch"}


def ask(redis, args, origin=JUNIPER, now=T):
    return asyncio.run(act.mark(args=args, origin=origin, redis_of=lambda: redis, correlation_id="trace-1", now=now))


def test_rest_then_wake_each_carry_the_trace():
    redis = FakeRedis()
    assert ask(redis, {"host": "circe", "action": "rest"})["status"] == "marked"
    assert ask(redis, {"host": "circe", "action": "rest"})["status"] == "unchanged", "a double click is one rest"
    out = ask(redis, {"host": "circe", "action": "wake"}, now=T + timedelta(hours=1))
    assert (out["status"], out["host_status"]) == ("marked", "waking")
    assert [(t.to_status, t.by, t.correlation_id) for t in parse(redis.raw).transitions] == [
        ("resting", "juniper", "trace-1"), ("waking", "juniper", "trace-1")]


def test_a_heartbeat_change_has_no_trace():
    state = set_status(RestModeStateV1(), "circe", "resting", now=T, by="heartbeat")
    assert state.transitions[0].correlation_id is None


@pytest.mark.parametrize("origin", [None, {**JUNIPER, "utterance_origin": "orion"},
                                    {**JUNIPER, "policy_dispatch_only": True}, {**JUNIPER, "capability_bridge": True}])
def test_only_juniper_may_ask(origin):
    redis = FakeRedis()
    assert ask(redis, {"host": "circe", "action": "rest"}, origin=origin)["reason"] == "origin_not_allowed"
    assert redis.raw is None


@pytest.mark.parametrize("args", [{}, {"host": "athena", "action": "rest"}, {"host": "circe", "action": "off"},
                                  {"host": "circe", "action": "rest", "force": True}])
def test_bad_arguments_write_nothing(args):
    redis = FakeRedis()
    assert ask(redis, args)["reason"] == "bad_arguments" and redis.raw is None


def test_a_write_that_fails_says_so():
    def gone():
        raise RuntimeError("bus not connected")

    out = asyncio.run(act.mark(args={"host": "circe", "action": "rest"}, origin=JUNIPER, redis_of=gone, correlation_id="c"))
    assert (out["status"], out["reason"]) == ("failed", "write_failed:RuntimeError")


def test_only_the_verb_and_the_heartbeat_check_write_the_rest_record():
    """The Hub wrote the record itself in Patch 1, so a rest had no cortex trace. A third writer needs a review."""
    writers = set()
    for top in ("orion", "services", "scripts"):
        for path in (ROOT / top).rglob("*.py"):
            if "tests" in path.parts or path.name in ("store.py", "state.py") and path.parent.name == "rest_mode":
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            rel = path.relative_to(ROOT).as_posix()
            # The key has one spelling, in the schema. Anyone else must import the name, so the checks below see them.
            assert "orion:mesh:rest_mode" not in re.sub(r'""".*?"""|#[^\n]*', "", text, flags=re.S) or rel == "orion/schemas/rest_mode.py", rel
            if "rest_mode" not in text and "REST_MODE_REDIS_KEY" not in text:
                continue
            if ("rest_store.update(" in text or re.search(r"\.(set|setex|getset|delete|unlink)\(\s*REST_MODE_REDIS_KEY", text)
                    or any("import" in line and "orion.rest_mode.store" in line and "update" in line
                           for line in text.splitlines())):
                writers.add(rel)
    assert writers == {"orion/rest_mode/act.py", "services/orion-equilibrium-service/app/service.py"}
