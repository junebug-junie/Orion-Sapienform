"""The keeper's call: how it is asked for, and what each kind of answer means. No database and no model. Invented words only."""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parents[1]


def _app(name: str):
    for key in list(sys.modules):
        if key == "app" or key.startswith("app."):
            del sys.modules[key]
    sys.path.insert(0, str(SERVICE_ROOT))
    return importlib.import_module(name)


ct = _app("app.chat_threads")

from orion.memory.threads.checks import Turn, Unreadable  # noqa: E402
from orion.memory.threads.keeper import KEEP_OPTIONS, CallFailed, NotAsked  # noqa: E402
from orion.schemas.chat_thread import KeeperShownV1, ThreadKeepV1  # noqa: E402

NOW = datetime(2026, 3, 2, 18, 0, tzinfo=timezone.utc)
SETTINGS = SimpleNamespace(CHAT_THREADS_KEEP_ROUTE="memory_distill", CHAT_THREADS_SEAT_WAIT_SEC=900.0, CHANNEL_CORTEX_RESULT_PREFIX="res", CHANNEL_CORTEX_REQUEST="req",
                           SERVICE_NAME="s", SERVICE_VERSION="1", NODE_NAME="n")


def result(content="", *, raw=None, meta=None, **more):
    return {"ok": bool(content), "steps": [{"result": {"LLMGatewayService": {"content": content, "raw": raw or {}, "meta": meta or {}, "model_used": "the-one-asked-for"}}}], **more}


def said(model="qwen-that-answered", finish="stop"):
    return {"model": model, "choices": [{"finish_reason": finish}]}


def test_it_reports_the_model_that_answered_and_how_long_the_model_took():
    got = ct.read_reply(result('{"moves": []}', raw=said(), meta={"pool_wait_ms": 4000}), 9000)
    assert (got.text, got.model, got.latency_ms) == ('{"moves": []}', "qwen-that-answered", 5000)


@pytest.mark.parametrize("reply, kind, why", [
    (result(raw={"error": "gpu_pool_unavailable", "details": {"reason": "shed:cabinet_hot"}}), NotAsked, "shed:cabinet_hot"),
    (result(raw={"error": "gpu_pool_unavailable", "details": {"reason": "deadline"}}), NotAsked, "deadline"),
    (result(raw={"error": "gpu_pool_recalled", "details": {"reason": "lease_owner_waiting"}}), NotAsked, "gpu_pool_recalled"),
    (result(raw={"error": "gpu_pool_unavailable", "details": {"reason": "backlog_max_age"}}), NotAsked, "backlog_max_age"),
    *((result(raw={"error": "gpu_pool_unavailable", "details": {"reason": r}}), ct.NotReached, r)
      for r in ("pool_bus_unavailable", "pool_unreachable", "unknown_class:x", "min_ctx_exceeds_class", "no_serviceable_role")),
    (result(raw={"error": "timeout", "details": {"reason": "caller_budget_exhausted"}}), ct.NotReached, "timeout"),
    (result(raw={"error": "upstream_timeout"}), ct.NotReached, "timeout"),
    (result(raw={"error": "upstream_http_4xx"}), CallFailed, "upstream_http_4xx"),
    (result("half an ans", raw=said(finish="length")), Unreadable, "cut_off"),
    (result(raw={"error": "upstream_http_5xx", "details": {"message": "x", "answer_refused": "cut_off"}}), Unreadable, "cut_off"),
    (result(raw={"error": "upstream_http_5xx", "details": {"message": "x", "answer_refused": "not_json"}}), Unreadable, "not_json"),
    (result(raw=said()), Unreadable, "no_text"),
    (result(raw={"error": "upstream_http_5xx", "details": {"message": "boom"}}), ct.NotReached, "upstream_http_5xx"),
    (result(raw={"error": "upstream_connect"}), ct.NotReached, "upstream_connect"),
    (result("words", raw={}), ct.NotReached, "does not name its model"),
    ({"ok": False, "steps": [], "error": {"message": "unknown verb"}}, ct.NotReached, "no answer"),
])
def test_what_each_answer_means(reply, kind, why):
    with pytest.raises(kind, match=why):
        ct.read_reply(reply, 1000)


def test_a_cut_off_answer_is_kept_for_the_row():
    with pytest.raises(Unreadable) as got:
        ct.read_reply(result("half an ans", raw=said(finish="length")), 1000)
    assert (got.value.raw, got.value.model, got.value.latency_ms) == ("half an ans", "qwen-that-answered", 1000)


class Bus:
    def __init__(self, reply):
        self.reply, self.sent = reply, []
        self.codec = SimpleNamespace(decode=lambda data: SimpleNamespace(ok=True, envelope=SimpleNamespace(payload=data)))

    async def rpc_request(self, channel, env, *, reply_channel, timeout_sec):
        self.sent.append((channel, env, timeout_sec))
        if isinstance(self.reply, Exception):
            raise self.reply
        return {"data": self.reply}


def test_the_call_names_the_lane_that_reaches_the_model_that_passed():
    bus = Bus(result('{"moves": []}', raw=said()))
    asyncio.run(ct.cortex_ask(bus, SETTINGS)("the prompt", dict(KEEP_OPTIONS)))
    [(channel, env, waits)] = bus.sent
    sent, options = env.payload, env.payload["options"]
    assert channel == "req" and sent["verb"] == "chat_thread_keep" and [m["content"] for m in sent["context"]["messages"]] == ["the prompt"]
    assert options["llm_route"] == "memory_distill" and options["llm_lane"] == "agent" and options["execution_lane"] == "background"
    assert options["chat_template_kwargs"] == {"enable_thinking": False} and options["return_json"] is True and options["caller_messages_verbatim"] is True
    assert options["max_tokens"] == 1200 and options["temperature"] == 0.1 and options["gateway_read_timeout_sec"] == 20.0
    assert sent["gateway_pool_wait_sec"] == 900.0 and waits > 900 + 20 + 45


def test_the_embedding_server_is_given_seconds(monkeypatch):
    made = {}
    monkeypatch.setattr(ct, "HostEmbed", lambda url, timeout_sec: made.update(url=url, timeout_sec=timeout_sec))
    ct.build_keeper(dsn="x", bus=None, settings=SimpleNamespace(**vars(SETTINGS), CRYSTALLIZER_EMBED_HOST_URL="http://embed", CRYSTALLIZER_EMBED_TIMEOUT_MS=8000))
    assert made == {"url": "http://embed", "timeout_sec": 8.0}


def test_a_silent_cortex_is_not_an_answer():
    with pytest.raises(ct.NotReached, match="TimeoutError"):
        asyncio.run(ct.cortex_ask(Bus(TimeoutError("some words")), SETTINGS)("p", dict(KEEP_OPTIONS)))


def test_a_route_that_may_reach_another_model_is_refused():
    for asked in ("metacog_background", "agent", "wonder", ""):
        assert ct.route_of(SimpleNamespace(CHAT_THREADS_KEEP_ROUTE=asked)) == "memory_distill"
    import yaml

    pool = yaml.safe_load((REPO_ROOT / "config/gpu_pool.yaml").read_text(encoding="utf-8"))
    for route in ct.ROUTES:
        assert pool["classes"][pool["routes"][route]["class"]]["roles"] == ["agent"] and pool["routes"][route]["priority"] == "system"


# --- what is due -------------------------------------------------------------------------------

SHOWN = dict(shown=KeeperShownV1(), input_sha256="x", prompt_version="p@1", finished_at=NOW)


def turn(minutes_ago, orion="Which leg?"):
    return Turn("t1", "The dog's limping.", orion, NOW - timedelta(minutes=minutes_ago))


def row(outcome="nothing", attempts=1, orion="h", read_no=1, **more):
    return ThreadKeepV1(turn_id="t1", read_no=read_no, outcome=outcome, attempts=attempts, orion_sha256=orion, **{**SHOWN, **more})


def test_when_a_turn_is_ready():
    def due(t, told=False):
        return ct.is_due(t, {}, NOW, told) is not None

    assert not due(turn(9)) and due(turn(10)) and due(turn(1), told=True)
    assert not due(turn(20, "")) and not due(turn(20, ""), told=True) and due(turn(30, ""))      # a long reply may still be coming


def test_a_turn_is_read_until_it_is_finished_or_failed_three_times():
    waiting = ThreadKeepV1(turn_id="t1", outcome="waiting", attempts=1, refused=2, asked_at=NOW)
    for before in (row("failed", 1), row("failed", 2), waiting):
        assert ct.is_due(turn(60), {1: before}, NOW, False).before == before
    for done in (row(), row("kept"), row("failed", 3)):
        assert ct.is_due(turn(60), {1: done}, NOW, False) is None


def test_a_reply_that_came_later_gets_its_own_read():
    second = ct.is_due(turn(60), {1: row("kept", orion=None)}, NOW, False)
    assert second.read_no == 2 and second.her_half_was_read
    assert ct.is_due(turn(60, ""), {1: row("kept", orion=None)}, NOW, False) is None
    assert ct.is_due(turn(60), {1: row("kept", orion=None), 2: row(read_no=2)}, NOW, False) is None
    assert not ct.is_due(turn(60), {1: row("failed", 3, orion=None)}, NOW, False).her_half_was_read


# --- the switch, and the event -----------------------------------------------------------------


def test_the_event_wakes_it_with_consolidation_off(monkeypatch):
    main = _app("app.main")
    source = Path(main.__file__).read_text(encoding="utf-8")
    assert source.index("wake_thread_keeper(env, _thread_keeper)") < source.index("if not settings.MEMORY_CONSOLIDATION_ENABLED:")
    woken = []
    keeper = SimpleNamespace(wake=woken.append)
    env = SimpleNamespace(kind="memory.turn.persisted.v1", payload={"correlation_id": "t9"})
    main.wake_thread_keeper(env, keeper)
    main.wake_thread_keeper(env, None)                                                             # it is off
    main.wake_thread_keeper(SimpleNamespace(kind="other", payload={"correlation_id": "t1"}), keeper)
    main.wake_thread_keeper(SimpleNamespace(kind="memory.turn.persisted.v1", payload={}), keeper)
    assert woken == ["t9"]


def test_the_switch_is_off_in_every_place_that_sets_it():
    """It goes on in a step of its own, after Juniper has read the three real days and said yes."""
    settings = _app("app.settings").Settings(_env_file=None)
    assert settings.CHAT_THREADS_KEEP_ENABLED is False and settings.CHAT_THREADS_KEEP_ROUTE == "memory_distill" and settings.CHAT_THREADS_SEAT_WAIT_SEC == 900
    example = (SERVICE_ROOT / ".env_example").read_text(encoding="utf-8")
    compose = (SERVICE_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    for key, value in (("CHAT_THREADS_KEEP_ENABLED", "false"), ("CHAT_THREADS_KEEP_ROUTE", "memory_distill"), ("CHAT_THREADS_SEAT_WAIT_SEC", "900")):
        assert f"\n{key}={value}\n" in example and f"- {key}=${{{key}:-{value}}}" in compose
    assert "jinja2" in (SERVICE_ROOT / "requirements.txt").read_text(encoding="utf-8")      # the keeper's prompt is a template


@pytest.mark.parametrize("guarded, outage, missing", [
    ((), None, ["leak_guard", "outage_check"]), (("chat_thread", "chat_thread_move"), object(), ["leak_guard"]),
    (("chat_thread", "chat_thread_move", "chat_thread_keep"), None, ["outage_check"]), (("chat_thread", "chat_thread_move", "chat_thread_keep"), object(), [])])
def test_the_switch_starts_nothing_before_the_guard_and_the_outage_check_are_there(monkeypatch, caplog, guarded, outage, missing):
    threads = _app("app.chat_threads")
    monkeypatch.setattr(threads.mesh_edge, "THREAD_TABLES", guarded, raising=False)
    monkeypatch.setattr(threads.importlib.util, "find_spec", lambda name: outage)
    monkeypatch.setattr(threads, "build_keeper", lambda **_: "the keeper")
    threads.STATUS.update(state="off", last_problem=None)
    assert threads.start_keeper(dsn="", bus=None, settings=SimpleNamespace(CHAT_THREADS_KEEP_ENABLED=False)) is None and threads.STATUS["state"] == "off"
    got = threads.start_keeper(dsn="", bus=None, settings=SimpleNamespace(CHAT_THREADS_KEEP_ENABLED=True))
    assert threads.what_is_missing() == missing
    if missing:
        assert got is None and threads.STATUS["state"] == "broken" and all(m in threads.STATUS["last_problem"] and m in caplog.text for m in missing)
    else:
        assert got == "the keeper" and threads.STATUS["state"] == "off"


def test_this_code_has_the_guard_and_the_outage_check():
    """The real ones, not stand-ins. Without them the switch would start nothing."""
    assert _app("app.chat_threads").what_is_missing() == []


def test_the_service_starts_the_keeper_only_through_that_check():
    source = (SERVICE_ROOT / "app/main.py").read_text(encoding="utf-8")
    assert "_thread_keeper = start_keeper(" in source and "build_keeper" not in source


def test_the_health_page_shows_a_keeper_that_is_broken():
    main = _app("app.main")
    main.CHAT_THREADS_STATUS.update(state="broken", last_problem="NotReached")
    page = asyncio.run(main.health())
    assert page["degraded"] is True and page["chat_threads"]["last_problem"] == "NotReached" and json.dumps(page)
