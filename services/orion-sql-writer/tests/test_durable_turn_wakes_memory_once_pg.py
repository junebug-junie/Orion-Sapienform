"""A durable chat turn reaches chat_history_log with both halves and wakes memory exactly once, against a REAL Postgres.

Conversation threads, Patch 1 (docs/superpowers/specs/2026-12-24-conversation-threads-design.md, section 1). The Hub's own
publisher makes the events and this service's own handler reads them, so a change on either side shows here.

``ORION_TEST_PG_URI`` must be a throwaway database: this DROPS the chat tables. Run it in its own process: it needs the Hub's
``scripts`` package.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import sys
from pathlib import Path
from uuid import uuid4

import pytest

SERVICE = Path(__file__).resolve().parents[1]
HUB = SERVICE.parent / "orion-hub"
PG = os.getenv("ORION_TEST_PG_URI", "")
pytestmark = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")
WAKES = "orion:memory:turn:persisted"


class _Bus:
    enabled = True

    def __init__(self):
        self.sent = []

    async def publish(self, channel, envelope):
        self.sent.append((channel, envelope))


@pytest.fixture
def writer(monkeypatch):
    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import sessionmaker

    def forget(*packages):
        for name in [n for n in sys.modules if n.split(".")[0] in packages]:
            monkeypatch.delitem(sys.modules, name)

    # Both services call their package ``app``. The Hub's publisher is loaded first, with its own, and then forgotten.
    forget("scripts", "app")
    elsewhere = [p for p in sys.path if Path(p or ".").resolve() != SERVICE]
    monkeypatch.setattr(sys, "path", [str(HUB), *elsewhere])      # its ``app`` has no __init__, so ours would win from any place
    for key in ("VOICE_TRANSCRIPT", "VOICE_LLM", "VOICE_TTS", "COLLAPSE_INTAKE", "COLLAPSE_TRIAGE"):     # settings the Hub has no default for
        monkeypatch.setenv(f"CHANNEL_{key}", os.environ.get(f"CHANNEL_{key}") or f"test:{key.lower()}")
    importlib.import_module("scripts.chat_history")
    forget("app")
    monkeypatch.setattr(sys, "path", [str(SERVICE), str(HUB), *elsewhere])
    spec = importlib.util.spec_from_file_location("sql_writer_worker_durable_once_pg", SERVICE / "app" / "worker.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    engine = create_engine(PG)
    models = (worker.ChatHistoryLogSQL, worker.ChatMessageSQL, worker.ChatReplyRefusalSQL)
    with engine.begin() as conn:
        for model in models:
            conn.execute(text(f'DROP TABLE IF EXISTS "{model.__tablename__}"'))
    for model in models:
        model.__table__.create(engine)
    factory = sessionmaker(bind=engine)
    monkeypatch.setattr(worker, "get_session", factory)
    monkeypatch.setattr(worker, "session_factory", factory)
    monkeypatch.setattr(worker, "remove_session", lambda: None)
    monkeypatch.setattr(worker.settings, "sql_writer_aitown_routing_enabled", False)
    monkeypatch.setattr(worker.settings, "sql_writer_emit_memory_turn_persisted", True)
    monkeypatch.setattr(worker.settings, "channel_memory_turn_persisted", WAKES)
    monkeypatch.setattr(worker.settings, "sql_writer_memory_turn_row_emit_delay_sec", 0.05)
    monkeypatch.setattr(worker, "_MEMORY_TURN_EMIT_CLAIMS", {})
    worker.test_engine = engine
    yield worker
    engine.dispose()


async def _publish_durable(bus, chat_id, reply="Oh no. Which leg?", attempt=1):
    from orion.hub import turn_orchestrator
    from orion.schemas.harness_finalize import HarnessRunV1

    turn = f"{chat_id}-try-{attempt}"
    run = HarnessRunV1(run_id="h1", correlation_id=turn, session_id="s1", mode="orion", step_count=1, grounding_status="grounded",
                       compliance_verdict="completed", finalize_ran=True, final_text=reply)
    await turn_orchestrator._publish_unified_turn_chat_history(
        bus=bus, correlation_id=turn, session_id="s1", user_message="The dog's been limping since last night.", response_text=reply, payload={}, run=run,
        persist_correlation_id=chat_id, persist_attempt=attempt, open_say_act=False)


@pytest.mark.parametrize("deliver", ["in order", "backwards", "each twice"])
def test_a_durable_turn_is_saved_whole_and_wakes_memory_once(writer, deliver):
    from sqlalchemy import text

    chat_id, hub, out = str(uuid4()), _Bus(), _Bus()

    async def go():
        from orion.core.bus.codec import OrionCodec

        await _publish_durable(hub, chat_id)
        codec = OrionCodec()       # over the bus and back, as the writer really gets them
        events = [codec.decode(codec.encode(e)).envelope for _, e in hub.sent if str(getattr(e, "kind", "")).startswith("chat.history")]
        assert len(events) == 3        # her message, the reply, and the two together
        order = {"in order": events, "backwards": events[::-1], "each twice": [e for e in events for _ in (1, 2)]}[deliver]
        for event in order:
            await writer.handle_envelope(event, bus=out)
        await asyncio.sleep(0.3)

    asyncio.run(go())
    with writer.test_engine.connect() as conn:
        rows = conn.execute(text("SELECT correlation_id, source, prompt, response FROM chat_history_log")).all()
    assert [tuple(r) for r in rows] == [(chat_id, "hub_orion", "The dog's been limping since last night.", "Oh no. Which leg?")]
    woke = [e.payload for channel, e in out.sent if channel == WAKES]
    assert [(p["correlation_id"], p["initiated_by"], bool(p["prompt"]), bool(p["response"])) for p in woke] == [(chat_id, "juniper", True, True)]
