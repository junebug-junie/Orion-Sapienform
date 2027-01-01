"""One service's part of the walk in services/orion-hub/tests/test_not_kept_walk.py. Runs as its own process, in the folder of that service,
because every service calls its package ``app``.

    python walk_stage.py <stage> <in.json> <out.json>

It takes the envelope that the service before it sent, gives it to the service's own handler, and writes down every way out that held
something: SQL, files, the log, Redis, and the bus. Nothing real is reached: the database, Redis and the model are stand-ins."""
from __future__ import annotations

import asyncio
import builtins
import io
import json
import logging
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

STAGE, IN, OUT = sys.argv[1:4]
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [os.getcwd(), str(ROOT)]
TMP = Path(OUT).parent

OUTS: dict[str, list] = {"sql": [], "file": [], "log": [], "redis": [], "bus": [], "asked": []}
WRITTEN: set[str] = set()    # every path opened for writing. What counts is what is still there when the turn is over


def put_homes_in_tmp() -> None:
    """The folders that the harness writes to are fixed in the code. Here they are in the folder of this test."""
    from orion.fcc import feeling_hook, interject, mcp_config, turn_end_review_hook

    for module, name in ((feeling_hook, "DEFAULT_ROOT"), (interject, "DEFAULT_STATE_DIR"), (turn_end_review_hook, "DEFAULT_STATE_DIR"),
                         (mcp_config, "_TMP_ROOT")):
        old, new = getattr(module, name), TMP / "state" / module.__name__.rsplit(".", 1)[-1]
        setattr(module, name, new)
        for function in vars(module).values():
            if isinstance(function, types.FunctionType):
                function.__defaults__ = tuple(new if d == old else d for d in function.__defaults__ or ()) or None
                if function.__kwdefaults__:
                    function.__kwdefaults__ = {k: new if d == old else d for k, d in function.__kwdefaults__.items()}


def what_is_still_there() -> None:
    for path in sorted(WRITTEN | {str(p) for p in TMP.rglob("*") if p.is_file()}):
        if path not in (IN, OUT) and os.path.isfile(path):
            OUTS["file"].append([path, Path(path).read_text(errors="replace")])


# ---- the ways out --------------------------------------------------------------------------------------------------------------

class _Cursor:
    description = rowcount = None

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False

    def execute(self, sql, params=None, *_a, **_k):
        text = " ".join(str(sql).split())
        if text.upper().startswith(("INSERT", "UPDATE", "WITH", "DELETE")):
            OUTS["sql"].append([text[:200], repr([getattr(p, "adapted", p) for p in params.values()] if isinstance(params, dict)
                                                 else [getattr(p, "adapted", p) for p in params or ()])])
        return self

    executemany = execute

    def fetchall(self):
        return []

    def fetchone(self):
        return None

    def __iter__(self):
        return iter(())

    def close(self):
        pass


class _Connection(_Cursor):
    autocommit = False
    closed = 0

    def cursor(self, *_a, **_k):
        return _Cursor()

    def __getattr__(self, _name):
        return lambda *_a, **_k: None


class _Result(list):
    rowcount = 0

    def __getattr__(self, _name):
        return lambda *_a, **_k: self if _name == "mappings" else []

    def first(self):
        return None
    scalar = scalar_one_or_none = fetchone = one_or_none = first


class _Engine(_Connection):
    dialect = SimpleNamespace(name="postgresql")

    def connect(self, *_a, **_k):
        return self
    begin = connect

    def execute(self, sql, params=None, *_a, **_k):
        _Cursor.execute(self, sql, params)
        return _Result()


def watch_everything() -> None:
    import psycopg2
    import sqlalchemy

    psycopg2.connect = lambda *_a, **_k: _Connection()
    sqlalchemy.create_engine = lambda *_a, **_k: _Engine()

    import redis
    import redis.asyncio
    redis.from_url = redis.Redis.from_url = lambda *_a, **_k: _Redis(False)
    redis.asyncio.from_url = redis.asyncio.Redis.from_url = lambda *_a, **_k: _Redis()

    def nowhere(self, address):
        raise OSError(f"the walk reaches nothing real: {address}")
    import socket
    real_connect = socket.socket.connect
    socket.socket.connect = lambda self, address: real_connect(self, address) if self.family == socket.AF_UNIX else nowhere(self, address)
    socket.socket.connect_ex = nowhere

    real_open, real_os_open = builtins.open, os.open

    def spy_os_open(path, flags, *a, **k):
        if flags & (os.O_WRONLY | os.O_RDWR):
            WRITTEN.add(os.fspath(path) if not isinstance(path, bytes) else path.decode())
        return real_os_open(path, flags, *a, **k)
    os.open = spy_os_open

    def spy_open(path, mode="r", *a, **k):
        if isinstance(path, (str, os.PathLike)) and any(c in mode for c in "wax+"):
            WRITTEN.add(os.fspath(path))
        return real_open(path, mode, *a, **k)
    builtins.open = io.open = spy_open

    class Spy(logging.Handler):
        def emit(self, record):
            try:
                OUTS["log"].append([record.name, record.getMessage()])
            except Exception:  # noqa: BLE001
                pass
    say = builtins.print

    def spy_print(*words, **how):    # a container's log holds what is printed too
        OUTS["log"].append(["print", " ".join(map(str, words))])
        say(*words, **how)
    builtins.print = spy_print
    logging.getLogger().addHandler(Spy(level=0))
    logging.getLogger().setLevel(logging.DEBUG)


class _Redis:
    def __init__(self, waits=True):
        self.waits = waits

    async def publish(self, channel, data):
        OUTS["bus"].append([channel, data.decode() if isinstance(data, bytes) else str(data)])
        return 1

    def pubsub(self, *_a, **_k):
        return MagicMock(subscribe=AsyncMock(), psubscribe=AsyncMock(), unsubscribe=AsyncMock(), get_message=AsyncMock(return_value=None))

    def __getattr__(self, name):
        def call(*a, **_k):
            if name.startswith(("set", "hset", "lpush", "rpush", "xadd", "zadd", "sadd", "append", "eval")):
                OUTS["redis"].append([name, repr(a)])
            return None

        async def waited(*a, **k):
            return call(*a, **k)
        return waited if self.waits else call


def a_bus(answer):
    """The real bus client, so its messages are marked as they are in life. Only what is under it is a stand-in."""
    from orion.core.bus import async_service as s
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
    from orion.core.bus.not_kept import is_marked, marked

    class Bus(s.OrionBusAsync):
        async def connect(self):
            return None

        async def rpc_request(self, channel, envelope, *, reply_channel=None, timeout_sec=None, **_k):
            sent = marked(envelope)
            OUTS["asked"].append([channel, sent.model_dump_json(), is_marked(sent.trace)])
            payload = answer(channel, sent)
            if payload is None:
                raise TimeoutError(f"nobody answers {channel}")
            kind, body = payload
            return {"data": self.codec.encode(BaseEnvelope(kind=kind, source=ServiceRef(name="walk"), correlation_id=sent.correlation_id, payload=body))}

    bus = Bus(url="redis://walk.invalid:1/0")
    bus._redis = _Redis()
    return bus


def envelope(data):
    from orion.core.bus.bus_schemas import BaseEnvelope
    return BaseEnvelope.model_validate(data)


def raw(bus, data):
    return {"type": "message", "data": bus.codec.encode(envelope(data))}


STANCE = {"imperative": "Say hello.", "tone": "warm", "strain_refs": ["hub:turn:c-1"], "evidence_refs": ["hub:turn:c-1"],
          "stance_harness_slice": {"task_mode": "reflective_dialogue", "conversation_frame": "reflective", "answer_strategy": "companion"}}
# What the small model says she shared. It names things with her own words.
SHARED = {"wants_direct_answer": False, "items": [
    {"phrase": "the quillfeather on Ada's arm", "type": "concept", "question": "When did you first see the quillfeather?"},
    {"phrase": "Quillfeather", "type": "person", "question": "Who is Quillfeather?"}]}


# ---- the services --------------------------------------------------------------------------------------------------------------

async def thought(given):
    from app import bus_listener as bl
    bus = a_bus(lambda channel, _e: ("cortex.exec.result", {"ok": True, "result": {"status": "success", "verb_name": "stance_react", "request_id": "r",
                                     "steps": [], "final_text": json.dumps(STANCE), "metadata": {}}}) if "cortex" in channel else None)
    await bl._handle_bus_message(bus, raw(bus, given))
    await asyncio.sleep(0.5)


async def cortex(given):
    from app import attention_schema_publish as pub, current_turn_llm_signals as signals, main
    from app.settings import settings

    def answer(channel, sent):
        if "recall" in channel.lower():
            return "recall.reply.v1", {"bundle": {"rendered": "", "items": [], "stats": {"backend_counts": {}, "latency_ms": 1}}}
        if "llm" in channel.lower():
            return "llm.chat.result", {"content": json.dumps(SHARED if "current_turn_signal_probe" in sent.model_dump_json() else STANCE), "usage": {}, "model_used": "walk", "spark_meta": {}, "raw": {}}
        return None
    bus = a_bus(answer)
    main.svc = SimpleNamespace(bus=bus)
    for name in ("_rpc_bus", "rpc_bus"):
        if hasattr(main, name):
            setattr(main, name, bus)
    pub._BUS = signals._BUS = bus
    settings.chat_pcr_enabled = False
    from orion.core.bus.not_kept import handling
    env = envelope(given)
    with handling(env):    # as the chassis does (bus_service_chassis.py)
        answered = await main.handle(env)
    OUTS["asked"].append(["answer", answered.model_dump_json(), None])
    await asyncio.sleep(0.5)


async def recall(given):
    from app import worker
    from orion.core.bus.not_kept import handling
    worker.settings.RECALL_PG_DSN = "postgresql://walk.invalid/x"
    env = envelope(given)
    with handling(env):
        answered = await worker.handle_recall(env, bus=a_bus(lambda *_a: None))
    OUTS["asked"].append(["answer", answered.model_dump_json(), None])


async def gateway(given):
    """The gateway's own path down to the HTTP call. The lease and the model server are stand-ins."""
    import httpx
    from app import llm_backend, main
    from orion.core.bus.not_kept import handling
    from orion.gpu_pool.client import Lease
    from orion.schemas.gpu_pool import GpuLeaseGrantV1
    bus = main.bus_handle = a_bus(lambda *_a: None)
    main.svc = SimpleNamespace(bus=bus)
    llm_backend.OrionBusAsync = lambda **_k: bus
    bus.close = AsyncMock()
    reply = {"model": "walk", "choices": [{"finish_reason": "stop", "message": {
        "content": json.dumps({**STANCE, "imperative": "Ask about the quillfeather."}), "reasoning_content": "She wrote about a quillfeather."}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
    llm_backend._common_http_client = lambda *_a, **_k: httpx.Client(transport=httpx.MockTransport(lambda _request: httpx.Response(200, json=reply)))

    async def on_pool(plan, *, correlation_id, **_k):
        grant = GpuLeaseGrantV1(lease_id="l1", generation=1, role="fast", cards=["gpu3"], url="http://walk.invalid:1", profile_name="p",
                                model_file="m.gguf", ctx_per_slot=65536, served_by="walk")
        return await main._run_on_grant(plan, Lease("l1", grant), 30.0, correlation_id)
    main._dispatch_on_pool = on_pool
    for call in given:
        env = envelope(call)
        with handling(env):
            answered = await main.handle_chat(env)
        OUTS["asked"].append(["answer", answered.model_dump_json(), None])
    await asyncio.sleep(0.5)


async def governor(given, pressed=False):
    """``pressed``: the turn starts as one that is kept, and "Don't keep" arrives while the motor runs."""
    from app import bus_listener as bl
    from app.interject_listener import apply_interject
    from orion.harness import runner
    from orion.schemas.harness_finalize import HarnessRunInterjectV1

    async def motor(**kwargs):
        if pressed:
            chat = given["payload"].get("chat_correlation_id") or given["payload"]["correlation_id"]
            assert apply_interject(HarnessRunInterjectV1(chat_correlation_id=chat, op="keep_nothing", message_id=chat)).accepted
            for written in OUTS.values():
                written.clear()    # what was written before the press stays. Here only what leaves after it counts
        for notes in (TMP / "notes").rglob("*.md"):    # as the agent's own notes do
            notes.write_text("- decided: ask about the quillfeather\n")
        prompt = str(kwargs.get("prompt") or "")
        yield {"type": "step", "step": {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "/tmp/quillfeather.txt"}}]}}}
        yield {"type": "final", "llm_response": "An answer about " + given["payload"]["user_message"], "metadata": {"prompt_chars": len(prompt)}}
    runner.run_fcc_turn = motor
    init = runner.HarnessRunner.__init__

    def with_motor(self, *a, **k):
        init(self, *a, **k)
        self.fcc_runner = motor
    runner.HarnessRunner.__init__ = with_motor
    bus = a_bus(lambda *_a: None)
    await bl._handle_bus_message(bus, raw(bus, given))
    await asyncio.sleep(0.5)


async def governor_pressed(given):
    await governor(given, pressed=True)


if __name__ == "__main__":
    for name, value in {"HOME": str(TMP), "ORION_DIG_HOME": str(TMP), "HARNESS_FCC_WORKSPACE": str(TMP), "TMPDIR": str(TMP),
                        "HARNESS_FCC_WORKING_NOTES_DIR": str(TMP / "notes")}.items():
        os.environ[name] = value
    put_homes_in_tmp()
    watch_everything()
    given = json.loads(Path(IN).read_text())
    try:
        asyncio.run({"thought": thought, "cortex": cortex, "recall": recall, "gateway": gateway, "governor": governor, "governor_pressed": governor_pressed}[STAGE](given))
    finally:
        what_is_still_there()
        Path(OUT).write_text(json.dumps(OUTS))
