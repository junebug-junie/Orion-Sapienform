"""One turn with one planted word, from Hub to the model and back: nothing that outlives the turn holds it.

"Just me" and "Don't keep what is said" at the car. Juniper's own turn, so no fence takes anything away. Hub's real turn makes the two requests.
Each service then runs in its own process on what the service before it really sent (orion/common_ground/tests/walk_stage.py), and every way
out is watched: SQL, files, Redis, the log, and the bus. The same walk with the words kept must find the word in the records that hold it
today. So a test that watches the wrong thing fails too."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.not_kept import is_marked
from test_car_door import drive  # noqa: F401 -- the fixture
from test_car_door_turn import at_the_car
from test_listener_fence_hub import mark

ROOT = Path(__file__).resolve().parents[3]
WORD = "quillfeather"
MESSAGE = f"My sister Ada has a {WORD} on her arm and I am scared. Is that something to worry about?"
FOLDER = {"thought": "orion-thought", "cortex": "orion-cortex-exec", "recall": "orion-recall", "gateway": "orion-llm-gateway",
          "governor": "orion-harness-governor"}


def _kinds():
    channels = yaml.safe_load((ROOT / "orion/bus/channels.yaml").read_text(encoding="utf-8"))["channels"]
    return {c["name"]: c.get("kind") for c in channels}


KINDS = _kinds()


def goes_to_somebody(channel: str) -> bool:
    """A request or its answer. Everything else on the bus is a record: some service stores it."""
    for name, kind in KINDS.items():
        if name == channel or (name.endswith("*") and channel.startswith(name[:-1])):
            return kind in ("request", "result")
    return channel.startswith("back")


def stage(name, given, tmp_path):
    folder = tmp_path / name
    folder.mkdir()
    (folder / "in.json").write_text(json.dumps(given))
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "LANG", "VIRTUAL_ENV")}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(ROOT), POSTGRES_URI="postgresql://walk.invalid/x", DATABASE_URL="postgresql://walk.invalid/x",
               SUBSTRATE_FELT_STATE_DATABASE_URL="postgresql://walk.invalid/x", ENABLE_CHAT_ATTENTION_SALIENCE_TRACE="true",
               RECALL_DEBUG_DUMP_TOP_N="5", LOG_LEVEL="DEBUG", ORION_BUS_ENABLED="false")
    done = subprocess.run([sys.executable, str(ROOT / "orion/common_ground/tests/walk_stage.py"), name, str(folder / "in.json"), str(folder / "out.json")],
                          cwd=ROOT / "services" / FOLDER[name], env=env, capture_output=True, text=True, timeout=240)
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads((folder / "out.json").read_text())


def leaves(out) -> set[str]:
    """Where the word stays after the turn."""
    found = {f"{way}: {where[:90]}" for way in ("sql", "file", "redis", "log") for where, what in out[way] if WORD in f"{where} {what}"}
    return found | {f"bus: {channel}" for channel, data in out["bus"] if WORD in data and not goes_to_somebody(channel)}


def asked(out, part: str):
    """The request this service sent on, as it went over the bus."""
    return next(json.loads(body) for channel, body, _marked in out["asked"] if part in channel.lower() and WORD in body)


async def walk(monkeypatch, drive, tmp_path, *, keep):  # noqa: F811
    await drive.choose(who="just_me", keep=keep)
    hub, _ = await at_the_car(monkeypatch, drive, user_message=MESSAGE)
    assert WORD in hub.stance.model_dump_json() and WORD in hub.run.user_message

    def sent(kind, model):
        return BaseEnvelope(kind=kind, source=ServiceRef(name="hub"), correlation_id="00000000-0000-4000-8000-0000000000c1", reply_to="back:1",
                            payload=model.model_dump(mode="json"), trace={} if keep else {"keep_nothing": True}).model_dump(mode="json")
    found = {"hub": {f"bus: {channel}" for channel, e in hub.published if WORD in e.model_dump_json()}}
    asks = sent("stance.react.request.v1", hub.stance)
    for stand_in in ("curiosity_run", "recall"):    # test_listener_fence_hub puts a mark where Hub puts her words for the lookup
        asks = json.loads(json.dumps(asks).replace(mark(stand_in), MESSAGE))
    outs = {"thought": stage("thought", asks, tmp_path)}
    outs["cortex"] = stage("cortex", asked(outs["thought"], "cortex"), tmp_path)
    outs["recall"] = stage("recall", asked(outs["cortex"], "recall"), tmp_path)
    outs["gateway"] = stage("gateway", asked(outs["cortex"], "llm"), tmp_path)
    outs["governor"] = stage("governor", sent("harness.run.request.v1", hub.run), tmp_path)
    for name, out in outs.items():
        for channel, body, marked in out["asked"]:
            if marked is not None:
                assert marked is not keep and is_marked(json.loads(body)["trace"]) is not keep, f"{name} -> {channel}"
    return {**found, **{name: leaves(out) for name, out in outs.items()}}, outs


@pytest.mark.asyncio
async def test_nothing_that_outlives_the_turn_holds_the_word(monkeypatch, drive, tmp_path):  # noqa: F811
    found, _outs = await walk(monkeypatch, drive, tmp_path, keep=False)
    assert {name: sorted(where) for name, where in found.items() if where} == {}


@pytest.mark.asyncio
async def test_the_same_walk_finds_it_when_the_words_are_kept(monkeypatch, drive, tmp_path):  # noqa: F811
    found, _outs = await walk(monkeypatch, drive, tmp_path, keep=True)
    print({k: sorted(v) for k, v in found.items()})
    everywhere = " ".join(f"{name} {where}" for name, places in found.items() for where in places)
    for record in ("hub bus: orion:chat:history:turn", "recall sql: INSERT INTO recall_telemetry", "cortex sql: INSERT INTO attention_salience_trace",
                   "cortex bus: orion:attention:schema", "governor bus: orion:harness:run:artifact"):
        assert record in everywhere, record
