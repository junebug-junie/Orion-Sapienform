"""Gate: town sim bridge caps, source forgery, outbox ack (living-world A7/A8)."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.codec import OrionCodec
from orion.embodiment.town_sim_bridge import TownSimBridge
from orion.schemas.town_sim import TownSimEventRequestV1


def _request(**kwargs):
    base = dict(
        correlation_id="req-1",
        world_id="world",
        source=kwargs.pop("source", "juniper"),
        kind="delivery",
        title="Parts arrived",
        effects=[{"op": "stock_delta", "target": "workshop.parts", "value": 3}],
        requested_by="operator",
    )
    base.update(kwargs)
    return TownSimEventRequestV1(**base)


def _bridge(**settings):
    defaults = dict(
        town_orion_events_per_day=5,
        town_mirror_per_day=3,
        town_orion_open_quests_max=2,
        town_orion_propose_enabled=False,
        town_sim_enabled=True,
    )
    defaults.update(settings)
    worker = SimpleNamespace(
        _world_id="world",
        _bus=SimpleNamespace(codec=OrionCodec()),
        _settings=SimpleNamespace(**defaults),
        _service_ref=lambda: ServiceRef(name="orion-embodiment"),
        _stop=__import__("asyncio").Event(),
    )
    return TownSimBridge(worker)


@pytest.mark.asyncio
async def test_source_forgery_refused_before_convex(monkeypatch):
    from orion.embodiment import aitown_client

    calls = []
    monkeypatch.setattr(aitown_client, "convex_mutation", lambda *a, **k: calls.append(a))
    with pytest.raises(ValueError, match="producer/source"):
        await _bridge().inject(_request(source="juniper"), "orion-cortex-exec")
    assert calls == []


@pytest.mark.asyncio
async def test_a7_orion_sixth_event_refused(monkeypatch):
    from orion.embodiment import aitown_client

    calls = []

    def mutation(path, args):
        calls.append((path, args))
        return {"accepted": True, "eventId": f"e{len(calls)}"}

    monkeypatch.setattr(aitown_client, "convex_mutation", mutation)
    b = _bridge()
    for i in range(5):
        await b.inject(
            _request(source="orion", correlation_id=f"c{i}", title=f"e{i}"),
            "orion-cortex-exec",
        )
    with pytest.raises(ValueError, match="orion daily event cap"):
        await b.inject(_request(source="orion", correlation_id="c6", title="sixth"), "orion-cortex-exec")
    assert len(calls) == 5
    assert all(c[0] == "sim/events:inject" for c in calls)
    assert calls[0][1]["event"]["source"] == "orion"


@pytest.mark.asyncio
async def test_a7_juniper_inject_accepted(monkeypatch):
    from orion.embodiment import aitown_client

    calls = []

    def mutation(path, args):
        calls.append((path, args))
        return {"accepted": True, "eventId": "j1"}

    monkeypatch.setattr(aitown_client, "convex_mutation", mutation)
    result = await _bridge().inject(_request(source="juniper"), "orion-hub")
    assert result["accepted"] is True
    assert calls[0][1]["event"]["source"] == "juniper"


@pytest.mark.asyncio
async def test_publish_does_not_ack_storage(monkeypatch):
    from orion.embodiment import aitown_client

    b = _bridge()
    b._emit = AsyncMock()
    calls = []
    payload = dict(
        id="world:scene",
        world_id="world",
        scene_id="scene",
        participants=["a", "b"],
        purpose="breeze",
        legal_results=[],
        chosen_results=[],
        effects_applied=[],
        seed=1,
        status="resolved",
        transcript=[],
    )

    def query(path, args):
        if path.endswith("pendingOutbox"):
            return [{"_id": "outbox", "kind": "town.sim.scene.resolved.v1", "payload": payload}]
        return []

    monkeypatch.setattr(aitown_client, "convex_query", query)
    monkeypatch.setattr(aitown_client, "convex_mutation", lambda path, args: calls.append(path))
    await b.poll_once()
    assert b._emit.await_count == 1
    # Publish alone still does not ack; expireOverdue runs each poll.
    assert calls == ["sim/predict:expireOverdue"]


@pytest.mark.asyncio
async def test_untrusted_ack_cannot_retire_outbox(monkeypatch):
    from orion.embodiment import aitown_client

    b = _bridge()
    calls = []
    monkeypatch.setattr(aitown_client, "convex_mutation", lambda *args, **k: calls.append(args))
    env = BaseEnvelope(
        kind="town.sim.stored.v1",
        source=ServiceRef(name="orion-hub"),
        payload={
            "world_id": "world",
            "event_id": "scene",
            "record_kind": "town.sim.scene.resolved.v1",
        },
    )
    await b.stored({"data": b.bus.codec.encode(env)})
    assert not calls


@pytest.mark.asyncio
async def test_sql_writer_ack_retires_outbox(monkeypatch):
    from orion.embodiment import aitown_client

    b = _bridge()
    calls = []
    monkeypatch.setattr(aitown_client, "convex_mutation", lambda *args, **k: calls.append(args))
    env = BaseEnvelope(
        kind="town.sim.stored.v1",
        source=ServiceRef(name="orion-sql-writer"),
        payload={
            "world_id": "world",
            "event_id": "scene-1",
            "record_kind": "town.sim.scene.resolved.v1",
        },
    )
    await b.stored({"data": b.bus.codec.encode(env)})
    assert calls == [
        ("sim/predict:acknowledge", {"eventId": "scene-1", "kind": "town.sim.scene.resolved.v1"})
    ]


def test_mirror_requires_provenance_and_quest_requires_goal():
    with pytest.raises(ValueError):
        _request(source="mirror")
    with pytest.raises(ValueError):
        TownSimEventRequestV1.model_validate({**_request().model_dump(), "kind": "quest"})


def test_a8_wall_channels_are_not_chat_or_memory():
    """Structural A8: town sim bus kinds never share chat/crystallization rails."""
    from pathlib import Path

    # CI runs pytest with cwd=services/orion-embodiment; resolve from this file.
    repo_root = Path(__file__).resolve().parents[3]
    channels = (repo_root / "orion" / "bus" / "channels.yaml").read_text()
    assert "orion:town:sim:scene:resolved" in channels
    assert "orion:town:sim:prediction:scored" in channels
    # Town sim traffic must not land on social/chat turn channels.
    block = channels[channels.index("orion:town:sim:event:request") : channels.index("orion:town:sim:stored") + 200]
    assert "orion:chat:social:turn" not in block
    assert "memory_crystallizations" not in block
    migration = (repo_root / "services" / "orion-sql-db" / "manual_migration_town_sim_v1.sql").read_text()
    assert "orion_readonly must not SELECT" in migration
    assert not any(line.strip().upper().startswith("GRANT ") for line in migration.splitlines())


@pytest.mark.asyncio
async def test_ack_uses_bare_scene_id_not_composite_payload_id(monkeypatch):
    """Regression for Orion PR #4560 r1: outbox eventId is bare conversationId."""
    from orion.embodiment import aitown_client
    from orion.schemas.town_sim import TownSimSceneResolvedV1, TownSimStoredV1

    scene = TownSimSceneResolvedV1(
        id="world:scene-1",
        world_id="world",
        scene_id="scene-1",
        participants=["a", "b"],
        purpose="breeze",
        legal_results=[],
        chosen_results=[],
        effects_applied=[],
        seed=1,
        status="resolved",
    )
    row = scene.model_dump(mode="json")
    # Mirror sql-writer ack selection.
    event_id = str(row.get("scene_id") or "")
    assert event_id == "scene-1"
    assert event_id != row["id"]
    stored = TownSimStoredV1(
        world_id=row["world_id"],
        event_id=event_id,
        record_kind="town.sim.scene.resolved.v1",
    )
    b = _bridge()
    calls = []
    monkeypatch.setattr(aitown_client, "convex_mutation", lambda *a, **k: calls.append(a))
    env = BaseEnvelope(
        kind="town.sim.stored.v1",
        source=ServiceRef(name="orion-sql-writer"),
        payload=stored.model_dump(mode="json"),
    )
    await b.stored({"data": b.bus.codec.encode(env)})
    assert calls == [
        ("sim/predict:acknowledge", {"eventId": "scene-1", "kind": "town.sim.scene.resolved.v1"})
    ]


@pytest.mark.asyncio
async def test_propose_event_includes_town_state_brief(monkeypatch):
    from orion.embodiment import aitown_client

    b = _bridge(town_orion_propose_enabled=True)
    seen = {}

    def query(path, args):
        assert path == "sim/state:snapshot"
        return {
            "state": {
                "minute": 12,
                "characters": {"cam_lin": {}, "sofia_bell": {}},
                "places": {"diner": {}, "workshop": {}},
                "stock": {"workshop.parts": 3},
            },
            "events": [{"kind": "delivery", "title": "Parts", "place": "workshop"}],
        }

    async def rpc_request(channel, env, reply_channel=None, timeout_sec=None):
        seen["payload"] = env.payload
        return {"data": b.bus.codec.encode(BaseEnvelope(kind="x", source=ServiceRef(name="cortex"), payload={}))}

    monkeypatch.setattr(aitown_client, "convex_query", query)
    b.bus.rpc_request = rpc_request
    b.settings.cortex_request_channel = "orion:cortex:exec:request"
    b.settings.cortex_result_prefix = "orion:cortex:exec:result"
    await b.propose_event()
    ctx = seen["payload"]["context"]
    brief = __import__("json").loads(ctx["user_message"])
    assert "cam_lin" in brief["people"]
    assert "diner" in brief["places"]
    assert "workshop.parts" in brief["stock_keys"]


@pytest.mark.asyncio
async def test_forecast_includes_town_state_and_legal_meanings(monkeypatch):
    """Orion PR #4560 r2: town_forecast must not see only the bare open request."""
    from orion.embodiment import aitown_client

    b = _bridge()
    seen = {}
    submit = []

    def query(path, args):
        assert path == "sim/state:snapshot"
        return {
            "state": {
                "minute": 40,
                "characters": {
                    "cam_lin": {"beliefs": {"sofia_owes_parts": True}},
                    "sofia_bell": {},
                },
                "places": {"workshop": {}},
                "stock": {"workshop.parts": 1},
            },
            "events": [],
        }

    def mutation(path, args):
        submit.append((path, args))
        return {"ok": True}

    async def rpc_request(channel, env, reply_channel=None, timeout_sec=None):
        seen["payload"] = env.payload
        # Cortex returns legal+none probabilities as JSON text in result.
        body = {"result": {"text": '{"success": 0.6, "none": 0.4}'}}
        return {
            "data": b.bus.codec.encode(
                BaseEnvelope(kind="x", source=ServiceRef(name="cortex"), payload=body)
            )
        }

    monkeypatch.setattr(aitown_client, "convex_query", query)
    monkeypatch.setattr(aitown_client, "convex_mutation", mutation)
    b.bus.rpc_request = rpc_request
    b.settings.cortex_request_channel = "orion:cortex:exec:request"
    b.settings.cortex_result_prefix = "orion:cortex:exec:result"
    await b.forecast(
        {
            "targetId": "quest-1",
            "request": {
                "kind": "quest",
                "purpose": "quest_step",
                "legal": ["success"],
                "legal_meanings": {
                    "success": "quest goal conditions hold before deadline",
                    "none": "quest fails",
                },
                "participants": ["cam_lin", "sofia_bell"],
                "title": "Fetch parts",
            },
        }
    )
    brief = __import__("json").loads(seen["payload"]["context"]["user_message"])
    assert brief["request"]["legal"] == ["success"]
    assert "success" in brief["request"]["legal_meanings"]
    assert "none" in brief["request"]["legal_meanings"]
    assert "cam_lin" in brief["people"]
    assert brief["beliefs"][0]["who"] == "cam_lin"
    assert submit == [
        ("sim/predict:submit", {"targetId": "quest-1", "probabilities": {"success": 0.6, "none": 0.4}})
    ]


@pytest.mark.asyncio
async def test_quest_open_stores_participants_and_meanings(monkeypatch):
    from orion.embodiment import aitown_client
    from orion.schemas.town_sim import TownConditionV1, TownQuestSpecV1

    opens = []

    def mutation(path, args):
        if path == "sim/events:inject":
            return {"accepted": True, "eventId": "ev-quest"}
        if path == "sim/predict:open":
            opens.append(args)
            return {"ok": True}
        raise AssertionError(path)

    monkeypatch.setattr(aitown_client, "convex_mutation", mutation)
    monkeypatch.setattr(aitown_client, "convex_query", lambda path, args=None: {"state": {"quests": {}}})
    quest = TownQuestSpecV1(
        goal=[TownConditionV1(kind="stock", target="workshop.parts", cmp=">=", value=5)],
        participants=["cam_lin", "sofia_bell"],
        deadline_in_minutes=60,
    )
    await _bridge().inject(
        _request(source="orion", kind="quest", title="Parts run", quest=quest),
        "orion-cortex-exec",
    )
    assert opens and opens[0]["targetId"] == "ev-quest"
    req = opens[0]["request"]
    assert req["participants"] == ["cam_lin", "sofia_bell"]
    assert req["legal_meanings"]["success"]
    assert req["goal"][0]["target"] == "workshop.parts"


def _quest_spec():
    from orion.schemas.town_sim import TownConditionV1, TownQuestSpecV1

    return TownQuestSpecV1(
        goal=[TownConditionV1(kind="stock", target="workshop.parts", cmp=">=", value=5)],
        participants=["cam_lin"],
        deadline_in_minutes=60,
    )


def _snapshot_with(**status_by_quest):
    # Mimics sim/state:snapshot: quests keyed by id, each with a status.
    def query(path, args=None):
        assert path == "sim/state:snapshot"
        return {"state": {"quests": {q: {"status": s} for q, s in status_by_quest.items()}}}

    return query


def _accept_mutation():
    calls = []

    def mutation(path, args):
        calls.append(path)
        if path == "sim/events:inject":
            return {"accepted": True, "eventId": "eq-1"}
        return {"ok": True}

    return calls, mutation


@pytest.mark.asyncio
async def test_orion_quest_refused_at_open_quest_cap(monkeypatch, caplog):
    from orion.embodiment import aitown_client

    calls, mutation = _accept_mutation()
    monkeypatch.setattr(aitown_client, "convex_mutation", mutation)
    monkeypatch.setattr(aitown_client, "convex_query",
                        _snapshot_with(q1="open", q2="open", q3="succeeded"))
    with caplog.at_level("WARNING", logger="orion.embodiment.town_sim_bridge"):
        with pytest.raises(ValueError, match="orion open quest limit"):
            await _bridge().inject(
                _request(source="orion", kind="quest", title="Parts run", quest=_quest_spec()),
                "orion-cortex-exec",
            )
    assert calls == []  # refused before any write
    assert "orion quest refused at open-quest cap" in caplog.text


@pytest.mark.asyncio
async def test_orion_quest_accepted_below_open_quest_cap(monkeypatch):
    from orion.embodiment import aitown_client

    calls, mutation = _accept_mutation()
    monkeypatch.setattr(aitown_client, "convex_mutation", mutation)
    monkeypatch.setattr(aitown_client, "convex_query", _snapshot_with(q1="open", q2="failed"))
    result = await _bridge().inject(
        _request(source="orion", kind="quest", title="Parts run", quest=_quest_spec()),
        "orion-cortex-exec",
    )
    assert result["accepted"] is True
    assert calls == ["sim/events:inject", "sim/predict:open"]


@pytest.mark.asyncio
async def test_orion_open_quest_cap_zero_refuses_first_quest(monkeypatch):
    from orion.embodiment import aitown_client

    calls, mutation = _accept_mutation()
    monkeypatch.setattr(aitown_client, "convex_mutation", mutation)
    monkeypatch.setattr(aitown_client, "convex_query", lambda path, args=None: {"state": {}})
    with pytest.raises(ValueError, match="orion open quest limit"):
        await _bridge(town_orion_open_quests_max=0).inject(
            _request(source="orion", kind="quest", title="Parts run", quest=_quest_spec()),
            "orion-cortex-exec",
        )
    assert calls == []


@pytest.mark.asyncio
async def test_juniper_quest_not_gated_by_orion_cap(monkeypatch):
    from orion.embodiment import aitown_client

    calls, mutation = _accept_mutation()
    monkeypatch.setattr(aitown_client, "convex_mutation", mutation)

    def query(path, args=None):
        raise AssertionError("juniper quests must not pay for the orion-cap read")

    monkeypatch.setattr(aitown_client, "convex_query", query)
    result = await _bridge().inject(
        _request(source="juniper", kind="quest", title="Town fair", quest=_quest_spec()),
        "orion-hub",
    )
    assert result["accepted"] is True
    assert calls == ["sim/events:inject", "sim/predict:open"]


@pytest.mark.asyncio
async def test_refused_open_quest_does_not_spend_daily_slot(monkeypatch):
    from orion.embodiment import aitown_client

    calls, mutation = _accept_mutation()
    monkeypatch.setattr(aitown_client, "convex_mutation", mutation)
    boards = [_snapshot_with(q1="open", q2="open"), _snapshot_with(q1="open")]

    def query(path, args=None):
        return boards.pop(0)(path, args)

    monkeypatch.setattr(aitown_client, "convex_query", query)
    b = _bridge(town_orion_events_per_day=1)
    first = _request(source="orion", kind="quest", title="Full board", quest=_quest_spec(),
                     correlation_id="c1")
    with pytest.raises(ValueError, match="orion open quest limit"):
        await b.inject(first, "orion-cortex-exec")
    second = _request(source="orion", kind="quest", title="Room now", quest=_quest_spec(),
                      correlation_id="c2")
    result = await b.inject(second, "orion-cortex-exec")  # the one daily slot is still here
    assert result["accepted"] is True


@pytest.mark.asyncio
async def test_orion_quest_refused_when_snapshot_has_no_world(monkeypatch):
    # sim/state:snapshot returns null outright with no default world (state.ts:32).
    # `or {}` read that as an empty board and posted the quest anyway; the write
    # would have thrown 'no default world' on the same condition (events.ts:27), so
    # the gate refuses instead, and names which failure it was.
    from orion.embodiment import aitown_client

    calls, mutation = _accept_mutation()
    monkeypatch.setattr(aitown_client, "convex_mutation", mutation)
    monkeypatch.setattr(aitown_client, "convex_query", lambda path, args=None: None)
    b = _bridge()
    with pytest.raises(ValueError, match="town state unreadable"):
        await b.inject(
            _request(source="orion", kind="quest", title="Parts run", quest=_quest_spec()),
            "orion-cortex-exec",
        )
    assert calls == []  # refused before any write
    status = b.open_quest_gate_status()
    assert status["checks"] == 1 and status["refusals_unreadable_board"] == 1
    assert status["refusals_at_cap"] == 0


@pytest.mark.asyncio
async def test_orion_quest_accepted_when_world_has_no_state_document(monkeypatch):
    # A world with no state document is not an unreadable board: sim/events:inject
    # calls ensureState (events.ts:28) and creates one with quests = {} (core.ts:231),
    # so zero open quests is the true count there and the quest goes through.
    from orion.embodiment import aitown_client

    calls, mutation = _accept_mutation()
    monkeypatch.setattr(aitown_client, "convex_mutation", mutation)
    monkeypatch.setattr(aitown_client, "convex_query", lambda path, args=None: {"state": None})
    result = await _bridge().inject(
        _request(source="orion", kind="quest", title="First quest in a fresh world",
                 quest=_quest_spec()),
        "orion-cortex-exec",
    )
    assert result["accepted"] is True
    assert calls == ["sim/events:inject", "sim/predict:open"]


@pytest.mark.asyncio
async def test_open_quest_gate_counts_are_visible(monkeypatch):
    # The refusal envelope is published to orion:town:sim:event:result and dropped --
    # nothing persists it -- so these counters are the witness that the gate costs
    # anything, served by GET /health (worker.town_open_quest_snapshot).
    from orion.embodiment import aitown_client

    calls, mutation = _accept_mutation()
    monkeypatch.setattr(aitown_client, "convex_mutation", mutation)
    monkeypatch.setattr(aitown_client, "convex_query", _snapshot_with(q1="open", q2="open"))
    b = _bridge()
    with pytest.raises(ValueError, match="orion open quest limit"):
        await b.inject(
            _request(source="orion", kind="quest", title="Full board", quest=_quest_spec()),
            "orion-cortex-exec",
        )
    status = b.open_quest_gate_status()
    assert status["max"] == 2
    assert status["checks"] == 1 and status["refusals_at_cap"] == 1
    assert status["last_open_count"] == 2
    assert status["last_check_ts"] is not None and status["last_refusal_ts"] is not None


@pytest.mark.asyncio
async def test_failed_snapshot_read_refuses_orion_quest(monkeypatch):
    from orion.embodiment import aitown_client

    calls, mutation = _accept_mutation()
    monkeypatch.setattr(aitown_client, "convex_mutation", mutation)

    def query(path, args=None):
        raise RuntimeError("convex down")

    monkeypatch.setattr(aitown_client, "convex_query", query)
    with pytest.raises(RuntimeError, match="convex down"):
        await _bridge().inject(
            _request(source="orion", kind="quest", title="Parts run", quest=_quest_spec()),
            "orion-cortex-exec",
        )
    assert calls == []  # no proof of the open count, no quest


@pytest.mark.asyncio
async def test_weather_skips_publish_when_snapshot_already_accepted(monkeypatch):
    """Design §5 dedupe: created:false + acceptedEventId must not republish."""
    from orion.embodiment import aitown_client

    b = _bridge(town_weather_provider_url="https://weather.example/obs", town_weather_region="town")
    publishes = []
    mutations = []

    def mutation(path, args):
        mutations.append((path, args))
        if path == "sim/mirror:retainSnapshot":
            return {
                "ok": True,
                "created": False,
                "snapshotId": args["snapshotId"],
                "acceptedEventId": "ev-already",
            }
        return {"accepted": True, "eventId": "e1"}

    async def publish_mirror(request):
        publishes.append(request)

    monkeypatch.setattr(aitown_client, "convex_mutation", mutation)
    monkeypatch.setattr(b, "_publish_mirror", publish_mirror)

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            import json
            from datetime import datetime, timezone

            return json.dumps(
                {
                    "observed_at": datetime.now(timezone.utc).isoformat(),
                    "condition": "hot",
                }
            ).encode()

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _Resp())
    await b.weather_once()
    assert any(p == "sim/mirror:retainSnapshot" for p, _ in mutations)
    assert publishes == []


@pytest.mark.asyncio
async def test_weather_retries_when_retained_but_not_accepted(monkeypatch):
    """Orphan retain (created:false, no acceptedEventId) must republish."""
    from orion.embodiment import aitown_client

    b = _bridge(town_weather_provider_url="https://weather.example/obs", town_weather_region="town")
    publishes = []

    def mutation(path, args):
        if path == "sim/mirror:retainSnapshot":
            return {
                "ok": True,
                "created": False,
                "snapshotId": args["snapshotId"],
                "acceptedEventId": None,
            }
        raise AssertionError(path)

    async def publish_mirror(request):
        publishes.append(request)

    monkeypatch.setattr(aitown_client, "convex_mutation", mutation)
    monkeypatch.setattr(b, "_publish_mirror", publish_mirror)

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            import json
            from datetime import datetime, timezone

            return json.dumps(
                {
                    "observed_at": datetime.now(timezone.utc).isoformat(),
                    "condition": "cold",
                }
            ).encode()

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _Resp())
    await b.weather_once()
    assert len(publishes) == 1


def _forecast_now(code: int, temp_f: float) -> dict:
    from datetime import datetime, timezone

    return {
        "current": {
            "time": datetime.now(timezone.utc).isoformat(),
            "weather_code": code,
            "temperature_2m": temp_f,
        }
    }


@pytest.mark.asyncio
async def test_weather_openmeteo_hot_is_retained_and_published(monkeypatch):
    """Coordinates and no custom URL use the public forecast, not urlopen."""
    from orion.embodiment import aitown_client
    from orion.weather import openmeteo

    b = _bridge(town_weather_lat="40.25", town_weather_lon="-105.50")
    publishes = []
    mutations = []
    calls = []

    def mutation(path, args):
        mutations.append((path, args))
        if path == "sim/mirror:retainSnapshot":
            return {"ok": True, "created": True, "snapshotId": args["snapshotId"]}
        raise AssertionError(path)

    async def publish_mirror(request):
        publishes.append(request)

    def forecast(lat, lon, **kwargs):
        calls.append((lat, lon, kwargs))
        return _forecast_now(0, 90)

    monkeypatch.setattr(aitown_client, "convex_mutation", mutation)
    monkeypatch.setattr(b, "_publish_mirror", publish_mirror)
    monkeypatch.setattr(openmeteo, "forecast", forecast)
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("urlopen")),
    )
    await b.weather_once()
    assert calls[0][0] == 40.25
    assert calls[0][1] == -105.50
    assert calls[0][2]["temperature_unit"] == "fahrenheit"
    assert calls[0][2]["tz"] == "UTC"
    assert calls[0][2]["forecast_days"] == 1
    assert any(path == "sim/mirror:retainSnapshot" for path, _ in mutations)
    assert mutations[0][1]["fields"]["condition"] == "hot"
    assert mutations[0][1]["region"] == "40.2500,-105.5000"
    assert mutations[0][1]["providerUrl"] == "https://api.open-meteo.com/v1/forecast"
    assert len(publishes) == 1
    assert publishes[0].kind == "weather_spell"


@pytest.mark.asyncio
async def test_weather_openmeteo_mild_publishes_nothing(monkeypatch):
    from orion.embodiment import aitown_client
    from orion.weather import openmeteo

    b = _bridge(town_weather_lat="40.25", town_weather_lon="-105.50")
    mutations = []

    def mutation(path, args):
        mutations.append((path, args))
        return {}

    def forecast(lat, lon, **kwargs):
        return _forecast_now(1, 70)

    monkeypatch.setattr(aitown_client, "convex_mutation", mutation)
    monkeypatch.setattr(openmeteo, "forecast", forecast)
    await b.weather_once()
    assert mutations == []


@pytest.mark.asyncio
async def test_weather_openmeteo_mild_logs_its_own_reason(monkeypatch, caplog):
    from orion.weather import openmeteo

    b = _bridge(town_weather_lat="40.25", town_weather_lon="-105.50")

    def forecast(lat, lon, **kwargs):
        return _forecast_now(1, 70)

    monkeypatch.setattr(openmeteo, "forecast", forecast)
    with caplog.at_level("INFO", logger="orion.embodiment.town_sim_bridge"):
        await b.weather_once()
    assert "town weather no spell reason=mild" in caplog.text


@pytest.mark.asyncio
async def test_weather_off_logs_when_coordinates_are_missing(caplog):
    b = _bridge()
    with caplog.at_level("INFO", logger="orion.embodiment.town_sim_bridge"):
        await b.weather_once()
        await b.weather_once()
    assert caplog.text.count("town weather off; no coordinates") == 1


@pytest.mark.asyncio
async def test_weather_future_observation_logs_future(monkeypatch, caplog):
    from datetime import datetime, timedelta, timezone

    from orion.embodiment import aitown_client
    from orion.weather import openmeteo

    b = _bridge(town_weather_lat="40.25", town_weather_lon="-105.50")
    mutations = []
    ahead = (datetime.now(timezone.utc) + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M")

    def mutation(path, args):
        mutations.append((path, args))
        return {}

    def forecast(lat, lon, **kwargs):
        return {"timezone": "GMT", "current": {"time": ahead, "weather_code": 0, "temperature_2m": 90.0}}

    monkeypatch.setattr(aitown_client, "convex_mutation", mutation)
    monkeypatch.setattr(openmeteo, "forecast", forecast)
    with caplog.at_level("INFO", logger="orion.embodiment.town_sim_bridge"):
        await b.weather_once()
    assert mutations == []
    assert "town weather observation rejected reason=future" in caplog.text


@pytest.mark.asyncio
async def test_weather_openmeteo_fetch_failure_publishes_nothing(monkeypatch):
    from orion.embodiment import aitown_client
    from orion.weather import openmeteo

    b = _bridge(town_weather_lat="40.25", town_weather_lon="-105.50")
    mutations = []

    def mutation(path, args):
        mutations.append((path, args))
        return {}

    def forecast(lat, lon, **kwargs):
        raise TimeoutError("down")

    monkeypatch.setattr(aitown_client, "convex_mutation", mutation)
    monkeypatch.setattr(openmeteo, "forecast", forecast)
    await b.weather_once()
    assert mutations == []


@pytest.mark.asyncio
async def test_weather_daily_cap_skips_the_fetch(monkeypatch, caplog):
    from orion.weather import openmeteo

    b = _bridge(
        town_weather_lat="40.25",
        town_weather_lon="-105.50",
        town_mirror_per_day=0,
    )

    def forecast(lat, lon, **kwargs):
        raise AssertionError("fetch")

    monkeypatch.setattr(openmeteo, "forecast", forecast)
    with caplog.at_level("INFO", logger="orion.embodiment.town_sim_bridge"):
        await b.weather_once()
    assert "town weather skipped reason=cap count=0 parts=none" in caplog.text


@pytest.mark.asyncio
async def test_weather_url_without_region_does_not_use_the_forecast(monkeypatch, caplog):
    from orion.weather import openmeteo

    b = _bridge(
        town_weather_provider_url="https://weather.example/obs",
        town_weather_lat="40.25",
        town_weather_lon="-105.50",
    )

    def forecast(lat, lon, **kwargs):
        raise AssertionError("forecast")

    monkeypatch.setattr(openmeteo, "forecast", forecast)
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("urlopen")),
    )
    with caplog.at_level("INFO", logger="orion.embodiment.town_sim_bridge"):
        await b.weather_once()
    assert "town weather off; url without region" in caplog.text


@pytest.mark.asyncio
async def test_refused_mirror_inject_does_not_spend_a_slot(monkeypatch):
    from orion.embodiment import aitown_client
    from orion.schemas.town_sim import TownSourceRefV1

    b = _bridge()

    def mutation(path, args):
        assert path == "sim/events:inject"
        return {"accepted": False, "reason": "refused"}

    monkeypatch.setattr(aitown_client, "convex_mutation", mutation)
    with pytest.raises(ValueError, match="refused"):
        await b.inject(
            _request(source="mirror", source_ref=TownSourceRefV1(kind="weather", id="snap-1")),
            "orion-embodiment",
        )
    assert b._count("mirror") == 0
    assert b._mirror_parts() == "none"


@pytest.mark.asyncio
async def test_accepted_mirror_inject_records_the_kind(monkeypatch):
    from orion.embodiment import aitown_client
    from orion.schemas.town_sim import TownSourceRefV1

    b = _bridge()

    def mutation(path, args):
        return {"accepted": True, "eventId": "e1"}

    monkeypatch.setattr(aitown_client, "convex_mutation", mutation)
    await b.inject(
        _request(source="mirror", source_ref=TownSourceRefV1(kind="weather", id="snap-1")),
        "orion-embodiment",
    )
    assert b._count("mirror") == 1
    assert b._mirror_parts() == "delivery=1"


@pytest.mark.asyncio
async def test_weather_custom_url_wins_over_coordinates(monkeypatch):
    from orion.embodiment import aitown_client
    from orion.weather import openmeteo

    b = _bridge(
        town_weather_provider_url="https://weather.example/obs",
        town_weather_region="town",
        town_weather_lat="40.25",
        town_weather_lon="-105.50",
    )
    publishes = []

    def mutation(path, args):
        if path == "sim/mirror:retainSnapshot":
            return {"ok": True, "created": True, "snapshotId": args["snapshotId"]}
        raise AssertionError(path)

    async def publish_mirror(request):
        publishes.append(request)

    def forecast(lat, lon, **kwargs):
        raise AssertionError("forecast")

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            import json
            from datetime import datetime, timezone

            return json.dumps(
                {
                    "observed_at": datetime.now(timezone.utc).isoformat(),
                    "condition": "cold",
                }
            ).encode()

    monkeypatch.setattr(aitown_client, "convex_mutation", mutation)
    monkeypatch.setattr(b, "_publish_mirror", publish_mirror)
    monkeypatch.setattr(openmeteo, "forecast", forecast)
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _Resp())
    await b.weather_once()
    assert len(publishes) == 1
    assert publishes[0].title == "The town has cold weather."


@pytest.mark.asyncio
async def test_digest_publish_reaches_handle_inject(monkeypatch):
    """Digest retain → publish → own REQUEST handler → inject (self-delivery path)."""
    import hashlib

    from orion.embodiment import aitown_client
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef

    b = _bridge()
    injects = []
    retained_ids = []

    def mutation(path, args):
        if path == "sim/mirror:retainSnapshot":
            retained_ids.append(args["snapshotId"])
            return {
                "ok": True,
                "created": True,
                "snapshotId": args["snapshotId"],
                "acceptedEventId": None,
            }
        if path == "sim/events:inject":
            injects.append(args)
            assert args["event"]["source"] == "mirror"
            assert args["event"].get("sourceRefId") == "news-42"
            assert args["event"].get("sourceRefKind") == "digest"
            # Guard looks up by correlationId (= retain snapshotId), not item_id.
            assert args["event"]["correlationId"] == retained_ids[0]
            assert args["event"]["correlationId"] == hashlib.sha256(b"digest:news-42").hexdigest()
            assert args["event"]["sourceRefId"] != args["event"]["correlationId"]
            return {"accepted": True, "eventId": "e-mirror-1", "status": "applied"}
        raise AssertionError(path)

    monkeypatch.setattr(aitown_client, "convex_mutation", mutation)

    # Simulate self-delivery: _publish_mirror encodes; handle consumes.
    async def publish_with_reconnect(bus, channel, env, log_label=None):
        await b.handle({"data": bus.codec.encode(env)})

    monkeypatch.setattr(
        "orion.embodiment.town_sim_bridge.publish_with_reconnect",
        publish_with_reconnect,
    )

    digest_env = BaseEnvelope(
        kind="world.pulse.digest.item.v1",
        source=ServiceRef(name="orion-world-pulse"),
        payload={
            "item_id": "news-42",
            "category": "science_climate_energy",
            "title": "PRIVATE",
            "summary": "x",
        },
    )
    await b.digest({"data": b.bus.codec.encode(digest_env)})
    assert len(injects) == 1
    assert injects[0]["event"]["kind"] in {"rumor", "late_shipment", "price_shift", "bug_going_around"}

