"""AI Town runs on circe: while circe rests it is shut on purpose, not unreachable."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from orion.rest_mode.state import set_status
from orion.schemas.rest_mode import RestModeStateV1


def _raw(*hosts):
    """The rest record with these hosts marked an hour ago."""
    state = RestModeStateV1()
    for h in hosts:
        state = set_status(state, h, "resting", now=datetime.now(timezone.utc) - timedelta(hours=1), by="juniper")
    return state.model_dump_json()


def _redis(*hosts):
    return SimpleNamespace(get=lambda key: asyncio.sleep(0, _raw(*hosts)))


def _unreadable(world_id):
    raise ConnectionError("convex")


@pytest.mark.parametrize("hosts,refusal", [(["circe"], "host_resting"), (["hecate"], "town_unreachable"),
                                           ([], "town_unreachable")])
def test_a_start_says_why_the_town_cannot_be_reached(hosts, refusal):
    from app.town_self_start import ERROR_REFUSALS
    from test_town_session_controller import at, make, req

    c, redis, town, _, _ = make(at(2026, 10, 30, 9))
    asyncio.run(c.tick())
    town.engine_running = _unreadable
    redis.kv["orion:mesh:rest_mode"] = _raw(*hosts)
    out = asyncio.run(c.start_session(req()))
    assert out.state == "refused" and out.refusal == refusal and out.retry_after_sec
    assert "host_resting" not in ERROR_REFUSALS


@pytest.mark.parametrize("hosts,status", [(["circe"], "denied"), ([], "error")])
def test_an_intent_to_a_resting_town_is_denied_not_an_error(hosts, status):
    from orion.embodiment.aitown_client import AitownClientError
    from orion.rest_mode.store import RestReader
    from orion.schemas.embodiment import EmbodimentIntentV1
    from test_worker_actuate import _worker

    w = _worker()
    w._rest = RestReader()
    asyncio.run(w._rest.refresh(lambda: _redis(*hosts)))
    intent = EmbodimentIntentV1(kind="wander", source="deliberate", reason="r", correlation_id="c", player_id="orion")
    with patch("app.worker.aitown_client.list_players", side_effect=AitownClientError("down")):
        out = w.process_intent(intent, now=datetime.now(timezone.utc))
    assert out.status == status
