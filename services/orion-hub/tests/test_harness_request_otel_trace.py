"""The harness request carries both span ids, or neither."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest.mock import MagicMock

REPO_ROOT = Path(__file__).resolve().parents[3]
HUB_ROOT = Path(__file__).resolve().parents[1]
for candidate in (REPO_ROOT, HUB_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from orion.harness.tests.fixtures import make_thought  # noqa: E402
from orion.schemas.cognition.answer_contract import AnswerContract  # noqa: E402
from orion.schemas.context_exec import ContextExecPermissionV1  # noqa: E402
from orion.schemas.harness_finalize import HarnessRunRequestV1  # noqa: E402
from scripts.harness_governor_client import HarnessGovernorClient  # noqa: E402
from scripts.settings import settings  # noqa: E402


def _request() -> HarnessRunRequestV1:
    return HarnessRunRequestV1(
        correlation_id="00000000-0000-4000-8000-000000000301",
        thought_event=make_thought(),
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )


def _client() -> tuple[HarnessGovernorClient, dict]:
    bus = MagicMock()
    bus._rpc_worker_task = None
    captured: dict = {}

    async def _grab(envelope, **_kwargs):
        captured["envelope"] = envelope
        return None

    client = HarnessGovernorClient(bus)
    client._run_via_ad_hoc_subscribe = _grab  # type: ignore[method-assign]
    return client, captured


def test_run_puts_both_ids_on_the_envelope(monkeypatch) -> None:
    monkeypatch.setattr(settings, "HUB_GOVERNOR_TIMEOUT_GRAMMAR_ENABLED", False)
    client, captured = _client()
    tid = "cd" * 16
    sid = "ef" * 8

    asyncio.run(client.run(_request(), otel_trace_id=tid.upper(), otel_span_id=sid))
    assert captured["envelope"].trace == {"otel_trace_id": tid, "otel_span_id": sid}


def test_run_omits_trace_when_either_id_is_missing(monkeypatch) -> None:
    monkeypatch.setattr(settings, "HUB_GOVERNOR_TIMEOUT_GRAMMAR_ENABLED", False)
    client, captured = _client()

    asyncio.run(client.run(_request(), otel_trace_id="ab" * 16))
    assert captured["envelope"].trace == {}

    asyncio.run(client.run(_request()))
    assert captured["envelope"].trace == {}
