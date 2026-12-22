"""The unified chat is the only caller that opens the Hub span."""
from __future__ import annotations

import asyncio
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[3]
HUB_ROOT = Path(__file__).resolve().parents[1]
for candidate in (REPO_ROOT, HUB_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from orion.hub.turn_orchestrator import dispatch_unified_harness_run  # noqa: E402


def test_dispatch_passes_the_span_ids_into_the_governor_client() -> None:
    ids = ("ab" * 16, "cd" * 8)

    seen: dict = {}

    @contextmanager
    def _span(**kwargs):
        seen.update(kwargs)
        yield ids

    run = AsyncMock(return_value="ran")
    client = MagicMock()
    client.run = run
    with patch("orion.observability.turn_span.chat_turn_span", _span), patch(
        "scripts.harness_governor_client.HarnessGovernorClient", return_value=client
    ):
        out = asyncio.run(
            dispatch_unified_harness_run(
                object(),
                object(),
                correlation_id="corr-1",
                liveness_check=None,
                utterance_origin=None,
                turn_source="endogenous_outreach",
            )
        )
    assert out == "ran"
    assert seen["correlation_id"] == "corr-1"
    assert seen["turn_source"] == "endogenous_outreach"
    assert seen["utterance_origin"] is None
    assert run.await_args.kwargs["otel_trace_id"] == ids[0]
    assert run.await_args.kwargs["otel_span_id"] == ids[1]
    assert run.await_args.kwargs["correlation_id"] == "corr-1"
