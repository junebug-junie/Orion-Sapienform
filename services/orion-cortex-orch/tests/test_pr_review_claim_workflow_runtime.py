"""cortex-orch publishes the PR number of the same rule that decides a message is a review ask."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
APP_ROOT = Path(__file__).resolve().parents[1]
for candidate in (REPO_ROOT, APP_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from app.workflow_runtime import _execute_pr_review_claim  # noqa: E402
from orion.core.bus.bus_schemas import ServiceRef  # noqa: E402

LINK = "https://github.com/junebug-junie/Orion-Sapienform/pull/4192"


class _Bus:
    def __init__(self):
        self.published = []
        self.redis = SimpleNamespace(pubsub_numsub=self._numsub)

    async def _numsub(self, channel):
        return [(channel, 1)]

    async def publish(self, channel, envelope):
        self.published.append(envelope.payload["pr_number"])


@pytest.mark.parametrize("prompt, numbers", [
    ("please review PR #4192", [4192]),
    (f"review {LINK}#4201", [4192]),
    (f"implement this {LINK}", []),
    (f"review #4201 {LINK}", []),
])
def test_orch_publishes_only_the_number_of_a_whole_message_ask(prompt, numbers):
    bus = _Bus()
    req = SimpleNamespace(context=SimpleNamespace(raw_user_text=prompt, user_message=prompt, metadata={}))
    result = asyncio.run(_execute_pr_review_claim(
        bus=bus, source=ServiceRef(name="cortex-orch"), correlation_id="00000000-0000-0000-0000-000000000001", req=req))
    assert bus.published == numbers
    assert result.ok is bool(numbers)
