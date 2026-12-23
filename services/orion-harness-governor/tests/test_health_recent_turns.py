"""GET /health says how many recent messages this governor accepts (PR #5715)."""
from __future__ import annotations

import asyncio
import json

from app.main import health
from orion.schemas.harness_finalize import HarnessRunRequestV1


def test_health_reports_the_limit_the_request_schema_enforces() -> None:
    limit = next(m.max_length for m in HarnessRunRequestV1.model_fields["recent_turns"].metadata if hasattr(m, "max_length"))
    assert json.loads(asyncio.run(health()).body)["recent_turns_max"] == limit
