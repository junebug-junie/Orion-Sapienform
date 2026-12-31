"""GET /health says how many recent messages this governor accepts (PR #5715)."""
from __future__ import annotations

import asyncio
import json

from pydantic import ValidationError

from app.main import health
from orion.schemas.harness_finalize import HarnessRunRequestV1


def test_health_reports_the_limit_the_request_schema_enforces() -> None:
    limit = json.loads(asyncio.run(health()).body)["recent_turns_max"]

    def refused(messages: int) -> bool:
        try:
            HarnessRunRequestV1.model_validate({"recent_turns": [{"role": "user", "content": "hi"}] * messages})
        except ValidationError as exc:
            return any(e["loc"] == ("recent_turns",) for e in exc.errors())
        return False

    assert not refused(limit) and refused(limit + 1)


def test_health_names_every_wonder_field_this_governor_knows() -> None:
    assert "page_turn" in json.loads(asyncio.run(health()).body)["wonder_binding_fields"]
