"""The run request of mind.understanding: which brief it takes, and that it cannot run without a GPU hold."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from orion.schemas.durable_run import DurableRunRequestV1
from orion.schemas.understanding import UNDERSTANDING_WORKFLOW, UnderstandingRunBriefV1

BRIEF = {"understanding": "mind.understanding", "trigger_kind": "chat_turn", "trigger_ref": "chat_turn:1",
         "trigger_at": datetime(2026, 12, 23, tzinfo=timezone.utc).isoformat(), "timeout_sec": 300}
ADMISSION = {"resource": "llm.route.metacog_background", "preferred_lane": "metacog_background", "priority": "background"}


def request(**changes):
    return DurableRunRequestV1.model_validate({"run_id": "mind-understanding-1", "workflow": UNDERSTANDING_WORKFLOW,
                                               "correlation_id": "c", "brief": BRIEF, "admission": ADMISSION, **changes})


def test_the_brief_survives_the_request_union():
    got = request()
    assert isinstance(got.brief, UnderstandingRunBriefV1)
    assert DurableRunRequestV1.model_validate(got.model_dump(mode="json")) == got


@pytest.mark.parametrize("changes", [{"admission": None}, {"workflow": "pr.field_note"},
                                     {"brief": {**BRIEF, "llm_route": "chat"}}])
def test_no_hold_another_workflow_or_another_route_is_refused(changes):
    with pytest.raises(ValidationError):
        request(**changes)
