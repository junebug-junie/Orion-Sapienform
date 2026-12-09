"""OrionWantEventV1 shape rules (issue #4693)."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from orion.schemas.orion_want import OrionWantEventV1
from orion.schemas.registry import resolve

T = datetime(2026, 12, 9, tzinfo=timezone.utc)
WID = "want_0123456789ab"
EID = "wantev_0123456789ab"


def test_registered_in_both_registries():
    assert resolve("OrionWantEventV1") is OrionWantEventV1


def test_spoke_changed_dropped():
    s = OrionWantEventV1(want_id=WID, action="spoke", words="w", because="b", status="active", at=T)
    assert s.event_id.startswith("wantev_") and s.turn_corr == ""
    OrionWantEventV1(want_id=WID, action="changed", words="w2", because="b", status="active", at=T,
                     supersedes_event_id=s.event_id)
    OrionWantEventV1(want_id=WID, action="dropped", words="w2", because="b", status="dropped", at=T,
                     supersedes_event_id=s.event_id)


@pytest.mark.parametrize("kw", [
    {"action": "spoke", "status": "active", "supersedes_event_id": EID},
    {"action": "changed", "status": "active"},
    {"action": "dropped", "status": "active", "supersedes_event_id": EID},
    {"action": "changed", "status": "dropped", "supersedes_event_id": EID},
    {"action": "spoke", "status": "active", "want_id": "want_x"},
    {"action": "spoke", "status": "active", "words": "   "},
    {"action": "spoke", "status": "active", "at": datetime(2026, 12, 9)},
    {"action": "spoke", "status": "active", "extra": 1},
])
def test_bad_shapes_refused(kw):
    base = {"want_id": WID, "words": "w", "because": "b", "at": T}
    with pytest.raises(ValidationError):
        OrionWantEventV1(**{**base, **kw})
