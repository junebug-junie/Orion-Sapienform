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


def test_also_supersedes_settles_a_race_and_is_checked():
    # Orion review round 2, question 1: one change or drop can end every head of a raced want.
    from datetime import datetime, timezone

    import pytest
    from pydantic import ValidationError

    from orion.schemas.orion_want import OrionWantEventV1

    at = datetime(2026, 12, 9, tzinfo=timezone.utc)
    base = dict(want_id="want_0123456789ab", because="settling it", at=at, supersedes_event_id="wantev_000000000001")
    ok = OrionWantEventV1(action="changed", words="x", status="active", also_supersedes=["wantev_000000000002"], **base)
    assert ok.also_supersedes == ["wantev_000000000002"]
    assert OrionWantEventV1(action="dropped", words="x", status="dropped", **base).also_supersedes == []
    for bad in (["nope"], ["wantev_000000000002", "wantev_000000000002"], ["wantev_000000000001"]):
        with pytest.raises(ValidationError):
            OrionWantEventV1(action="changed", words="x", status="active", also_supersedes=bad, **base)
    with pytest.raises(ValidationError):
        OrionWantEventV1(want_id="want_0123456789ab", action="spoke", words="x", because="b", status="active", at=at,
                         also_supersedes=["wantev_000000000002"])


def test_an_event_never_supersedes_itself():
    # Review finding 5: a self-superseding event would leave the want with no head.
    from datetime import datetime, timezone

    import pytest
    from pydantic import ValidationError

    from orion.schemas.orion_want import OrionWantEventV1

    at = datetime(2026, 12, 9, tzinfo=timezone.utc)
    base = dict(want_id="want_0123456789ab", because="b", at=at, action="changed", words="x", status="active",
                event_id="wantev_000000000009")
    with pytest.raises(ValidationError, match="supersedes itself"):
        OrionWantEventV1(supersedes_event_id="wantev_000000000009", **base)
    with pytest.raises(ValidationError, match="supersedes itself"):
        OrionWantEventV1(supersedes_event_id="wantev_000000000001", also_supersedes=["wantev_000000000009"], **base)
