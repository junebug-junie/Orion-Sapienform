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


def test_only_a_spoke_or_held_event_names_needs_and_only_the_three():
    from orion.schemas.orion_want import WANT_NEEDS

    base = dict(want_id=WID, words="w", because="b", at=T, status="active")
    reach = "needreach_0123456789ab"
    said = OrionWantEventV1(action="spoke", serves=["learning", "connection"], from_need=reach, **base)
    assert (said.serves, said.from_need) == (["learning", "connection"], reach)
    assert OrionWantEventV1(action="held", supersedes_event_id=EID, serves=list(WANT_NEEDS), **base).from_need is None
    for bad in ({"action": "changed", "serves": ["connection"]}, {"action": "waiting", "wait_for": "next_touch", "from_need": reach},
                {"action": "held", "serves": ["horizon"]}, {"action": "held", "serves": ["learning", "learning"]},
                {"action": "held", "from_need": "needreach_1"}, {"action": "held", "from_need": ""}):
        with pytest.raises(ValidationError):
            OrionWantEventV1(supersedes_event_id=EID, **{**base, **bad})


def test_a_reach_id_is_one_rise_of_one_need_for_one_want():
    from orion.schemas.orion_want import need_reach_id

    # sha256("connection|silence:1|"), first 12 hex, worked out with sha256sum.
    assert need_reach_id("connection", "silence:1") == "needreach_548a869f50c5"
    assert len({need_reach_id("connection", "silence:1", WID), need_reach_id("connection", "silence:1"),
                need_reach_id("connection", "silence:2"), need_reach_id("surprise", "silence:1")}) == 4
