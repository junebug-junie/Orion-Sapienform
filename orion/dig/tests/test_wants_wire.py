"""An ordinary want must be storable by the sql-writer from before the life of a want (PR #5908): it refuses unknown fields."""
from datetime import datetime, timezone

import pytest

from orion.dig.wants import wire_payload
from orion.schemas.orion_want import OrionWantEventV1

AT = datetime(2026, 12, 25, tzinfo=timezone.utc)
OLD = {"schema_version", "event_id", "want_id", "action", "words", "because", "status", "at", "turn_corr", "supersedes_event_id",
       "also_supersedes"}


def event(action, status="active", **more):
    first = {} if action == "spoke" else {"supersedes_event_id": "wantev_aaaaaaaaaaaa"}
    return OrionWantEventV1(want_id="want_aaaaaaaaaaaa", action=action, words="a pond", because="calm", status=status, at=AT, **first, **more)


@pytest.mark.parametrize("action, status", [("spoke", "active"), ("changed", "active"), ("dropped", "dropped")])
def test_the_old_acts_send_exactly_the_old_fields(action, status):
    assert set(wire_payload(event(action, status))) == OLD


@pytest.mark.parametrize("action, more", [("held", {"about": ["place:garden"]}), ("waiting", {"wait_for": "juniper_chat"}),
                                          ("trying", {"expect": "it freezes"})])
def test_a_new_field_is_sent_when_set_and_reads_back_the_same(action, more):
    sent = event(action, **more)
    assert set(wire_payload(sent)) == OLD | set(more) and OrionWantEventV1(**wire_payload(sent)) == sent
