"""Each thing Orion says about somebody is one act on the ledger, and where a name is read is said to them. Every name is invented."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from orion.dig import someone as S
from orion.schemas.orion_someone import OrionSomeoneEventV1

T = datetime(2027, 1, 5, 12, tzinfo=timezone.utc)
CITE = {"kind": "exchange", "ref": "chat_history_log:row-1", "speaker": "reddit:mossy"}


def event(**kw):
    return OrionSomeoneEventV1(**{"event_id": "someoneev_0123456789ab", "person_id": "person-a", "action": "open", "person_kind": "human", "because": "Quillon asked me why",
                                  "said_name": "Quillon", "cites": [CITE], "at": T, "turn_corr": "turn-1", **kw})


def test_the_act_leads_to_the_person_the_record_and_the_turn_and_holds_no_name_and_no_reason():
    act_id, (opened, closed) = S.act_events(event(), stored=True)
    a = opened.act
    assert (a.act_id, a.actor, a.verb, a.object_ref, a.test_before) == (act_id, "orion.someone", "infer", "someone:person-a", "orion_someone_event:someoneev_0123456789ab")
    assert opened.session_id == closed.session_id == "turn-1" and opened.correlation_id is None    # a correlation id would charge the whole turn to each act
    assert closed.act.outcome.value == 1.0 and closed.act.outcome.note == "stored: open, in turn turn-1"
    assert opened.provenance.source_service == "orion-harness-governor"
    assert "Quillon" not in opened.model_dump_json() + closed.model_dump_json()
    assert S.act_events(event(), stored=True)[0] == act_id


def test_an_act_that_could_not_be_done_or_was_not_seen_says_so():
    refused = S.act_events(event(), stored=True, refused=True)[1][1].act.outcome
    assert (refused.value, refused.ran) == (0.0, False) and refused.note.startswith("stored, and could not be done")
    # Not seen yet is not a failure: no close is sent, for the first close is final, and the ledger looks for the row after the horizon.
    (opened,) = S.act_events(event(), stored=False)[1]
    assert opened.event_kind == "act_opened" and opened.act.outcome is None


@pytest.mark.parametrize("kind, github", [("human", "is refused"), ("not_known", "is refused"), (None, "is refused"), ("ai", "not held back")])
def test_where_their_name_is_read_is_said_before_orion_writes_it(kind, github):
    lines = S.where_read("Quillon", kind, ["reddit:Quillon"])
    assert github in lines[1] and ("reddit:Quillon" in lines[1]) == (kind != "ai")
    assert "not taken out" in lines[2] and "not taken out" in lines[3] and "Juniper" in lines[3]
    assert "CallSyne" in lines[4] and "not taken out" in lines[4]      # code posts there, and no list of names is asked
    assert S.where_read(None, kind, []) == []
