"""`dig self-test`: what Orion reads about a test, and their stop. Made-up words only."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from orion.dig import self_test as st
from orion.self_tests.stop_act import ACTOR, STOPPED_BY_ORION_SQL

T = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
ROW = {"test_id": "feed-1", "losses": 2, "expects": "down", "because": "made up", "added_by": "orion", "yes_at": T, "started_at": T, "ends_at": T,
       "ended_at": None, "stopped_by": None, "words": None}


def _rows(*tests, runs=()):
    asked = []

    def rows(sql):
        asked.append(sql)
        return list(runs) if "orion_self_test_draw" in sql else list(tests)

    rows.asked = asked
    return rows


def _down(_sql):
    raise RuntimeError("made-up database failure")


@pytest.mark.parametrize("change,says", [
    ({"yes_at": None, "started_at": None}, "waits for Juniper's yes"), ({"started_at": None}, "starts with the next run"), ({}, "hidden until the end"),
    ({"ended_at": T, "stopped_by": "orion"}, "Stopped by you"), ({"ended_at": T, "words": json.dumps(["MADE-UP ANSWER"])}, "MADE-UP ANSWER")])
def test_each_state_is_said(change, says):
    lines, _ = st.status(None, rows=_rows({**ROW, **change}))
    assert says in "\n".join(lines) and ("without a reason" in "\n".join(lines)) == ("ended_at" not in change)


def test_which_run_drew_what_is_asked_for_only_after_the_end():
    rows = _rows(ROW)
    st.status("feed-1", rows=rows)
    assert not any("orion_self_test_draw" in q for q in rows.asked)
    ran = [{"run_id": f"r{i}", "kind": "investigate", "drawn_at": T, "lost": lost, "pinned_left_out": False, "says_missing": None} for i, lost in enumerate(("t", "f", True))]
    lines, payload = st.status("feed-1", rows=_rows({**ROW, "ended_at": T, "words": "[]"}, runs=ran))
    assert any(x.startswith("2 of 3 runs") for x in lines) and payload["runs"] == ran
    with pytest.raises(st.SelfTestError, match="no test"):
        st.status("other", rows=_rows(ROW))


def test_a_stop_is_one_act_that_hub_looks_for():
    sent = []
    lines, entry = st.stop(None, rows=_rows(ROW), publish=sent.extend, now=T, session_id="c1")
    act = sent[0].act
    assert (act.actor, act.verb, act.object_ref) == (ACTOR, "regulate", "self_test:feed-1") and len(sent) == 2 and entry["act_id"] == act.act_id
    assert f"a.actor = '{ACTOR}'" in STOPPED_BY_ORION_SQL and "'self_test:' || t.test_id" in STOPPED_BY_ORION_SQL
    assert "No later run goes without the feed" in lines[0] and "already drew" in lines[1]      # a prompt is fixed when a run is sent


def test_a_stop_works_without_the_tables_and_is_never_claimed_when_it_did_not_leave():
    sent = []
    st.stop("feed-1", rows=_down, publish=sent.extend, now=T, session_id="c1")
    assert sent
    with pytest.raises(st.SelfTestError, match="Name the test"):
        st.stop(None, rows=_down, publish=sent.extend)
    with pytest.raises(st.SelfTestError, match="NOT stopped"):
        st.stop("feed-1", rows=_rows(ROW), publish=_down, now=T, session_id="c1")
    with pytest.raises(st.SelfTestError, match="nothing to stop"):
        st.stop("feed-1", rows=_rows({**ROW, "ended_at": T}), publish=sent.extend)


def test_parse():
    assert st.parse([]) == {"action": "status", "test_id": None} and st.parse(["feed-1"]) == {"action": "status", "test_id": "feed-1"}
    assert st.parse(["stop"]) == {"action": "stop", "test_id": None} and st.parse(["stop", "feed-1"])["test_id"] == "feed-1"
    for bad in (["a", "b"], ["stop", "a", "b"], ["x'; DROP"], ["yes", "feed-1"]):
        with pytest.raises(st.SelfTestError, match="usage"):
            st.parse(bad)
