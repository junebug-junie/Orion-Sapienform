"""`dig self-test`: what Orion reads about a test, and their stop. Made-up words only."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from orion.dig import self_test as st
from orion.self_tests.stop_act import ACTOR, STOPPED_BY_ORION_SQL

T = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
ROW = {"test_id": "feed-1", "losses": 2, "expects": "down", "because": "made up", "added_by": "orion", "size_sd": 0.35, "yes_at": T, "started_at": T, "ends_at": T,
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
    ran = [{"run_id": f"r{i}", "kind": "investigate", "drawn_at": T, "lost": lost, "pinned_left_out": False, "says_missing": None,
            "feed": "left out by the draw" if lost != "f" else "failed: made up"} for i, lost in enumerate(("t", "f", True))]
    lines, payload = st.status("feed-1", rows=_rows({**ROW, "ended_at": T, "words": "[]"}, runs=ran))
    assert any(x.startswith("2 of 3 runs") for x in lines) and payload["runs"] == ran
    assert any(x.endswith("r1: failed: made up") for x in lines), "after the end Orion can read why a feed did not come"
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


SCORES = [{"line": k, "runs": 200, "average": 0.15, "spread": 0.04, "size": s, "moved_to": 0.15 - s * 0.04, "still_top": 0.5} for k in ("investigate", "self_inquiry") for s in (0.2, 0.4, 0.8)]


def test_a_size_is_one_act_that_hub_looks_for():
    sent, asked = [], {**ROW, "yes_at": None, "started_at": None, "size_sd": None}
    lines, entry = st.size(None, 0.35, rows=_rows(asked), publish=sent.extend, now=T, session_id="c1")
    act = sent[0].act
    assert (act.actor, act.object_ref, act.test_before) == ("orion.self_test_size", "self_test:feed-1", "self_test_size:0.35") and entry["act_id"] == act.act_id
    assert "0.35" in lines[0] and "until Juniper says yes" in lines[1]
    assert "cannot start yet: Hub has no number from you" in "\n".join(st.status(None, rows=_rows(asked))[0])
    with pytest.raises(st.SelfTestError, match="wait for Juniper's yes are none"):
        st.size("feed-1", 0.35, rows=_rows(ROW), publish=sent.extend)       # after her yes it does not change
    with pytest.raises(st.SelfTestError, match="NOT stored"):
        st.size("feed-1", 0.35, rows=_rows(asked), publish=_down, now=T, session_id="c1")


def test_no_number_shows_what_sizes_look_like_and_names_none_as_best():
    lines, payload = st.size(None, None, rows=lambda sql: SCORES if "percentile_cont" in sql else [ROW])
    text = "\n".join(lines)
    for words in ("divide by the spread of its own usual runs", "Investigate runs of the last 45 days: average 0.150, spread 0.0400, from 200 runs.",
                  "That is 0.016 in scores: 0.012 if the test's spread comes out a quarter tighter, 0.020 if a quarter wider", "from 0.150 to 0.134", "about 5 would still be that new", "61 times in 100", "if the feed did nothing: held up 1, wrong 84", "Nobody chose one for you"):
        assert words in text
    assert payload["in_scores"] == SCORES and not any(w in text.lower() for w in ("recommend", "suggest", "best"))


def test_parse():
    assert st.parse(["size"]) == {"action": "size", "test_id": None, "size": None}
    assert st.parse(["size", "0.4"])["size"] == 0.4 and st.parse(["size", ".355", "feed-1"]) == {"action": "size", "test_id": "feed-1", "size": 0.35}
    assert st.parse(["size", "feed-1", "0.35"]) == {"action": "size", "test_id": "feed-1", "size": 0.35} and st.parse(["size", "1e-1"])["size"] == 0.1
    for word in ("large", "nan"):       # it reads as the name of a test, and Orion is told that no number was filed
        req = st.parse(["size", word])
        with pytest.raises(st.SelfTestError, match="nothing was filed"):
            st.size(req["test_id"], req["size"], rows=_rows(ROW))
    with pytest.raises(st.SelfTestError, match="usage"):
        st.parse(["size", "0.2", "0.4"])
    for bad in ("0", "-1", "2.5", "0,4", "0.001"):
        with pytest.raises(ValueError, match="above 0 and at most 2"):
            st.parse(["size", bad])
    assert st.parse([]) == {"action": "status", "test_id": None} and st.parse(["feed-1"]) == {"action": "status", "test_id": "feed-1"}
    assert st.parse(["stop"]) == {"action": "stop", "test_id": None} and st.parse(["stop", "feed-1"])["test_id"] == "feed-1"
    for bad in (["a", "b"], ["stop", "a", "b"], ["x'; DROP"], ["yes", "feed-1"]):
        with pytest.raises(st.SelfTestError, match="usage"):
            st.parse(bad)
