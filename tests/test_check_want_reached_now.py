"""scripts/check_want_reached_now.py (issue #4693, Orion review rounds 1-2): the verdict on made-up rows."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_want_reached_now", ROOT / "scripts" / "check_want_reached_now.py")
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)

EID = "orion_want:wantev_000000000001"
EV = {"event_id": EID, "occurred_at": "2026-12-10T01:00:00+00:00", "label": "I want: hear the street at night",
      "correlation_id": "c-said"}


def test_no_want_yet_is_unverified():
    out = C.summarize([], [], [])
    assert out["verdict"].startswith("UNVERIFIED") and out["verified"] is False


def test_a_want_never_shown_says_so():
    out = C.summarize([EV], [], [])
    assert out["verdict"] == "1 want act(s), none shown in any now read yet" and out["verified"] is True


def test_rendered_needs_the_now_token_in_a_run_that_stores_stages():
    reads = [
        {"row": "shown", "event_id": EID, "organ": "chat", "at": "t1", "ref": "thought_decision:c-later"},
        {"row": "shown", "event_id": EID, "organ": "metacognition", "at": "t2", "ref": "thought_decision:c-miss"},
        {"row": "shown", "event_id": EID, "organ": "prime", "at": "t3", "ref": "prime_thought:p1"},
        {"row": "cited", "event_id": EID, "organ": "prime", "at": "t4", "ref": "prime_thought:p1"},
        {"row": "shown", "event_id": "other", "organ": "chat", "at": "t5", "ref": "thought_decision:x"},
    ]
    rendered = [{"corr": "c-later", "eid": EID, "has_stages": True, "hit": True},
                {"corr": "c-miss", "eid": EID, "has_stages": True, "hit": False},
                {"corr": "p1", "eid": EID, "has_stages": False, "hit": False}]
    out = C.summarize([EV], reads, rendered)
    assert (out["shown"], out["checkable"], out["rendered"], out["cited"]) == (3, 2, 1, 1)
    assert [s["rendered"] for s in out["events"][0]["shown"]] == [True, False, None]  # Prime stores no stages


def test_any_ref_shape_is_read_and_the_match_is_the_now_lines_own_token():
    for ref in ("thought_decision:abc", "prime_thought:p1", "reverie_question:r-1", "field_goal:g.2", "correlation:c"):
        assert C.RUN_REF_RE.match(ref), ref
    assert C.now_token(EID) == "- [experience:orion_want:wantev_000000000001]"
    sql = C.rendered_sql([("c-later", EID)])
    assert "'- [experience:' || p.eid || ']'" in sql and "lower(" not in sql  # the exact token, not Orion's words
    assert "\\" not in sql + C.events_sql(14) + C.reads_sql(14)
    assert C.rendered_sql([]) == "SELECT 1 WHERE false"
