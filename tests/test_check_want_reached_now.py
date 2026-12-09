"""scripts/check_want_reached_now.py (issue #4693, Orion review round 1, question 2): the verdict on made-up rows."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_want_reached_now", ROOT / "scripts" / "check_want_reached_now.py")
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)

EV = {"event_id": "orion_want:wantev_000000000001", "occurred_at": "2026-12-10T01:00:00+00:00",
      "label": "I want: hear the street at night", "correlation_id": "c-said"}


def test_no_want_yet_is_unverified():
    out = C.summarize([], [], [])
    assert out["verdict"].startswith("UNVERIFIED") and out["verified"] is False


def test_a_want_never_shown_says_so():
    out = C.summarize([EV], [], [])
    assert out["verdict"] == "1 want act(s), none shown in any now read yet" and out["verified"] is True


def test_shown_rendered_and_cited_are_counted_separately():
    reads = [
        {"row": "shown", "event_id": EV["event_id"], "organ": "chat", "at": "t1", "ref": "thought_decision:c-later"},
        {"row": "shown", "event_id": EV["event_id"], "organ": "prime", "at": "t2", "ref": "prime_thought:p1"},
        {"row": "cited", "event_id": EV["event_id"], "organ": "prime", "at": "t3", "ref": "prime_thought:p1"},
        {"row": "shown", "event_id": "other", "organ": "chat", "at": "t4", "ref": "thought_decision:x"},
    ]
    rendered = [{"row": "rendered", "corr": "c-later", "snip": C.snippet(EV["label"])}]
    out = C.summarize([EV], reads, rendered)
    assert (out["shown"], out["rendered"], out["cited"]) == (2, 1, 1)
    shown = out["events"][0]["shown"]
    assert shown[0]["rendered"] is True and shown[1]["rendered"] is None  # a Prime read has no turn to look in


def test_snippet_is_orions_first_plain_words_and_sql_stays_backslash_free():
    assert C.snippet(EV["label"]) == "hear the street at"
    assert C.snippet("I changed a want to: it's \"quiet\" now, please") == "it's quiet now please"
    sql = C.rendered_sql([("c-later", "it's quiet now please")])
    assert "\\" not in sql and "'it''s quiet now please'" in sql
    assert "\\" not in C.events_sql(14) + C.reads_sql(14)
    assert C.rendered_sql([]) == "SELECT 1 WHERE false"
