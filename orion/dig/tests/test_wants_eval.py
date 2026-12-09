"""The wants trace eval's scoring (orion/dig/evals/run_wants_trace_eval.py), pinned on made-up rows."""
from __future__ import annotations

from datetime import datetime, timezone

from orion.dig.evals import run_wants_trace_eval as E

NOW = datetime(2026, 12, 9, tzinfo=timezone.utc)


def _row(wid, corr, **ctx):
    return {"event_id": "wantev_" + wid[5:], "want_id": wid, "action": "spoke", "words": "w", "because": "eval",
            "status": "active", "at": "2026-12-08T15:37:00+00:00", "turn_corr": corr, "supersedes_event_id": None,
            "session_id": None, "chat_at": None, "prompt": None, "response": None, "workflow": None, "trace_at": None,
            **ctx}


def test_replay_sql_is_one_rolled_back_temp_table_script():
    body, by_want = E.replay_sql([{"correlation_id": "c'1", "workflow": "chat"}])
    assert body.startswith("BEGIN;\nCREATE TEMP TABLE orion_want_event") and body.rstrip().endswith("ROLLBACK;")
    assert "'c''1'" in body and list(by_want) == ["want_000000000000"]


def test_score_counts_chat_run_and_broken():
    by_want = {"want_000000000001": {"correlation_id": "a", "workflow": "chat"},
               "want_000000000002": {"correlation_id": "b", "workflow": "endogenous_outreach"},
               "want_000000000003": {"correlation_id": "c", "workflow": "curiosity_self_inquiry"},
               "want_000000000004": {"correlation_id": "d", "workflow": "chat"}}
    rows = [_row("want_000000000001", "a", session_id="s", prompt="hi", response="hello", workflow="chat"),
            _row("want_000000000002", "b", session_id="s", prompt="", response="I wanted to say", workflow="x"),
            _row("want_000000000003", "c", workflow="curiosity_self_inquiry", trace_at="2026-12-08T14:00:00"),
            _row("want_000000000004", "d", workflow="chat")]  # a chat turn whose chat row is missing: broken
    got = E.score(by_want, rows, NOW)
    assert got["traced_chat"] == 2 and got["traced_run"] == 1
    assert [b["turn"] for b in got["broken"]] == ["d"] and got["pass"] is False
