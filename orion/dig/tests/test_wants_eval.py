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


def test_race_check_needs_the_drop_then_one_settled_head_and_a_per_row_clock():
    from orion.dig.evals import run_wants_trace_eval as E

    base = {"want_id": E.RACE_WANT, "because": "eval", "turn_corr": "t", "session_id": None}

    def ev(eid, action, words, status, sup, also, stored):
        return {**base, "event_id": eid, "action": action, "words": words, "status": status, "supersedes_event_id": sup,
                "also_supersedes": also, "at": "2026-12-09T00:00:00+00:00", "stored_at": stored}

    events = [ev("wantev_fffffffffff0", "spoke", "w", "active", None, [], "2026-12-09T00:00:01+00:00"),
              ev("wantev_fffffffffff1", "dropped", "w", "dropped", "wantev_fffffffffff0", [], "2026-12-09T00:00:02+00:00"),
              ev("wantev_fffffffffff2", "changed", "w2", "active", "wantev_fffffffffff0", [], "2026-12-09T00:00:03+00:00"),
              ev("wantev_fffffffffff3", "changed", "w3", "active", "wantev_fffffffffff1", ["wantev_fffffffffff2"],
                 "2026-12-09T00:00:04+00:00")]
    head = lambda e, n: {k: v for k, v in {**e, "n_heads": n}.items() if k != "session_id"}  # noqa: E731
    good = [head(events[1], 2), head(events[3], 1), *events]
    assert E.race_check(good)["pass"] is True
    same_clock = [head(events[1], 2), head(events[3], 1), *[{**e, "stored_at": "2026-12-09T00:00:01+00:00"} for e in events]]
    assert E.race_check(same_clock)["clock_per_row"] is False and E.race_check(same_clock)["pass"] is False
    unsettled = [head(events[1], 2), head(events[1], 2), *events[:3]]
    assert E.race_check(unsettled)["pass"] is False


def test_the_replay_runs_the_real_migration_ddl():
    from orion.dig.evals import run_wants_trace_eval as E

    ddl = E.temp_table_ddl(E.MIGRATION.read_text(encoding="utf-8"))
    assert ddl.startswith("CREATE TEMP TABLE orion_want_event (") and "DEFAULT clock_timestamp()" in ddl
    assert "also_supersedes" in ddl and "--" not in ddl
    body, _ = E.replay_sql([{"correlation_id": "c1", "workflow": "chat"}])
    assert ddl in body and "stored_at" not in body.split(ddl, 1)[1].split("SELECT row_to_json", 1)[0]
    assert "\\" not in body and body.rstrip().endswith("ROLLBACK;") and body.count("pg_sleep") == 4
