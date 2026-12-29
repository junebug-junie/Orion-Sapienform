"""Tests for scripts/check_chore_turn_live.py (issue #5450's live canary).

Covers both the pure helpers (chain completeness, Denver-day rules, log markers, board/progress
agreement, restart-after-offer-tick detection) and main() / board_write_roundtrip() / read_rows() /
actor_sql() control flow and exit-code contracts (0 pass, 1 fail, 2 unreadable) using fakes.
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
import urllib.error
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import check_chore_turn_live as live  # noqa: E402


def _row(event_id: str, verdict: str, act_id: str | None = None, denver: str | None = "2026-12-25T03:00:27") -> dict:
    return {"event_id": event_id, "verdict": verdict, "act_id": act_id, "denver_ts": denver}


# --- Pure helper tests ---

def test_a_full_chain_with_prime_acts_passes() -> None:
    rows = [
        _row("chore:2026-12-25:5526:offered", "offered", denver="2026-12-25T00:06:04"),
        _row("chore:2026-12-25:5526:taken", "taken", "act_3ecd700166a24d44b1431575"),
        _row("chore:2026-12-25:5526:review", "review", "act_3ecd700166a24d44b1431575"),
        _row("chore:2026-12-25:5526:done", "done", "act_3ecd700166a24d44b1431575", denver="2026-12-25T11:32:08"),
    ]
    assert live.day_mismatches(rows) == []
    ch = live.chains(rows)
    assert live.complete_chains(ch) == [("2026-12-25", 5526)]
    assert live.issues_with_done(ch) == {5526}
    assert ch[("2026-12-25", 5526)]["acts_by_verdict"]["taken"] == ["act_3ecd700166a24d44b1431575"]


def test_a_chain_stuck_at_taken_is_not_complete() -> None:
    rows = [
        _row("chore:2026-12-27:4040:offered", "offered"),
        _row("chore:2026-12-27:4040:taken", "taken", "act_66876e491298682d038f381a"),
    ]
    assert live.complete_chains(live.chains(rows)) == []


def test_taken_needs_its_own_act_row_not_one_from_another_verdict() -> None:
    rows = [
        _row("chore:2026-12-25:5526:offered", "offered", "act_3ecd700166a24d44b1431575"),
        _row("chore:2026-12-25:5526:taken", "taken", None),
        _row("chore:2026-12-25:5526:review", "review", "act_3ecd700166a24d44b1431575"),
    ]
    ch = live.chains(rows)
    chain = ch[("2026-12-25", 5526)]
    assert not chain["acts_by_verdict"].get("taken")


def test_offered_and_refused_stamped_on_wrong_denver_day_are_flagged() -> None:
    rows = [
        _row("chore:2026-12-25:5526:offered", "offered", denver="2026-12-26T01:00:00"),
        _row("chore:2026-12-25:5527:refused", "refused", denver="2026-12-26T01:05:00"),
    ]
    bad = live.day_mismatches(rows)
    assert len(bad) == 2


def test_done_row_on_later_merge_day_is_matched_by_issue() -> None:
    rows = [
        _row("chore:2026-12-25:5526:offered", "offered", denver="2026-12-25T00:06:04"),
        _row("chore:2026-12-25:5526:taken", "taken", "act_3ecd700166a24d44b1431575"),
        _row("chore:2026-12-25:5526:review", "review", "act_3ecd700166a24d44b1431575"),
        _row("chore:2026-12-27:5526:done", "done", "act_3ecd700166a24d44b1431575", denver="2026-12-27T09:00:00"),
    ]
    assert live.day_mismatches(rows) == []
    ch = live.chains(rows)
    assert live.complete_chains(ch) == [("2026-12-25", 5526)]
    assert live.issues_with_done(ch) == {5526}


def test_a_refused_verdict_alone_needs_no_chain() -> None:
    rows = [
        _row("chore:2026-12-26:4040:offered", "offered", denver="2026-12-26T00:05:43"),
        _row("chore:2026-12-26:4040:refused", "refused", denver="2026-12-26T01:14:07"),
    ]
    assert live.day_mismatches(rows) == []
    assert live.complete_chains(live.chains(rows)) == []


def test_unknown_verdict_is_rejected_by_parse_event_id() -> None:
    assert live.parse_event_id("not-a-chore") is None
    assert live.parse_event_id("chore:2026-12-25:5526:made_up") is None
    assert live.parse_event_id("chore:2026-12-25:5526:blocked") == ("2026-12-25", 5526, "blocked")


def test_log_counts_sees_the_old_bug_and_the_markers() -> None:
    text = (
        "INFO chore_now_read issue=5450 shown_id=x items=2 cites=0 use_status=200\n"
        "INFO prime_chore_offered issue=5450\n"
        "ModuleNotFoundError: No module named 'requests'\n"
        "prime_chore_offer_failed\n"
    )
    counts = live.log_counts(text)
    assert counts["chore_now_read"] == 1
    assert counts["prime_chore_offered"] == 1
    assert counts["prime_chore_offer_failed"] == 1
    assert counts[live.OLD_BUG] == 1


def test_restarted_after_offer_tick_detection() -> None:
    # 2026-12-28 00:05 Denver is 07:05 UTC (MST = UTC-7).
    now = datetime(2026, 12, 28, 16, 0, tzinfo=timezone.utc)
    before_tick = datetime(2026, 12, 28, 6, 0, tzinfo=timezone.utc)
    after_tick = datetime(2026, 12, 28, 8, 0, tzinfo=timezone.utc)
    assert not live.restarted_after_offer_tick(before_tick, now)
    assert live.restarted_after_offer_tick(after_tick, now)


def test_board_columns_must_match_the_progress_string() -> None:
    progress_cards = {"5450": {"column": "working"}, "5526": {"column": "done"}, "4040": {"column": "review"}}
    get_cards = [
        {"number": 5450, "column": "working"},
        {"number": 5526, "column": "done"},
        {"number": 4040, "column": "review"},
    ]
    assert live.board_columns_match(progress_cards, get_cards) == []

    drift = [{"number": 5450, "column": "open"}, {"number": 5526, "column": "done"}]
    bad = live.board_columns_match(progress_cards, drift)
    assert any("5450" in m for m in bad) and any("4040" in m for m in bad)


def test_actor_sql_qualifies_orion_scope_and_validates_act_id() -> None:
    sql = live.actor_sql("act_3ecd700166a24d44b1431575")
    assert "orion_scope.grammar_acts" in sql
    with pytest.raises(ValueError):
        live.actor_sql("act_123'; DROP TABLE grammar_acts; --")


# --- Control flow, exit codes, and safety tests ---

def _fake_urlopen_response(payload: Any, status: int = 200):
    raw = json.dumps(payload).encode("utf-8")

    class _Resp(io.BytesIO):
        def __init__(self) -> None:
            super().__init__(raw)
            self.status = status

        def __enter__(self) -> "_Resp":
            return self

        def __exit__(self, *_a: Any) -> None:
            self.close()

    return _Resp()


def _patch_happy_env(monkeypatch: pytest.MonkeyPatch, *, rows: list[dict[str, Any]], board: dict[str, Any],
                     redis_map: dict[str, str], started_iso: str = "2026-12-27T20:00:00Z",
                     logs_text: str = "chore_now_read\nprime_chore_offered\n",
                     actors: dict[str, str | None] | None = None) -> None:
    monkeypatch.setenv("ORION_READONLY_PG_DSN", "postgresql://orion_readonly@localhost/conjourney")
    actors_map = actors if actors is not None else {"act_3ecd700166a24d44b1431575": "prime"}

    def fake_run(argv: list[str], timeout: int = 60) -> tuple[int, str, str]:
        if argv[:2] == ["docker", "inspect"]:
            return 0, f"true|{started_iso}\n", ""
        if argv[:2] == ["docker", "logs"]:
            return 0, logs_text, ""
        if argv[0] == "psql":
            sql = argv[-1]
            if "temporal_self_event" in sql:
                return 0, "\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""), ""
            if "orion_scope.grammar_acts" in sql:
                for aid, who in actors_map.items():
                    if aid in sql:
                        return 0, (who or "") + ("\n" if who else ""), ""
                return 0, "", ""
        if argv[0] == "redis-cli":
            key = argv[-1]
            return 0, redis_map.get(key, "") + "\n", ""
        raise AssertionError(f"unexpected argv: {argv}")

    monkeypatch.setattr(live, "_run", fake_run)
    monkeypatch.setattr(live.urllib.request, "urlopen", lambda req, timeout=15: _fake_urlopen_response(board))


def test_main_exits_0_through_done(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    rows = [
        _row("chore:2026-12-25:5526:offered", "offered", denver="2026-12-25T00:06:04"),
        _row("chore:2026-12-25:5526:taken", "taken", "act_3ecd700166a24d44b1431575"),
        _row("chore:2026-12-25:5526:done", "done", "act_3ecd700166a24d44b1431575"),
    ]
    board = {"cards": [{"number": 5526, "column": "done"}], "taken_today": True}
    redis_map = {
        "orion:chores:board:juniper": "[1,2]",
        "orion:chores:board:orion": "[]",
        "orion:chores:board:progress": json.dumps({"cards": {"5526": {"column": "done"}}}),
    }
    _patch_happy_env(monkeypatch, rows=rows, board=board, redis_map=redis_map)
    rc = live.main(["--hub", "http://hub.test", "--bus", "redis://bus.test/0"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "chore turn is live end to end (verified through done)" in out


def test_main_exits_1_on_zero_postgres_rows_no_pass_by_emptiness(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    board = {"cards": [{"number": 5526, "column": "done"}]}
    redis_map = {
        "orion:chores:board:juniper": "[1,2]",
        "orion:chores:board:orion": "[]",
        "orion:chores:board:progress": json.dumps({"cards": {"5526": {"column": "done"}}}),
    }
    _patch_happy_env(monkeypatch, rows=[], board=board, redis_map=redis_map)
    rc = live.main(["--hub", "http://hub.test", "--bus", "redis://bus.test/0"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "0 chore rows" in out
    assert "chore turn is live" not in out


def test_main_exits_1_on_empty_progress_and_issues_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    rows = [
        _row("chore:2026-12-25:5526:offered", "offered", denver="2026-12-25T00:06:04"),
        _row("chore:2026-12-25:5526:taken", "taken", "act_3ecd700166a24d44b1431575"),
        _row("chore:2026-12-25:5526:review", "review", "act_3ecd700166a24d44b1431575"),
    ]
    board = {"cards": [], "issues_error": "github 502"}
    redis_map = {
        "orion:chores:board:juniper": "[1,2]",
        "orion:chores:board:orion": "[]",
        "orion:chores:board:progress": "{}",
    }
    _patch_happy_env(monkeypatch, rows=rows, board=board, redis_map=redis_map)
    rc = live.main(["--hub", "http://hub.test", "--bus", "redis://bus.test/0"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "issues_error" in out
    assert "progress has no cards" in out
    assert "board ok:" not in out


def test_main_exits_2_on_missing_binary(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ORION_READONLY_PG_DSN", "")
    monkeypatch.setenv("ORION_CURIOSITY_PG_DSN", "")
    monkeypatch.setattr(live, "read_dotenv_key", lambda _k: "")

    def missing_bin(*_a: Any, **_kw: Any) -> Any:
        raise FileNotFoundError("no such file")

    monkeypatch.setattr(live.subprocess, "run", missing_bin)
    monkeypatch.setattr(live.urllib.request, "urlopen", lambda req, timeout=15: _fake_urlopen_response({"cards": []}))
    rc = live.main(["--hub", "http://hub.test", "--bus", "redis://bus.test/0"])
    out = capsys.readouterr().out
    assert rc == 2
    assert "UNREADABLE" in out
    assert "binary not found" in out


def test_main_review_only_does_not_claim_verified_through_done(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    rows = [
        _row("chore:2026-12-27:4040:offered", "offered", denver="2026-12-27T00:06:04"),
        _row("chore:2026-12-27:4040:taken", "taken", "act_3ecd700166a24d44b1431575"),
        _row("chore:2026-12-27:4040:review", "review", "act_3ecd700166a24d44b1431575"),
    ]
    board = {"cards": [{"number": 4040, "column": "review"}]}
    redis_map = {
        "orion:chores:board:juniper": "[1,2]",
        "orion:chores:board:orion": "[]",
        "orion:chores:board:progress": json.dumps({"cards": {"4040": {"column": "review"}}}),
    }
    _patch_happy_env(monkeypatch, rows=rows, board=board, redis_map=redis_map)
    rc = live.main(["--hub", "http://hub.test", "--bus", "redis://bus.test/0"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "no merged done chain yet" in out

    rc_req = live.main(["--hub", "http://hub.test", "--bus", "redis://bus.test/0", "--require-done"])
    assert rc_req == 1


def test_main_http_500_on_board_exits_1_not_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    rows = [
        _row("chore:2026-12-25:5526:offered", "offered", denver="2026-12-25T00:06:04"),
        _row("chore:2026-12-25:5526:taken", "taken", "act_3ecd700166a24d44b1431575"),
        _row("chore:2026-12-25:5526:done", "done", "act_3ecd700166a24d44b1431575"),
    ]
    redis_map = {
        "orion:chores:board:juniper": "[1,2]",
        "orion:chores:board:orion": "[]",
        "orion:chores:board:progress": json.dumps({"cards": {"5526": {"column": "done"}}}),
    }
    _patch_happy_env(monkeypatch, rows=rows, board={}, redis_map=redis_map)

    def raise_500(req: Any, timeout: int = 15) -> Any:
        raise urllib.error.HTTPError(req.full_url, 500, "boom", {}, None)

    monkeypatch.setattr(live.urllib.request, "urlopen", raise_500)
    rc = live.main(["--hub", "http://hub.test", "--bus", "redis://bus.test/0"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "FAIL board: GET /api/chores returned HTTP 500" in out


def test_board_write_restores_in_finally_on_mid_swap_error(monkeypatch: pytest.MonkeyPatch) -> None:
    state = {
        "orion:chores:board:juniper": "[10,20,30]",
        "orion:chores:board:orion": "[]",
        "orion:chores:board:progress": "{}",
    }
    get_calls = 0

    def fake_run(argv: list[str], timeout: int = 60) -> tuple[int, str, str]:
        nonlocal get_calls
        key = argv[-1]
        get_calls += 1
        # Fail on the post-swap read (4th redis-cli GET)
        if get_calls == 4:
            raise live.LaneUnreadable("transient redis timeout")
        return 0, state[key] + "\n", ""

    puts: list[list[int]] = []

    def fake_urlopen(req: Any, timeout: int = 15) -> Any:
        body = json.loads(req.data.decode("utf-8"))
        puts.append(body["issue_numbers"])
        state["orion:chores:board:juniper"] = json.dumps(body["issue_numbers"], separators=(",", ":"))
        return _fake_urlopen_response({"saved": True}, status=200)

    monkeypatch.setattr(live, "_run", fake_run)
    monkeypatch.setattr(live.urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(live.LaneUnreadable, match="order restored"):
        live.board_write_roundtrip("http://hub.test", "redis://bus.test/0")
    # First PUT swapped [20, 10, 30]; finally PUT restored [10, 20, 30].
    assert puts == [[20, 10, 30], [10, 20, 30]]
    assert state["orion:chores:board:juniper"] == "[10,20,30]"


def test_board_write_refuses_when_fewer_than_two_issues(monkeypatch: pytest.MonkeyPatch) -> None:
    state = {
        "orion:chores:board:juniper": "[10]",
        "orion:chores:board:orion": "[]",
        "orion:chores:board:progress": "{}",
    }
    monkeypatch.setattr(live, "_run", lambda argv, timeout=60: (0, state[argv[-1]] + "\n", ""))
    ok, msg = live.board_write_roundtrip("http://hub.test", "redis://bus.test/0")
    assert ok is None
    assert "fewer than two" in msg


def test_today_offer_settled_uses_real_progress_keys() -> None:
    now = datetime(2026, 12, 28, 16, 0, tzinfo=timezone.utc)  # 2026-12-28 Denver
    assert live.today_offer_settled({"taken_today": True}, {}, now)
    assert live.today_offer_settled({}, {"offered_day": "2026-12-28"}, now)
    assert live.today_offer_settled({}, {"refused_day": "2026-12-28"}, now)
    assert live.today_offer_settled({}, {"taken_day": "2026-12-28"}, now)
    # A card's done_day (merge date) or an unrelated day key does not settle today's offer.
    assert not live.today_offer_settled(
        {"taken_today": False},
        {"offered_day": "2026-12-27", "cards": {"5526": {"column": "done", "done_day": "2026-12-28"}}},
        now,
    )


def test_board_write_refused_before_today_offer_settled(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    rows = [
        _row("chore:2026-12-25:5526:offered", "offered", denver="2026-12-25T00:06:04"),
        _row("chore:2026-12-25:5526:taken", "taken", "act_3ecd700166a24d44b1431575"),
        _row("chore:2026-12-25:5526:done", "done", "act_3ecd700166a24d44b1431575"),
    ]
    board = {"cards": [{"number": 5526, "column": "done"}], "taken_today": False}
    redis_map = {
        "orion:chores:board:juniper": "[1,2]",
        "orion:chores:board:orion": "[]",
        "orion:chores:board:progress": json.dumps({"offered_day": "2026-12-25", "cards": {"5526": {"column": "done"}}}),
    }
    _patch_happy_env(monkeypatch, rows=rows, board=board, redis_map=redis_map)
    rc = live.main(["--hub", "http://hub.test", "--bus", "redis://bus.test/0", "--board-write"])
    out = capsys.readouterr().out
    assert rc == 2
    assert "refused before today's Denver offer is settled" in out
