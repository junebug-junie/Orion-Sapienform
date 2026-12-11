"""Issue #4876 option D: the now seats one review memory per pull request, the latest round.

Earlier rounds stay stored. The chronicle still writes one experience per round. This filter runs
before the per-kind cut, so kind_total is the collapsed count.

Two paths the 60-brief ranking test does not pin (Orion, round 3 on the issue):

* second-row: a later round of the same PR is not a second row of the kind
* busier-kind: one row per distinct PR still counts, so a day of many PRs stays a busy kind
"""
from __future__ import annotations

import importlib.util
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT)]

from app.temporal_self_store import NOW_CANDIDATES_SQL  # noqa: E402
from orion.temporal_self.now import keep_latest_review_per_pr  # noqa: E402

T0 = datetime(2026, 12, 8, 18, 0, tzinfo=timezone.utc)


def _review(event_id: str, pr: int | None, round_index, at: datetime, *, payload_json: bool = False) -> dict:
    payload = {} if pr is None else {"pr_number": pr, "round_index": round_index}
    row = {"event_id": event_id, "source_kind": "body_change_review", "occurred_at": at,
           "ingested_at": at}
    if payload_json:
        row["payload_json"] = payload
    else:
        row["payload"] = payload
    return row


def _ids(rows) -> list[str]:
    return [r["event_id"] for r in keep_latest_review_per_pr(rows)]


def test_the_latest_round_of_each_pr_is_kept_and_other_kinds_pass_through():
    rows = [
        _review("r1", 1, 1, T0),
        _review("r3", 1, 3, T0),
        _review("r2-later", 1, 2, T0 + timedelta(hours=5)),
        _review("other-pr", 2, 1, T0),
        {"event_id": "memory_episode:x", "source_kind": "memory_episode", "occurred_at": T0, "payload": {}},
        _review("no-pr", None, 1, T0),
    ]
    ids = _ids(rows)
    assert "r3" in ids and "other-pr" in ids and "memory_episode:x" in ids and "no-pr" in ids
    assert "r1" not in ids and "r2-later" not in ids


def test_the_same_round_and_the_same_time_keep_the_greater_event_id():
    rows = [
        _review("b-id", 4810, 2, T0),
        _review("a-id", 4810, 2, T0),
    ]
    assert _ids(rows) == ["b-id"]


def test_a_later_time_wins_when_the_round_index_ties_and_payload_json_counts():
    rows = [
        _review("early", 9, "2", T0, payload_json=True),
        _review("late", 9, "2", T0 + timedelta(minutes=1), payload_json=True),
    ]
    assert _ids(rows) == ["late"]


def test_a_non_digit_round_index_is_zero_so_a_real_round_wins():
    rows = [
        _review("junk", 4, "2a", T0 + timedelta(hours=1)),
        _review("real", 4, 1, T0),
        _review("bool-round", 5, True, T0),
        _review("also", 5, 0, T0 + timedelta(seconds=1)),
    ]
    ids = _ids(rows)
    assert ids == ["real", "also"] or set(ids) == {"real", "also"}


def test_second_row_path_collapses_rounds_of_one_pr():
    """Two rounds of one PR leave one candidate. The earlier round is not a second row of the kind."""
    rows = [_review("round-1", 7, 1, T0), _review("round-2", 7, 2, T0 + timedelta(minutes=10))]
    kept = keep_latest_review_per_pr(rows)
    assert [r["event_id"] for r in kept] == ["round-2"]


def test_busier_kind_path_keeps_one_row_per_distinct_pr():
    """Distinct PRs each keep a row, so a day of many reviews is still a busy kind."""
    rows = [_review(f"p{i}", i, 1, T0 + timedelta(minutes=i)) for i in range(3)]
    kept = keep_latest_review_per_pr(rows)
    assert len(kept) == 3


def test_the_now_sql_drops_an_older_round_before_it_counts_the_kind():
    sql = " ".join(NOW_CANDIDATES_SQL.split())
    assert "body_change_review" in sql and "pr_number" in sql and "round_index" in sql
    # The collapse is in the inner WHERE, the same query that computes kind_total, so the count sees one row per PR.
    inner = sql.split(") x WHERE", 1)[0]
    assert "AND NOT (" in inner and "count(*) OVER" in inner and "source_kind = 'body_change_review'" in inner
    replay = (REPO_ROOT / "scripts" / "body_now_mix_replay.py").read_text()
    assert "pr_number" in replay and "round_index" in replay and "keep_latest_review_per_pr" in replay


def test_the_replay_counts_kind_total_after_the_collapse():
    spec = importlib.util.spec_from_file_location(
        "body_now_mix_replay", REPO_ROOT / "scripts" / "body_now_mix_replay.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = [
        _review("round-1", 7, 1, T0),
        _review("round-2", 7, 2, T0 + timedelta(minutes=10)),
        _review("other", 8, 1, T0),
    ]
    out = mod.candidates(rows, T0 - timedelta(hours=1), T0 + timedelta(hours=1), set(), 8)
    reviews = [r for r in out if r["source_kind"] == "body_change_review"]
    assert sorted(r["event_id"] for r in reviews) == ["other", "round-2"]
    assert {r["kind_total"] for r in reviews} == {2}
