"""Orion's review of PR #4711, point 3: a curiosity finding bet never changes a turn-bet aggregate."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.turn_self_bets import FACULTIES, TurnSelfBets, finding_summary, live_summary

NOW = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
REPO = Path(__file__).resolve().parents[3]


def _turn(i, faculty, status, p):
    return {"bet_id": f"c{i}:{faculty}", "correlation_id": f"c{i}", "faculty": faculty, "claim_kind": "probability",
            "caller": "chat", "placed_at": NOW - timedelta(hours=i), "settled_at": NOW, "status": status,
            "void_reason": None, "stated_p": p, "stated_lo": None, "stated_hi": None, "coverage": 0.8,
            "observed": None, "reference": None, "hit": status == "happened"}


def _finding(i, status, p=0.95, void_reason=None):
    return {**_turn(i, "curiosity.finding", status, p), "bet_id": f"curiosity.finding:r{i}",
            "correlation_id": f"finding:r{i}", "caller": "curiosity", "void_reason": void_reason}


TURN_ROWS = [_turn(i, f, "happened" if i % 3 else "not_happened", 0.3 + 0.01 * i)
             for i in range(60) for f in ("turn.self.asks_question", "turn.self.more_steps_than_usual")]
FINDING_ROWS = [_finding(i, "not_happened") for i in range(30)] + [_finding(99, "void", void_reason="timeout")]


def test_finding_rows_change_no_turn_aggregate():
    assert live_summary(TURN_ROWS + FINDING_ROWS) == live_summary(TURN_ROWS)
    assert "curiosity.finding" not in FACULTIES


def test_finding_bets_are_reported_apart():
    s = finding_summary(TURN_ROWS + FINDING_ROWS)
    assert s["n_rows"] == 31 and s["n_graded"] == 30 and s["n_graded_all"] == 30 and s["counts"] == {"not_happened": 30, "timeout": 1}
    assert s["hit_rate"] == 0.0 and abs(s["brier"] - 0.95 ** 2) < 1e-9


class _Store:
    def turn_self_bets(self, since, limit):
        return TURN_ROWS

    def finding_bets_settled(self, since):
        return FINDING_ROWS


def test_live_carries_a_separate_finding_block():
    out = TurnSelfBets(_Store(), clock=lambda: NOW).live(force=True)
    assert out["finding_bets"]["n_rows"] == 31 and out["n_rows"] == len(TURN_ROWS)


def test_every_turn_bet_reader_excludes_finding_bets():
    import re
    for rel in ("services/orion-prediction/evals/run_turn_surprise_replay_eval.py",
                "scripts/analysis/reverie_patch0_measure.py", "services/orion-thought/app/reverie_seeds.py"):
        text = (REPO / rel).read_text()
        reads = len(re.findall(r"from prediction_turn_self_bet", text, re.IGNORECASE))
        assert reads and text.count("faculty <> 'curiosity.finding'") >= reads, rel
    store = (REPO / "services/orion-prediction/app/store.py").read_text()
    body = store.split("def turn_self_bets(")[1].split("def ")[0]
    assert "faculty <> 'curiosity.finding'" in body


def test_calibration_counts_one_bet_per_query_thread_day():
    """Orion review pt 10: the same query re-bet on the same thread the same day counts once."""
    same = [{**_finding(i, "not_happened"), "observable": "SELECT count(*)  FROM t", "thread": "ref:1",
             "placed_at": NOW - timedelta(minutes=i)} for i in range(3)]
    other_day = {**_finding(7, "happened"), "observable": "select COUNT(*) from t", "thread": "ref:1",
                 "placed_at": NOW - timedelta(days=1)}
    s = finding_summary(same + [other_day])
    assert s["n_graded_all"] == 4 and s["n_graded"] == 2 and s["hit_rate"] == 0.5
