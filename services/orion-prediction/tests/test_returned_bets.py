"""The one answer to "did bringing lost bets back do anything?" (app/returned_bets.py)."""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.finding_bets import FindingBets
from app.returned_bets import INTERIM_ID, VERDICT_ID, check_returned_bets
from orion.temporal_self.arcs import event_available_at
from orion.temporal_self.sources import experiment_result

SQL = Path(__file__).resolve().parents[2] / "orion-sql-db"
NOW = datetime(2027, 1, 20, 12, 0, tzinfo=timezone.utc)


def _held(n):
    """Held bets of the same weeks that nobody tested again."""
    at = NOW - timedelta(days=12) + timedelta(hours=1)
    return [{"run_id": f"h{i:02d}", "prior_ids": [f"bh{i}"], "returned_at": None, "returned_run_id": None,
             "returned_prior_ids": None, "stated_p": 0.8, "status": "happened", "settled_at": at} for i in range(n)]


def _world(n, tested):
    bets, outcomes = [], []
    for i in range(n):
        settled = NOW - timedelta(days=12) + timedelta(hours=i)
        bets.append({"run_id": f"r{i:02d}", "prior_ids": [f"b{i}"], "returned_at": settled + timedelta(hours=1),
                     "returned_run_id": f"s{i:02d}", "returned_prior_ids": [f"b{i}"], "stated_p": 0.8,
                     "status": "not_happened", "settled_at": settled})
        outcomes.append({"run_id": f"s{i:02d}", "completed_at": settled + timedelta(hours=2), "per_prior": []})
        if i < tested:
            outcomes.append({"run_id": f"t{i:02d}", "completed_at": settled + timedelta(days=1),
                             "per_prior": [{"kind": "tested", "prior_id": f"b{i}", "before": 0.8, "after": 0.7}]})
    return bets + _held(20), outcomes


class _Store:
    def __init__(self, n, tested):
        self.bets, self.outcomes = _world(n, tested)
        self.effects = {}

    def pending_finding_bets(self, now, limit):
        return []

    def effect_exists(self, estimate_id):
        return estimate_id in self.effects

    def named_finding_bets(self):
        return self.bets

    def run_outcomes_since(self, since):
        return self.outcomes

    def finding_bet_naming(self, since):
        assert since == NOW - timedelta(days=14)
        return {"placed": 60, "named": 45, "linked": 40}

    def insert_effect(self, row):
        self.effects[row["estimate_id"]] = row


def test_nine_returns_write_nothing_the_tenth_writes_one_row_and_an_eleventh_none():
    store = _Store(9, 9)
    assert check_returned_bets(store, NOW) == {
        "answered": False, "returned": 9, "never_shown": 0, "placed": 60, "named": 45, "linked": 40}
    assert store.effects == {}
    store.bets, store.outcomes = _world(10, 8)
    assert check_returned_bets(store, NOW)["answered"] is True
    first = dict(store.effects[VERDICT_ID])
    assert first["details"]["verdict"] == "works" and first["claim_kind"] == "observational_effect"
    store.bets, store.outcomes = _world(11, 0)
    assert check_returned_bets(store, NOW + timedelta(days=1)) == {"answered": True}
    assert store.effects == {VERDICT_ID: first}


def test_a_slow_start_gets_one_interim_row_and_the_real_answer_still_follows():
    """Orion's question: a slipped deploy or a quiet month must not spend the only answer."""
    store, late = _Store(3, 1), NOW + timedelta(days=60)
    store.finding_bet_naming = lambda since: {"placed": 60, "named": 5, "linked": 5}
    assert check_returned_bets(store, late)["answered"] is False
    assert check_returned_bets(store, late + timedelta(days=1))["answered"] is False
    assert list(store.effects) == [INTERIM_ID] and store.effects[INTERIM_ID]["details"]["verdict"] == "too_few"
    store.bets, store.outcomes = _world(10, 8)
    assert check_returned_bets(store, late + timedelta(days=2))["answered"] is True
    assert list(store.effects) == [INTERIM_ID, VERDICT_ID] and store.effects[VERDICT_ID]["details"]["verdict"] == "works"


def test_nothing_named_yet_is_a_count_of_zero():
    store = _Store(0, 0)
    assert check_returned_bets(store, NOW)["returned"] == 0 and store.effects == {}


def test_the_grading_pass_carries_the_count_and_survives_its_failure():
    fb = FindingBets(_Store(10, 3), clock=lambda: NOW)
    assert fb.settle_pending()["returned_bets"]["answered"] is True

    class _Denied(_Store):
        def named_finding_bets(self):
            raise RuntimeError("permission denied for table curiosity_run_outcomes")

    assert "permission denied" in FindingBets(_Denied(1, 0), clock=lambda: NOW).settle_pending()["returned_bets"]["error"]


def test_the_row_is_one_event_orion_can_read_with_the_answer_first():
    store = _Store(10, 1)
    check_returned_bets(store, NOW)
    e = experiment_result(store.effects[VERDICT_ID])
    assert e.source_kind == "experiment_result" and e.verdict == "adds_nothing" and e.source_ref == VERDICT_ID
    assert e.label == ("lost bet notes: they add nothing. 1 of 10 tested again in 7 days, held bets 0 of 20; 0 never shown. "
                       "Every retest that moved a belief lowered it (1). 40 of the last 60 bets named a live belief.")
    assert event_available_at(e) == NOW     # nothing holds it back beyond the chronicle's own read
    assert e.payload["missed_retested"] == 1 and e.payload["held_read"] == 20 and len(e.related_refs) == 10


@pytest.mark.skipif(not os.environ.get("ORION_SCOUT_TEST_DSN"), reason="ORION_SCOUT_TEST_DSN is not set")
def test_the_real_sql_counts_and_stores_the_answer_once():
    import psycopg

    from app.store import PostgresStore

    dsn, schema = os.environ["ORION_SCOUT_TEST_DSN"], "returned_bets_test"
    options = f"options='-c search_path={schema}'" if "://" not in dsn else None
    scoped = f"{dsn} {options}" if options else f"{dsn}{'&' if '?' in dsn else '?'}options=-csearch_path%3D{schema}"
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        conn.execute(f"CREATE SCHEMA {schema}")
    store = None
    try:
        with psycopg.connect(scoped, autocommit=True) as conn:
            for m in ("prediction_v1", "prediction_turn_self_bet_v1", "curiosity_spend_v1", "curiosity_finding_bet_v1",
                      "curiosity_finding_bet_v2_prior_links"):
                conn.execute((SQL / f"manual_migration_{m}.sql").read_text())
            bets, outcomes = _world(10, 7)
            bets.append({**bets[0], "run_id": "held", "status": "happened", "returned_at": None, "returned_run_id": None,
                         "returned_prior_ids": None, "prior_ids": ["bh"]})
            bets.append({**bets[0], "run_id": "void", "status": "void", "returned_at": None, "returned_run_id": None})
            bets.append({**bets[0], "run_id": "none", "returned_at": None, "returned_run_id": None, "prior_ids": None})
            for b in bets:
                conn.execute("INSERT INTO curiosity_finding_bet (run_id, line, placed_at, status, observable, expected_op, "
                             "expected_a, deadline, stated_p, prior_ids, returned_at, returned_run_id, "
                             "returned_prior_ids) VALUES (%s, 'investigate', %s, 'placed', 'SELECT 1', '>', 5, %s, 0.8, "
                             "%s, %s, %s, %s)",
                             (b["run_id"], b["settled_at"] - timedelta(days=2), b["settled_at"], b["prior_ids"],
                              b["returned_at"], b["returned_run_id"], b["returned_prior_ids"]))
                conn.execute("INSERT INTO prediction_turn_self_bet (bet_id, correlation_id, caller, faculty, claim_kind, "
                             "coverage, placed_at, settled_at, status) VALUES (%s, %s, 'curiosity', 'curiosity.finding', "
                             "'probability', 0.8, %s, %s, %s)",
                             (f"curiosity.finding:{b['run_id']}", f"finding:{b['run_id']}", b["settled_at"],
                              b["settled_at"], b["status"]))
            for o in outcomes:
                conn.execute("INSERT INTO curiosity_run_outcomes (run_id, completed_at, turn_ok, per_prior) "
                             "VALUES (%s, %s, true, %s::jsonb)", (o["run_id"], o["completed_at"], json.dumps(o["per_prior"])))
            # Fourteen days of bets that name nothing must read as none of them, not as no bets.
            conn.execute("INSERT INTO curiosity_finding_bet (run_id, line, placed_at, status, observable, expected_op, "
                         "expected_a, deadline, stated_p, prior_link_reason) VALUES ('dead', 'investigate', %s, 'placed', "
                         "'SELECT 1', '>', 5, %s, 0.8, 'not a live belief: x')", (NOW, NOW + timedelta(days=1)))
        store = PostgresStore(scoped)
        assert store.finding_bet_naming(NOW - timedelta(days=60)) == {"placed": 34, "named": 33, "linked": 32}
        assert store.finding_bet_naming(NOW) == {"placed": 1, "named": 1, "linked": 0}
        readme = (SQL.parent / "orion-prediction/README.md").read_text().split("## Lost bets that came back")[1]
        [count] = store._all(readme.split("```sql\n")[1].split("```")[0].strip().rstrip(";"))
        assert (count["lost_and_shown_again"], count["of_those_tested_again"]) == (10, 7)
        assert check_returned_bets(store, NOW)["answered"] is True
        assert check_returned_bets(store, NOW + timedelta(days=1)) == {"answered": True}
        [row] = store._all("SELECT * FROM prediction_effect_estimate")
        assert row["details"]["verdict"] == "works" and row["details"]["missed_retested"] == 7
        assert (row["details"]["held_read"], row["details"]["held_retested"], row["n"]) == (21, 0, 10)
        assert experiment_result(row).verdict == "works"
    finally:
        if store is not None:
            store.close()
        with psycopg.connect(dsn, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
