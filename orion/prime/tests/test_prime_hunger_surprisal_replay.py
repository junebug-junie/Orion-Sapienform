"""The B0 hunger replay's pure parts (orion/prime/evals/run_prime_hunger_surprisal_replay.py)."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from orion.prime.evals import run_prime_hunger_surprisal_replay as rp

T = datetime(2026, 11, 23, 0, 0, tzinfo=timezone.utc)


def test_act_surprisal_is_minus_ln_the_stated_chance_of_what_happened_floored():
    assert rp.act_surprisal(0.7, 1) == pytest.approx(-math.log(0.7))
    assert rp.act_surprisal(0.7, 0) == pytest.approx(-math.log(0.3))
    assert rp.act_surprisal(0.999, 0) == pytest.approx(-math.log(0.01))  # floored: one miss is at most 4.6 nats
    assert rp.act_surprisal(0.05, 1) >= math.log(10)  # an unlikely act that succeeds passes too


def test_act_kinds_and_prime_own_rows_are_skipped():
    assert rp.act_kinds("hub.world_pulse_read", "look", "https://x") == ["action_outcome", "reading_turn"]
    assert rp.act_kinds("prime", "make", "intention:abc") == ["action_outcome", "intention_close"]
    acts = [{"act_id": "t", "actor": "prime", "verb": "infer", "object_ref": "prime_thought:1", "at": T.isoformat(),
             "predicted": 0.99, "value": 0},
            {"act_id": "p", "actor": "prime", "verb": "predict", "object_ref": "x", "at": T.isoformat(),
             "predicted": 0.95, "value": 0}]
    rows = rp.rows_from(acts, [])
    assert [r["event_id"] for r in rows] == ["action_outcome:p"]  # Prime's thought act and prime_thought dropped


def test_simulate_reaches_every_row_unless_the_cap_was_full_at_every_read():
    rows = [{"event_id": f"a{i}", "source_kind": "action_outcome", "occurred_at": T + timedelta(minutes=i),
             "surprise_nats": 4.0 - 0.01 * i, "family": "f"} for i in range(5)]
    rows.append({"event_id": "low", "source_kind": "action_outcome", "occurred_at": T, "surprise_nats": 1.0,
                 "family": "f"})
    r = rp.simulate(rows, T - timedelta(hours=1), T + timedelta(hours=2), cap=10)
    assert set(r["first_pick"]) == {f"a{i}" for i in range(5)} and r["missed"] == [] and r["full_reads"] == 0
    tight = rp.simulate(rows, T - timedelta(hours=1), T + timedelta(hours=2), cap=2)
    assert tight["missed"] == [] and tight["full_reads"] > 0 and len(tight["first_pick"]) < 5
    weeks = rp.report(rows, r)
    assert weeks == {"2026-11-23": {"candidates": 5, "over_bar": 5, "by_kind": {"action_outcome": 5},
                                    "by_family": {"f": 5}}}


def test_full_cap_reads_owned_by_one_family_are_counted():
    """Orion's review of #4103, question 2: one incident (one family's burst) can hold every place in the cap."""
    burst = [{"event_id": f"b{i}", "source_kind": "action_outcome", "occurred_at": T,
              "surprise_nats": 3.0 - 0.01 * i, "family": "hub.retro_watch.look"} for i in range(3)]
    r = rp.simulate(burst, T - timedelta(hours=1), T + timedelta(hours=2), cap=2)
    assert r["full_reads"] > 0 and r["one_family_full"] == {"hub.retro_watch.look": r["full_reads"]}
    mixed = burst + [{"event_id": "j", "source_kind": "action_outcome", "occurred_at": T, "surprise_nats": 2.99,
                      "family": "hub.retro_commentary.say"}]
    m = rp.simulate(mixed, T - timedelta(hours=1), T + timedelta(hours=2), cap=3)
    assert m["full_reads"] > 0 and m["one_family_full"] == {}  # 3.0, 2.99 (other family), 2.99: two families


def test_lifetime_reach_names_the_starved_row_and_wakes_spend_the_budget():
    """Orion's review of #4086, question 5: with more over-bar rows in a day than the cap, the smallest one can lose
    every read and die unseen; the replay must say so. Question 4: wakes, not reach."""
    rows = [{"event_id": f"a{i}", "source_kind": "action_outcome", "occurred_at": T,
             "surprise_nats": 4.6 - 0.01 * i, "family": "f"} for i in range(3)]  # one burst: they age out together
    r = rp.simulate(rows, T - timedelta(hours=1), T + timedelta(hours=30), cap=2)
    assert r["died_unseen"] == ["a2"] and r["missed"] == []  # exempt (every read was full), but counted
    assert set(r["first_pick"]) == {"a0", "a1"}
    wakes = rp.simulate_wakes(rows, T - timedelta(hours=1), T + timedelta(hours=30), cap=10)
    assert [w[1]["event_id"] for w in wakes] == ["a0", "a1", "a2"]  # one wake per read, strongest first
    assert len(rp.simulate_wakes(rows, T - timedelta(hours=1), T + timedelta(hours=30), budget=2)) == 2
    rep = rp.wake_report(wakes, T, T + timedelta(days=2))
    assert rep["wakes"] == 3 and rep["per_day_mean"] == 1.5 and rep["busiest_days"][0]["families"] == {"f": 3}


def test_pull_sql_has_no_placeholder_left(monkeypatch):
    sent = []
    monkeypatch.setattr(rp, "_psql", lambda sql: sent.append(sql) or [])
    rp.pull(T - timedelta(days=1), T)
    assert len(sent) == 2 and not any("%(" in s for s in sent)
    assert "'ran', (SELECT" in sent[0] and "'note', outcome_note" in sent[0]


def test_could_not_run_closes_never_reach_hunger():
    """Orion's review of #4103, round 2, question 2: the B0 replay mirrors #4125's not-run rule (same replay_ran as
    the Patch B replay), so a seat refusal or a cancelled run is not counted as a hunger candidate."""
    base = {"actor": "hub.retro_watch", "verb": "look", "object_ref": "x", "at": T.isoformat(), "predicted": 0.99,
            "value": 0, "source": "producer", "signal": "artifact_produced"}
    acts = [{**base, "act_id": "seat", "note": "look no_seat: pool:deadline"},
            {**base, "act_id": "said", "note": "", "ran": False},
            {**base, "act_id": "ran", "note": "look produced nothing"},
            {**base, "act_id": "run", "actor": "durable.session_roundup", "verb": "ask", "note": "cancelled"}]
    assert [r["event_id"] for r in rp.rows_from(acts, [])] == ["action_outcome:ran"]
