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
