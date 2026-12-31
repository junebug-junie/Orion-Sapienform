"""The issue #4740 eval's SQL builder, parser and gate (services/orion-sql-writer/evals/act_lease_join_by_family.py)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "evals" / "act_lease_join_by_family.py"
_spec = importlib.util.spec_from_file_location("act_lease_join_by_family", _PATH)
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)


def test_sql_joins_on_the_acts_own_correlation_id_and_escapes_literals():
    sql = ev.family_sql("2026-12-09 00:00+00", ("topic_foundry.run", "o'brien"))
    assert "g.turn_correlation_id = a.correlation_id" in sql
    assert "'o''brien'" in sql and "'2026-12-09 00:00+00'::timestamptz" in sql


def test_an_empty_wh_map_is_not_counted_as_measured():
    # Orion's review of PR #4757, Q4: {} is a JSON object too.
    assert "<> '{}'::jsonb" in ev.family_sql("2026-12-09", ("x",))


def test_measured_energy_is_counted_among_joined_acts_only():
    # Follow-up review: wh over all acts could exceed joined and pass a wh/joined rate above 1.0.
    sql = ev.family_sql("2026-12-09", ("x",))
    assert sql.count("g.turn_correlation_id = a.correlation_id") == 2


def test_exact_thresholds_pass_and_zero_acts_never_divides():
    rows = ev.parse("x|4|2|2\ny|20|10|10\n")
    assert ev.gate(rows, ["x", "y"]) == []
    assert ev.gate({}, ["z"], min_acts=0) == ["z: 0 closed acts in the window, fewer than 0 (cannot judge)"]


def test_gate_uses_rates_and_a_minimum_sample():
    rows = ev.parse("topic_foundry.run|65|0|0\nhub.retro_leisure|10|9|8\nthought.dream_hop|5|5|5\n"
                    "thought.painting[artifact_produced]|8|5|5\nthought.painting[output_used]|2|1|1\n"
                    "prime|2|2|2\nnoise line\n")
    assert rows["thought.dream_hop"] == (5, 5, 5)
    bad = ev.gate(rows, ["topic_foundry.run", "hub.retro_leisure", "thought.dream_hop", "thought.painting",
                         "prime", "aitown.session"])
    assert bad == ["topic_foundry.run: 0/65 acts joined to a lease, under 0.50",
                   "hub.retro_leisure: 8/9 joined acts with wh_by_host, under 0.95",
                   "prime: 2 closed acts in the window, fewer than 3 (cannot judge)",
                   "aitown.session: 0 closed acts in the window, fewer than 3 (cannot judge)"]


def test_paintings_are_split_by_signal_and_totalled():
    rows = ev.parse("thought.painting[artifact_produced]|8|5|5\nthought.painting[output_used]|2|1|0\n")
    assert rows["thought.painting"] == (10, 6, 5)
    assert "a.signal_id" in ev.family_sql("2026-12-09", ("thought.painting",))


def test_stamp_sql_reports_expected_window_share_and_matches():
    sql = ev.stamp_sql("2026-12-09")
    assert "(l.holder = 'orion-topic-foundry' and w.actor in ('topic_foundry.run'))" in sql
    assert "a.correlation_id = l.turn_correlation_id" in sql


def test_a_stamp_naming_a_real_but_wrong_act_fails():
    rows = [("orion-topic-foundry", "topic_foundry.run", 3000), ("orion-thought", "thought.painting", 50),
            ("orion-hub-retro", "hub.chat_reply", 2)]
    assert ev.wrong_family(rows) == ["orion-hub-retro: 2 leases name a hub.chat_reply act (not hub.retro_leisure)"]
    assert "join grammar_acts a on a.correlation_id = g.turn_correlation_id" in ev.stamp_actor_sql("2026-12-09")
