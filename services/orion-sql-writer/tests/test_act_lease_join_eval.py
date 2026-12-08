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


def test_gate_names_each_way_a_family_can_fail():
    rows = ev.parse("topic_foundry.run|65|0|0\nhub.retro_leisure|4|3|0\nthought.dream_hop|5|5|5\nnoise line\n")
    assert rows["thought.dream_hop"] == (5, 5, 5)
    bad = ev.gate(rows, ["topic_foundry.run", "hub.retro_leisure", "thought.dream_hop", "prime"])
    assert bad == ["topic_foundry.run: 65 acts, none joined to a lease",
                   "hub.retro_leisure: 3 acts joined to a lease, none with wh_by_host",
                   "prime: no closed acts in the window (cannot judge)"]
