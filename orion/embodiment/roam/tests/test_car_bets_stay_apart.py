"""The house map's bets (body 'car') are read by the map alone: not by Orion's play ledger, not by the self-monitor.

Design: docs/superpowers/specs/2026-12-29-body-house-map-design.md, "Metric gate"."""
from __future__ import annotations

import sqlite3

from orion.dig import play
from orion.self_monitor.collect import SOURCES


def test_only_play_bets_reach_the_play_ledger_and_the_self_monitor():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE prediction_action_bet (bet_id, domain, skill, p, placed_at, settled_at, result, body)")
    for body in ("retro", "mind", "car"):
        db.execute("INSERT INTO prediction_action_bet VALUES (?, 'd', 's', 0.5, 1, 2, 'success', ?)", (body, body))
    monitor = next(sql for name, sql, _ in SOURCES if name == "prediction_action_bet")
    assert [r[0] for r in db.execute(monitor, {"since": 0})] == ["retro"]
    assert [r[0] for r in db.execute(f"SELECT bet_id FROM prediction_action_bet WHERE {play._PLAY_BODY}")] == ["retro"]
