"""Pin that every current ``self:definition`` reader prefers ``self.now`` rows
(``change_note IS NOT NULL``) ahead of pre-split anatomy rows, then ``created_at DESC``.
"""
from __future__ import annotations

from pathlib import Path

from orion.curiosity.self_now_gather import NEWEST_SELF_DEFINITION_SQL
from orion.curiosity.self_panel import _HISTORY_SQL
from orion.evals.self_sense import SELF_DEFINITION_VERSION_SQL
from orion.evals.self_sense_runner import SELF_DEFINITION_VERSION_SQL_POSITIONAL
from orion.orion_day.whole_self import SELF_DESCRIPTION_SQL
from orion.substrate.felt_state_reader import _LANES

PREFER = "ORDER BY (change_note IS NOT NULL) DESC, created_at DESC"
REPO = Path(__file__).resolve().parents[3]


def test_all_six_readers_prefer_self_now_rows_over_pre_split_rows() -> None:
    assert PREFER in NEWEST_SELF_DEFINITION_SQL
    assert PREFER in _HISTORY_SQL
    assert PREFER in SELF_DEFINITION_VERSION_SQL
    assert PREFER in SELF_DEFINITION_VERSION_SQL_POSITIONAL
    assert PREFER in SELF_DESCRIPTION_SQL

    self_def_lane = next(l for l in _LANES if l.ctx_key == "orion_self_definition")
    assert "(change_note IS NOT NULL) DESC, created_at DESC" in self_def_lane.order_by_sql

    reverie_src = (REPO / "services/orion-thought/app/reverie_seeds.py").read_text(encoding="utf-8")
    assert PREFER in reverie_src
