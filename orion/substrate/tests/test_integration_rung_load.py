"""The integration test's reads, shared by the replay script and the weekly run (issue #3296, patch 3).

The script's queries for the fixed window are pinned by hash: a moved loader may not change what patch 2 reads.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from orion.substrate import integration_rung as ir
from orion.substrate import integration_rung_load as load

REPO = Path(__file__).resolve().parents[3]
# Taken from scripts/integration_rung_replay.py at 26e1c91018, before the loading code moved: every query it sends, in this order.
FIXED_QUERIES = "a34fb422af4473d6"


def replay():
    sys.path.insert(0, str(REPO))
    spec = importlib.util.spec_from_file_location("integration_rung_replay_load_t", REPO / "scripts" / "integration_rung_replay.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def answers(asked: list[str]):
    """Made-up rows. No test here can reach a database."""
    def read(q: str) -> list[list[str]]:
        asked.append(" ".join(q.split()))
        if "bus_traffic_rollup_5m" in q:
            return [[str(h), "b", " ".join(f"{s}=30" for s in load.NEEDED)] for h in range(ir.WINDOW_HOURS)]
        if "floor(" in q:
            return [[str(h), "5"] for h in range(ir.WINDOW_HOURS)]
        if "waited_ms" in q:
            return [["1.5", "900", "cortex-exec", ""], ["-2", "5", "durable-runs:x", "reading.turn"]]
        return []
    return read


def test_the_script_asks_the_same_questions_as_before_the_code_moved(monkeypatch):
    rp, asked = replay(), []
    monkeypatch.setattr(rp, "read", answers(asked))
    rp.load_rows(), rp.missing_hours(), rp.load_sittings(), rp.reach_table()
    at, ms, owner, rec = rp.load_waits()
    asked += [" ".join(q.split()) for q in rp.COUNT_QUERIES.values()]
    assert hashlib.sha256("\n".join(asked).encode()).hexdigest()[:16] == FIXED_QUERIES
    assert (at.tolist(), ms.tolist(), owner.tolist()) == ([1.5, -2.0], [900.0, 5.0], [load.ELSE, "inquiry"])
    assert rec["rows_by_part"] == {load.ELSE: 1, "inquiry": 0}  # a wait before the window is a cause, not a row in it
    assert rp.WINDOW == load.FIXED and ir.parts_hash() == "af1e21cb88478157"


def test_a_moving_window_moves_every_date_and_keeps_the_length():
    w, asked = load.window_ending(date(2026, 12, 28)), []
    assert load.window_ending(date(2026, 12, 22)) == load.FIXED and load.FIXED.hours == ir.WINDOW_HOURS
    assert (w.start, w.end, w.hours) == ("2026-12-01T00:00:00+00:00", "2026-12-28T00:00:00+00:00", ir.WINDOW_HOURS)
    read = answers(asked)
    for fn in (load.load_rows, load.load_waits, load.missing_hours, load.load_sittings, load.reach_table):
        fn(read, w)
    asked += [load.census_query(w), *load.count_queries(w).values()]
    assert all("2026-12-28" in q for q in asked)
    assert not [q for q in asked if "2026-11-25" in q or "2026-12-22" in q]


def test_weekends_follow_the_window_and_are_unchanged_for_the_fixed_one():
    grid = ir.window_grid(1.0)
    day = np.floor((grid.starts - 7) / 24).astype(int)  # what the code said before: day 0 is Wednesday 2026-11-25, UTC-7
    assert np.array_equal(ir.slow_causes(grid)[:, 0], np.isin((day + 2) % 7, (5, 6)).astype(float))
    moved = ir.slow_causes(load.window_ending(date(2026, 12, 28)).grid(1.0))[:, 0]
    assert np.flatnonzero(moved)[0] == 4 * 24 + 7  # Saturday 2026-12-05 00:00 in Denver
    summer = ir.slow_causes(load.window_ending(date(2027, 7, 1)).grid(1.0))[:, 0]
    assert np.flatnonzero(summer)[0] == 24 + 6  # window starts Friday 2027-06-04; Denver is six hours behind UTC in summer


def test_a_reason_that_is_about_the_fixed_window_is_not_said_of_another():
    w = load.window_ending(date(2026, 12, 28))
    counts = {"hub_browse": 9, "retro_play": 3, "gpu_wait": 5, "prime_thought": 7}
    assert load.census(counts, load.FIXED) == ir.census(counts)
    out = load.census(counts, w)
    for kind in ("hub_browse", "retro_play"):
        assert out[kind]["left_out"].startswith("left out when the parts were frozen") and "2026-11-25 to 2026-12-22" in out[kind]["left_out"]
    assert out["gpu_wait"] == ir.census(counts)["gpu_wait"] and out["prime_thought"]["part"] == "prime"
    with pytest.raises(ir.UnlistedKind, match="brand_new_kind"):
        load.census({"brand_new_kind": 3}, w)


def test_a_kind_that_began_later_is_left_out_with_its_day_and_the_frozen_hash_stays():
    out = load.census({"prime_thought": 7, "chore": 3}, load.window_ending(date(2026, 12, 28)))
    assert out["chore"] == {"rows": 3, "part": None, "left_out": load.ADDED_LATER["chore"]} and "2026-12-22" in out["chore"]["left_out"]
    assert not set(load.ADDED_LATER) & (set(ir.LEFT_OUT) | {k for ks in ir.PARTS.values() for k in ks})
    assert ir.parts_hash() == "af1e21cb88478157"


def test_every_kind_orion_can_have_is_placed():
    """A new kind fails here, in the change that adds it. Unplaced, it would turn a later week into could_not_measure.
    To place it, add it to ADDED_LATER with its first day. Making it a part needs a dated revision of the spec."""
    from typing import get_args

    from orion.schemas.temporal_self import TemporalSourceKind
    from orion.temporal_self.sources import RETIRED_KINDS

    placed = {k for ks in ir.PARTS.values() for k in ks} | set(ir.LEFT_OUT) | set(load.ADDED_LATER)
    assert set(get_args(TemporalSourceKind)) - RETIRED_KINDS - placed == set()


def test_a_stored_roam_does_not_stop_the_weekly_measure():
    from orion.substrate import integration_measure as im

    week = load.window_ending(date(2026, 12, 28))
    row = load.census({"embodied_roam": 2, "prime_thought": 3}, week)["embodied_roam"]
    assert row["part"] is None and row["rows"] == 2 and "2026-12-25" in row["left_out"]

    # The whole measure gets past the census: it stops on the missing hours of this fake record, not on the kind.
    def read(q):
        if "GROUP BY 1" in q and "source_kind, count(*)" in q:
            return [["embodied_roam", "2"], ["prime_thought", "3"]]
        return [] if "bus_traffic" in q else [[str(h), "1"] for h in range(300)]

    out = im.measure(read, date(2026, 12, 28), runner=None)
    assert "hours" in str(out) and "embodied_roam" in {k["kind"] for k in out["left_out_kinds"]}


def test_too_many_missing_hours_is_a_reason_the_script_still_stops_on(monkeypatch):
    few = lambda q: [] if "bus_traffic" in q else [[str(h), "1"] for h in range(300)]  # noqa: E731
    with pytest.raises(load.CannotMeasure, match="54% of hours"):
        load.missing_hours(few, load.window_ending(date(2026, 12, 28)))
    rp = replay()
    monkeypatch.setattr(rp, "read", few)
    with pytest.raises(SystemExit, match="54% of hours"):
        rp.missing_hours()
