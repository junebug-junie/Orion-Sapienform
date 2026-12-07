"""Mechanics of the camera scene-change calm eval (PE retire Patch 3): v2-only bands, seed share,
displacement in full sets."""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_scene_change_calm_eval as ev  # noqa: E402

ROOM, WALK = ev.CAMERAS


def _calm(n: int, seed: int = 1) -> list[float]:
    rng = random.Random(seed)
    return [max(0.0, -__import__("math").log((rng.randrange(288) + 1) / 289) - 1.0) for _ in range(n)]


def test_calm_values_pass_and_a_saturating_scale_fails():
    assert all(c.ok for c in ev.history_checks(ROOM, _calm(4000), min_rows=500))
    stuck = [0.0] * 300 + [4.67] * 700
    assert not all(c.ok for c in ev.history_checks(ROOM, stuck, min_rows=500))
    (c,) = ev.history_checks(ROOM, _calm(100), min_rows=500)
    assert c.ok is None


def _set(*seeds):
    return [{"focal_node_refs": [n], "notes": ["endogenous_seed", s]} for n, s in seeds]


_DISP = "displacement in full sets (worst camera-attributable drop)"


def test_seed_share_band_and_total_and_displacement():
    other = ("node:prediction.room", "source:prediction_error")
    before = [_set(other, ("x", "source:repair_pressure"), ("y", "source:attention_open_loop"))] * 50
    after = [_set((ROOM, "source:scene_change"))] * 5 + [_set((WALK, "source:scene_change"))] * 5 + [_set()] * 90
    after += [_set(other, ("x", "source:repair_pressure"), ("y", "source:attention_open_loop"))] * 45
    checks = {c.name: c for c in ev.curiosity_checks(after, before)}
    assert checks[f"{ROOM} seeds in share of sets"].ok
    assert checks["camera seeds total (7 d)"].ok
    assert checks[_DISP].ok  # 50 -> 45 is -10 %
    # Before: `other` appears in both camera-free and camera-containing full sets.
    # After: camera-free keeps `other`; camera sets replace it — attributable fail.
    before_mixed = (
        [_set(other, ("x", "source:repair_pressure"), ("y", "source:attention_open_loop"))] * 30
        + [_set(other, (ROOM, "source:scene_change"), ("y", "source:attention_open_loop"))] * 20
    )
    after_crowded = (
        [_set(other, ("x", "source:repair_pressure"), ("y", "source:attention_open_loop"))] * 30
        + [_set((ROOM, "source:scene_change"), ("x", "source:repair_pressure"), ("y", "source:attention_open_loop"))] * 20
        + [_set((WALK, "source:scene_change"))] * 5
        + [_set()] * 50
    )
    checks = {c.name: c for c in ev.curiosity_checks(after_crowded, before_mixed)}
    assert checks[_DISP].ok is False
    assert checks[_DISP].value is not None and checks[_DISP].value > ev.MAX_DISPLACEMENT


def test_retired_pe_nodes_do_not_count_as_displacement():
    """Killed PE nodes (PR #3809) go to zero because they were retired, not displaced."""
    live = ("node:prediction.room", "source:prediction_error")
    killed = ("node:substrate.execution", "source:attention_open_loop")
    before = [_set(live, killed, ("y", "source:repair_pressure"))] * 50
    # Live source holds; killed source vanishes entirely (retirement).
    after = (
        [_set((ROOM, "source:scene_change"))] * 5
        + [_set((WALK, "source:scene_change"))] * 5
        + [_set()] * 90
        + [_set(live, ("y", "source:repair_pressure"), ("z", "source:q"))] * 45
    )
    checks = {c.name: c for c in ev.curiosity_checks(after, before)}
    assert checks[_DISP].ok
    assert "node:substrate.execution" not in checks[_DISP].detail
    assert killed[0] in ev.RETIRED_PREDICTION_ERROR_NODE_IDS


def test_independent_pe_seed_decline_is_not_camera_displacement():
    """A source that drops equally in camera-free sets does not fail the gate."""
    other = ("node:prediction.body", "source:prediction_error")
    before = [_set(other, ("x", "source:repair_pressure"), ("y", "source:attention_open_loop"))] * 50
    # Halve `other` everywhere (camera-free and with cameras) — not camera crowding.
    after = (
        [_set((ROOM, "source:scene_change"))] * 5
        + [_set((WALK, "source:scene_change"))] * 5
        + [_set()] * 90
        + [_set(other, ("x", "source:repair_pressure"), ("y", "source:attention_open_loop"))] * 25
    )
    checks = {c.name: c for c in ev.curiosity_checks(after, before)}
    assert checks[_DISP].ok
    assert checks[_DISP].value is not None and checks[_DISP].value <= 0.0


def test_the_eval_sql_reads_v2_rows_only():
    assert "scale = 'v2'" in ev.ROWS_SQL
    assert "scale IN ('v2','v2_partial')" in ev.CUTOVER_SQL
    assert ev.KNOWN_CUTOVER.year == 2026
    assert ev.KNOWN_CUTOVER_SUNSET > ev.KNOWN_CUTOVER
