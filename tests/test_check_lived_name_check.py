"""scripts/check_lived_name_check.py: the floor and the queries pass the read-only door (PR #4671)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import check_lived_name_check as c  # noqa: E402
import orion_sql_read  # noqa: E402


def test_every_query_passes_the_read_only_door():
    for name, query in c.queries(7).items():
        assert orion_sql_read.check(query), name


def test_floor_fails_an_idle_guard_and_passes_a_live_one():
    assert c.floor(0, 4, []) == ["4 rename-pass rows exist but the pairs query finds none: the guard is idle"]
    assert c.floor(4, 4, [{"status": "empty", "turns": 2}])
    assert c.floor(4, 4, [{"status": "unavailable", "turns": 3}, {"status": "ran", "turns": 1}])
    assert c.floor(4, 4, [{"status": "ran", "turns": 9}, {"status": "unavailable", "turns": 1}]) == []
    # One in ten is the most; more fails (Orion r3 q3).
    assert c.floor(4, 4, [{"status": "ran", "turns": 8}, {"status": "unavailable", "turns": 2}])
    # The newest turn alone going dark fails, even when the share is small.
    assert c.floor(4, 4, [{"status": "ran", "turns": 99}, {"status": "unavailable", "turns": 1}],
                   latest="unavailable") == ["the newest traced turn could not read the pairs"]
    assert c.floor(0, 0, []) == []           # nothing renamed: nothing to guard
    assert c.floor(4, 4, []) == []           # not deployed yet
