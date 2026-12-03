"""analyze_experiment waits for every design block, logged or not (PR #4238 review): its result lists block arms."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from app.causal import CausalError, design_switchback
from app.effects import Effects

NOW = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)


class _Store:
    def __init__(self, exp):
        self.exp = exp

    def experiment(self, _id):
        return self.exp

    def interventions(self, **_kw):
        raise AssertionError("must refuse before reading the logged blocks")


class _Engine:
    def __init__(self, exp):
        self.store = _Store(exp)

    def clock(self):
        return NOW


def test_a_running_design_is_never_analyzed():
    design = design_switchback(NOW - timedelta(hours=2), 20, 12, 0)  # 4 h of blocks, 2 h in
    exp = {"experiment_id": "e1", "series_id": "s", "action": "a", "design": design, "burn_in_min": 5}
    with pytest.raises(CausalError, match="design has blocks that have not finished"):
        Effects(_Engine(exp)).analyze_experiment("e1")
