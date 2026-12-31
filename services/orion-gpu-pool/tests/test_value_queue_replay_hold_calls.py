"""The value-queue replay reads each durable-runs hold from gpu_pool_events. Since #4217 a hold's own
calls read 'background' and carry the hold's holder, so they would count as extra holds. The replay
leaves them out (Orion's review of #4265, round 2; code review finding 3)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from orion.gpu_pool.priority_ceiling import not_a_hold_child_sql


def test_value_queue_replay_counts_holds_not_their_calls():
    path = Path(__file__).resolve().parents[1] / "evals" / "value_queue_replay.py"
    spec = importlib.util.spec_from_file_location("value_queue_replay_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod          # its dataclasses look their module up by name
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)
    assert not_a_hold_child_sql() in mod._HOLDS_SQL
