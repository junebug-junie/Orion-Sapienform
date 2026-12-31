"""The priority ceiling rule (#4217) as a pure function, checked against the real config.

orion/gpu_pool/priority_ceiling.py: work done for a hold never outranks the hold, and the rule only
ever lowers. services/orion-gpu-pool/tests/test_priority_ceiling_runtime.py drives it through the
pool's attach/acquire verbs."""
from __future__ import annotations

from pathlib import Path

import pytest

from orion.gpu_pool.config import load_pool_config
from orion.gpu_pool.priority_ceiling import TurnHoldIndex, capped_priority, not_a_shadow_run_sql

CFG = load_pool_config(Path(__file__).resolve().parents[3] / "config" / "gpu_pool.yaml")
P = list(CFG.priorities)


@pytest.mark.parametrize("route", sorted(CFG.routes))
@pytest.mark.parametrize("hold_priority", P)
def test_no_route_resolves_above_its_hold_and_none_is_raised(route, hold_priority):
    requested = CFG.routes[route].priority
    got = capped_priority(P, requested, hold_priority)
    assert P.index(got) >= P.index(hold_priority), (route, requested, hold_priority, got)
    assert P.index(got) >= P.index(requested), "the ceiling never raises a call"
    assert got in (requested, hold_priority)


def test_the_cases_that_matter_live():
    # reading / curiosity / consult / field note: route agent (system) under a background hold
    assert capped_priority(P, "system", "background") == "background"
    # session round-up and Orion's day letter hold at system: their calls stay system
    assert capped_priority(P, "system", "system") == "system"
    # an urgent hold's calls keep their route's priority; nothing is raised to urgent
    assert capped_priority(P, "system", "urgent") == "system"
    # no hold: unchanged (Juniper's turns, Prime, the senses)
    for p in P:
        assert capped_priority(P, p, None) == p


def test_unknown_names_change_nothing():
    assert capped_priority(P, "system", "bogus") == "system"
    assert capped_priority(P, "bogus", "background") == "bogus"


def test_every_background_named_route_is_background_priority():
    # The gateway's lane router and its callers pick routes by these names (quick_background,
    # metacog_background, operator*): a name that says background must mean background.
    for name, spec in CFG.routes.items():
        if name.endswith("_background") or name.startswith("operator"):
            assert spec.priority == "background", name


def test_turn_index_is_bounded_and_keeps_the_newest():
    idx = TurnHoldIndex(max_turns=2)
    idx.put("t1", "h1")
    idx.put("t2", "h2")
    idx.put("t1", "h1b")   # refresh moves t1 to newest
    idx.put("t3", "h3")    # evicts t2, the oldest
    assert idx.get("t1") == "h1b" and idx.get("t2") is None and idx.get("t3") == "h3"
    assert len(idx) == 2
    idx.put(None, "h")
    idx.put("t4", "")
    assert idx.get(None) is None and idx.get("t4") is None


def test_the_replay_moves_a_turn_call_only_while_its_hold_is_live():
    # Orion's review of #4265, Q5: the pool caps a turn's off-hold call only while the hold is live.
    from orion.gpu_pool.evals.priority_ceiling_replay import replay

    child = {"lease_id": "c", "holder": "http:anthropic", "work_class": "agent", "priority": "system",
             "t": "turn-1", "hold_lease_id": "h", "hold_pri": "background",
             "hold_ended": "2026-12-02T10:00:00+00:00", "created_at": "2026-12-02T09:00:00+00:00", "held_ms": 60000}
    during = {"lease_id": "m1", "holder": "cortex-exec", "work_class": "metacog", "priority": "system", "t": "turn-1",
              "hold_lease_id": None, "created_at": "2026-12-02T09:30:00.5+00:00", "held_ms": 60000}
    after = dict(during, lease_id="m2", created_at="2026-12-02T10:00:01+00:00")
    moved, moved_n, protected = replay([child, during, after])
    turn_rows = {k: n for k, n in moved_n.items() if k[2] == "turn"}
    assert sum(turn_rows.values()) == 1 and not protected


def test_the_replay_sql_ends_a_hold_only_at_a_terminal_event():
    # Code review of rev 2: a retryable hold survives `aborted` (re-queued) and `expired` (retry_wait),
    # and the pool keeps capping its turn then. Only these end it.
    import re

    from orion.gpu_pool.evals.priority_ceiling_replay import SQL

    ended = re.search(r"min\(e\.generated_at\).*?event in \(([^)]*)\)\) hold_ended", SQL, re.S)
    assert ended, "hold_ended must use the pool's clock (generated_at)"
    events = {x.strip().strip("'") for x in ended.group(1).split(",")}
    assert events == {"released", "cancelled", "dead_lettered", "unavailable"}


def test_the_shadow_filter_is_safe_in_both_query_styles():
    import re

    sql = not_a_shadow_run_sql()
    assert sql == "left(gpu_pool_events.holder, 32) <> 'durable-runs:mind-understanding-'"
    # SQLAlchemy's own rule for a bind parameter in text() (TextClause._bind_params_regex); this suite runs without SQLAlchemy.
    assert "%" not in sql and not re.search(r"(?<![:\w\x5c]):(\w+)(?!:)", sql)
