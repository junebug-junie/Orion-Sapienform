"""Rule R33: a full lane takes no exploration model call (orion/exploration/lane_rule.py)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

from orion.exploration.lane_rule import LANE_FULL_SQL, lane_rule, sharing
from orion.gpu_pool.config import load_pool_config
from orion.rhythm.registry import load_clock_registry

ROOT = Path(__file__).resolve().parents[3]
CFG = load_pool_config(ROOT / "config/gpu_pool.yaml")


@pytest.mark.parametrize("route", ["metacog_background", "quick_background", "commission"])
def test_a_lane_is_a_pool_role_and_the_numbers_come_from_the_clocks_file(route):
    rule = lane_rule(route)
    assert (rule.full_wait_s, rule.gave_up_wait_s) == (600, 250)
    assert set(rule.roles) == set(CFG.classes[CFG.routes[route].work_class].roles)
    assert CFG.routes[route].work_class in rule.classes
    for name, spec in CFG.classes.items():
        assert (name in rule.classes) == bool(set(spec.roles) & set(rule.roles)), name
    assert sharing(CFG, ["no-such-role"]) == ()


def test_the_clock_registry_does_not_take_the_two_numbers_for_clocks():
    """config/rhythm/clocks.yaml has one other reader, orion/rhythm/registry.py. It reads ``clocks`` and ``exemptions`` and nothing else."""
    raw = yaml.safe_load((ROOT / "config/rhythm/clocks.yaml").read_text(encoding="utf-8"))
    assert set(raw) == {"lane_full_wait_s", "lane_gave_up_wait_s", "clocks", "exemptions"}
    reg = load_clock_registry(ROOT)
    assert set(reg.clocks) == set(raw["clocks"]) and set(reg.exemptions) == set(raw["exemptions"])


def test_no_limits_or_no_route_is_an_error_and_never_a_free_lane(tmp_path):
    with pytest.raises(KeyError):
        lane_rule("no_such_route")
    (tmp_path / "config/rhythm").mkdir(parents=True)
    for text in ("clocks: []\n", "lane_full_wait_s: 0\nlane_gave_up_wait_s: 250\n", "lane_full_wait_s: true\nlane_gave_up_wait_s: 250\n"):
        (tmp_path / "config/rhythm/clocks.yaml").write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="lane_full_wait_s"):
            lane_rule("metacog_background", root=tmp_path, cfg=CFG)


def test_the_refusal_names_the_class_the_wait_and_the_lease():
    rule = lane_rule("commission")
    assert rule.why_full(None) is None
    assert rule.why_full({"lease_id": "l1", "work_class": "agent", "status": "queued", "wait_s": 744.4}) == "lane_full: a agent request has waited 744 s (lease l1)"
    assert rule.why_full({"lease_id": "l2", "work_class": "fast", "status": "released", "wait_s": 301.0}) == "lane_full: a fast request gave up after 301 s (lease l2)"


DSN = os.environ.get("ORION_EXPLORER_TEST_DSN", "").strip()


@pytest.mark.skipif(not DSN or "test" not in DSN.rsplit("/", 1)[-1], reason="no throwaway database")
@pytest.mark.parametrize("status,waited,ended_ago,granted,full", [
    ("queued", 599, None, False, False), ("queued", 601, None, False, True),
    # The pool stores a request its caller cancelled as released, never granted.
    ("released", 249, 60, False, False), ("released", 251, 60, False, True), ("unavailable", 300, 590, False, True),
    ("unavailable", 300, 610, False, False), ("released", 900, 60, True, False), ("dead_letter", 900, 60, False, False),
])
def test_what_makes_a_lane_full(status, waited, ended_ago, granted, full):
    import psycopg
    from psycopg.rows import dict_row

    rule = lane_rule("commission")
    other = next((n for n in CFG.classes if n not in rule.classes), None)
    with psycopg.connect(DSN, row_factory=dict_row) as conn:
        conn.execute("DROP TABLE IF EXISTS pg_temp.gpu_pool_leases")
        ddl = (ROOT / "services/orion-sql-db/manual_migration_gpu_pool_v1.sql").read_text(encoding="utf-8")
        conn.execute("CREATE TEMP " + ddl[ddl.index("TABLE IF NOT EXISTS gpu_pool_leases"):].split(";", 1)[0])
        put = ("INSERT INTO pg_temp.gpu_pool_leases (lease_id, request_id, holder, work_class, priority, kind, status, created_at, queued_since, granted_at,"
               " updated_at) SELECT %(id)s, %(id)s, 'h', %(cls)s, 'system', 'k', %(st)s, e.at - make_interval(secs => %(w)s), NULL,"
               " CASE WHEN %(g)s THEN e.at END, e.at FROM (SELECT now() - make_interval(secs => %(ago)s) AS at) e")
        if other:
            conn.execute(put, {"id": "elsewhere", "cls": other, "st": "queued", "w": 9000, "g": False, "ago": 0})
        assert conn.execute(LANE_FULL_SQL, rule.params).fetchone() is None
        conn.execute(put, {"id": "a", "cls": rule.classes[0], "st": status, "w": waited, "g": granted, "ago": ended_ago or 0})
        why = rule.why_full(conn.execute(LANE_FULL_SQL, rule.params).fetchone())
        assert (why is not None) == full, why
        assert not full or why.endswith("(lease a)")
        conn.rollback()
