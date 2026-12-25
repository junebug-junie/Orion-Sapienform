from __future__ import annotations

import re
from pathlib import Path

import importlib

from orion.sky_trail import hops, relations, retention

resolve = importlib.import_module("orion.sky_trail.resolve")  # the package re-exports the function by this name
from orion.sky_trail.hops import GENERIC_OK, HOPS, uncovered_kinds
from orion.temporal_self.history_sources import HISTORY_ADAPTERS
from orion.temporal_self.sources import ADAPTERS

REPO = Path(__file__).resolve().parents[3]


def test_registries_exist_and_every_kind_has_a_hop_or_a_reason():
    assert ADAPTERS and HISTORY_ADAPTERS  # a renamed registry fails here instead of passing over nothing
    assert uncovered_kinds() == []
    assert all(reason.strip() for reason in GENERIC_OK.values())


def test_a_new_adapter_without_a_hop_or_reason_fails():
    def brand_new(row, tz):  # noqa: ARG001
        return None
    assert uncovered_kinds([{"brand_new_kind": brand_new}]) == ["brand_new_kind"]


def test_a_hand_written_hop_covers_its_kind_by_table():
    def fake(row, tz):  # noqa: ARG001
        return _event(kind="x", table="gpu_pool_events")  # noqa: F821 - read as source only
    assert "gpu_pool_events" in HOPS
    assert uncovered_kinds([{"some_gpu_kind": fake}]) == []


def test_scoped_views_equal_the_views_scripts_sql_creates():
    assert relations.scoped_views_in_sql(REPO / "scripts" / "sql") == set(relations.SCOPED_VIEWS)


# SQL here is written in upper case (FROM/JOIN); prose "from" in docstrings is not SQL.
_REL = re.compile(r"(?<!epoch )\b(?:FROM|JOIN)\s+([A-Za-z_{][\w.{}()'\"]*)")


def test_resolver_sql_names_every_relation_with_a_schema():
    for mod in (hops, resolve, retention):
        src = Path(mod.__file__).read_text()
        for m in _REL.finditer(src):
            name = m.group(1)
            if name.startswith("{rel(") or name.startswith("(") or name.startswith("{sql"):
                continue
            assert name.startswith(("pg_catalog.", "orion_scope.")) or name.startswith("public."), \
                f"{mod.__name__}: unqualified relation {name!r}"
            if name.startswith("public."):
                assert name.split(".", 1)[1] not in relations.SCOPED_VIEWS, name


def test_rel_picks_the_view_when_one_exists():
    assert relations.rel("temporal_self_event") == "orion_scope.temporal_self_event"
    assert relations.rel("substrate_action_outcomes") == "orion_scope.substrate_action_outcomes"
    assert relations.rel("gpu_pool_events") == "public.gpu_pool_events"
    assert relations.rel("cockpit_turn_sighting") == "orion_scope.cockpit_turn_sighting"
    assert relations.rel("harness_turn_trace") == "orion_scope.harness_turn_trace"
    assert relations.rel("grammar_acts") == "orion_scope.grammar_acts"
    assert relations.rel("vision_naming_answer") == "orion_scope.vision_naming_answer"


def test_the_hub_login_can_read_every_experience_source_table():
    """Live 2026-12-24: 122 of 173 red and amber cards said "no read grant on orion_metacog" after the Hub moved to
    its own login. A name in no registry entry is a live snapshot, with no table to read."""
    import yaml

    from orion.postgres.role_sql import grants_for

    reg = yaml.safe_load((REPO / "config/integration/postgres_table_writers.yaml").read_text())
    stored = {t for svc in reg["services"] for t in grants_for(reg, svc)}
    hub = grants_for(reg, "orion-hub")
    named = {relations.rel(t) for fn in ADAPTERS.values() for t in hops.adapter_tables(fn)}
    assert "public.orion_metacog" in named & stored
    # a name with no table must be declared, so a typo or a new lane never passes as "a snapshot" unseen
    assert {t for fn in ADAPTERS.values() for t in hops.adapter_tables(fn) if relations.rel(t) not in stored} == hops.SNAPSHOT_SOURCES
    left_out = {relations.rel(t) for t in hops.HUB_LEFT_OUT}
    assert all("SELECT" not in hub.get(t, set()) for t in left_out)  # granted after all: take it off the list
    assert sorted(t for t in (named & stored) - left_out if "SELECT" not in hub.get(t, set())) == []
