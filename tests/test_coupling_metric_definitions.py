"""The two coupling numbers are in the metric lock, and the lock follows the rules they compute with."""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

from orion.metrics import coupling_rules as rules
from orion.metrics.definitions import build_lock, diff_locks
from orion.metrics.lineage import MetricGraph, build_graph, resolve_coupling

REPO_ROOT = Path(__file__).resolve().parents[1]
URN = "metric://coupling/orion-field-digester/whole_body_structure#"


def _lock() -> dict:
    return build_lock(MetricGraph({n.urn: n for n in resolve_coupling()}))


def test_both_numbers_have_a_record():
    assert {n.urn for n in build_graph().by_surface("coupling")} == {URN + "body_coupling", URN + "body_mind_coupling"}


@pytest.mark.parametrize("name, value, moved", [
    ("TWO_SIDED_BUS_CHANNELS", frozenset(), ["body_mind_coupling"]),  # what PR #5651 changed, unseen
    ("BIOMETRICS_DERIVED_BUS_CHANNELS", frozenset({"orion:telemetry:biometrics"}), ["body_mind_coupling"]),
    ("BODY_BUS_PREFIX", "orion:body", ["body_mind_coupling"]),
    ("BODY_CHANNEL_PREFIX", "organ:", ["body_coupling", "body_mind_coupling"]),
    ("COUNT_SOURCES", {"grammar_acts": "mind"}, ["body_mind_coupling"]),
    ("SPAN_DAYS", 8, ["body_mind_coupling"]),
    ("LOAD_DAYS", 7, ["body_coupling"]),
    ("LEVEL_CHANNELS", (), ["body_mind_coupling"]),
    *[(n, v, ["body_coupling", "body_mind_coupling"]) for n, v in (
        ("PROFILE_DAYS", 15), ("PROFILE_MIN_DAYS", 4), ("MIN_PRESENCE", 0.8), ("WINDOW_MIN_PRESENCE", 0.7),
        ("WINDOW_BUCKETS", 144), ("COPY_THRESHOLD", 0.9), ("SHRINKAGE", 0.2), ("N_NULL", 40))],
])
def test_changing_a_rule_is_a_high_severity_change(monkeypatch, name, value, moved):
    before = _lock()
    monkeypatch.setattr(rules, name, value)
    changes = diff_locks(before, _lock()).changes
    assert sorted(c.urn.removeprefix(URN) for c in changes) == moved
    assert {(c.kind, c.severity) for c in changes} == {("semantics_changed", "high")}


def test_the_record_needs_no_numpy():
    """The static gates install no numpy; importing it here would break them all."""
    code = "import sys; sys.modules['numpy'] = None; from orion.metrics.lineage import resolve_coupling as r; assert len(r()) == 2"
    subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, check=True)


def test_the_producer_computes_with_these_rules():
    pytest.importorskip("numpy")
    from orion.substrate import causal_geometry_channels as channels
    from orion.substrate import whole_body_structure as wbs
    from orion.substrate import whole_body_structure_live as live
    from orion.substrate import whole_body_structure_producer as producer

    for module, names in {
        wbs: ("PROFILE_DAYS", "PROFILE_MIN_DAYS", "MIN_PRESENCE", "SHRINKAGE", "COPY_THRESHOLD", "BUCKETS_PER_DAY"),
        live: ("WINDOW_BUCKETS", "SPAN_DAYS", "N_NULL", "WINDOW_MIN_PRESENCE", "LEVEL_CHANNELS", "TWO_SIDED_BUS_CHANNELS",
               "BODY_CHANNEL_PREFIX"),
        producer: ("LOAD_DAYS", "TWO_SIDED_BUS_CHANNELS", "BODY_CHANNEL_PREFIX"),
        channels: ("COUNT_SOURCES", "BIOMETRICS_DERIVED_BUS_CHANNELS", "BODY_BUS_PREFIX", "BODY_CHANNEL_PREFIX"),
    }.items():
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module == rules.__name__
                    for a in n.names if a.asname is None}
        stored = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        read = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        assert set(names) <= imported, module.__name__
        assert not set(names) & stored, f"set again in {module.__name__}"
        assert set(names) - {"SPAN_DAYS"} <= read, f"imported but not used in {module.__name__}"
        assert "body:" not in {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)}, module.__name__
    source = Path(channels.__file__).read_text(encoding="utf-8")
    assert all(f'"{label}"' in source for label in rules.COUNT_SOURCES)  # a source the loader dropped must leave the record
