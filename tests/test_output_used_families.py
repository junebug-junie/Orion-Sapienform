"""Act consequence bets, Patch 1b: the per-actor switch to the output_used bet (#3953).

Spec: docs/superpowers/specs/2026-11-25-act-consequence-bets-design.md, Patch 1b.
"""

from __future__ import annotations

import ast
import typing
from pathlib import Path

import pytest
import yaml

from orion.grammar import output_used_families as fam
from orion.grammar.evals import output_used_rollout_gate as gate
from orion.schemas.grammar import ActSignal

REPO = Path(__file__).resolve().parents[1]
DAY_ONE = {"thought.painting", "hub.world_pulse_read", "hub.retro_watch", "dream.cycle"}


# --- config -------------------------------------------------------------------------------------

def test_the_checked_in_file_lists_the_day_one_actors_that_passed_the_gate():
    listed = fam.load_output_used_actors()
    assert listed == DAY_ONE
    # hub.retro_leisure was a day-one candidate; it failed the gate on 2026-12-02 (0 credited uses in 14 d).
    assert "hub.retro_leisure" not in listed


def test_never_listed_actors():
    listed = fam.load_output_used_actors()
    assert "durable.session_roundup" not in listed       # the review loop must not grade itself (#4008)
    assert "hub.retro_commentary" not in listed          # its guest / Juniper split is keyed on signal


def test_no_doer_in_the_self_monitor_signal_tables_is_listed():
    from orion.self_monitor import adapters

    doers = {k[0] for k in adapters.SIGNAL_FACULTY_NAMES} | {k[0] for k in adapters.RECEIPT_SPLITS}
    assert not (doers & fam.load_output_used_actors())


@pytest.mark.parametrize("doc, err", [
    ({"actors": ["look"]}, "not an actor name"),
    ({"actors": ["hub.retro_watch", "hub.retro_watch"]}, "listed twice"),
    ({"actors": ["durable.session_roundup"]}, "never bet"),
    ({"actors": ["hub.retro_watch"], "verbs": ["look"]}, "unknown keys"),
    ({"actors": "hub.retro_watch"}, "must be a list"),
    ({"actors": [" hub.retro_watch"]}, "bad actor entry"),
    (["hub.retro_watch"], "top level"),
])
def test_parser_rejects_malformed_files(doc, err):
    with pytest.raises(ValueError, match=err):
        fam.parse_output_used_actors(doc)


def test_parser_accepts_empty_and_valid():
    assert fam.parse_output_used_actors(None) == frozenset()
    assert fam.parse_output_used_actors({"actors": []}) == frozenset()
    assert fam.parse_output_used_actors({"actors": ["a.b", "c.d"]}) == frozenset({"a.b", "c.d"})


def test_a_missing_file_switches_nobody(tmp_path):
    assert fam.load_output_used_actors(tmp_path / "nope.yaml") == frozenset()


def test_file_parses_with_plain_yaml():
    doc = yaml.safe_load(fam.FAMILIES_PATH.read_text(encoding="utf-8"))
    assert set(doc) == {"actors"}


def test_signal_names_match_the_schema_and_the_resolver():
    from orion.grammar.output_used import OUTPUT_USED_SIGNAL

    assert fam.OUTPUT_USED_SIGNAL == OUTPUT_USED_SIGNAL
    assert {fam.OUTPUT_USED_SIGNAL, fam.ARTIFACT_PRODUCED_SIGNAL} <= set(typing.get_args(ActSignal))
    assert fam.ROLLOUT_MAX_LAG_SEC == fam.OUTPUT_USED_HORIZON_SEC / 2 == 43200.0


# --- helper -------------------------------------------------------------------------------------

def test_listed_actor_gets_output_used_and_the_24h_horizon_with_its_own_deadline_in_the_basis():
    out = fam.act_signal_for("look", "hub.retro_watch", horizon_sec=120.0, basis="artifact_produced by 120s: x",
                             actors=frozenset({"hub.retro_watch"}))
    assert out["signal_id"] == "output_used" and out["horizon_sec"] == 86400.0
    assert out["basis"].startswith("output_used by 86400s") and "deadline 120s: artifact_produced by 120s: x" in out["basis"]


def test_unlisted_actor_is_unchanged():
    out = fam.act_signal_for("make", "actions.journal", horizon_sec=3600.0, basis="b",
                             actors=frozenset({"hub.retro_watch"}))
    assert out == {"signal_id": "artifact_produced", "horizon_sec": 3600.0, "basis": "b"}


def test_the_decision_is_per_actor_not_per_verb():
    listed = frozenset({"hub.world_pulse_read"})
    assert fam.act_signal_for("look", "hub.world_pulse_read", horizon_sec=1.0, basis="b", actors=listed)[
        "signal_id"] == "output_used"
    assert fam.act_signal_for("look", "orion.camera_look", horizon_sec=1.0, basis="b", actors=listed)[
        "signal_id"] == "artifact_produced"


def test_a_never_switch_actor_stays_unswitched_even_if_handed_in():
    out = fam.act_signal_for("ask", "durable.session_roundup", horizon_sec=21600.0, basis="b",
                             actors=frozenset({"durable.session_roundup"}))
    assert out["signal_id"] == "artifact_produced" and out["horizon_sec"] == 21600.0


def test_a_long_producer_basis_is_cut():
    out = fam.act_signal_for("make", "a.b", horizon_sec=1.0, basis="x" * 2000, actors=frozenset({"a.b"}))
    assert len(out["basis"]) < 600 and out["basis"].endswith("...")


# --- sweep: no act-open site writes the literal ------------------------------------------------------

_OPENERS = {"build_act", "ActExpectV1"}


def _has_literal(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Constant) and n.value == "artifact_produced" for n in ast.walk(node))


def _call_name(call: ast.Call) -> str:
    f = call.func
    return f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")


def literal_act_open_sites(path: Path) -> list[int]:
    """Lines where an act-open call (build_act / ActExpectV1) gets signal_id from a literal "artifact_produced",
    directly, in a conditional, or through a **{"signal_id": ...} dict."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    hits = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _call_name(node) not in _OPENERS:
            continue
        for kw in node.keywords:
            if kw.arg == "signal_id" and _has_literal(kw.value):
                hits.append(node.lineno)
            if kw.arg is None and isinstance(kw.value, ast.Dict):
                for k, v in zip(kw.value.keys, kw.value.values):
                    if isinstance(k, ast.Constant) and k.value == "signal_id" and _has_literal(v):
                        hits.append(node.lineno)
    return hits


def _source_files():
    for p in REPO.rglob("*.py"):
        rel = p.relative_to(REPO)
        parts = rel.parts
        if any(x in parts for x in ("tests", ".venv", "node_modules", ".git", "graphify-out", "__pycache__")):
            continue
        if parts[0].startswith(".") or p.name.startswith("test_"):
            continue
        yield p


def test_no_act_open_site_writes_artifact_produced_literally():
    offenders = []
    for p in _source_files():
        try:
            lines = literal_act_open_sites(p)
        except (SyntaxError, UnicodeDecodeError):
            continue
        offenders += [f"{p.relative_to(REPO)}:{n}" for n in lines]
    assert offenders == [], ("call orion.grammar.output_used_families.act_signal_for instead of writing "
                             f"signal_id='artifact_produced' at an act open: {offenders}")


def test_the_sweep_check_catches_each_shape(tmp_path):
    f = tmp_path / "m.py"
    f.write_text(
        'build_act(actor="a.b", verb="make", key="k", signal_id="artifact_produced", horizon_sec=1, basis="b")\n'
        'acts.build_act(signal_id="juniper_replied" if j else "artifact_produced")\n'
        'build_act(**{"signal_id": "artifact_produced"})\n'
        'ActExpectV1(signal_id="artifact_produced", horizon_sec=1, basis="b")\n'
        'build_act(**act_signal_for("make", "a.b", horizon_sec=1, basis="artifact_produced by 1s"))\n'
        'x = {"signal_id": "artifact_produced"}\n'
    )
    assert literal_act_open_sites(f) == [1, 2, 3, 4]


# --- deploy: every listed actor's producer image carries the file --------------------------------------

# Actor -> the Dockerfiles of every service that opens its acts. A new listed actor must be added here.
PRODUCER_IMAGES = {
    "thought.painting": ["services/orion-thought/Dockerfile"],
    "hub.world_pulse_read": ["services/orion-hub/Dockerfile"],
    "hub.retro_watch": ["services/orion-hub/Dockerfile"],
    "hub.retro_leisure": ["services/orion-hub/Dockerfile"],
    "dream.cycle": ["services/orion-dream/Dockerfile", "services/orion-durable-runs/Dockerfile"],
}


def test_every_listed_actor_has_its_producer_images_named_and_they_copy_the_file():
    for actor in fam.load_output_used_actors():
        assert actor in PRODUCER_IMAGES, f"name the producer images of {actor} in PRODUCER_IMAGES"
        for dockerfile in PRODUCER_IMAGES[actor]:
            text = (REPO / dockerfile).read_text(encoding="utf-8")
            assert "config/grammar/output_used_families.yaml" in text, f"{dockerfile} must COPY the file ({actor})"


# --- rollout gate (pure part) --------------------------------------------------------------------

def _row(actor, lag=None, value=1.0, source="producer", observable=True):
    return {"actor": actor, "lag_sec": lag, "outcome_value": value, "outcome_source": source, "observable": observable}


def test_gate_passes_only_under_half_the_horizon_and_reports_produced_and_used_apart():
    rows = [_row("a.b", 100.0), _row("a.b", 4000.0), _row("a.b", None, value=0.0), _row("a.b", None, value=None,
                                                                                         source=None)]
    g = gate.gate_actor("a.b", rows, listed=True)
    assert (g.acts, g.produced, g.producer_zero, g.used) == (4, 2, 1, 2)
    assert g.passes and g.lag_max == 4000.0 and g.lag_p50 == 100.0
    late = gate.gate_actor("a.b", rows + [_row("a.b", 43200.0)], listed=True)
    assert not late.passes and "half the horizon" in late.reason
    none = gate.gate_actor("c.d", [_row("c.d", None)], listed=False)
    assert not none.passes and none.reason == "no observed use in the window"
