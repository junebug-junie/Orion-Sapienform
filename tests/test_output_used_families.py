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
# hub.retro_watch passed the lag gate but waits on #4317 (its look experience carries no correlation_id).
DAY_ONE = {"thought.painting", "dream.cycle"}
_SOURCES = REPO / "orion" / "temporal_self" / "sources.py"
_KIND_CORRELATION_ID: dict[str, bool] | None = None


def _kind_adapter_sets_correlation_id(kind: str) -> bool:
    """True when the chronicle adapter's _event call passes correlation_id (path (a) can join live)."""
    global _KIND_CORRELATION_ID
    if _KIND_CORRELATION_ID is None:
        tree = ast.parse(_SOURCES.read_text(encoding="utf-8"))
        out: dict[str, bool] = {}
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            out[node.name] = any(
                isinstance(sub, ast.keyword) and sub.arg == "correlation_id"
                for sub in ast.walk(node)
            )
        _KIND_CORRELATION_ID = out
    return bool(_KIND_CORRELATION_ID.get(kind))


# --- config -------------------------------------------------------------------------------------

def test_the_checked_in_file_lists_the_day_one_actors_that_passed_the_gate():
    listed = fam.load_output_used_actors()
    assert listed == DAY_ONE
    # hub.retro_leisure was a day-one candidate; it failed the gate on 2026-12-02 (0 credited uses in 14 d).
    assert "hub.retro_leisure" not in listed
    # hub.world_pulse_read passed the lag gate, but its only experience exists after the act closes (below).
    assert "hub.world_pulse_read" not in listed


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
    consts = _module_constants(tree)

    def bad(v: ast.AST) -> bool:
        return _has_literal(v) or any(isinstance(n, ast.Name) and n.id in consts for n in ast.walk(v))

    hits = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _call_name(node) not in _OPENERS:
            continue
        for kw in node.keywords:
            if kw.arg == "signal_id" and bad(kw.value):
                hits.append(node.lineno)
            if kw.arg is None and isinstance(kw.value, ast.Dict):
                for k, v in zip(kw.value.keys, kw.value.values):
                    if isinstance(k, ast.Constant) and k.value == "signal_id" and bad(v):
                        hits.append(node.lineno)
    return hits


def _module_constants(tree: ast.Module) -> set[str]:
    """Module-level names bound to the literal (``SIGNAL = "artifact_produced"``)."""
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Constant) \
                and node.value.value == "artifact_produced":
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names |= {t.id for t in targets if isinstance(t, ast.Name)}
    return names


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
        lines = literal_act_open_sites(p)   # a file that does not parse fails here, never skipped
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
        'SIGNAL = "artifact_produced"\n'
        'build_act(signal_id=SIGNAL, horizon_sec=1, basis="b")\n'
    )
    assert literal_act_open_sites(f) == [1, 2, 3, 4, 8]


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


# --- a listed actor's output must be citable while its act is still open ---------------------------

def _experience_kinds_read_from_act_closes() -> dict[str, bool]:
    """kind -> True when its source query reads grammar_acts (an act-close experience), from the durable-runs
    source list (services/orion-durable-runs/app/temporal_self_sources.py SourceQuery("kind", "<sql>"))."""
    tree = ast.parse((REPO / "services/orion-durable-runs/app/temporal_self_sources.py").read_text(encoding="utf-8"))
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _call_name(node) == "SourceQuery" and len(node.args) >= 2 \
                and isinstance(node.args[0], ast.Constant) and isinstance(node.args[1], ast.Constant):
            out[node.args[0].value] = "from grammar_acts" in str(node.args[1].value).lower()
    return out


def test_arc_spread_provenance_ships_before_trusting_path_a_grades():
    """issue #4490: USED_ARC_NOTE / experience_arc must exist before path (a) arc grades are trusted.
    Day-one actors may stamp correlation_id (#4317) once this provenance is present."""
    from orion.grammar import output_used as ou

    assert ou.USED_ARC_NOTE != ou.USED_NOTE
    assert "via arc-spread" in ou.USED_ARC_NOTE
    assert ou.USE_PATH_EXPERIENCE_ARC == "experience_arc"
    assert "experience_arc" in ou.DUE_OUTPUT_USED_SQL.text
    assert "arc:" in ou.DUE_OUTPUT_USED_SQL.text  # site carries arc id for arc-spread credits


# Actors whose listed path-(a) stamp was reviewed with #4490 provenance in the same slice.
# Expanding this set (chat/metacog, hub.retro_watch, …) is a deliberate listing decision — not silent.
PATH_A_REVIEWED_ACTORS = frozenset(DAY_ONE)


def test_listed_actor_with_correlation_id_kinds_must_be_path_a_reviewed():
    """Orion PR #4516 r1 Q2: restore the listing guard. Day-one may stamp after #4490; anyone else with
    corr-id-ready join kinds stays blocked until explicitly added to PATH_A_REVIEWED_ACTORS."""
    from orion.grammar.output_used import act_output_kinds
    from orion.integration.organs import load_organs

    reg = load_organs()
    kinds = act_output_kinds(reg.raw, reg.organ_of)
    by_actor: dict[str, list[str]] = {}
    for actor, kind in zip(kinds.kind_actors, kinds.kinds):
        by_actor.setdefault(actor, []).append(kind)
    for actor in fam.load_output_used_actors():
        arc_ready = [k for k in by_actor.get(actor, []) if _kind_adapter_sets_correlation_id(k)]
        if not arc_ready:
            continue
        assert actor in PATH_A_REVIEWED_ACTORS, (
            f"{actor} output_used join kinds {arc_ready} stamp correlation_id; "
            "add to PATH_A_REVIEWED_ACTORS only after reviewing arc-spread grade impact "
            "(do not list chat/metacog here by accident)"
        )


# Kinds whose adapters must pass correlation_id into _event (issue #4508 / #4317 / #4514).
# memory_episode stamps only when SourceQuery joins a dream.cycle act (channel='dream'); chat
# distill stays NULL — that is honest, not a missing kwarg.
# retro_look is included so hub.retro_watch re-list cannot land with a silent NULL stamp.
_CORR_STAMP_KINDS = (
    "visual_run",
    "dream_cycle",
    "dream_day",
    "dream_hypothesis",
    "retro_look",
    "memory_episode",
)


def test_painting_dream_retro_adapters_stamp_correlation_id():
    """issue #4508: deleting correlation_id= from these adapters must turn this red."""
    missing = [k for k in _CORR_STAMP_KINDS if not _kind_adapter_sets_correlation_id(k)]
    assert not missing, f"adapters omit correlation_id kwarg (issue #4317/#4508): {missing}"


def test_visual_run_and_dream_day_source_queries_supply_act_correlation_id():
    """Orion PR #4516 r2 Q1: the adapter keyword gate is not enough — the SQL must keep selecting the
    supply. Renaming stage_json.act_correlation_id or dropping the dream_day LATERAL must turn red."""
    text = (REPO / "services/orion-durable-runs/app/temporal_self_sources.py").read_text(encoding="utf-8")
    # Pull each SourceQuery("kind", """...""") body without importing the service module.
    import re
    bodies = {m.group(1): m.group(2) for m in re.finditer(
        r'SourceQuery\(\s*"([^"]+)"\s*,\s*"""(.*?)"""', text, flags=re.S)}
    visual = bodies["visual_run"]
    assert "act_correlation_id" in visual
    assert "stage_json->>'act_correlation_id'" in visual.replace(" ", "").replace("\n", "") or \
        "stage_json->>'act_correlation_id'" in visual
    assert "->>'act_correlation_id'" in visual
    day = bodies["dream_day"]
    assert "act_correlation_id" in day
    assert "grammar_acts" in day
    assert "durable_run:" in day
    assert "LATERAL" in day.upper()
    mem = bodies["memory_episode"]
    assert "act_correlation_id" in mem
    assert "grammar_acts" in mem
    assert "durable_run:" in mem
    assert "LATERAL" in mem.upper()
    assert "channel = 'dream'" in mem or "channel='dream'" in mem.replace(" ", "")


def test_every_listed_actor_has_an_experience_that_exists_before_its_act_closes():
    """The resolver credits a use only when another organ cites an experience of the act's own organ
    (orion/grammar/output_used.py). An output_used act stays open until then, so an organ whose experiences are
    all built from closed acts (reading_turn) could never be credited: every act would expire unused."""
    from orion.integration.organs import load_organs

    reg = load_organs()
    by_kind = _experience_kinds_read_from_act_closes()
    assert by_kind.get("reading_turn") is True        # the case this guards
    for actor in fam.load_output_used_actors():
        organs = [o for o, spec in reg.raw.items() if actor in ((spec or {}).get("families") or [])]
        assert len(organs) == 1, (actor, organs)
        kinds = [k for k in reg.kinds_of(organs[0]) if k != "action_outcome"]
        usable = [k for k in kinds if by_kind.get(k) is False]
        assert usable, f"{actor} ({organs[0]}): every experience kind {kinds} is read from closed acts or unknown"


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
    # After a switch the producer's "made it" close defers: it shows only as cost_json.seconds.
    switched = [dict(_row("e.f", 50.0, source="resolver"), signal_id="output_used", producer_seconds="12.5"),
                dict(_row("e.f", None, value=None, source=None), signal_id="output_used", producer_seconds="3.0"),
                dict(_row("e.f", None, value=0.0, source="producer"), signal_id="output_used", producer_seconds="1"),
                dict(_row("e.f", None, value=None, source=None), signal_id="output_used", producer_seconds=None)]
    s = gate.gate_actor("e.f", switched, listed=True)
    assert (s.produced, s.producer_zero, s.used) == (2, 1, 1)
    none = gate.gate_actor("c.d", [_row("c.d", None)], listed=False)
    assert not none.passes and none.reason == "no observed use in the window"


def test_gate_fails_a_listed_actor_that_still_opens_artifact_produced_after_its_switch():
    """Orion r1 Q3 on #4263: an image missing the families file opens the old bet with one info line. The gate
    reads the ledger and fails the actor, so a missed COPY or an undeployed second producer cannot hide."""
    from datetime import datetime, timedelta, timezone

    t0 = datetime(2026, 12, 3, tzinfo=timezone.utc)

    def at(minutes, signal, lag=None):
        return dict(_row("e.f", lag), signal_id=signal, start_at=t0 + timedelta(minutes=minutes))

    # Before the switch: old opens only. Not stale; the switch just is not live yet.
    pre = [at(0, "artifact_produced", 100.0), at(10, "artifact_produced")]
    g = gate.gate_actor("e.f", pre, listed=True)
    assert g.passes and (g.output_used_opens, g.stale_opens) == (0, 0)
    # Clean switch: old opens before the first output_used open are history, not stale.
    clean = pre + [at(20, "output_used"), at(30, "output_used")]
    g = gate.gate_actor("e.f", clean, listed=True)
    assert g.passes and (g.output_used_opens, g.stale_opens) == (2, 0)
    # One producer still on the old path (dream.cycle opens from two services).
    stale = clean + [at(40, "artifact_produced")]
    g = gate.gate_actor("e.f", stale, listed=True)
    assert not g.passes and g.stale_opens == 1 and "output_used_families.yaml" in g.reason
    # Unlisted (switched back): old opens after an earlier switch are expected, not a failure.
    assert gate.gate_actor("e.f", stale, listed=False).passes
    # Fixed a day ago: a stale open older than stale_since (main passes now - 24 h) no longer holds the gate red.
    assert gate.gate_actor("e.f", stale, listed=True, stale_since=t0 + timedelta(minutes=41)).passes
    assert not gate.gate_actor("e.f", stale, listed=True, stale_since=t0 + timedelta(minutes=40)).passes
    assert gate.STALE_WINDOW_SEC == 86400.0
    # The live query returns start_at so the detector has its clock.
    assert "a.start_at" in gate.GATE_SQL.split("FROM acts a")[0]


def test_gate_fails_a_listed_actor_never_switched_or_dark_in_the_last_24h():
    """Orion r2 Q4/Q5 on #4263: stale opens count only after a first output_used open, so a container that was never
    redeployed (no output_used open at all) passed on its old chat-path uses, and a dark actor (no opens) passed too."""
    from datetime import datetime, timedelta, timezone

    t0 = datetime(2026, 12, 3, tzinfo=timezone.utc)
    live = t0 + timedelta(hours=1)

    def at(minutes, signal, lag=100.0):
        return dict(_row("e.f", lag), signal_id=signal, start_at=t0 + timedelta(minutes=minutes))

    never = [at(0, "artifact_produced"), at(90, "artifact_produced"), at(120, "artifact_produced")]
    g = gate.gate_actor("e.f", never, listed=True, stale_since=live, live_since=live)
    assert not g.passes and g.reason.startswith("not switched") and (g.recent_acts, g.recent_output_used_opens) == (2, 0)
    # Before deploy (--before-switch) the same rows pass: the listing decision reads old opens on purpose.
    assert gate.gate_actor("e.f", never, listed=True, live_since=live, expect_switched=False).passes
    # Switched: an output_used open in the window passes.
    ok = never[:1] + [at(90, "output_used"), at(120, "output_used")]
    assert gate.gate_actor("e.f", ok, listed=True, stale_since=live, live_since=live).passes
    # Dark: no open since live_since fails, with or without the switch check.
    dark = [at(0, "output_used")]
    for expect in (True, False):
        g = gate.gate_actor("e.f", dark, listed=True, live_since=live, expect_switched=expect)
        assert not g.passes and g.reason.startswith("dark") and g.recent_acts == 0 and g.dark
    # Orion r3 Q1: after the switch a dark actor is UNVERIFIED (exit 3), not a failed switch (exit 1); before the
    # switch it still fails the listing (exit 1). A real failure beside it still exits 1.
    dark_g = gate.gate_actor("e.f", dark, listed=True, live_since=live)
    ok_g = gate.gate_actor("g.h", [dict(r, actor="g.h") for r in ok], listed=True, stale_since=live, live_since=live)
    never_g = gate.gate_actor("e.f", never, listed=True, stale_since=live, live_since=live)
    assert ok_g.passes and not ok_g.dark
    assert gate.exit_code([ok_g]) == 0
    assert gate.exit_code([ok_g, dark_g]) == 3
    assert gate.exit_code([ok_g, dark_g], before_switch=True) == 1
    assert gate.exit_code([never_g, dark_g]) == 1
    # Unlisted actors are never held to either check.
    assert gate.gate_actor("e.f", dark, listed=False, live_since=live).passes
    # No live_since (the pure tests above): neither check runs.
    assert gate.gate_actor("e.f", never, listed=True).recent_acts is None
