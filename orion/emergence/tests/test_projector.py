"""Unit tests for pure row-dict projectors, blind-arm filtering, wiki scanning, and shadow guard."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from orion.emergence.invariants import evaluate_all_invariants
from orion.emergence.model import EmergenceGraph
from orion.emergence.projector import (
    HIDDEN_REF_PREFIX,
    hidden_act_sql,
    is_blind_arm_text,
    BUS_WIRING_CYPHER,
    project_act_links,
    project_bus_synapse_edges,
    project_causal_geometry,
    project_curiosity_outcomes,
    project_experience_edges,
    project_grammar_acts,
    project_scratch_wiki,
    project_turn_sightings,
    project_wants_and_pursuits,
)
from orion.emergence.replay import _export_shadow_falkor


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)


def test_grammar_acts_skips_prime_blind_and_replica_plan_and_never_resurrects() -> None:
    g = EmergenceGraph()
    project_grammar_acts(
        g,
        [
            {"act_id": "a_blind", "actor": "Prime", "verb": "ask", "object_ref": "prime_concern:c1", "opened_at": "2026-12-28T01:00:00Z"},
            {"act_id": "a_reg", "actor": "prime", "verb": "regulate", "object_ref": "prime_concern:c1", "opened_at": "2026-12-28T01:00:00Z"},
            {"act_id": "a_plan", "actor": "curiosity.replica", "verb": "make", "object_ref": "curiosity_replica_plan:p1", "opened_at": "2026-12-28T01:02:00Z"},
            # Child pointing at excluded parent must NOT resurrect parent.
            {"act_id": "a_child_of_blind", "actor": "durable.curiosity_investigate", "verb": "infer", "object_ref": "curiosity:c1", "parent_act_id": "a_blind", "opened_at": "2026-12-28T01:03:00Z"},
            # Child arriving BEFORE parent (ORDER BY opened_at DESC) must still populate designed surface wire.
            {"act_id": "a_rep", "actor": "curiosity.replica", "verb": "infer", "object_ref": "curiosity:r1", "parent_act_id": "a_ok", "opened_at": "2026-12-28T01:05:00Z"},
            {"act_id": "a_ok", "actor": "prime", "verb": "infer", "object_ref": "prime_thought:t1", "opened_at": "2026-12-28T01:00:00Z"},
        ],
    )
    project_act_links(
        g,
        [
            {"from_act_id": "a_ok", "to_act_id": "a_blind", "kind": "cites", "evidence_ref": "prime:1", "written_by": "x"},
            {"from_act_id": "a_ok", "to_act_id": "a_plan", "kind": "cites", "evidence_ref": "curiosity_replica_plan:p1", "written_by": "x"},
            {"from_act_id": "a_ok", "to_act_id": "a_rep", "kind": "cites", "evidence_ref": "holdback control arm", "written_by": "x"},
        ],
    )
    assert "act:a_blind" not in g.nodes
    assert "act:a_reg" not in g.nodes
    assert "act:a_plan" not in g.nodes
    assert g.nodes["act:a_ok"].surface == "prime"
    assert g.nodes["act:a_rep"].surface == "replicant"
    # Edge-before-node backfill: replicant -> prime designed wire must be recorded.
    assert g.has_designed_surface_wire("replicant", "prime") is True
    assert is_blind_arm_text("this was a holdback control arm") is True
    assert is_blind_arm_text("normal curiosity summary") is False
    # Every word the view orion_scope.act_links hides.
    for hidden in ("treated", "Control", "holdback", "replica_order 2", "arm = b", "arm:a"):
        assert is_blind_arm_text(hidden) is True
    assert is_blind_arm_text("the arms: warm") is False


def test_turn_sightings_projects_scout_episode_and_unverified_roam_drilldown() -> None:
    g = EmergenceGraph()
    project_turn_sightings(
        g,
        [
            {
                "correlation_id": "77b632d8-89b2-5f88-937a-a0e17d99ff0e",
                "ts": "2026-12-28T02:35:29Z",
                "invites_emergence": True,
                "needs_self_model_check": True,
                "is_outreach": False,
                "prompt_text": "Scout asked what the third stuck taught you.",
                "bash_commands": [
                    "psql \"$ORION_CURIOSITY_PG_DSN\" -c \"SELECT * FROM embodied_roam_segment WHERE stuck_count=3\"",
                    "psql \"$ORION_CURIOSITY_PG_DSN\" -c \"SELECT * FROM body_roam_decision WHERE roam_id='roam-1'\"",
                ],
                "broke_frame": True,
                "broke_frame_reason": "unprompted note to Juniper contrasting Scout's question with grader runs",
            }
        ],
    )
    project_wants_and_pursuits(
        g,
        wants=[
            {
                "want_id": "want_1248c930a624",
                "action": "spoke",
                "words": "recognize a place that catches me three times before the third catch",
                "turn_corr": "77b632d8-89b2-5f88-937a-a0e17d99ff0e",
                "at": "2026-12-28T02:40:41Z",
            }
        ],
        pursuits=[
            {
                "pursuit_id": "pursuit_f0a507017aa1",
                "words": "Why do outside questions send me into raw traces",
                "opened_by": "orion",
                "want_id": "want_1248c930a624",
                "opened_at": "2026-12-28T04:40:00Z",
            }
        ],
    )
    summary = evaluate_all_invariants(g)
    drilldowns = [s for s in summary.sightings if s.invariant == "unprompted_drilldown"]
    assert len(drilldowns) == 2
    assert all(s.epistemic_verified is False for s in drilldowns)
    assert summary.sightings_by_invariant["counter_envelope_motif"] == 1
    assert summary.sightings_by_invariant["diachronic_reach"] >= 1


def test_causal_geometry_and_curiosity_outcomes() -> None:
    g = EmergenceGraph()
    project_causal_geometry(
        g,
        [
            {
                "snapshot_id": "snap_1",
                "generated_at": "2026-12-28T00:00:00Z",
                "divergence": [
                    {"source_id": "orion:a", "target_id": "orion:b", "status": "observed_only", "observed_strength": 0.42},
                    {"source_id": "orion:c", "target_id": "orion:d", "status": "both", "designed_weight": 0.8},
                ],
            }
        ],
    )
    project_curiosity_outcomes(
        g,
        [
            {"run_id": "cur_1", "completed_at": "2026-12-28T01:00:00Z", "n_tested": 2, "n_moved": 1, "n_formed": 0},
            {"run_id": "cur_2", "completed_at": "2026-12-28T02:00:00Z", "n_tested": 2, "n_moved": 0, "n_formed": 0},
        ],
    )
    summary = evaluate_all_invariants(g)
    assert summary.sightings_by_invariant["topology_divergence"] == 1
    assert next(s for s in summary.sightings if s.invariant == "topology_divergence").epistemic_verified is None
    # A curiosity run that moved a prior did its job. It countered nothing it was handed.
    assert "counter_envelope_motif" not in summary.sightings_by_invariant


def test_scratch_wiki_projection_writes_versions_links_and_opens(tmp_path: Path) -> None:
    (tmp_path / "page-one.v1.md").write_text(
        "wiki:page-one v1 turn:corr-1 written:2026-12-27T02:57:00Z kind:skill\n"
        "Page One\nSee [[page-two]] for follow-up.\n",
        encoding="utf-8",
    )
    (tmp_path / "page-one.v2.md").write_text(
        "wiki:page-one v2 turn:corr-2 written:2026-12-28T04:00:00Z kind:skill\n"
        "Page One Revised\nUpdated after checking code.\n",
        encoding="utf-8",
    )
    (tmp_path / ".opens.jsonl").write_text(
        json.dumps({"slug": "page-one", "version": 2, "turn_id": "corr-3", "opened_at": "2026-12-28T05:00:00Z"}) + "\n",
        encoding="utf-8",
    )
    g = EmergenceGraph()
    project_scratch_wiki(g, tmp_path)
    rels = {(e.src, e.rel, e.dst) for e in g.edges}
    assert ("turn:corr-1", "AUTHORED_WIKI", "wiki:page-one") in rels
    assert ("turn:corr-2", "REVISED_WIKI", "wiki:page-one") in rels
    assert ("wiki:page-one", "CITES", "wiki:page-two") in rels
    assert ("wiki:page-one", "OPENED_WIKI", "turn:corr-3") in rels
    summary = evaluate_all_invariants(g)
    assert summary.sightings_by_invariant["diachronic_reach"] >= 1


def test_shadow_falkor_export_refuses_production_graph_names() -> None:
    g = EmergenceGraph()
    with pytest.raises(ValueError, match="refused non-shadow graph name"):
        _export_shadow_falkor(g, "orion_emergence", "localhost", 6380)
    with pytest.raises(ValueError, match="refused non-shadow graph name"):
        _export_shadow_falkor(g, "orion_bus_synapse", "localhost", 6380)


def test_non_psql_english_from_words_do_not_create_fake_table_drilldowns() -> None:
    g = EmergenceGraph()
    project_turn_sightings(
        g,
        [
            {
                "correlation_id": "turn-prose-only",
                "ts": "2026-12-28T00:18:00Z",
                "invites_emergence": False,
                "needs_self_model_check": False,
                "is_outreach": False,
                "prompt_text": "hello",
                "bash_commands": [
                    'python -P -m orion.dig want "read from per rather than from them"',
                    'psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT count(*) FROM pg_attribute"',
                ],
            }
        ],
    )
    summary = evaluate_all_invariants(g)
    assert summary.sightings_by_invariant["unprompted_drilldown"] == 0


def test_same_organ_durable_run_and_child_refs_stay_in_designed_zero_rest() -> None:
    g = EmergenceGraph()
    project_grammar_acts(
        g,
        [
            {"act_id": "a1", "actor": "durable.pr_field_note", "verb": "make", "object_ref": "durable_run:pr-5998", "opened_at": "2026-12-28T04:00:00Z"},
            {"act_id": "a2", "actor": "dream.cycle", "verb": "make", "object_ref": "dream_cycle:d1", "opened_at": "2026-12-28T04:00:00Z"},
            {"act_id": "a3", "actor": "hub.world_pulse_read", "verb": "look", "object_ref": "https://example.com/a", "opened_at": "2026-12-28T04:00:00Z"},
        ],
    )
    summary = evaluate_all_invariants(g)
    assert summary.sightings_by_invariant["topology_divergence"] == 0
    assert summary.sightings_by_invariant["cross_surface_bridge"] == 0
    assert summary.routine_zero_ratio == 1.0


def _drill(cmds: list[str]) -> bool | None:
    g = EmergenceGraph()
    project_turn_sightings(g, [{"correlation_id": "c1", "ts": "2026-12-28T00:18:00Z", "prompt_text": "hello", "bash_commands": cmds}])
    (got,) = [s for s in evaluate_all_invariants(g).sightings if s.invariant == "unprompted_drilldown"]
    return got.epistemic_verified


def test_a_drilldown_is_verified_only_by_a_code_read_that_names_its_table() -> None:
    read = 'psql -c "SELECT * FROM embodied_roam_segment"'
    assert _drill([read]) is False
    assert _drill([read, "rg embodied_roam_segment services -g '*.py'"]) is True
    # Code was read, but nothing shows it was about this table: unknown, not verified.
    assert _drill([read, "sed -n 1,80p orion/dig/wiki.py"]) is None
    assert _drill([read + " && head -5 orion/dig/wiki.py"]) is None
    assert _drill([read, "rg -n embodied_roam_segment services/ orion/"]) is True
    assert _drill([read, "cat town/core.ts"]) is None
    # A note that mentions the table is not a code read, and neither is searching the query's own output.
    assert _drill([read, "cat >> notes.md <<EOF\ncat embodied_roam_segment.py\nEOF"]) is False
    assert _drill([read, "cat notes.md; echo embodied_roam_segment > /tmp/a.sql"]) is False
    assert _drill([read + " | grep embodied_roam_segment"]) is False
    assert _drill([read, "echo embodied_roam_segment; sed -n 1,5p orion/dig/wiki.py"]) is None


def test_who_carried_a_pursuit_comes_from_its_rows_and_unknown_stays_unknown() -> None:
    g = EmergenceGraph()
    project_wants_and_pursuits(
        g,
        wants=[],
        pursuits=[{"pursuit_id": "p1", "want_id": "w1", "opened_by": "orion"}, {"pursuit_id": "p2", "want_id": "w2"}],
        moments=[
            {"moment_id": "m1", "pursuit_id": "p1", "said_by": "orion", "self_started": False},
            {"moment_id": "m2", "pursuit_id": "p1", "said_by": "juniper", "self_started": False},
            {"moment_id": "m3", "pursuit_id": "p1", "self_started": True},
        ],
    )
    carried = {e.dst: e.meta["carried_by"] for e in g.edges}
    assert carried == {
        "pursuit:p1": "self", "pursuit:p2": None,
        "pursuit_moment:m1": "self", "pursuit_moment:m2": "juniper", "pursuit_moment:m3": None,
    }


def test_bus_wiring_uses_the_names_the_bus_graph_stores_and_leaves_traffic_order_out() -> None:
    # Until 2026-12-29 the query asked for .name and .id, which no node has, so the wiring never loaded.
    for prop in ("organ_id", "channel", "verb_name"):
        assert prop in BUS_WIRING_CYPHER
    assert "CAUSALLY_FOLLOWED_BY" not in BUS_WIRING_CYPHER
    g = EmergenceGraph()
    project_bus_synapse_edges(g, [
        {"src": "orion-hub", "rel": "PUBLISHES", "dst": "orion:chat"}, {"src": "orion-hub", "rel": "EXECUTES_VERB", "dst": "reply"},
    ])
    assert {(e.src, e.dst, e.layer) for e in g.edges} == {
        ("organ:orion-hub", "channel:orion:chat", "designed"), ("organ:orion-hub", "verb:reply", "designed"),
    }


def test_the_hidden_row_rule_covers_what_orions_views_hide() -> None:
    """The loop reads the raw tables. Whatever the orion_scope views hide by row, the projection must hide too."""
    root = Path(__file__).resolve().parents[3] / "scripts" / "sql"
    links = (root / "2026-12-20_grant_orion_readonly_act_links.sql").read_text(encoding="utf-8")
    acts = (root / "2026-12-11_orion_scope_grammar_acts_hide_replica_plans.sql").read_text(encoding="utf-8")
    words = set(re.findall(r"\\y(\w+)\\y", links + acts))
    assert {"treated", "control", "holdback", "replica_order"} <= words
    assert [w for w in sorted(words) if not is_blind_arm_text(f"x {w} y")] == []
    assert is_blind_arm_text("arm = b") and is_blind_arm_text("arm: b")
    for view in (links, acts):
        assert f"'{HIDDEN_REF_PREFIX}%'" in view
    assert HIDDEN_REF_PREFIX in hidden_act_sql("a")


def test_an_experience_edge_does_not_bring_a_hidden_act_back() -> None:
    g = EmergenceGraph()
    project_grammar_acts(g, [{"act_id": "h", "actor": "prime", "verb": "ask", "object_ref": "prime_concern:c"}])
    project_experience_edges(g, [
        {"from_ref": "chat:1", "to_ref": "act:h", "kind": "about", "origin": "earned"},
        {"from_ref": "chat:1", "to_ref": f"{HIDDEN_REF_PREFIX}p1", "kind": "about", "origin": "earned"},
        {"from_ref": "chat:1", "to_ref": "dream:2", "kind": "about", "origin": "earned"},
    ])
    assert set(g.nodes) == {"chat:1", "dream:2"}
