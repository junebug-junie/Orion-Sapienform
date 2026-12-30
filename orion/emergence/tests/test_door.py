"""Unit tests for Swing 2 locked-door sanitizer, scoped snapshot builder, and blind-arm guard."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from orion.emergence.door import (
    assert_no_blind_arm_properties,
    build_unlock_snapshot,
    contains_blind_experiment_mention,
    sanitize_sighting_for_unlock,
)
from orion.emergence.falkor_sync import sync_emergence_graph_to_falkor
from orion.emergence.model import EmergenceGraph, GraphEdge, GraphNode
from orion.schemas.emergence import (
    EMERGENCE_INVITATION_KIND,
    EMERGENCE_UNLOCK_KIND,
    EMERGENCE_UNLOCK_SNAPSHOT_KIND,
)
from orion.schemas.registry import SCHEMA_REGISTRY, resolve


def test_blind_experiment_mention_distinguishes_arms_from_ordinary_english() -> None:
    for bad in (
        "this was a holdback run",
        "assigned to the control arm",
        "treated group got the offer",
        "replica_order 2",
        "arm=b",
        "arm: treated",
        "curiosity_replica_plan:p123",
        "the question was held back",
        "attention_win offer",
    ):
        assert contains_blind_experiment_mention(bad) is True, bad

    for benign in (
        "ordinary curiosity run",
        "the arms: warm in the sun",
        "self control under load",
        "control flow in roam.py",
        "turn:77b632d8 checked body_roam_decision",
    ):
        assert contains_blind_experiment_mention(benign) is False, benign


def test_falkor_sync_refuses_graph_with_blind_arm_property() -> None:
    g = EmergenceGraph()
    g.add_node(GraphNode(ref="turn:t1", kind="episode", surface="chat", label="assigned to control arm"))
    with pytest.raises(ValueError, match="blind-arm mention"):
        assert_no_blind_arm_properties(g)

    class _NoopClient:
        def execute_command(self, *args: object) -> list[object]:
            raise AssertionError("must refuse before touching FalkorDB")

    with pytest.raises(ValueError, match="blind-arm mention"):
        sync_emergence_graph_to_falkor(g, _NoopClient(), graph_name="orion_emergence_shadow_test")


def test_falkor_sync_refuses_blind_arm_in_edge_meta() -> None:
    g = EmergenceGraph()
    g.add_node(GraphNode(ref="turn:t1", kind="episode", surface="chat", label="ok"))
    g.add_node(GraphNode(ref="want:w1", kind="want", surface="want", label="ok"))
    g.add_edge(GraphEdge(src="turn:t1", dst="want:w1", rel="ORIGINATED", layer="observed", meta={"note": "holdback test"}))
    with pytest.raises(ValueError, match="blind-arm mention"):
        assert_no_blind_arm_properties(g)


def test_sanitize_sighting_drops_blind_refs_and_unblinds_sentences() -> None:
    blind_row = {
        "sighting_id": "ems_111111111111",
        "invariant": "topology_divergence",
        "domain_kind": "cognitive",
        "seed_ref": "curiosity_replica_plan:p9",
        "surfaces": ["replicant", "curiosity"],
        "path_refs": ["curiosity_replica_plan:p9", "curiosity:r1"],
        "scaffolding_account": "none",
        "surplus_summary": "link",
    }
    model, _ = sanitize_sighting_for_unlock(blind_row)
    assert model is None

    mixed_row = {
        "sighting_id": "ems_222222222222",
        "invariant": "unprompted_drilldown",
        "domain_kind": "cognitive",
        "seed_ref": "turn:77b632d8",
        "surfaces": ["chat", "roam"],
        "path_refs": ["turn:77b632d8", "table:body_roam_decision"],
        "observed_at": datetime(2026, 12, 28, 2, 35, tzinfo=timezone.utc),
        "scaffolding_account": "designed envelope: TRIGGERED_BY(trigger:chat:77b6). This was in the control arm.",
        "surplus_summary": "unprompted primary-source inspection turn:77b632d8 -> table:body_roam_decision",
        "epistemic_verified": False,
        "metrics": {"query_count": 2, "holdback_flag": True, "safe": "ok"},
    }
    clean, redacted = sanitize_sighting_for_unlock(mixed_row)
    assert clean is not None
    assert redacted is True
    assert "control arm" not in clean.scaffolding_account.lower()
    assert "holdback_flag" not in clean.metrics
    assert clean.metrics["query_count"] == 2
    assert clean.epistemic_verified is False


def test_build_unlock_snapshot_respects_max_hops_and_drops_blind() -> None:
    sightings = [
        {
            "sighting_id": "ems_direct_0001",
            "invariant": "unprompted_drilldown",
            "domain_kind": "cognitive",
            "seed_ref": "turn:t1",
            "surfaces": ["chat", "roam"],
            "path_refs": ["turn:t1", "want:w1"],
            "observed_at": "2026-12-28T02:35:00Z",
            "scaffolding_account": "designed envelope: TRIGGERED_BY(trigger:chat:t1)",
            "surplus_summary": "direct drilldown",
            "epistemic_verified": False,
            "metrics": {},
        },
        {
            "sighting_id": "ems_hop2_0002",
            "invariant": "diachronic_reach",
            "domain_kind": "cognitive",
            "seed_ref": "want:w1",
            "surfaces": ["want", "pursuit"],
            "path_refs": ["want:w1", "pursuit:p1"],
            "observed_at": "2026-12-28T04:40:00Z",
            "scaffolding_account": "no designed trigger",
            "surplus_summary": "carried to pursuit",
            "epistemic_verified": None,
            "metrics": {},
        },
        {
            "sighting_id": "ems_hop3_0003",
            "invariant": "self_modeling_cycle",
            "domain_kind": "cognitive",
            "seed_ref": "pursuit:p1",
            "surfaces": ["pursuit", "wiki"],
            "path_refs": ["pursuit:p1", "wiki:case-study"],
            "observed_at": "2026-12-28T05:00:00Z",
            "scaffolding_account": "no designed trigger",
            "surplus_summary": "cycle via wiki",
            "epistemic_verified": None,
            "metrics": {},
        },
        {
            "sighting_id": "ems_blind_0004",
            "invariant": "topology_divergence",
            "domain_kind": "cognitive",
            "seed_ref": "turn:t1",
            "surfaces": ["chat", "replicant"],
            "path_refs": ["turn:t1", "curiosity_replica_plan:secret"],
            "observed_at": "2026-12-28T02:36:00Z",
            "scaffolding_account": "none",
            "surplus_summary": "blind plan",
            "epistemic_verified": None,
            "metrics": {},
        },
    ]

    snap1 = build_unlock_snapshot("turn:t1", sightings, max_hops=1)
    assert [s.sighting_id for s in snap1.matched_sightings] == ["ems_direct_0001"]
    assert snap1.dropped_blind_count == 1

    snap2 = build_unlock_snapshot("turn:t1", sightings, max_hops=2)
    assert [s.sighting_id for s in snap2.matched_sightings] == ["ems_direct_0001", "ems_hop2_0002"]

    snap3 = build_unlock_snapshot("turn:t1", sightings, max_hops=3)
    assert [s.sighting_id for s in snap3.matched_sightings] == ["ems_direct_0001", "ems_hop2_0002", "ems_hop3_0003"]
    assert [s.hop for s in snap3.matched_sightings] == [1, 2, 3]
    assert (snap3.direct_count, snap3.matched_before_cap) == (1, 3)
    assert "3 sighting(s) returned: 1 direct (name the seed) / 2 further out within 3 hop(s)" in snap3.note

    empty = build_unlock_snapshot("turn:quiet", sightings, max_hops=2)
    assert empty.matched_sightings == []
    assert "No stored emergence sightings were returned" in empty.note
    assert "withheld under the blind registry" in empty.note

    # Blind-only match: empty result still names blind-registry withholding rather than benign causes alone.
    blind_only = build_unlock_snapshot(
        "turn:blind",
        [
            {
                "sighting_id": "ems_blind_only_1",
                "invariant": "topology_divergence",
                "domain_kind": "cognitive",
                "seed_ref": "turn:blind",
                "surfaces": ["chat", "replicant"],
                "path_refs": ["turn:blind", "curiosity_replica_plan:secret"],
                "scaffolding_account": "none",
                "surplus_summary": "blind",
            }
        ],
        max_hops=1,
        projector_run_id="emg_run_1",
        projector_status="partial",
        window_days=30,
        turn_window_days=2,
        read_back_to={"turns": "2026-12-27T00:00:00Z"},
        sighting_scan_truncated=True,
        sighting_scan_limit=5000,
    )
    assert blind_only.matched_sightings == []
    assert blind_only.dropped_blind_count == 1
    assert "withheld under the blind registry" in blind_only.note
    assert "cannot tell you whether a specific seed had sightings withheld" in blind_only.note
    assert "Window: 30d general / 2d turns." in blind_only.note
    assert "partial" in blind_only.note
    assert "5000-row sighting cap" in blind_only.note
    assert blind_only.projector_run_id == "emg_run_1"
    assert blind_only.read_back_to == {"turns": "2026-12-27T00:00:00Z"}
    assert blind_only.sighting_scan_truncated is True

    # Long seed_ref never truncates warnings at the end of the 1200-char note.
    long_seed = "turn:" + ("x" * 240)
    long_snap = build_unlock_snapshot(
        long_seed,
        [],
        max_hops=3,
        projector_status="partial",
        window_days=30,
        turn_window_days=2,
        sighting_scan_truncated=True,
        sighting_scan_limit=5000,
    )
    assert len(long_snap.note) <= 1200
    assert "5000-row sighting cap" in long_snap.note
    assert "Window: 30d general / 2d turns." in long_snap.note

    # All-blanked sightings warn explicitly; runs_used drives partial warning rather than unrelated latest run.
    blanked_snap = build_unlock_snapshot(
        "turn:blanked",
        [
            {
                "sighting_id": "ems_blanked_1",
                "run_id": "emg_run_ok",
                "invariant": "topology_divergence",
                "domain_kind": "cognitive",
                "seed_ref": "turn:blanked",
                "surfaces": ["chat", "want"],
                "path_refs": ["turn:blanked", "want:w1"],
                "scaffolding_account": "control arm",
                "surplus_summary": "",
            }
        ],
        max_hops=1,
        projector_status="partial",
        runs_used=[{"run_id": "emg_run_ok", "status": "ok", "window_days": 30, "turn_window_days": 2, "read_back_to": {}}],
    )
    assert blanked_snap.redacted_sighting_count == 1
    assert blanked_snap.sighting_run_ids == ["emg_run_ok"]
    assert "all 1 returned sighting(s) are blanked" in blanked_snap.note
    assert "status=partial" not in blanked_snap.note


def test_a_partial_run_is_explained_by_its_own_reason_and_the_note_still_fits() -> None:
    row = {"sighting_id": "ems_wiki_1", "run_id": "emg_run_1", "invariant": "topology_divergence", "domain_kind": "cognitive", "seed_ref": "turn:w",
           "surfaces": ["chat", "want"], "path_refs": ["turn:w", "want:w1"], "scaffolding_account": "none", "surplus_summary": "a link"}
    latest = build_unlock_snapshot("turn:w", [], projector_status="partial", projector_problem="scratch wiki has no pages")
    assert "status was partial: scratch wiki has no pages." in latest.note and "row" not in latest.note.split("partial:")[1].split(".")[0]
    runs = [{"run_id": f"emg_run_{n}" + "x" * 60, "status": "partial", "problem": "row limit reached: " + "turns, " * 60} for n in range(5)]
    used = build_unlock_snapshot("turn:" + "x" * 240, [{**row, "seed_ref": "turn:" + "x" * 240, "scaffolding_account": "control arm", "surplus_summary": ""}],
                                 runs_used=runs, window_days=30, turn_window_days=2, sighting_scan_truncated=True, seed_scan_truncated=True)
    assert len(used.note) <= 1200 and "row limit reached: turns" in used.note and "and 3 more" in used.note and "Window: 30d" in used.note
    assert "its reason was not stored" in build_unlock_snapshot("turn:w", [], projector_status="partial").note


def _row(sid: str, seed: str, *refs: str, at: str = "2026-12-28T00:00:00Z") -> dict[str, object]:
    return {
        "sighting_id": sid,
        "invariant": "unprompted_drilldown",
        "seed_ref": seed,
        "path_refs": [seed, *refs],
        "observed_at": at,
        "scaffolding_account": "designed envelope",
        "surplus_summary": "read",
    }


def test_item_cap_is_told_and_keeps_the_nearest_first() -> None:
    rows = [_row(f"ems_near_{i:02d}", "turn:t1", "table:x") for i in range(20)]
    # Newer than every direct match, but another episode: it must not push a direct one out.
    rows += [_row(f"ems_far_{i:02d}", f"turn:o{i}", "table:x", at="2026-12-29T00:00:00Z") for i in range(10)]
    snap = build_unlock_snapshot("turn:t1", rows, max_hops=2)
    assert len(snap.matched_sightings) == 25
    assert (snap.direct_count, snap.matched_before_cap) == (20, 30)
    assert "20 direct (name the seed) / 5 further out" in snap.note
    assert "Warning: 30 sighting(s) matched; only the nearest, then newest, 25 are shown." in snap.note

    whole = build_unlock_snapshot("turn:t1", rows[:20], max_hops=2)
    assert whole.matched_before_cap == 20 and "are shown" not in whole.note


def test_blind_rows_never_show_through_a_count_or_a_bridge() -> None:
    blind = [_row(f"ems_blind_{i:02d}", "turn:t1", "curiosity_replica_plan:p", "want:hidden") for i in range(6)]
    seen = [_row(f"ems_seen_{i:02d}", "turn:t1") for i in range(24)]
    behind_blind = [_row("ems_behind", "want:hidden")]
    with_blind = build_unlock_snapshot("turn:t1", blind + seen + behind_blind, max_hops=3)
    without = build_unlock_snapshot("turn:t1", seen, max_hops=3)
    # What Orion reads is the same whether or not blind rows were there.
    assert with_blind.dropped_blind_count == 6
    assert with_blind.note == without.note
    assert with_blind.matched_before_cap == without.matched_before_cap == 24
    assert [s.sighting_id for s in with_blind.matched_sightings] == [s.sighting_id for s in without.matched_sightings]


def test_a_cut_of_the_direct_matches_is_not_called_complete() -> None:
    rows = [_row("ems_near_00", "turn:t1")]
    seed_cut = build_unlock_snapshot("turn:t1", rows, seed_scan_truncated=True, sighting_scan_limit=7)
    assert seed_cut.seed_scan_truncated is True and seed_cut.sighting_scan_truncated is True
    assert "older direct matches are missing" in seed_cut.note
    assert "every direct seed match was read" not in seed_cut.note
    far_cut = build_unlock_snapshot("turn:t1", rows, sighting_scan_truncated=True, sighting_scan_limit=7)
    assert far_cut.seed_scan_truncated is False
    assert "every direct seed match was read" in far_cut.note


def test_sanitize_empty_vs_redacted_text() -> None:
    missing_row = {
        "sighting_id": "ems_missing_1",
        "invariant": "topology_divergence",
        "domain_kind": "cognitive",
        "seed_ref": "turn:t2",
        "surfaces": ["chat", "want"],
        "path_refs": ["turn:t2", "want:w2"],
        "scaffolding_account": "",
        "surplus_summary": None,
    }
    clean, redacted = sanitize_sighting_for_unlock(missing_row)
    assert clean is not None
    assert redacted is False
    assert clean.scaffolding_account == "(field missing)"
    assert clean.surplus_summary == "(field missing)"


def test_swing2_schemas_are_dual_registered() -> None:
    for name, kind in (
        ("EmergenceUnlockV1", EMERGENCE_UNLOCK_KIND),
        ("EmergenceUnlockSnapshotV1", EMERGENCE_UNLOCK_SNAPSHOT_KIND),
        ("EmergenceInvitationV1", EMERGENCE_INVITATION_KIND),
    ):
        cls = resolve(name)
        assert cls is not None
        assert SCHEMA_REGISTRY[name].kind == kind
