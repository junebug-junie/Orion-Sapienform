from __future__ import annotations

from datetime import datetime, timezone


def test_brain_frame_schema_roundtrips_and_defaults():
    from orion.schemas.brain_frame import (
        SUBSTRATE_BRAIN_FRAME_KIND,
        BrainRegionV1,
        SubstrateBrainFrameV1,
    )

    assert SUBSTRATE_BRAIN_FRAME_KIND == "substrate.brain_frame.v1"

    region = BrainRegionV1(
        dimension="node_kind",
        region_id="node_kind:tension",
        label="Tension",
        intensity=0.9,
        state="firing",
        node_count=3,
        as_of=datetime(2026, 7, 7, tzinfo=timezone.utc),
        stale=False,
    )
    frame = SubstrateBrainFrameV1(
        frame_id="abc123",
        generated_at=datetime(2026, 7, 7, tzinfo=timezone.utc),
        tick_seq=1,
        phase="warming",
        regions=[region],
    )
    dumped = frame.model_dump(mode="json")
    again = SubstrateBrainFrameV1.model_validate(dumped)
    assert again.phase == "warming"
    assert again.regions[0].state == "firing"
    assert again.spotlight is None
    assert again.nodes == [] and again.edges == []
    assert again.schema_version == "substrate.brain_frame.v1"


from types import SimpleNamespace


def _node(node_id, kind, activation, pressure=0.0, dormant=False):
    # Mirror the real BaseSubstrateNodeV1 shape: activation is nested at
    # signals.activation.activation (there is NO flat `activation` attribute).
    return SimpleNamespace(
        node_id=node_id,
        node_kind=kind,
        label=f"{kind}:{node_id}",
        signals=SimpleNamespace(
            salience=activation,
            activation=SimpleNamespace(activation=activation),
        ),
        metadata={"dynamic_pressure": pressure, "dormant": dormant},
    )


def _settings():
    return SimpleNamespace(
        brain_frame_sample_nodes=40,
        brain_frame_sample_edges=60,
        brain_frame_firing_threshold=0.5,
        brain_frame_starving_threshold=0.1,
        brain_frame_spotlight_cadence_sec=30.0,
    )


def test_producer_yields_firing_and_starving_regions_and_samples():
    from datetime import datetime, timezone

    from app.brain_frame_producer import assemble_brain_frame

    now = datetime(2026, 7, 7, 12, 0, 0, tzinfo=timezone.utc)
    nodes = [
        _node("t1", "tension", activation=0.95, pressure=0.9),
        _node("t2", "tension", activation=0.8, pressure=0.7),
        _node("c1", "concept", activation=0.02, pressure=0.0, dormant=True),
    ]
    lane_health = {
        "cursor_lag_by_reducer": {"execution_trajectory": 1.0, "transport_bus": 400.0},
        "pending_backlog_by_reducer": {"execution_trajectory": 12, "transport_bus": 0},
        "quarantine_by_reducer": {},
    }
    frame = assemble_brain_frame(
        nodes=nodes,
        edges=[],
        lane_health=lane_health,
        attention=None,
        attention_payload=None,
        settings=_settings(),
        now=now,
        tick_seq=7,
    )
    assert frame.phase == "live"  # real activation present
    kinds = {r.region_id: r for r in frame.regions if r.dimension == "node_kind"}
    assert kinds["node_kind:tension"].state == "firing"
    assert kinds["node_kind:concept"].state == "starving"
    lanes = {r.region_id: r for r in frame.regions if r.dimension == "lane"}
    # Fresh lane (low lag, backlog) fires; badly-lagged lane starves.
    assert lanes["lane:execution_trajectory"].state in {"firing", "steady"}
    assert lanes["lane:transport_bus"].state == "starving"
    assert len(frame.nodes) >= 1  # non-empty decoration
    assert frame.tick_seq == 7


def test_producer_warming_when_graph_dead():
    from datetime import datetime, timezone

    from app.brain_frame_producer import assemble_brain_frame

    now = datetime(2026, 7, 7, tzinfo=timezone.utc)
    frame = assemble_brain_frame(
        nodes=[_node("c1", "concept", activation=0.0)],
        edges=[],
        lane_health={"cursor_lag_by_reducer": {}, "pending_backlog_by_reducer": {}, "quarantine_by_reducer": {}},
        attention=None,
        settings=_settings(),
        now=now,
        tick_seq=0,
    )
    assert frame.phase == "warming"


def test_self_state_dimension_is_retired():
    """2026-10-07: the self_state brain region was retired with SelfStateV1.
    assemble_brain_frame() no longer takes a self_state input, and the
    contract refuses the dimension outright."""
    import inspect
    from datetime import datetime, timezone

    import pytest
    from pydantic import ValidationError

    from app.brain_frame_producer import assemble_brain_frame
    from orion.schemas.brain_frame import BrainRegionV1

    assert "self_state" not in inspect.signature(assemble_brain_frame).parameters
    with pytest.raises(ValidationError):
        BrainRegionV1(
            dimension="self_state",
            region_id="self_state:coherence",
            label="Coherence",
            intensity=0.5,
            state="steady",
            as_of=datetime(2026, 10, 7, tzinfo=timezone.utc),
        )


def test_naive_datetimes_do_not_crash_and_compute_staleness():
    from datetime import datetime, timezone

    from app.brain_frame_producer import assemble_brain_frame

    now = datetime(2026, 7, 7, 12, 0, 0, tzinfo=timezone.utc)
    # tz-NAIVE attention generated_at, 5s in the past -> fresh (not stale).
    attention = SimpleNamespace(
        generated_at="2026-07-07T11:59:55",
        attended_node_ids=["t1"],
        dwell_ticks=2,
        coalition_stability_score=0.9,
        selected_description="focus",
    )
    frame = assemble_brain_frame(
        nodes=[_node("t1", "tension", 0.9, 0.9)],
        edges=[],
        lane_health={"cursor_lag_by_reducer": {}, "pending_backlog_by_reducer": {}, "quarantine_by_reducer": {}},
        attention=attention,
        settings=_settings(),
        now=now,
        tick_seq=4,
    )
    assert frame.spotlight is not None
    assert frame.spotlight.stale is False  # 5s < 30s cadence
    assert frame.spotlight.attended_node_ids == ["t1"]


def test_edge_sample_cap_zero_yields_no_edges():
    from datetime import datetime, timezone

    from app.brain_frame_producer import assemble_brain_frame

    now = datetime(2026, 7, 7, 12, 0, 0, tzinfo=timezone.utc)
    settings = _settings()
    settings.brain_frame_sample_edges = 0
    nodes = [
        _node("a1", "concept", activation=0.9),
        _node("a2", "concept", activation=0.8),
    ]
    edges = [SimpleNamespace(src="a1", dst="a2", weight=0.7)]
    frame = assemble_brain_frame(
        nodes=nodes,
        edges=edges,
        lane_health={"cursor_lag_by_reducer": {}, "pending_backlog_by_reducer": {}, "quarantine_by_reducer": {}},
        attention=None,
        settings=settings,
        now=now,
        tick_seq=5,
    )
    assert frame.edges == []


def test_activation_read_from_nested_signals_not_flat_attr():
    """Regression: activation must come from signals.activation.activation.

    Real SubstrateNodeV1 nodes have no flat ``activation`` attribute, so reading
    ``node.activation`` yields 0.0 and stalls the frame at phase=warming with
    every node_kind starving. This node carries a MISLEADING flat activation=0.9
    but a real nested activation of 0.9; if the producer ever regresses to the
    flat read, dropping the nested bundle would flip these assertions.
    """
    from datetime import datetime, timezone

    from app.brain_frame_producer import assemble_brain_frame

    now = datetime(2026, 7, 7, 12, 0, 0, tzinfo=timezone.utc)

    # Nested-only active node (no flat attr): must fire + drive phase live.
    active = SimpleNamespace(
        node_id="t1",
        node_kind="tension",
        label="tension:t1",
        signals=SimpleNamespace(
            salience=0.9,
            activation=SimpleNamespace(activation=0.9),
        ),
        metadata={"dynamic_pressure": 0.8},
    )
    # Node whose FLAT activation lies high (0.95) but nested says dormant (0.0):
    # the producer must honor the nested 0.0 and treat it as starving.
    flat_liar = SimpleNamespace(
        node_id="c1",
        node_kind="concept",
        label="concept:c1",
        activation=0.95,  # must be ignored
        signals=SimpleNamespace(
            salience=0.0,
            activation=SimpleNamespace(activation=0.0),
        ),
        metadata={"dynamic_pressure": 0.0},
    )
    frame = assemble_brain_frame(
        nodes=[active, flat_liar],
        edges=[],
        lane_health={"cursor_lag_by_reducer": {}, "pending_backlog_by_reducer": {}, "quarantine_by_reducer": {}},
        attention=None,
        settings=_settings(),
        now=now,
        tick_seq=9,
    )
    assert frame.phase == "live"  # nested activation present, not flat-attr driven
    kinds = {r.region_id: r for r in frame.regions if r.dimension == "node_kind"}
    assert kinds["node_kind:tension"].state == "firing"
    assert kinds["node_kind:tension"].intensity == 0.9
    # Flat-attr liar is honored as dormant via nested 0.0.
    assert kinds["node_kind:concept"].state == "starving"
    assert kinds["node_kind:concept"].intensity == 0.0
    samples = {n.node_id: n for n in frame.nodes}
    assert samples["t1"].activation == 0.9
    assert samples["c1"].activation == 0.0
    assert samples["c1"].dormant is True


def test_honesty_regions_with_valid_confidence():
    from datetime import datetime, timezone

    from app.brain_frame_producer import _honesty_regions

    now = datetime(2026, 7, 7, 12, 0, 0, tzinfo=timezone.utc)
    payload = {"prediction_error_confidence": 0.75}
    regions = _honesty_regions(payload, now)

    assert len(regions) == 1
    assert regions[0].dimension == "honesty_metrics"
    assert regions[0].region_id == "honesty:confidence"
    assert regions[0].intensity == 0.75
    assert regions[0].state == "firing"  # confidence > 0.7
    assert regions[0].label == "Prediction Confidence"


def test_honesty_regions_with_steady_confidence():
    from datetime import datetime, timezone

    from app.brain_frame_producer import _honesty_regions

    now = datetime(2026, 7, 7, 12, 0, 0, tzinfo=timezone.utc)
    payload = {"prediction_error_confidence": 0.5}
    regions = _honesty_regions(payload, now)

    assert len(regions) == 1
    assert regions[0].state == "steady"  # 0.4 < confidence <= 0.7


def test_honesty_regions_with_low_confidence():
    from datetime import datetime, timezone

    from app.brain_frame_producer import _honesty_regions

    now = datetime(2026, 7, 7, 12, 0, 0, tzinfo=timezone.utc)
    payload = {"prediction_error_confidence": 0.2}
    regions = _honesty_regions(payload, now)

    assert len(regions) == 1
    assert regions[0].state == "starving"  # confidence <= 0.4


def test_honesty_regions_with_none_confidence():
    from datetime import datetime, timezone

    from app.brain_frame_producer import _honesty_regions

    now = datetime(2026, 7, 7, 12, 0, 0, tzinfo=timezone.utc)
    payload = {"prediction_error_confidence": None}
    regions = _honesty_regions(payload, now)

    assert len(regions) == 0


def test_honesty_regions_with_empty_payload():
    from datetime import datetime, timezone

    from app.brain_frame_producer import _honesty_regions

    now = datetime(2026, 7, 7, 12, 0, 0, tzinfo=timezone.utc)
    regions = _honesty_regions(None, now)

    assert len(regions) == 0


def test_honesty_regions_included_in_frame():
    from datetime import datetime, timezone

    from app.brain_frame_producer import assemble_brain_frame

    now = datetime(2026, 7, 7, 12, 0, 0, tzinfo=timezone.utc)
    payload = {"prediction_error_confidence": 0.8}
    frame = assemble_brain_frame(
        nodes=[_node("t1", "tension", 0.9, 0.9)],
        edges=[],
        lane_health={"cursor_lag_by_reducer": {}, "pending_backlog_by_reducer": {}, "quarantine_by_reducer": {}},
        attention=None,
        attention_payload=payload,
        settings=_settings(),
        now=now,
        tick_seq=10,
    )
    honesty = {r.region_id: r for r in frame.regions if r.dimension == "honesty_metrics"}
    assert len(honesty) == 1
    assert honesty["honesty:confidence"].intensity == 0.8


def test_field_anomaly_region_is_retired():
    """The mood-arc anomaly scorer retired 2026-12-02 (#4310): no frame carries a
    field_anomaly region and the schema no longer admits one."""
    import pytest
    from pydantic import ValidationError

    import app.brain_frame_producer as producer
    from orion.schemas.brain_frame import BrainRegionV1

    assert not hasattr(producer, "_field_anomaly_regions")
    now = datetime(2026, 12, 2, 12, 0, 0, tzinfo=timezone.utc)
    frame = producer.assemble_brain_frame(
        nodes=[_node("t1", "tension", 0.9, 0.9)],
        edges=[],
        lane_health={"cursor_lag_by_reducer": {}, "pending_backlog_by_reducer": {}, "quarantine_by_reducer": {}},
        attention=None,
        attention_payload=None,
        settings=_settings(),
        now=now,
        tick_seq=11,
    )
    assert all(r.dimension != "field_anomaly" for r in frame.regions)
    with pytest.raises(ValidationError):
        BrainRegionV1(
            dimension="field_anomaly", region_id="field_anomaly:reconstruction", label="x",
            intensity=0.0, state="steady", as_of=now,
        )


def test_lane_quarantine_reads_count_from_store_shaped_entry():
    """Regression (2026-10-02): the first-ever unacknowledged quarantine rows
    made every brain-frame tick crash with ``float() ... not 'dict'`` because
    ``quarantine_by_reducer`` entries are dicts from ``store.quarantine_summary``,
    not bare counts. Every earlier test passed an empty quarantine map."""
    from app.brain_frame_producer import assemble_brain_frame

    now = datetime(2026, 10, 2, 8, 30, 0, tzinfo=timezone.utc)
    lane_health = {
        "cursor_lag_by_reducer": {"storage_write": 2.0, "vision_organ": 3.0},
        "pending_backlog_by_reducer": {"storage_write": 1, "vision_organ": 0},
        # Exact shape store.quarantine_summary() returns (live sample 2026-10-02).
        "quarantine_by_reducer": {
            "storage_write": {
                "unacknowledged_count": 1,
                "recent_examples": [
                    {
                        "event_id": "e1",
                        "trace_id": "t1",
                        "reason": "boom",
                        "quarantined_at": "2026-10-02T08:26:13+00:00",
                    }
                ],
            },
            "vision_organ": {"unacknowledged_count": 3, "recent_examples": []},
        },
    }
    frame = assemble_brain_frame(
        nodes=[_node("t1", "tension", activation=0.9, pressure=0.8)],
        edges=[],
        lane_health=lane_health,
        attention=None,
        attention_payload=None,
        settings=_settings(),
        now=now,
        tick_seq=1,
    )
    lanes = {r.region_id: r for r in frame.regions if r.dimension == "lane"}
    assert lanes["lane:storage_write"].detail["quarantine"] == 1.0
    assert lanes["lane:vision_organ"].detail["quarantine"] == 3.0
    # Lanes with no quarantine entry still read zero.
    assert all(
        r.detail["quarantine"] == 0.0
        for rid, r in lanes.items()
        if rid not in {"lane:storage_write", "lane:vision_organ"}
    )


def test_lane_quarantine_only_lane_and_bare_number_fallback():
    """A lane present only in the quarantine map still renders, and a bare
    numeric entry (already-reduced caller) is read as the count."""
    from app.brain_frame_producer import assemble_brain_frame

    frame = assemble_brain_frame(
        nodes=[_node("t1", "tension", activation=0.9, pressure=0.8)],
        edges=[],
        lane_health={
            "cursor_lag_by_reducer": {},
            "pending_backlog_by_reducer": {},
            "quarantine_by_reducer": {
                "quarantine_only_lane": {"unacknowledged_count": 2, "recent_examples": []},
                "execution_trajectory": 4,
            },
        },
        attention=None,
        attention_payload=None,
        settings=_settings(),
        now=datetime(2026, 10, 2, 8, 30, 0, tzinfo=timezone.utc),
        tick_seq=1,
    )
    lanes = {r.region_id: r for r in frame.regions if r.dimension == "lane"}
    assert lanes["lane:quarantine_only_lane"].detail["quarantine"] == 2.0
    assert lanes["lane:execution_trajectory"].detail["quarantine"] == 4.0
