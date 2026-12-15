"""World-first substrate broadcast (spec 2026-10-07 self-calibration, section A).

The pre-world-first docstring said "always one winner" and "magnitude is never
read by scoring, so it cannot change who wins". Both change here ON PURPOSE:
with world_first=True magnitude is the gate and a calm tick has no winner.
The flag-off behaviour is pinned by tests/test_attention_world_first_parity.py
and the existing test_attention_broadcast*.py.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

import orion.substrate.attention_broadcast as ab
from orion.attention.world_first import (
    WORLD_CHAT_SOURCE_ID,
    WORLD_READING_SOURCE_ID,
    chat_candidate,
    reading_candidate,
)
from orion.schemas.attention_frame import PredictionErrorMagnitudeV1


# node:substrate.execution was retired 2026-11-24 (#3576). Its role here (a live event-written level
# body node) is played by the test-only EVENT_BODY probe from tests/fixtures/self_readings_history.py.
import importlib.util as _probe_ilu  # noqa: E402
from pathlib import Path as _ProbePath  # noqa: E402

_probe_spec = _probe_ilu.spec_from_file_location(
    "self_readings_history_probe_test_attention_broadcast_world_first",
    _ProbePath(__file__).resolve().parents[3] / "tests" / "fixtures" / "self_readings_history.py",
)
_probe_fx = _probe_ilu.module_from_spec(_probe_spec)
_probe_spec.loader.exec_module(_probe_fx)
EVENT_BODY = _probe_fx.EVENT_BODY


@pytest.fixture(autouse=True)
def _install_probe_glossary(monkeypatch):
    _probe_fx.install_probe_glossary(monkeypatch)


NOW = datetime(2026, 10, 9, 12, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    monkeypatch.setenv("ORION_ATTENTION_TOPDOWN_ENABLED", "false")
    ab._coalition_history.clear()
    ab._transition_history.clear()
    ab._current_active_coalition = None
    ab._dwell_ticks = 0
    yield


_CAMERAS = frozenset({"node:substrate.perception", "node:substrate.perception_walkway"})


def _node(node_id, label, *, pressure=0.2, pe=0.3, **extra_md):
    md = {"dynamic_pressure": pressure, "dynamic_pressure_reason": "prediction_error_seed"}
    if pe is not None:
        if node_id in _CAMERAS:
            # PE retire Patch 3: a camera carries camera scene change in signal_value (nats).
            md["signal_value"] = pe
            md["signal_kind"] = "scene_change"
            md["signal_scale"] = "v2"
        else:
            md["prediction_error"] = pe
    md.update(extra_md)
    return SimpleNamespace(
        node_id=node_id, label=label, node_kind="concept", metadata=md,
        signals=SimpleNamespace(confidence=0.8),
        temporal=SimpleNamespace(observed_at=NOW - timedelta(seconds=30)),
    )


def _mag(pct, value=0.3, age=30.0):
    band = "quiet" if pct < 0.5 else "usual" if pct < 0.9 else "high" if pct < 0.99 else "unusual"
    return PredictionErrorMagnitudeV1(
        value=value, age_sec=age, percentile_now=pct, n_readings_7d=4000, band=band, trend="flat"
    )


def _frame(nodes, mags, external=None):
    return ab.build_substrate_attention_frame(
        nodes=nodes, now=NOW, magnitude_by_node_id=mags,
        world_first=True, external_candidates=external or [],
    )


def test_calm_tick_has_no_winner() -> None:
    nodes = [_node(EVENT_BODY, "Execution PE"), _node("node:prediction.body_joint", "Body joint PE")]
    frame = _frame(nodes, {EVENT_BODY: _mag(0.7), "node:prediction.body_joint": _mag(0.3)})
    assert frame.open_loops == []
    assert frame.selected_action.action_type == "none"
    wf = frame.debug["world_first"]
    assert wf["no_winner"] is True and len(wf["candidates"]) == 2
    proj = ab.broadcast_projection_from_frame(frame)
    assert proj.attended_node_ids == [] and proj.selected_open_loop_id is None


def test_magnitude_now_decides_who_wins() -> None:
    """Pressure says the body joint (biometrics retired 2026-11-18, #3575); its own history says the event-written probe (was execution, retired 2026-11-24, #3576) is the alarm."""
    nodes = [
        _node(EVENT_BODY, "Execution PE", pressure=0.06),
        _node("node:prediction.body_joint", "Body joint PE", pressure=0.9),
    ]
    frame = _frame(nodes, {EVENT_BODY: _mag(0.995), "node:prediction.body_joint": _mag(0.6)})
    proj = ab.broadcast_projection_from_frame(frame)
    assert proj.attended_node_ids == [EVENT_BODY]
    loop = frame.open_loops[0]
    assert loop.salience == 0.995 and loop.provenance["source_kind"] == "internal"
    assert "borda_salience" in loop.provenance


def test_internal_below_high_cannot_enter_even_with_huge_pressure() -> None:
    frame = _frame([_node("node:substrate.route", "Route PE", pressure=1.0)], {"node:substrate.route": _mag(0.89)})
    assert frame.open_loops == []


def test_chat_external_candidate_wins_on_a_calm_body() -> None:
    turns = [NOW - timedelta(days=d, minutes=30) for d in range(1, 7)] + [NOW - timedelta(minutes=2)]
    frame = _frame(
        [_node("node:prediction.body_joint", "Body joint PE")],
        {"node:prediction.body_joint": _mag(0.4)},
        external=[chat_candidate(turns, now=NOW)],
    )
    proj = ab.broadcast_projection_from_frame(frame)
    assert proj.attended_node_ids == [WORLD_CHAT_SOURCE_ID]
    assert frame.open_loops[0].provenance["source_kind"] == "external"
    assert proj.selected_action_type == "watch"


def test_reading_candidate_attends_recent_concepts() -> None:
    old = [
        (NOW - timedelta(days=d), f"sub-concept-old-{d}", f"sub-concept-old-{d}-obj")
        for d in range(1, 7)
    ]
    burst = [
        (NOW - timedelta(minutes=i), f"sub-concept-wp-read-{i}", f"sub-concept-wp-read-{i}-obj")
        for i in range(6)
    ]
    candidate = reading_candidate(old + burst, now=NOW)
    assert candidate.source_id == WORLD_READING_SOURCE_ID
    assert candidate.unusualness.band in {"high", "unusual"}
    assert candidate.absent is False
    assert len(candidate.evidence_refs[1:]) <= 8
    frame = _frame(
        [_node("node:prediction.body_joint", "Body joint PE")],
        {"node:prediction.body_joint": _mag(0.4)},
        external=[candidate],
    )
    attended = ab.broadcast_projection_from_frame(frame).attended_node_ids
    assert attended[0] == WORLD_READING_SOURCE_ID
    assert any(ref.startswith("sub-concept-wp-read-") for ref in attended)
    loop = frame.open_loops[0]
    assert any(ref.startswith("sub-concept-wp-read-") for ref in loop.source_refs)
    from orion.substrate.endogenous_curiosity import EndogenousCuriosityConfig, endogenous_curiosity_candidates

    curiosity = endogenous_curiosity_candidates(
        attention_frame=frame,
        config=EndogenousCuriosityConfig(enabled=True),
    )
    assert curiosity and curiosity[0].focal_node_refs[0].startswith("sub-concept-wp-read-")


def test_reading_failure_is_absent_and_calm_reading_is_reachable() -> None:
    failed = reading_candidate(None, now=NOW)
    assert failed.absent is True
    assert failed.absent_reason == "reading journal unreadable"

    old = [
        (NOW - timedelta(days=d), f"sub-concept-old-{d}", f"sub-concept-old-{d}-obj")
        for d in range(1, 7)
    ]
    calm = reading_candidate(old, now=NOW)
    assert calm.unusualness.value == 0.0
    assert calm.unusualness.band == "quiet"
    assert calm.absent is False
    short_history = reading_candidate(old[:4], now=NOW)
    assert short_history.unusualness.band == "insufficient_history"


def test_malformed_reading_links_do_not_count_as_activity() -> None:
    old = [
        (NOW - timedelta(days=d), f"sub-concept-old-{d}", f"sub-concept-old-{d}-obj")
        for d in range(1, 7)
    ]
    malformed = [
        (NOW - timedelta(minutes=i), "", f"sub-concept-invalid-{i}")
        for i in range(3)
    ] + [
        (NOW - timedelta(minutes=i), f"sub-concept-self-{i}", f"sub-concept-self-{i}")
        for i in range(3, 6)
    ]
    candidate = reading_candidate(old + malformed, now=NOW)
    assert candidate.unusualness.value == 0.0
    assert candidate.evidence_refs == [WORLD_READING_SOURCE_ID]


def test_chat_yields_over_reading() -> None:
    old = [
        (NOW - timedelta(days=d), f"sub-concept-wp-read-{d}", f"sub-concept-wp-read-{d}-obj")
        for d in range(1, 7)
    ]
    burst = [
        (NOW - timedelta(minutes=i), f"sub-concept-wp-read-burst-{i}", f"sub-concept-wp-read-burst-{i}-obj")
        for i in range(6)
    ]
    turns = [NOW - timedelta(days=d, minutes=30) for d in range(1, 7)] + [NOW - timedelta(minutes=2)]
    frame = _frame(
        [],
        {},
        external=[chat_candidate(turns, now=NOW), reading_candidate(old + burst, now=NOW)],
    )
    projection = ab.broadcast_projection_from_frame(frame)
    assert projection.attended_node_ids == [WORLD_CHAT_SOURCE_ID]
    reading = next(
        candidate for candidate in frame.debug["world_first"]["candidates"]
        if candidate["source_id"] == WORLD_READING_SOURCE_ID
    )
    assert reading["eligible"] is False
    assert reading["reason"] == "yields to Juniper (world:chat eligible)"


def test_perception_is_external_and_absent_when_embeddings_stale() -> None:
    stale = _node("node:substrate.perception", "Perception PE", pe=0.0, embedding_staleness=1.0)
    frame = _frame([stale], {"node:substrate.perception": _mag(0.97)})
    assert frame.open_loops == []
    (c,) = frame.debug["world_first"]["candidates"]
    assert c["source_kind"] == "external" and c["absent"] is True
    fresh = _node("node:substrate.perception", "Perception PE", pe=0.4, embedding_staleness=0.0)
    frame = _frame([fresh], {"node:substrate.perception": _mag(0.95)})
    assert frame.open_loops and frame.open_loops[0].provenance["source_kind"] == "external"


def test_uncalibrated_graph_nodes_are_traced_not_attended() -> None:
    concept = _node("node:concept.x", "unresolved contradiction", pressure=0.9, pe=None)
    frame = _frame([concept], {})
    assert frame.open_loops == []
    assert frame.debug["world_first"]["uncalibrated"] == ["node:concept.x"]


def test_body_node_without_magnitude_is_absent_not_calm() -> None:
    frame = _frame([_node(EVENT_BODY, "Execution PE")], {})
    (c,) = frame.debug["world_first"]["candidates"]
    assert c["absent"] is True and c["eligible"] is False


def test_empty_coalition_never_activates_or_dwells() -> None:
    """Two no-winner ticks used to 'activate' a size-0 coalition."""
    calm = _frame([_node(EVENT_BODY, "Execution PE")], {EVENT_BODY: _mag(0.2)})
    for _ in range(4):
        proj = ab.broadcast_projection_from_frame(calm)
    assert proj.dwell_ticks == 0
    assert not any(e["event"] == "activated" for e in proj.coalition_history)


def test_real_coalition_still_activates_and_decays_across_empty_ticks() -> None:
    hot = _frame([_node(EVENT_BODY, "Execution PE")], {EVENT_BODY: _mag(0.995)})
    calm = _frame([_node(EVENT_BODY, "Execution PE")], {EVENT_BODY: _mag(0.2)})
    ab.broadcast_projection_from_frame(hot)
    proj = ab.broadcast_projection_from_frame(hot)
    assert proj.dwell_ticks == 1 and proj.coalition_history[-1]["event"] == "activated"
    for _ in range(3):
        proj = ab.broadcast_projection_from_frame(calm)
    assert proj.coalition_history[-1]["event"] == "decayed" and proj.dwell_ticks == 0


def test_camera_noise_at_its_median_does_not_win() -> None:
    fresh = _node("node:substrate.perception", "Perception PE", pe=0.01, embedding_staleness=0.0)
    assert _frame([fresh], {"node:substrate.perception": _mag(0.75)}).open_loops == []


def test_mid_rank_breaks_a_ceiling_tie_in_the_broadcast() -> None:
    nodes = [_node(EVENT_BODY, "Execution PE"), _node("node:substrate.codebase", "Codebase PE")]
    frame = ab.build_substrate_attention_frame(
        nodes=nodes, now=NOW, world_first=True,
        magnitude_by_node_id={EVENT_BODY: _mag(0.965), "node:substrate.codebase": _mag(0.97)},
        rank_percentile_by_node_id={EVENT_BODY: 0.982},
    )
    assert ab.broadcast_projection_from_frame(frame).attended_node_ids == [EVENT_BODY]


def test_no_winner_tick_reports_no_dwell_while_the_old_coalition_decays() -> None:
    hot = _frame([_node(EVENT_BODY, "Execution PE")], {EVENT_BODY: _mag(0.995)})
    calm = _frame([_node(EVENT_BODY, "Execution PE")], {EVENT_BODY: _mag(0.2)})
    ab.broadcast_projection_from_frame(hot)
    ab.broadcast_projection_from_frame(hot)
    proj = ab.broadcast_projection_from_frame(calm)
    assert proj.attended_node_ids == [] and proj.dwell_ticks == 0
    assert proj.coalition_stability_score == 0.3


def test_unreadable_sources_are_named_in_the_trace() -> None:
    frame = _frame([_node(EVENT_BODY, "Execution PE")], {})
    assert frame.debug["world_first"]["absent_sources"] == [EVENT_BODY]


def test_walkway_wins_only_in_its_own_p99_band() -> None:
    """node:substrate.perception_walkway competes in the world-first contest
    only for its own p99+ tail (ATTENTION_MIN_BAND_BY_NODE_ID, 2026-10-21);
    its p90-p99 band was at chance for street events. It stays out of the
    legacy salience signals, which judge no band."""
    from orion.schemas.attention_candidate import PERCEPTION_WALKWAY_NODE_ID

    walkway = _node(PERCEPTION_WALKWAY_NODE_ID, "Walkway PE", pressure=1.0, pe=3.2, embedding_staleness=0.0)
    frame = _frame([walkway], {PERCEPTION_WALKWAY_NODE_ID: _mag(0.999, value=3.2)})
    proj = ab.broadcast_projection_from_frame(frame)
    assert proj.attended_node_ids == [PERCEPTION_WALKWAY_NODE_ID]
    (cand,) = frame.debug["world_first"]["candidates"]
    assert cand["source_kind"] == "external" and cand["band"] == "unusual" and cand["eligible"]

    frame = _frame([walkway], {PERCEPTION_WALKWAY_NODE_ID: _mag(0.95, value=1.4)})
    assert frame.open_loops == []
    (cand,) = frame.debug["world_first"]["candidates"]
    assert cand["band"] == "high" and not cand["eligible"]
    assert "below this source's unusual floor" in cand["reason"]
    assert ab.substrate_pressure_signals([walkway], min_salience=0.0) == []


def test_camera_placeholder_for_missing_input_is_absent_not_quiet() -> None:
    from orion.schemas.attention_candidate import PERCEPTION_NODE_ID, PERCEPTION_WALKWAY_NODE_ID
    from orion.substrate.prediction_error_freshness import PREDICTION_ERROR_MISSING_REASON_KEY

    walkway = _node(PERCEPTION_WALKWAY_NODE_ID, "Walkway PE", pe=0.0, embedding_staleness=1.0)
    room = _node(PERCEPTION_NODE_ID, "Room PE", pe=0.0, embedding_staleness=0.0,
                 **{PREDICTION_ERROR_MISSING_REASON_KEY: "warming"})
    frame = _frame([walkway, room], {
        PERCEPTION_WALKWAY_NODE_ID: _mag(0.999, value=1.0), PERCEPTION_NODE_ID: _mag(0.999, value=1.0),
    })
    assert frame.open_loops == []
    by_id = {c["source_id"]: c for c in frame.debug["world_first"]["candidates"]}
    assert by_id[PERCEPTION_WALKWAY_NODE_ID]["absent"] is True
    assert by_id[PERCEPTION_NODE_ID]["absent"] is True
    assert sorted(frame.debug["world_first"]["absent_sources"]) == sorted(by_id)


def _chat_frame(minutes_ago, latest=None):
    turns = [NOW - timedelta(days=d, minutes=30) for d in range(1, 7)] + [
        NOW - timedelta(minutes=m) for m in minutes_ago
    ]
    return _frame(
        [_node("node:prediction.body_joint", "Body joint PE")],
        {"node:prediction.body_joint": _mag(0.4)},
        external=[chat_candidate(turns, now=NOW, latest_turn=latest)],
    )


def test_chat_loop_id_is_stable_as_messages_arrive() -> None:
    """Live bug 2026-11: 'Juniper is talking (N messages ...)' gave every N its own loop id."""
    ids = set()
    for minutes_ago in ([1], [1, 3], [1, 3, 5]):
        proj = ab.broadcast_projection_from_frame(_chat_frame(minutes_ago))
        assert proj.attended_node_ids == [WORLD_CHAT_SOURCE_ID]
        ids.add(proj.selected_open_loop_id)
    assert len(ids) == 1


def test_chat_evidence_reaches_the_winning_loop_not_the_trace() -> None:
    latest = ("turn-7", NOW - timedelta(minutes=1), "did the camera move?")
    frame = _chat_frame([1, 3], latest=latest)
    loop = frame.open_loops[0]
    ev = loop.provenance["world_evidence"]
    assert ev["message_excerpt"] == "did the camera move?"
    assert ev["chat_turn_id"] == "turn-7" and ev["messages_in_window"] == 2
    # No ranking side effect: the loop's refs are unchanged.
    assert loop.source_refs == [WORLD_CHAT_SOURCE_ID]
    assert "did the camera move?" not in str(frame.debug["world_first"])
    no_ev = _chat_frame([1, 3]).open_loops[0]
    assert "world_evidence" not in no_ev.provenance
    assert no_ev.id == loop.id and no_ev.salience == loop.salience


def test_a_human_dismiss_no_longer_changes_the_contest(monkeypatch) -> None:
    """Attention winner design, acceptance check 7. A Resolve or Dismiss used to bar a loop for
    48 h. Here the database holds a fresh dismissal of the chat loop, and chat still wins.
    Reading the verdicts at all would be the old coupling, so any query is a failure too."""
    import sqlalchemy

    opened: list[str] = []
    dismissed: list[dict] = []

    class _Dismissed:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def connect(self):
            return self

        def execute(self, *args, **kwargs):
            return self

        def mappings(self):
            return self

        def all(self):
            return list(dismissed)

    def _create_engine(url, *args, **kwargs):
        opened.append(str(url))
        return _Dismissed()

    # Before the first frame: a lookup that keeps its engine would otherwise keep a real one.
    monkeypatch.setattr(sqlalchemy, "create_engine", _create_engine)
    chat_id = _chat_frame([1]).open_loops[0].id
    dismissed.append({"loop_id": chat_id, "verdict": "dismissed", "created_at": NOW})
    proj = ab.broadcast_projection_from_frame(_chat_frame([1, 3]))
    assert proj.selected_open_loop_id == chat_id
    assert opened == []
