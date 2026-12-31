from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from app.substrate_felt_state_reader import (
    _LANES,
    SubstrateFeltStateReader,
    hydrate_felt_state_ctx,
    reset_reader_for_tests,
)


@pytest.fixture(autouse=True)
def _no_bus(monkeypatch):
    from orion.self_state.operational import reset_operational_cache_for_tests

    monkeypatch.delenv("ORION_BUS_URL", raising=False)
    reset_operational_cache_for_tests()
    yield
    reset_operational_cache_for_tests()


def _make_reader(max_age_sec: int = 120) -> SubstrateFeltStateReader:
    # Build disabled (no create_engine / no DB), then flip to enabled with no engine.
    reader = SubstrateFeltStateReader(
        enabled=False, database_url="postgresql://unused", max_age_sec=max_age_sec
    )
    reader._enabled = True
    reader._engine = None
    return reader


# What a switched-off reader writes on purpose, so "off" never reads as "Orion has no record":
# the voice-note marker (PR #4346, Q3) and the self-definition status (PR #5577, round 3, Q4).
def _assert_only_reader_off_markers(ctx: dict) -> None:
    assert set(ctx) == {"orion_voice_note_stale", "orion_self_definition", "orion_operational_self"}
    # A Redis read, not this reader's: here there is no bus to ask, and it says so.
    assert ctx["orion_operational_self"] == {"state": None, "reason": "read_failed"}
    assert ctx["orion_voice_note_stale"] == {"reader_off": True}
    assert ctx["orion_self_definition"]["status"] == "read_failed"
    assert ctx["orion_self_definition"]["read_error"] == "reader_off"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def test_fresh_rows_all_lanes_hydrated():
    reader = _make_reader()

    def fake_fetch(lane):
        return ({"lane": lane.ctx_key, "value": 1}, _now())

    reader._fetch_lane = fake_fetch  # type: ignore[assignment]

    ctx: dict = {}
    reader.hydrate(ctx)

    for lane in _LANES:
        assert ctx.get(lane.ctx_key) == {"lane": lane.ctx_key, "value": 1}


@pytest.mark.parametrize("past_max_age_sec, expect_injected", [(60, False), (-60, True)])
def test_a_row_is_injected_only_inside_its_own_lanes_max_age(past_max_age_sec, expect_injected):
    """Lanes age differently (a core page 365 days, page:lately 21), so each row sits just
    outside, or just inside, its own lane's limit."""
    default_max_age = 120
    reader = _make_reader(max_age_sec=default_max_age)

    def fake_fetch(lane):
        limit = lane.max_age_sec if lane.max_age_sec is not None else default_max_age
        return ({"lane": lane.ctx_key}, _now() - timedelta(seconds=limit + past_max_age_sec))

    reader._fetch_lane = fake_fetch  # type: ignore[assignment]

    ctx: dict = {}
    reader.hydrate(ctx)

    for lane in _LANES:
        assert (lane.ctx_key in ctx) is expect_injected, lane.ctx_key


def test_existing_ctx_key_not_overwritten():
    reader = _make_reader()
    sentinel = {"preexisting": True}

    def fake_fetch(lane):
        return ({"lane": lane.ctx_key}, _now())

    reader._fetch_lane = fake_fetch  # type: ignore[assignment]

    ctx: dict = {"execution_trajectory_projection": sentinel}
    reader.hydrate(ctx)

    assert ctx["execution_trajectory_projection"] is sentinel


def test_disabled_reads_nothing_and_says_it_is_off():
    reader = SubstrateFeltStateReader(
        enabled=False, database_url="postgresql://unused", max_age_sec=120
    )

    def fake_fetch(lane):
        raise AssertionError("should not be called when disabled")

    reader._fetch_lane = fake_fetch  # type: ignore[assignment]

    ctx: dict = {}
    reader.hydrate(ctx)

    _assert_only_reader_off_markers(ctx)


def test_one_lane_raises_fail_open_others_hydrate():
    reader = _make_reader()

    def fake_fetch(lane):
        if lane.ctx_key == "self_state":
            raise RuntimeError("boom")
        return ({"lane": lane.ctx_key}, _now())

    reader._fetch_lane = fake_fetch  # type: ignore[assignment]

    ctx: dict = {}
    # Must not raise.
    reader.hydrate(ctx)

    assert "self_state" not in ctx
    for lane in _LANES:
        if lane.ctx_key == "self_state":
            continue
        assert ctx.get(lane.ctx_key) == {"lane": lane.ctx_key}


def test_entrypoint_flag_unset_says_the_reader_is_off(monkeypatch):
    monkeypatch.delenv("ENABLE_SUBSTRATE_FELT_STATE_CTX", raising=False)
    reset_reader_for_tests()

    ctx: dict = {}
    hydrate_felt_state_ctx(ctx)

    _assert_only_reader_off_markers(ctx)

    reset_reader_for_tests()


@pytest.mark.parametrize("case, expect_status", [
    ("reader_off", "read_failed(reader_off)"),
    ("unreachable", "read_failed(unreachable)"),
    ("no_row", "not_recorded"),
    ("healthy", None),
])
def test_a_failed_definition_read_reaches_the_graded_row_as_not_a_measurement(case, expect_status):
    """Both ends in one process, no fake status anywhere: the real reader, the capsule, its trip over
    the bus as JSON, and the self-sense row (Orion's review of PR #5692, Q1 and Q6). Not the harness
    run, the governor's reply, Hub or durable-runs: each has its own test."""
    from app.grounding_capsule import build_grounding_capsule
    from orion.evals.self_sense_runner import build_row
    from orion.schemas.self_sense import scores_are_measurement
    from orion.schemas.thought import GroundingCapsuleV1
    from orion.substrate.relational.adapters.self_definition_ctx import (
        definition_read_status_from_capsule,
        definition_stamp_from_capsule,
    )

    reader = SubstrateFeltStateReader(
        enabled=case != "reader_off",
        database_url="postgresql://nobody:x@127.0.0.1:1/none?connect_timeout=2",  # nothing listens on port 1
        max_age_sec=120,
    )
    if case == "no_row":
        reader._self_reader._query_one = lambda concept_id: None
    elif case == "healthy":
        reader._self_reader._query_one = lambda concept_id: {
            "content": "I am Orion.", "version": 149, "entry_id": "self-definition:x", "created_at": _now()}
    ctx: dict = {}
    reader.hydrate(ctx, lanes=("orion_self_definition",))
    sent = build_grounding_capsule(ctx, pcr_ran=False, core_pages_enabled=False).model_dump_json()
    capsule = GroundingCapsuleV1.model_validate_json(sent)
    status, read_error = definition_read_status_from_capsule(capsule)
    entry_id, version = definition_stamp_from_capsule(capsule)
    row = build_row(
        run_id="r", question_key="what_are_you", question="q", http_text="I am a mesh.", trace_text=None,
        correlation_id="00000000-0000-4000-8000-000000000002", self_definition_version=149,
        self_definition_entry_id=entry_id, hydrated_definition_version=version,
        self_definition_status=status, self_definition_read_error=read_error)
    assert scores_are_measurement(row.notes) is (expect_status is None)
    if expect_status:
        assert f"self_definition_status={expect_status}" in row.notes
