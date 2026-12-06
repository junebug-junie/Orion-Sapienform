"""Acceptance A1 for the clock registry.

The design's A1 check is four facts: every census band has clocks, an
unregistered loop fails the CI gate, the API shape shows both the configured
period and the measured rate period, and the six slow loops name configured
versus live in their notes.

The API fact uses the route serializer and the measure model. It does not
start durable-runs.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from orion.rhythm.registry import load_clock_registry
from orion.schemas.rhythm import RhythmClockMeasureV1
from scripts.check_rhythm_registry import check, gather

# Census loops the design names, one clock id each. Band is the registry value.
CENSUS_IDS = {
    0: {
        "orion-heartbeat.organ_emission",
        "orion-field-digester.receipt_poll",
        "orion-attention-runtime.attention_frames",
        "orion-vision-window.scene_inventory",
        "orion-heartbeat.tick",
        "orion-equilibrium-service.metacog_tick",
        "orion-hub.outreach_decision",
        "orion-mind.prime_tick",
        "orion-mind.curiosity_replica_tick",
        "orion-substrate-runtime.substrate_dynamics",
    },
    1: {
        "orion-sql-writer.action_outcome",
        "orion-substrate-runtime.attention_self_model",
        "orion-substrate-runtime.attention_broadcast",
        "orion-equilibrium-service.metacog_observation",
        "orion-prediction.prediction_tick",
        "orion-durable-runs.physiology",
        "orion-vision-window.vision_percept",
        "orion-thought.reverie",
        "orion-substrate-runtime.endogenous_curiosity",
    },
    2: {
        "orion-hub.chat_turn",
        "orion-hub.world_pulse_read",
        "orion-mind.prime_thought",
        "orion-durable-runs.arousal",
        "orion-hub.curiosity_investigation",
    },
    3: {
        "orion-thought.reverie_question",
        "orion-thought.visual_chain",
        "orion-memory-consolidation.window_close",
        "orion-memory-crystallizer.crystallize",
        "orion-dream.cycle",
    },
    4: {
        "orion-actions.daily_pulse",
        "orion-durable-runs.day_close",
        "orion-durable-runs.day_letter",
        "orion-durable-runs.dream_day",
        "orion-durable-runs.core_page_fold",
        "orion-durable-runs.reminiscence",
    },
    5: {
        "orion-field-digester.plasticity_half_life",
        "orion-durable-runs.personality_half_life",
        "orion-thought.thread_lapse",
        "orion-substrate-runtime.concept_activation_half_life",
        "orion-mind.appetite_window",
    },
}

# Five loops the design measured slower than configured, plus the digester
# note that field decay (2 s) outruns biometrics (15–30 s).
SLOW_CONFIGURED_VS_LIVE = {
    "orion-substrate-runtime.attention_broadcast": ("30", "199"),
    "orion-substrate-runtime.endogenous_curiosity": ("60", "206"),
    "orion-thought.reverie": ("60", "256"),
    "orion-prediction.prediction_tick": ("30", "255"),
    "orion-substrate-runtime.substrate_dynamics": ("30", "11"),
}

UTC = timezone.utc
NOW = datetime(2026, 12, 5, 17, 0, tzinfo=UTC)


def test_every_census_band_has_clocks(repo_root: Path):
    reg = load_clock_registry(repo_root)
    present = {clock.band for clock in reg.clocks.values()}
    assert present == {0, 1, 2, 3, 4, 5}
    for band, ids in CENSUS_IDS.items():
        missing = sorted(ids - set(reg.clocks))
        assert not missing, f"band {band} missing {missing}"
        for clock_id in ids:
            assert reg.clocks[clock_id].band == band


def test_unregistered_loop_fails_the_gate():
    assert check() == []
    inp = gather()
    planted_key = "PLANTED_ACCEPTANCE_LOOP_TICK_SEC"
    planted = replace(
        inp,
        env_keys=inp.env_keys + (planted_key,),
        key_paths={
            **inp.key_paths,
            planted_key: "services/orion-mind/.env_example",
        },
    )
    errs = check(planted)
    assert len(errs) == 1
    assert planted_key in errs[0]
    assert "services/orion-mind/.env_example" in errs[0]
    assert "config/rhythm/clocks.yaml" in errs[0]


def _sample_measure(clock_id: str, rate_period_sec: float) -> dict:
    start = NOW - timedelta(days=14)
    shares = [0.0] * 24
    shares[4] = 1.0
    return RhythmClockMeasureV1(
        clock_id=clock_id,
        window_start=start,
        window_end=NOW,
        window_length_sec=(NOW - start).total_seconds(),
        tick_count=4,
        rate_period_sec=rate_period_sec,
        median_tick_gap_sec=100.0,
        spread=0.4,
        active_day_share=1 / 24,
        hourly_tick_shares=shares,
        last_event_phase=0.25,
        load_holds_ge_10m=None,
        burst=False,
    ).model_dump(mode="json")


def test_api_payload_shows_configured_sec_and_measured_rate(repo_root: Path):
    service_root = repo_root / "services" / "orion-durable-runs"
    if str(service_root) not in sys.path:
        sys.path.insert(0, str(service_root))
    from app.rhythm_routes import clock_payload

    reg = load_clock_registry(repo_root)
    clocks = [clock_payload(entry) for entry in reg.clocks.values()]
    assert clocks
    for row in clocks:
        assert "configured_sec" in row
        assert "configured_from" in row

    prime_id = "orion-mind.prime_tick"
    measured = _sample_measure(prime_id, rate_period_sec=199.0)
    body = {
        "clocks": clocks,
        "measures": {
            row["id"]: measured if row["id"] == prime_id else None
            for row in clocks
        },
    }
    prime = next(row for row in body["clocks"] if row["id"] == prime_id)
    assert prime["configured_sec"] == 15
    assert "rate_period_sec" in body["measures"][prime_id]
    assert body["measures"][prime_id]["rate_period_sec"] == 199.0
    assert body["measures"]["orion-field-digester.receipt_poll"] is None


def test_six_slow_loops_name_configured_versus_live(repo_root: Path):
    reg = load_clock_registry(repo_root)
    for clock_id, needles in SLOW_CONFIGURED_VS_LIVE.items():
        notes = reg.clocks[clock_id].notes.lower()
        assert "configured" in notes, clock_id
        assert "live" in notes, clock_id
        for needle in needles:
            assert needle in notes, f"{clock_id} notes missing {needle!r}"

    moved = {
        "orion-substrate-runtime.attention_self_model": "105",
        "orion-substrate-runtime.attention_broadcast": "199",
        "orion-equilibrium-service.metacog_observation": "210",
        "orion-prediction.prediction_tick": "255",
    }
    for clock_id, median in moved.items():
        clock = reg.clocks[clock_id]
        assert clock.band == 1
        assert clock.configured_sec == 30
        notes = clock.notes.lower()
        assert "census band" in notes
        assert "scheduler" in notes
        assert "configured" in notes
        assert "live" in notes
        assert median in notes

    digester = reg.clocks["orion-field-digester.receipt_poll"]
    notes = digester.notes.lower()
    assert digester.configured_sec == 2.0
    assert "configured" in notes
    assert "live" in notes
    assert "decay" in notes
    assert "biometrics" in notes
    assert "15" in notes
    assert "30" in notes
