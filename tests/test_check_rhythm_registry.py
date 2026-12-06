"""The rhythm gate (scripts/check_rhythm_registry.py): the repo passes; a planted period key fails
and names the fix; a stale exemption fails."""

from __future__ import annotations

from dataclasses import replace

from scripts.check_rhythm_registry import Placement, check, gather, period_keys_in_text


def test_gate_passes_on_repo_root():
    assert check() == []


def test_gate_fails_when_env_key_unregistered():
    inp = gather()
    planted = replace(
        inp,
        env_keys=inp.env_keys + ("PLANTED_MIND_TICK_SEC",),
        key_paths={**inp.key_paths, "PLANTED_MIND_TICK_SEC": "services/orion-mind/.env_example"},
    )
    errs = check(planted)
    assert len(errs) == 1
    assert "PLANTED_MIND_TICK_SEC" in errs[0]
    assert "services/orion-mind/.env_example" in errs[0]
    assert "config/rhythm/clocks.yaml" in errs[0]


def test_stale_exemption_fails():
    inp = gather()
    exemptions = dict(inp.exemptions)
    exemptions["GONE_LOOP_INTERVAL_SEC"] = "the loop was removed"
    errs = check(replace(inp, exemptions=exemptions))
    assert len(errs) == 1
    assert "GONE_LOOP_INTERVAL_SEC" in errs[0]
    assert "stale" in errs[0]
    assert "config/rhythm/clocks.yaml" in errs[0]

    exemptions = dict(inp.exemptions)
    exemptions["temporal_kind:gone_kind"] = "the kind was removed"
    errs = check(replace(inp, exemptions=exemptions))
    assert len(errs) == 1
    assert "temporal_kind:gone_kind" in errs[0]
    assert "stale" in errs[0]


def test_gate_fails_when_temporal_kind_unregistered():
    inp = gather()
    planted = replace(inp, temporal_kinds=inp.temporal_kinds + ("planted_kind",))
    errs = check(planted)
    assert len(errs) == 1
    assert "planted_kind" in errs[0]
    assert "temporal_kind:planted_kind" in errs[0]


def test_loader_failure_is_a_check_error(tmp_path):
    errs = check(gather(tmp_path))
    assert len(errs) == 1
    assert "clock registry failed to load" in errs[0]


def test_thirty_second_clock_on_band_one_fails():
    inp = gather()
    planted = replace(
        inp,
        placements=inp.placements + (
            Placement("orion-test.fast", 1, 30.0, "configured 30 s, measured later"),
        ),
    )
    errs = check(planted)
    assert any("orion-test.fast" in err and "band 0" in err for err in errs)


def test_thirty_second_clock_on_band_one_passes_when_notes_name_the_census_band():
    inp = gather()
    planted = replace(
        inp,
        placements=inp.placements + (
            Placement(
                "orion-test.slow_poll",
                1,
                30.0,
                "Configured 30 s is the scheduler target. The band is the live census band.",
            ),
        ),
    )
    errs = check(planted)
    assert not any("orion-test.slow_poll" in err for err in errs)


def test_configured_period_outside_band_without_a_note_fails():
    inp = gather()
    planted = replace(
        inp,
        placements=inp.placements + (
            Placement("orion-test.day", 0, 86400.0, "once a day"),
        ),
    )
    errs = check(planted)
    assert any("orion-test.day" in err and "outside band 0" in err for err in errs)


def test_env_scan_ignores_comments_and_non_period_keys():
    text = """
# PLANTED_TICK_SEC=1
HEARTBEAT_INTERVAL_SEC=10
FLUSH_INTERVAL_MS=5000
export DREAM_CYCLE_CHECK_INTERVAL_SEC=600
TIMEOUT_SEC=5
prime_tick_sec=15
"""
    assert period_keys_in_text(text) == [
        "HEARTBEAT_INTERVAL_SEC",
        "DREAM_CYCLE_CHECK_INTERVAL_SEC",
    ]
