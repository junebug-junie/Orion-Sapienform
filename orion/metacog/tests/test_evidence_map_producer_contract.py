"""Producer -> evidence_map contract.

Builds triggers with the REAL equilibrium gate builders and asserts the
mapper reads them (not no_evidence). If a gate renames an upstream key, rows
would otherwise silently degrade to nominal/no_evidence; this fails instead.
The gate files are loaded by path (they import only orion.*), so no
equilibrium-service settings/bus are needed.
"""
from __future__ import annotations

import importlib.util
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from orion.metacog.evidence_map import map_trigger
from orion.substrate.metacog_trigger_signals import ConfidenceRecovery

ROOT = Path(__file__).resolve().parents[3]
GATES = ROOT / "services" / "orion-equilibrium-service" / "app"
COMMON = {"zen_state": "zen", "pressure": 0.1, "recall_enabled": False}


def _gate(name: str):
    spec = importlib.util.spec_from_file_location(f"_contract_{name}", GATES / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    # Registered first: @dataclass resolves its module via sys.modules.
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _assert_mapped(trigger, *, severity=None):
    assert trigger is not None
    m = map_trigger(trigger.trigger_kind, trigger.reason, trigger.upstream)
    assert not m.density_rationale.startswith("no_evidence"), (trigger.upstream, m)
    assert m.evidence and m.touches
    if severity:
        assert m.severity == severity
    return m


def test_transport_snapshot_gate_is_retired_but_history_still_maps():
    """The pooled rpc_health timeout builder was killed 2026-09-29 (a coarser
    copy of the per-call atom). Stored rows from it still exist, so the mapper
    must keep reading their upstream shape."""
    g = _gate("transport_metacog_gate")
    assert not hasattr(g, "build_transport_metacog_trigger_from_snapshot")
    m = map_trigger(
        "transport",
        "transport:cortex-exec:timeout_count=2",
        {
            "evidence_source": "rpc_health_snapshot",
            "fired_conditions": ["timeout_count=2"],
            "service": "cortex-exec",
            "success_count": 3,
            "timeout_count": 2,
            "channel_counts": {"orion:state:request": 5},
        },
    )
    assert not m.density_rationale.startswith("no_evidence") and m.severity == "critical"


def test_transport_grammar_gate():
    g = _gate("transport_metacog_gate")
    t = g.build_transport_metacog_trigger_from_grammar_atom(
        {
            "semantic_role": "rpc_transport_timeout",
            "text_value": "orion:cortex:request",
            "summary": "RPC timeout: orion:cortex:request -> x after 420.0s (elapsed 420001.5ms)",
        },
        correlation_id="c",
        **COMMON,
    )
    _assert_mapped(t, severity="degraded")


def test_telemetry_anomaly_history_rows_still_map():
    """The telemetry_anomaly producer retired 2026-12-02 (#4310); stored
    metacog_trigger rows keep its upstream shape and must still map (capture
    replay reads them). Shape copied from a real 2026-09-22 row."""
    upstream = {
        "deviation_direction": "elevated",
        "encoder_id": "mood-arc-encoder:v4",
        "recon_error_p95": 0.004,
        "recon_loss": 0.03,
        "threshold": 0.012,
        "threshold_multiplier": 3.0,
        "top_channels": ["failure_pressure=0.35"],
    }
    m = map_trigger("telemetry_anomaly", "telemetry_anomaly:elevated:recon_loss=0.03000:threshold=0.01200", upstream)
    assert not m.density_rationale.startswith("no_evidence"), m
    assert m.evidence and m.touches
    assert m.severity == "critical"  # 0.03 / 0.012 = 2.5x


def test_chat_turn_gate():
    g = _gate("chat_turn_metacog_gate")
    t = g.build_chat_turn_metacog_trigger(
        correlation_id="c",
        thought_event={"disposition": "proceed"},
        run_artifact={
            "reflection": {"alignment_verdict": "misaligned", "strain_unresolved": True},
            "compliance_verdict": "failed",
            "exit_code": 0,
        },
        timed_out=False,
        surprise_threshold=0.7,
        **COMMON,
    )
    _assert_mapped(t, severity="critical")


def test_relational_gate():
    g = _gate("repair_pressure_metacog_gate")
    t = g.build_repair_pressure_metacog_trigger(
        correlation_id="c",
        appraisal={
            "level": 0.85,
            "level_label": "HIGH",
            "confidence": 0.8,
            "evidence": [{"evidence_kind": "trust_rupture", "score": 0.9, "confidence": 0.8}],
        },
        level_floor=0.5,
        confidence_floor=0.7,
        **COMMON,
    )
    _assert_mapped(t, severity="critical")


def test_insight_gate():
    # The flow gate was retired 2026-10-10; map_flow survives only for
    # historical rows and is covered by test_evidence_map.py.
    now = datetime.now(timezone.utc)
    insight = _gate("insight_metacog_gate").build_insight_metacog_trigger(
        ConfidenceRecovery(
            low_at=now, high_at=now, low_value=0.69, high_value=0.93,
            ticks_to_cross=1, cross_span_sec=37.0, confirm_ticks=2, window_ticks=20,
        ),
        low_threshold=0.7,
        high_threshold=0.9,
        **COMMON,
    )
    _assert_mapped(insight, severity="nominal")


# orion-mind builds its trigger inline (services/orion-mind/app/uncertainty_metacog.py);
# its gate fires on any of three conditions. Each must map to a real event.
@pytest.mark.parametrize(
    "unc,detail",
    [
        ({"unstable_span_count": 1, "mean_top1_margin": 14.0, "low_logprob_token_count": 0, "token_count_observed": 97},
         "unstable_span"),
        ({"unstable_span_count": 0, "mean_top1_margin": 0.3, "low_logprob_token_count": 0, "token_count_observed": 97},
         "low_mean_margin"),
        ({"unstable_span_count": 0, "mean_top1_margin": 5.0, "low_logprob_token_count": 30, "token_count_observed": 100},
         "high_low_logprob_ratio"),
    ],
)
def test_llm_surface_instability_every_mind_gate_condition(unc, detail):
    up = {"llm_uncertainty": {"available": True, **unc}, "phase": "semantic_synthesis", "instability_detail": detail}
    m = map_trigger("llm_surface_instability", "language_surface_unstable", up)
    assert not m.density_rationale.startswith("no_evidence")
    assert m.magnitude > 0
    assert f"fired as {detail}" in m.evidence


def test_self_signal_episode_gate():
    """Open maps to the band's severity (high -> degraded, unusual ->
    critical); close maps to nominal with the episode's return."""
    from orion.metacog.self_signal_episode import EpisodeEvent, SignalObservation, step_signal

    g = _gate("self_signal_episode_gate")
    t0 = 1_791_400_000.0
    ep, events = None, []
    for i in range(12):
        pct, band = (0.995, "unusual") if i == 5 else (0.95, "high")
        obs = SignalObservation(
            signal_id="node:substrate.biometrics", kind="hot", at=t0 + 30 * i, reason="r",
            label="biometrics prediction error", value=0.2 + i / 100, percentile=pct, band=band,
            observed_at=t0 + 30 * i - 3, p50_7d=0.02, p90_7d=0.07,
        )
        ep, ev = step_signal(ep, obs)
        if ev is not None:
            events.append(ev)
    assert [e.phase for e in events] == ["open"]
    t = g.build_self_signal_episode_trigger(events[0], **COMMON)
    _assert_mapped(t, severity="critical")
    calm = SignalObservation(
        signal_id="node:substrate.biometrics", kind="calm", at=t0 + 2000, reason="r",
        label="biometrics prediction error", value=0.01, percentile=0.2, band="quiet",
    )
    close = EpisodeEvent("close", ep, calm, "calm", t0 + 2000)
    m = _assert_mapped(g.build_self_signal_episode_trigger(close, **COMMON), severity="nominal")
    assert "settled (calm)" in m.evidence[0]
