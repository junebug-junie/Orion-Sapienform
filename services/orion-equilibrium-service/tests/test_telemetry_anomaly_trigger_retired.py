"""The mood-arc telemetry-anomaly metacog trigger is retired (2026-12-02, #4310).

It shipped OFF from 2026-11-11 (PE suite rebuild step 5) while its producer, the
orion-field-digester anomaly scorer, kept running. The scorer then flagged 100%
of windows every day, so both were killed outright. Kill means kill: no gate
module, no settings field, no subscription, no flag left defaulting to off.
"""
from pathlib import Path

from app.settings import Settings

SVC = Path(__file__).resolve().parents[1]


def test_gate_module_is_gone():
    assert not (SVC / "app" / "telemetry_anomaly_metacog_gate.py").exists()


def test_no_settings_field_survives():
    fields = Settings.model_fields
    assert not [name for name in fields if "telemetry_anomaly" in name]
    assert "channel_field_channel_anomaly_score" not in fields


def test_service_never_subscribes_to_the_anomaly_channel():
    text = (SVC / "app" / "service.py").read_text(encoding="utf-8")
    assert "anomaly_score" not in text
    assert "anomaly_episode" not in text
