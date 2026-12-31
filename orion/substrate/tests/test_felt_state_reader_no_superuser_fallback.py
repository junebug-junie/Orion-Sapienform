"""Issue #5601: felt_state_reader must not fall back to a built-in postgres superuser DSN."""
from __future__ import annotations

import logging
import pytest

from orion.self_state.reader import READ_ERROR_OTHER, SELF_DEFINITION_CTX_KEY
from orion.substrate import felt_state_reader as mod


def test_no_default_superuser_dsn_and_missing_env_raises(monkeypatch) -> None:
    monkeypatch.delenv("SUBSTRATE_FELT_STATE_DATABASE_URL", raising=False)
    monkeypatch.delenv("ENDOGENOUS_RUNTIME_SQL_DATABASE_URL", raising=False)

    assert not hasattr(mod, "_DEFAULT_DATABASE_URL")
    with pytest.raises(RuntimeError, match="SUBSTRATE_FELT_STATE_DATABASE_URL"):
        mod._database_url()
    with pytest.raises(RuntimeError, match="SUBSTRATE_FELT_STATE_DATABASE_URL"):
        mod.substrate_felt_state_database_url()

    monkeypatch.setenv("ENDOGENOUS_RUNTIME_SQL_DATABASE_URL", "postgresql://role:pw@host/db")
    assert mod._database_url() == "postgresql://role:pw@host/db"

    monkeypatch.setenv("SUBSTRATE_FELT_STATE_DATABASE_URL", "postgresql://primary:pw@host/db")
    assert mod._database_url() == "postgresql://primary:pw@host/db"


def test_enabled_reader_rejects_blank_url_but_disabled_reader_allows_it(monkeypatch) -> None:
    monkeypatch.delenv("SUBSTRATE_FELT_STATE_DATABASE_URL", raising=False)
    monkeypatch.delenv("ENDOGENOUS_RUNTIME_SQL_DATABASE_URL", raising=False)

    with pytest.raises(RuntimeError, match="SUBSTRATE_FELT_STATE_DATABASE_URL"):
        mod.SubstrateFeltStateReader(enabled=True, database_url="   ", max_age_sec=60)

    disabled = mod.SubstrateFeltStateReader(enabled=False, database_url="", max_age_sec=60)
    assert disabled._engine is None


def test_hydrate_felt_state_ctx_logs_warning_and_marks_lanes_when_dsn_missing(monkeypatch, caplog) -> None:
    monkeypatch.delenv("SUBSTRATE_FELT_STATE_DATABASE_URL", raising=False)
    monkeypatch.delenv("ENDOGENOUS_RUNTIME_SQL_DATABASE_URL", raising=False)
    monkeypatch.setenv("ENABLE_SUBSTRATE_FELT_STATE_CTX", "true")
    monkeypatch.setattr(mod, "_READER", None)

    ctx: dict = {}
    with caplog.at_level(logging.WARNING, logger="orion.substrate.felt_state_reader"):
        mod.hydrate_felt_state_ctx(ctx)

    assert "hydrate_felt_state_ctx unavailable" in caplog.text
    assert ctx[mod.LIVED_ANSWERS_READ_FAILED_KEY] is True
    assert ctx[mod.LIVED_ANSWERS_READ_ERROR_KEY] == "RuntimeError"
    assert ctx[SELF_DEFINITION_CTX_KEY]["status"] == "read_failed"
    assert ctx[SELF_DEFINITION_CTX_KEY]["read_error"] == READ_ERROR_OTHER
    for lane in mod._LANES:
        if lane.stale_ctx_key:
            assert ctx[lane.stale_ctx_key] == {"read_failed": True, "reason": "no_dsn"}

    from orion.personality.voice_mirror import voice_note_status

    assert voice_note_status(ctx, enabled=True) == "read_failed"


def test_hydrate_felt_state_ctx_runtime_error_in_hydrate_marks_error_not_no_dsn(monkeypatch) -> None:
    class _BoomReader:
        def hydrate(self, _ctx, *, lanes=None):
            raise RuntimeError("hydrate boom")

    monkeypatch.setattr(mod, "_READER", _BoomReader())
    ctx: dict = {}
    mod.hydrate_felt_state_ctx(ctx)
    for lane in mod._LANES:
        if lane.stale_ctx_key:
            assert ctx[lane.stale_ctx_key] == {"read_failed": True, "reason": "error"}


def test_hydrate_felt_state_ctx_when_disabled_does_not_require_dsn(monkeypatch) -> None:
    monkeypatch.delenv("SUBSTRATE_FELT_STATE_DATABASE_URL", raising=False)
    monkeypatch.delenv("ENDOGENOUS_RUNTIME_SQL_DATABASE_URL", raising=False)
    monkeypatch.setenv("ENABLE_SUBSTRATE_FELT_STATE_CTX", "false")
    monkeypatch.setattr(mod, "_READER", None)

    ctx: dict = {}
    mod.hydrate_felt_state_ctx(ctx)
    assert mod._READER is not None
    assert mod._READER._engine is None
    assert ctx[SELF_DEFINITION_CTX_KEY]["status"] == "read_failed"


def test_hydrate_logs_warning_and_stamps_read_failures_on_42501_and_57014(caplog) -> None:
    """PR #5634 review Q4/Q9: 42501 and 57014 inside hydrate log WARNING and stamp ctx failure markers."""
    class _PgErr(Exception):
        def __init__(self, msg: str, pgcode: str) -> None:
            super().__init__(msg)
            self.pgcode = pgcode

    reader = mod.SubstrateFeltStateReader(enabled=False, database_url="", max_age_sec=60)
    reader._enabled = True

    def fake_fetch(lane):
        if lane.ctx_key == "attention_broadcast":
            raise _PgErr("permission denied", "42501")
        if lane.ctx_key == "orion_voice_note":
            raise _PgErr("statement timeout", "57014")
        return None

    reader._fetch_lane = fake_fetch  # type: ignore[assignment]
    reader._hydrate_lived_answers = lambda _ctx: (_ for _ in ()).throw(_PgErr("denied", "42501"))  # type: ignore[assignment]

    ctx: dict = {}
    with caplog.at_level(logging.WARNING, logger="orion.substrate.felt_state_reader"):
        reader.hydrate(ctx, lanes=("attention_broadcast", "orion_voice_note", mod.LIVED_ANSWERS_CTX_KEY))

    assert "felt_state_lane_read_failed lane=attention_broadcast" in caplog.text
    assert "reason=permission_denied sqlstate=42501" in caplog.text
    assert "felt_state_lane_read_failed lane=orion_voice_note" in caplog.text
    assert "reason=timeout sqlstate=57014" in caplog.text
    assert "felt-state lived answers lane failed sqlstate=42501" in caplog.text
    assert ctx[mod.FELT_STATE_READ_FAILURES_CTX_KEY] == {
        "attention_broadcast": "permission_denied",
        "orion_voice_note": "timeout",
    }
    assert ctx["orion_voice_note_stale"] == {"read_failed": True, "reason": "timeout"}
    assert ctx[mod.LIVED_ANSWERS_READ_FAILED_KEY] is True
    assert ctx[mod.LIVED_ANSWERS_READ_ERROR_KEY] == "_PgErr"


def test_the_turn_record_says_which_live_self_state_the_turn_saw() -> None:
    """PR #5794 review, question 9: ``cockpit_turn_sighting`` (stage motor_boot) is the row that keeps it."""
    from types import SimpleNamespace

    from orion.hub.cockpit_emit import emit_motor_boot_hop, motor_boot_operational_self

    saw = {"reason": "fresh", "computed_at": "2026-12-23T05:20:00Z"}
    thought = SimpleNamespace(grounding_capsule=SimpleNamespace(provenance={"operational_self": saw}))
    hop = emit_motor_boot_hop("c1", prompt="hello", operational_self=motor_boot_operational_self(thought))["hop"]
    assert hop["summary"]["operational_self"] == hop["raw"]["operational_self"] == saw
    old_exec = SimpleNamespace(grounding_capsule=SimpleNamespace(provenance={}))
    assert motor_boot_operational_self(old_exec) == {"reason": "no_receipt"}
    assert motor_boot_operational_self(None) == motor_boot_operational_self(SimpleNamespace(grounding_capsule=None)) == {
        "reason": "no_capsule"}
    assert "operational_self" not in emit_motor_boot_hop("c2", prompt="hello")["hop"]["summary"]


def test_emit_motor_boot_hop_persists_felt_state_read_failures_when_present() -> None:
    """PR #5634 review Round 3 Q1: felt_state_read_failures reaches motor_boot hop summary/raw (cockpit_turn_sighting)."""
    from types import SimpleNamespace

    from orion.hub.cockpit_emit import emit_motor_boot_hop, motor_boot_felt_state_read_failures

    thought_fail = SimpleNamespace(
        grounding_capsule=SimpleNamespace(
            provenance={"felt_state_read_failures": {"attention_broadcast": "permission_denied"}}
        )
    )
    extracted = motor_boot_felt_state_read_failures(thought_fail)
    assert extracted == {"attention_broadcast": "permission_denied"}

    frame = emit_motor_boot_hop(
        "corr-r3-q1",
        prompt="hello",
        felt_state_read_failures=extracted,
    )
    assert frame["hop"]["summary"]["felt_state_read_failures"] == {"attention_broadcast": "permission_denied"}
    assert frame["hop"]["raw"]["felt_state_read_failures"] == {"attention_broadcast": "permission_denied"}

    thought_ok = SimpleNamespace(grounding_capsule=SimpleNamespace(provenance={}))
    assert motor_boot_felt_state_read_failures(thought_ok) is None
    frame_ok = emit_motor_boot_hop("corr-r3-q1-ok", prompt="hello", felt_state_read_failures=None)
    assert "felt_state_read_failures" not in frame_ok["hop"]["summary"]
    assert "felt_state_read_failures" not in frame_ok["hop"]["raw"]
