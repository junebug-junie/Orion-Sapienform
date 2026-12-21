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
