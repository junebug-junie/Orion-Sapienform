from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services/orion-substrate-runtime"))

import app.receipt_pruner as pruner
from app.receipt_pruner import (
    SAFE_PRUNE_DELETE_SQL_FRAGMENT,
    maybe_run_emergency_prune,
    refresh_pressure_cache,
)


@dataclass
class _PrunerSettings:
    receipt_critical_table_gb: float = 20.0
    receipt_max_table_gb: float = 25.0
    receipt_prune_interval_sec: float = 300.0
    receipt_prune_batch_size: int = 10000
    receipt_retention_success_minutes: int = 30
    receipt_retention_error_hours: int = 6
    receipt_postgres_data_path: str = "/nonexistent"
    receipt_disk_critical_pct: float = 85.0
    receipt_warn_table_gb: float = 15.0


def test_safe_prune_sql_requires_expires_and_applied_or_error():
    assert "expires_at < now()" in SAFE_PRUNE_DELETE_SQL_FRAGMENT
    assert "substrate_field_applied_deltas" in SAFE_PRUNE_DELETE_SQL_FRAGMENT


def test_emergency_success_delete_requires_applied_deltas_guard():
    engine = MagicMock()
    conn = MagicMock()
    engine.begin.return_value.__enter__.return_value = conn
    pruner.run_emergency_prune(engine, _PrunerSettings())
    calls = [str(c.args[0]) for c in conn.execute.call_args_list]
    success_sql = calls[0]
    debug_sql = calls[1]
    assert "receipt_kind = 'success'" in success_sql
    assert "substrate_field_applied_deltas" in success_sql
    assert "NOT EXISTS" in success_sql
    assert "receipt_kind = 'debug_sample'" in debug_sql
    assert "substrate_field_applied_deltas" in debug_sql


def test_maybe_run_emergency_prune_respects_cooldown():
    pruner._last_emergency_prune_monotonic = float("-inf")
    settings = _PrunerSettings(receipt_critical_table_gb=0.001)
    engine = MagicMock()

    with patch("app.receipt_pruner.table_size_gb", return_value=100.0):
        with patch("app.receipt_pruner.run_emergency_prune") as mock_emergency:
            assert maybe_run_emergency_prune(engine, settings) is True
            assert mock_emergency.call_count == 1
            assert maybe_run_emergency_prune(engine, settings) is False
            assert mock_emergency.call_count == 1


def test_refresh_pressure_cache_updates_cached_state():
    settings = _PrunerSettings(receipt_critical_table_gb=100.0)
    engine = MagicMock()

    with patch("app.receipt_pruner.table_size_gb", return_value=50.0):
        refresh_pressure_cache(engine, settings)
        disk_critical, table_critical = pruner.get_cached_pressure_state()
        assert disk_critical is False
        assert table_critical is False


def test_safe_prune_deletes_in_batches_and_never_asks_for_a_vacuum():
    """Only the table's owner may VACUUM it. The service is not, so each attempt was skipped by Postgres."""
    engine = MagicMock()
    conn = engine.begin.return_value.__enter__.return_value
    conn.execute.side_effect = [MagicMock(rowcount=10), MagicMock(rowcount=4)]
    assert pruner.run_safe_prune(engine, batch_size=10) == 14
    assert conn.execute.call_count == 2
    engine.connect.assert_not_called()


def test_an_emergency_prune_may_run_right_after_the_host_starts():
    """The clock counts from host boot, so a start value of 0 read as "one ran at boot"."""
    src = Path(pruner.__file__).read_text()
    assert '_last_emergency_prune_monotonic = float("-inf")' in src
    pruner._last_emergency_prune_monotonic = float("-inf")
    with patch("app.receipt_pruner.table_size_gb", return_value=100.0), patch("app.receipt_pruner.run_emergency_prune"), \
            patch("app.receipt_pruner.time.monotonic", return_value=40.0):
        assert maybe_run_emergency_prune(MagicMock(), _PrunerSettings(receipt_critical_table_gb=0.001)) is True
