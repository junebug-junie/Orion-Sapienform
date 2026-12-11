"""A deploy refuses to recreate a service until its limited role exists and the DSN has a password.

The migration gate does not see scripts/sql role files. This check runs before compose.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from orion.postgres.dsn import require_role  # noqa: E402
from orion.postgres.role_ready import (  # noqa: E402
    ledger_verdict,
    password_verdict,
    role_present_verdict,
    role_sql_files,
    unknown_verdict,
)

ENTRY = {
    "current_role": "orion_gpu_pool",
    "role": "orion_gpu_pool",
    "dsn_env_keys": ["GPU_POOL_PG_DSN", "POSTGRES_URI"],
}


def test_a_service_without_a_role_file_is_not_checked(tmp_path: Path) -> None:
    verdict = password_verdict("orion-hub", {"current_role": "postgres"}, [], None)
    assert verdict is not None
    assert verdict.code == 0
    assert "nothing to check" in verdict.line
    assert role_sql_files(tmp_path, "orion_gpu_pool") == []


def test_an_empty_password_refuses_and_does_not_repeat_the_url(tmp_path: Path) -> None:
    sql = tmp_path / "scripts" / "sql"
    sql.mkdir(parents=True)
    path = sql / "2026-12-11_create_role_orion_gpu_pool.sql"
    path.write_text("-- role\n", encoding="utf-8")
    files = role_sql_files(tmp_path, "orion_gpu_pool")
    blank = password_verdict("orion-gpu-pool", ENTRY, files, "GPU_POOL_PG_DSN=\n")
    assert blank is not None and blank.code == 1
    assert "GPU_POOL_PG_DSN" in blank.line
    assert "no password" in blank.line or "is empty" in blank.line
    assert "postgresql://orion_gpu_pool:@" not in blank.line
    assert "<password>" in blank.line
    assert "stays up" in blank.line
    empty_pw = password_verdict(
        "orion-gpu-pool", ENTRY, files,
        "GPU_POOL_PG_DSN=postgresql://orion_gpu_pool:@orion-athena-sql-db:5432/conjourney\n",
    )
    assert empty_pw is not None and empty_pw.code == 1
    assert "postgresql://orion_gpu_pool:@" not in empty_pw.line
    assert "secret" not in empty_pw.line
    ready = password_verdict(
        "orion-gpu-pool", ENTRY, files,
        'GPU_POOL_PG_DSN="postgresql://orion_gpu_pool:secret@orion-athena-sql-db:5432/conjourney"\n',
    )
    assert ready is None


def test_a_missing_role_refuses_and_a_present_role_passes(tmp_path: Path) -> None:
    sql = tmp_path / "scripts" / "sql"
    sql.mkdir(parents=True)
    (sql / "2026-12-11_create_role_orion_gpu_pool.sql").write_text("-- role\n", encoding="utf-8")
    files = role_sql_files(tmp_path, "orion_gpu_pool")
    missing = role_present_verdict("orion-gpu-pool", "orion_gpu_pool", files, False)
    assert missing.code == 1
    assert "not in pg_roles" in missing.line
    assert "2026-12-11_create_role_orion_gpu_pool.sql" in missing.line
    assert "secret" not in missing.line
    present = role_present_verdict("orion-gpu-pool", "orion_gpu_pool", files, True)
    assert present.code == 0
    unknown = unknown_verdict("orion-gpu-pool", "could not connect")
    assert unknown.code == 2
    assert "UNKNOWN" in unknown.line
    assert "could not connect" in unknown.line


def test_a_checkpoint_ledger_off_the_pin_refuses_before_compose() -> None:
    match = ledger_verdict("orion-gpu-pool", present=True, version=9, latest=9)
    assert match is not None and match.code == 0
    ahead = ledger_verdict("orion-durable-runs", present=True, version=10, latest=9)
    assert ahead is not None and ahead.code == 1
    assert "ahead" in ahead.line
    assert "stays up" in ahead.line
    behind = ledger_verdict("orion-gpu-pool", present=True, version=8, latest=9)
    assert behind is not None and behind.code == 1 and "behind" in behind.line
    assert ledger_verdict("orion-prediction", present=True, version=1, latest=9) is None


def test_a_superuser_login_is_refused() -> None:
    require_role("orion_gpu_pool", "orion_gpu_pool")
    try:
        require_role("postgres", "orion_gpu_pool")
    except RuntimeError as exc:
        assert "postgres" in str(exc)
        assert "orion_gpu_pool" in str(exc)
        assert "postgresql://" not in str(exc)
    else:
        raise AssertionError("superuser login was accepted")
