"""Static repo gates for D1 closeout:
- Issue #5308: no test suite falls back to the live Postgres superuser DSN on port 55432/conjourney.
- Issue #5409: smoke_notify scripts route through safe_docker_build.sh, never raw docker compose up.
- Live container env audit: hub-retro-gateway, orion-mind, and orion-spark-concept-induction keep
  retired or leftover superuser DSN keys overridden/blanked in compose.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Matches any superuser URL pointing at the live host-mapped Postgres port (55432/conjourney)
# or the container-internal live Postgres host (orion-athena-sql-db:5432/conjourney).
LIVE_SUPERUSER_DSN_RE = re.compile(
    r"postgres(?:ql)?(?:\+\w+)?://postgres:[^@\s\"']*@(?:[^/\s\"']*55432|orion-athena-sql-db:5432)/conjourney"
)

# Narrow allowlist: pure string/env-parsing tests with zero DB drivers that never open a connection.
ALLOWLIST = frozenset({
    "services/orion-hub/tests/test_postgres_env_resolution.py",
    "tests/scripts/test_safe_docker_build_env_file_wins.py",
    "tests/scripts/test_sync_local_env_from_example.py",
})


def test_no_test_file_hardcodes_live_postgres_superuser_dsn() -> None:
    listed = subprocess.run(
        ["git", "ls-files", "*test_*.py", "*_test.py", "*conftest.py"],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    )
    hits: list[str] = []
    for rel in sorted(listed.stdout.splitlines()):
        if not rel or rel in ALLOWLIST:
            continue
        lines = (REPO / rel).read_text(encoding="utf-8", errors="replace").splitlines()
        code = "\n".join(line for line in lines if not line.lstrip().startswith("#"))
        if LIVE_SUPERUSER_DSN_RE.search(code):
            hits.append(rel)
    assert hits == [], (
        "Tests must not hardcode the live superuser Postgres DSN (issue #5308); "
        f"require a test-only env var and skip when unset: {hits}"
    )


def test_smoke_notify_scripts_use_safe_docker_build_not_raw_compose_up() -> None:
    """Issue #5409: smoke scripts must not bypass safe_docker_build.sh (role + migration gates)."""
    raw_compose_up = re.compile(r"\bdocker\s+compose\b[^\n]*\bup\b")
    for rel in ("scripts/smoke_notify.sh", "scripts/smoke_notify_prefs.sh"):
        text = (REPO / rel).read_text(encoding="utf-8")
        assert not raw_compose_up.search(text), f"{rel} still calls raw docker compose up"
        assert "scripts/safe_docker_build.sh" in text, f"{rel} does not route through safe_docker_build.sh"


def test_compose_blocks_leaked_superuser_dsn_keys_on_audited_services() -> None:
    hub = (REPO / "services/orion-hub/docker-compose.yml").read_text(encoding="utf-8")
    retro_block = hub.split("hub-retro-gateway:", 1)[1].split("hub-app:", 1)[0]
    for key in (
        "RECALL_PG_DSN",
        "POSTGRES_URI",
        "DATABASE_URL",
        "SUBSTRATE_FELT_STATE_DATABASE_URL",
        "GRAMMAR_ATLAS_POSTGRES_URI",
        "SUBSTRATE_CONTROL_PLANE_POSTGRES_URL",
        "SUBSTRATE_POLICY_POSTGRES_URL",
    ):
        assert f"{key}=${{HUB_PG_DSN:?" in retro_block, f"hub-retro-gateway missing {key} override"

    mind = (REPO / "services/orion-mind/docker-compose.yml").read_text(encoding="utf-8")
    assert 'RECALL_TRANSPORT_PG_DSN: ""' in mind

    spark = (REPO / "services/orion-spark-concept-induction/docker-compose.yml").read_text(encoding="utf-8")
    assert "- CONCEPT_CHAT_PG_DSN=" in spark
