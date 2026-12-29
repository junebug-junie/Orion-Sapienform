from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RECALL_SERVICE_ROOT = ROOT / "services" / "orion-recall"
if str(RECALL_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(RECALL_SERVICE_ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


import pytest


@pytest.fixture(autouse=True)
def _reset_substrate_store_singleton():
    """app.substrate_store keeps a process-level store plus retry-backoff
    state; a failure recorded by one test must not suppress the next test's
    build (or leak a fake store into it)."""
    from app import substrate_store

    substrate_store._reset_for_tests()
    yield
    substrate_store._reset_for_tests()


@pytest.fixture(autouse=True)
def _self_ledger_dir_is_not_the_live_one(monkeypatch, tmp_path_factory):
    """Issue #4546: recall reads the live self ledgers in production. A test that
    forgets to set the directory must not read those files."""
    from app.settings import settings

    missing = tmp_path_factory.mktemp("no-self-ledgers") / "absent"
    monkeypatch.setattr(settings, "RECALL_SELF_LEDGER_DIR", str(missing))
