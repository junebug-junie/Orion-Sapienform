from __future__ import annotations

import sys
from pathlib import Path

import pytest

# CI and local: make `import app...` work when pytest is run from this service dir.
_ROOT = Path(__file__).resolve().parents[1]
_REPO = Path(__file__).resolve().parents[3]
for _path in (_REPO, _ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


@pytest.fixture(autouse=True)
def _isolate_body_state_paths(tmp_path, monkeypatch):
    """Keep listen/tests off the operator's ~/.orion and off the live bus."""

    monkeypatch.setenv("ORION_BODY_OUTBOX", str(tmp_path / "outbox.jsonl"))
    monkeypatch.setenv("ORION_BODY_DEDUPE", str(tmp_path / "dedupe.json"))
    monkeypatch.setenv("ORION_BODY_STATE_MIRROR", str(tmp_path / "state.json"))
    monkeypatch.setenv("ORION_BUS_URL", "")
    monkeypatch.setenv("ORION_BODY_PUBLISH", "0")
