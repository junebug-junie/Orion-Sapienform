"""Ensure orion-harness-governor ``app`` resolves to this service during tests."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_GOVERNOR_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _GOVERNOR_ROOT.parents[1]


def _ensure_governor_paths() -> None:
    for key in list(sys.modules):
        if key == "app" or key.startswith("app."):
            del sys.modules[key]
    for p in (str(_REPO_ROOT), str(_GOVERNOR_ROOT)):
        try:
            sys.path.remove(p)
        except ValueError:
            pass
    sys.path.insert(0, str(_REPO_ROOT))
    sys.path.insert(0, str(_GOVERNOR_ROOT))


_ensure_governor_paths()


@pytest.fixture(autouse=True)
def _governor_service_isolation() -> None:
    _ensure_governor_paths()
    yield


@pytest.fixture(autouse=True)
def _turn_end_review_state_in_tmp(tmp_path, monkeypatch):
    """The listener writes turn-end review records and registers turns; never into the live /mnt/orion-fcc."""
    from orion.fcc import feeling_hook, interject, turn_end_review_hook

    monkeypatch.setattr(feeling_hook, "DEFAULT_ROOT", tmp_path / "feelings")
    monkeypatch.setattr(interject, "DEFAULT_STATE_DIR", tmp_path / "interject_state")
    monkeypatch.setattr(turn_end_review_hook, "DEFAULT_STATE_DIR", tmp_path / "turn_end_review_state")
    monkeypatch.setattr(turn_end_review_hook, "git_dirty_paths", lambda cwd: ["already-dirty.py"])
    yield
