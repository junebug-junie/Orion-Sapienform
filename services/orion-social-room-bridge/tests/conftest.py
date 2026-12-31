from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _the_door_is_open(monkeypatch):
    """These tests are about a bridge that answers. Without this key the door is shut (test_answering.py has that test)."""
    monkeypatch.setenv("SOCIAL_BRIDGE_ENABLED", "true")
