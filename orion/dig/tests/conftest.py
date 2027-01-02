"""Want-write tests must not call live Hub for a with-you ask. Each test that cares replaces the Hub."""
from __future__ import annotations

import pytest

from orion.dig import wants as W


class _NoWaitingAsk:
    def get(self, url: str):
        return 200, {"ask": None, "enabled": True}


@pytest.fixture(autouse=True)
def _isolate_with_you_hub(monkeypatch):
    monkeypatch.setattr(W, "_with_you_hub", _NoWaitingAsk())
