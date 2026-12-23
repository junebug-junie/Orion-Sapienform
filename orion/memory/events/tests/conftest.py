"""Most of these tests start at the held-out run. The rule that tuning comes first is switched off for them, and
tested for real by the ones marked ``tuning_first`` and by ``evals/story_page_browser.py``. Juniper's open choices are
taken as answered, so that a test does not change when she answers one."""

import pytest

from orion.memory.events import store


def pytest_configure(config):
    config.addinivalue_line("markers", "tuning_first: keep the rule that the tuning stories are run before the held-out ones")


@pytest.fixture(autouse=True)
def choices_answered(monkeypatch):
    monkeypatch.setattr(store, "OPEN_CHOICES", {step: () for step in store.OPEN_CHOICES})


@pytest.fixture(autouse=True)
def tuned_already(request, monkeypatch):
    if request.node.get_closest_marker("tuning_first") is None:
        monkeypatch.setattr(store, "tuned_cleanly", lambda ledger, sha: True)
