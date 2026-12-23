"""Most of these tests start at the held-out run. The rule that tuning comes first is switched off for them, and so
are the events from the tuning stories. Both are tested for real by the ones marked ``tuning_first`` and by
``evals/story_page_browser.py``."""

import pytest

from orion.memory.events import runner, store


def pytest_configure(config):
    config.addinivalue_line("markers", "tuning_first: keep the rule that the tuning stories are run before the held-out ones")


@pytest.fixture(autouse=True)
def tuned_already(request, monkeypatch):
    if request.node.get_closest_marker("tuning_first") is None:
        monkeypatch.setattr(store, "clean_tuning_run", lambda ledger, sha: "switched off")
        monkeypatch.setattr(runner, "other_stories", lambda inputs, gold, tuning_run: [])
        real = runner.same_server
        monkeypatch.setattr(runner, "same_server", lambda gold, run_id, seat: run_id == "switched off" or real(gold, run_id, seat))
