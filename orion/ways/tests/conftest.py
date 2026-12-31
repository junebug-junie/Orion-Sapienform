import os

import pytest


@pytest.fixture(autouse=True)
def _no_live_marks(monkeypatch):
    """The marks behind a title are a read of the live database. A test that needs one gives its own."""
    def refuse(_turns):
        raise AssertionError("this test would read the live database: give it its own marks")

    monkeypatch.setattr("orion.dig.wiki.turn_marks", refuse)


@pytest.fixture(autouse=True)
def _no_primary_checkout(monkeypatch):
    """Without ORION_DIG_NOW_ROOT the personal-terms list comes from the live checkout, which CI does not have."""
    from orion.dig import wiki

    real = wiki._now_root

    def own_root(environ=None):
        env = os.environ if environ is None else environ
        assert env.get("ORION_DIG_NOW_ROOT"), "this test would read the live checkout: set ORION_DIG_NOW_ROOT"
        return real(environ)

    monkeypatch.setattr(wiki, "_now_root", own_root)
