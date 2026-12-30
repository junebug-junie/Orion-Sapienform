import pytest


@pytest.fixture(autouse=True)
def _no_live_marks(monkeypatch):
    """The marks behind a title are a read of the live database. A test that needs one gives its own."""
    def refuse(_turns):
        raise AssertionError("this test would read the live database: give it its own marks")

    monkeypatch.setattr("orion.dig.wiki.turn_marks", refuse)
