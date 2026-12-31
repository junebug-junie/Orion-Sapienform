import pytest


@pytest.fixture(autouse=True)
def _own_wiki(tmp_path, monkeypatch):
    """The letter reads Orion's wiki folder (orion/orion_day/ways_day.py). A test gets an empty one, never the live one."""
    home = tmp_path / "dig-home"
    (home / "wiki").mkdir(parents=True)
    monkeypatch.setenv("ORION_DIG_HOME", str(home))
