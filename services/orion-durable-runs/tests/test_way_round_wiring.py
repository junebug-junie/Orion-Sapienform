"""The way round, 6a and 6b, without a database: both switches ship off, off reads nothing, and the catch-up says the words too."""
from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_experience_now import SERVICE_ROOT, T0, MemDB, routes  # noqa: E402, F401
from temporal_self_world import World  # noqa: E402

KEYS = ("WAY_ROUND_WORDS_ENABLED", "WAY_ROUND_SEATS_ENABLED")


def test_both_switches_ship_off_everywhere():
    from app.settings import Settings

    for key in KEYS:
        assert Settings.model_fields[key.lower()].default is False
        assert f"\n{key}=false\n" in (SERVICE_ROOT / ".env_example").read_text()
        assert f"- {key}=${{{key}:-false}}" in (SERVICE_ROOT / "docker-compose.yml").read_text()


def test_off_nothing_of_it_is_reached_and_the_body_is_the_old_one(routes, monkeypatch):  # noqa: F811
    import app.temporal_self_store as store_mod

    main, client = routes
    db = MemDB(World(T0))
    monkeypatch.setattr(store_mod, "ExperienceStore", lambda _pool: db)
    monkeypatch.setattr(main, "_way_round", lambda **_: pytest.fail("read while off"))
    plain = client.get("/temporal-self/now", params={"organ": "prime"})
    asked = client.get("/temporal-self/now", params={"organ": "prime", "about": ["want:want_aaaaaaaaaaaa"]})
    assert plain.status_code == asked.status_code == 200
    assert set(plain.json()) == set(asked.json()) and all("about_seats" not in r for r in db.shown_rows.values())
    monkeypatch.setattr(main._settings, "way_round_seats_enabled", True)
    assert client.get("/temporal-self/now", params={"organ": "prime"}).status_code == 200, "on, but this caller did not ask"


def test_the_catch_up_says_the_words(routes, monkeypatch):  # noqa: F811
    import app.temporal_self_store as store_mod

    main, client = routes
    at = T0 - timedelta(hours=1)
    row = {"event_id": "curiosity_run:aaaaaaaaaaaa", "source_kind": "curiosity_run", "occurred_at": at, "ingested_at": at, "source_ref": "aaaaaaaaaaaa",
           "label": "", "verdict": None, "payload": {"n_tested": 1, "n_moved": 1, "n_formed": 0}, "n_moved": 1, "n_formed": 0, "closed": False,
           "pr_number": None, "round_index": None, "reached": None, "no_daily_limit": None, "related_refs": []}

    class DB(MemDB):
        async def catchup_floor(self, as_of):
            return at - timedelta(days=1)

        async def catchup_rows(self, **_):
            return [row], None

        async def by_id(self, ids, own_kinds):
            return [row]

        async def catchup_gaps(self, *_, **__):
            return {}

    class Words:
        async def words(self, reader, rows):
            assert reader == "prime_catchup"
            return {r["event_id"]: "it reported (evidence stored): The pump hums." for r in rows}

    monkeypatch.setattr(store_mod, "ExperienceStore", lambda _pool: DB(World(T0)))
    monkeypatch.setattr(main, "_way_round", lambda **_: Words())
    [old] = client.get("/temporal-self/catch-up").json()["episodes"]
    monkeypatch.setattr(main._settings, "way_round_words_enabled", True)
    [new] = client.get("/temporal-self/catch-up").json()["episodes"]
    assert new["text"] == old["text"] + ". it reported (evidence stored): The pump hums."

