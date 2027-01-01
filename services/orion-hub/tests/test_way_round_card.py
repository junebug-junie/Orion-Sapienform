"""``GET /api/way-round`` (scripts/way_round_routes.py): off, on, and what it says when a read fails. Every sentence is invented."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.settings import Settings
from orion.way_round import trips as T
from scripts import way_round_routes as R

HUB = Path(__file__).resolve().parents[1]
SWITCHES = sorted(n for n in Settings.model_fields if n.startswith("WAY_ROUND_"))
BET = {"run_id": "r1", "prior_ids": ["tea"], "why": "Tea cools <img src=x>", "expected_op": ">", "expected_a": 5, "expected_b": None, "observed": 3,
       "settled_at": datetime.now(timezone.utc).isoformat()}


class Pool:
    def __init__(self, down=(), **tables):
        self.tables, self.down, self.asked, self.readonly = tables, down, [], []

    def acquire(self):
        return self

    def transaction(self, *, readonly=False):
        self.readonly.append(readonly)
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def fetch(self, sql):
        self.asked.append(sql)
        if any(f"FROM {name}" in sql for name in self.down):
            raise RuntimeError("no such table")
        return [{"row": json.dumps(r)} for name, rows in self.tables.items() if f"FROM {name}" in sql for r in rows]


@pytest.fixture
def ask(monkeypatch):
    import scripts.settings as held

    def _ask(pool, *on):
        class Switches(Settings):
            pass

        settings = Switches.model_construct(**{n: n in on for n in SWITCHES})
        monkeypatch.setattr(held, "settings", settings)
        app = FastAPI()
        app.state.memory_pg_pool = pool
        app.include_router(R.router)
        return TestClient(app).get("/api/way-round")

    return _ask


def test_off_reads_nothing_and_says_only_that_it_is_off(ask):
    pool = Pool(curiosity_finding_bet=[BET])
    assert ask(pool).json() == {"ok": True, "enabled": False} and pool.asked == []


@pytest.mark.parametrize("switch", SWITCHES)
def test_any_switch_of_the_way_round_turns_it_on(ask, switch):
    assert ask(Pool(), switch).json() == {"ok": True, "enabled": True, "trips": [], "unread": [],
                                          "status": "Nothing has come back in the last 30 days, so nothing has gone round yet."}


def test_every_switch_ships_off():
    assert len(SWITCHES) >= 5 and all(Settings.model_fields[n].default is False for n in SWITCHES)
    example = (HUB / ".env_example").read_text()
    assert all(re.search(rf"^{n}=false$", example, re.M) for n in SWITCHES)


def test_the_card_has_the_words_that_dig_round_has(ask):
    pool = Pool(curiosity_finding_bet=[BET], worldview_last_words=[{"node_key": "prior:tea", "words": "Tea cools fast."}])
    body = ask(pool, SWITCHES[0]).json()
    told, total = T.trips({"bets": [BET]}, now=datetime.now(timezone.utc))
    assert {k: body[k] for k in ("status", "trips", "unread")} == T.page(told, total, {"beliefs": [{"node_key": "prior:tea", "words": "Tea cools fast."}]}, set())
    assert all(pool.readonly) and len(pool.readonly) == len(pool.asked)
    assert not any("orion_scope" in s or re.search(r"\b(insert|update|delete)\b", s, re.I) for s in pool.asked)


def test_a_part_that_fails_is_named_and_no_page_at_all_is_an_error(ask, caplog):
    body = ask(Pool(down=("mind_answer",), curiosity_finding_bet=[BET]), SWITCHES[0]).json()
    assert body["unread"] == ["answers", "asked_acts"] and "Nothing has gone" not in body["status"]
    gone = ask(Pool(down=("mind_answer", "mind_expectation", "curiosity_finding_bet", "reading_resonance")), SWITCHES[0])
    assert gone.status_code == 503 and ask(None, SWITCHES[0]).status_code == 503
    assert "way_round_card_unread" in caplog.text and "Tea cools" not in caplog.text


def test_it_can_only_be_read_and_main_has_it():
    assert {m for r in R.router.routes for m in r.methods} == {"GET"}
    assert "app.include_router(way_round_router)" in (HUB / "scripts" / "main.py").read_text()


def test_the_script_never_puts_words_in_as_html():
    js = (HUB / "static" / "js" / "way-round.js").read_text()
    assert ".innerHTML" not in js and "insertAdjacentHTML" not in js and "method:" not in js
