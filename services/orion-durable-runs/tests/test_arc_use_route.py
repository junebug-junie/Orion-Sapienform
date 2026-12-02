"""Integration patch 7d: POST /temporal-self/arcs/use on durable-runs, no database.

A chat stance decision's shown arcs and gated arc cites become one closed experience_shown row (the events behind
the shown arcs, advances_cursor false) and experience_use rows for the events behind the cited arcs. An in-memory
store with the same contract as ExperienceStore.arc_evidence / record_arc_use.

Spec: docs/superpowers/specs/2026-11-25-chat-stance-cites-into-experience-use-design.md.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT)]

T0 = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
A1, A2, A3 = "a" * 16, "b" * 16, "c" * 16


class ArcDB:
    def __init__(self) -> None:
        self.arcs = {A1: [f"chat_history_log:{i}" for i in range(15)],
                     A2: ["dream_cycle:d1", "chat_history_log:0"],
                     A3: ["physiology:cpu:keepalive:1", "substrate_attention_broadcast_log:7"]}
        self.events = {f"chat_history_log:{i}": (f"chat_turn:{i}", T0 + timedelta(minutes=i)) for i in range(15)}
        self.events["dream_cycle:d1"] = ("dream_cycle:d1", T0 + timedelta(hours=3))
        self.shown_rows: dict[str, dict] = {}
        self.use_rows: dict[str, dict] = {}

    async def arc_evidence(self, arc_ids):
        arcs = {a: self.arcs[a] for a in arc_ids if a in self.arcs}
        refs = {r for rs in arcs.values() for r in rs}
        return arcs, {r: v for r, v in self.events.items() if r in refs}

    async def record_arc_use(self, *, shown_id, reader_organ, reader_run_ref, event_ids, shown_at, decide):
        self.shown_rows.setdefault(shown_id, {"shown_id": shown_id, "reader_organ": reader_organ,
                                              "reader_run_ref": reader_run_ref, "event_ids": list(event_ids),
                                              "since": shown_at, "shown_at": shown_at, "advances_cursor": False,
                                              "closed_at": None})
        row = self.shown_rows[shown_id]
        result = decide(dict(row), [u["event_id"] for u in self.use_rows.values() if u["shown_id"] == shown_id])
        for u in result.uses:
            self.use_rows.setdefault(u.use_id, u.model_dump())
        if row["closed_at"] is None:
            row["closed_at"] = shown_at
        return result


@pytest.fixture
def routes(monkeypatch):
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/unused")
    from fastapi.testclient import TestClient

    from app import main
    import app.temporal_self_store as store_mod

    db = ArcDB()
    monkeypatch.setattr(main, "_checkpointer_cm", object())
    monkeypatch.setattr(store_mod, "ExperienceStore", lambda _pool: db)
    return main, TestClient(main.app), db


def _post(client, **kw):
    body = {"turn_workflow": "chat", "reader_run_ref": "thought_decision:corr-1", "shown_arc_ids": [A1, A2, A3],
            "cited_arc_ids": [A1, A2]} | kw
    return client.post("/temporal-self/arcs/use", json=body)


def test_one_closed_shown_row_and_uses_behind_the_cited_arcs_only(routes):
    _main, client, db = routes
    r = _post(client, cited_arc_ids=[f"arc:{A2}", A3])
    assert r.status_code == 200, r.text
    body = r.json()
    (row,) = db.shown_rows.values()
    assert row["reader_organ"] == "chat" and row["reader_run_ref"] == "thought_decision:corr-1"
    assert row["advances_cursor"] is False and row["closed_at"] is not None
    assert set(row["event_ids"]) == {f"chat_turn:{i}" for i in range(15)} | {"dream_cycle:d1"}
    # A2's newest first (dream), then its chat row; A3 names no experience.
    assert [u["event_id"] for u in body["uses"]] == ["dream_cycle:d1", "chat_turn:0"]
    assert {u["citing_ref"] for u in body["uses"]} == {f"thought_decision:corr-1|arc:{A2}"}
    assert body["arcs_without_events"] == [A3] and body["shown_events"] == 16
    assert {u["citing_organ"] for u in db.use_rows.values()} == {"chat"}


def test_expansion_stops_at_twelve_round_robin_and_over_cap_is_counted(routes):
    _main, client, db = routes
    body = _post(client).json()
    ids = [u["event_id"] for u in body["uses"]]
    assert len(ids) == 12 and len(body["rejected_over_cap"]) == 4
    assert ids[:3] == ["chat_turn:14", "dream_cycle:d1", "chat_turn:13"]  # A1 newest, A2 newest, A1 next


def test_a_decision_that_cites_nothing_still_writes_a_closed_read(routes):
    _main, client, db = routes
    body = _post(client, cited_arc_ids=[]).json()
    assert body["uses"] == [] and len(db.shown_rows) == 1
    assert next(iter(db.shown_rows.values()))["closed_at"] is not None and db.use_rows == {}


def test_a_retry_of_the_same_decision_is_idempotent(routes):
    _main, client, db = routes
    first = _post(client).json()
    second = _post(client).json()
    assert len(db.shown_rows) == 1 and len(db.use_rows) == 12
    assert first["shown_id"] == second["shown_id"] and second["uses"] == []


def test_refusals_and_the_flag(routes, monkeypatch):
    main, client, db = routes
    assert _post(client, cited_arc_ids=["d" * 16]).status_code == 422  # cited, never shown
    assert _post(client, turn_workflow="external_room").status_code == 422  # unmapped: never guessed as chat
    assert _post(client, turn_workflow=None).status_code == 422
    assert _post(client, shown_arc_ids=[], cited_arc_ids=[]).status_code == 422
    assert db.shown_rows == {} and db.use_rows == {}
    monkeypatch.setattr(main._settings, "temporal_self_now_enabled", False)
    assert _post(client).status_code == 404


def test_cites_are_filed_under_the_turns_own_organ(routes):
    """The stance runs on readings and curiosity runs too (live: 84% of decisions are not Hub chat)."""
    _main, client, db = routes
    body = _post(client, turn_workflow="curiosity_investigation", reader_run_ref="thought_decision:corr-9").json()
    assert body["citing_organ"] == "curiosity" and body["stored"] is True
    (row,) = db.shown_rows.values()
    assert row["reader_organ"] == "curiosity"
    assert {u["citing_organ"] for u in db.use_rows.values()} == {"curiosity"}
    assert _post(client, turn_workflow="world_pulse_read_stage2",
                 reader_run_ref="thought_decision:corr-10").json()["citing_organ"] == "reading"


def test_shown_arcs_with_no_experience_write_nothing(routes):
    """No empty shell: a decision shown only binding/attention arcs read no experience, so no 'cited nothing' row."""
    _main, client, db = routes
    body = _post(client, shown_arc_ids=[A3], cited_arc_ids=[A3]).json()
    assert body["stored"] is False and body["uses"] == [] and body["arcs_without_events"] == [A3]
    assert db.shown_rows == {} and db.use_rows == {}
