"""Night ideation Patch 1: sleep replays a lived day, not only alarms.

Pinned: five life sources map to citable candidates; floors keep a want, a
project step, and one of painting/question/play; metacog is capped at
DREAM_METACOG_REPLAY_CAP (default 3, 6 restores today's half tray); a
dream_hop attempt never becomes a painting row; a painting is not paired
with the reverie question that seeded it, on either arm; life sources never
add sleep pressure.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

NOW = datetime(2027, 1, 1, 8, 0, tzinfo=timezone.utc)
SINCE = NOW - timedelta(hours=9)
REPO = Path(__file__).resolve().parents[3]
LIFE_TABLES = (
    "public.orion_want_event",
    "public.orion_project",
    "public.orion_project_step",
    "public.reverie_visual_chain",
    "public.reverie_question",
    "public.retro_play_sessions",
)
LIFE_KINDS = ("want", "project_step", "painting", "reverie_question", "play")
GROUP = ("painting", "reverie_question", "play")


def _t(minutes: int) -> datetime:
    return NOW - timedelta(minutes=minutes)


def _item(ref, kind, weight, *, minute=10, tags=None):
    from orion.schemas.dream_cycle import ReplayItemV1

    return ReplayItemV1(
        ref_id=ref, source_kind=kind, text=f"text {ref}", weight=weight, reason="r",
        tags=tags or [kind], occurred_at=_t(minute),
    )


def _want(**kw):
    row = {
        "want_id": "w1", "action": "spoke", "words": "keep the night tray honest",
        "status": "active", "at": _t(20),
    }
    row.update(kw)
    return row


def _step(**kw):
    row = {
        "step_id": "s1", "project_id": "p1", "title": "Night tray",
        "note": "replay a lived day", "closed_at": _t(25),
    }
    row.update(kw)
    return row


def _painting(**kw):
    row = {
        "chain_id": "c1", "terminal_reason": "max_steps",
        "prior_description": "a quiet room with the lamp on",
        "created_at": _t(30),
        "chain_json": {"context_selection": {"reverie": {"thought_id": "reverie_question:q1"}}},
    }
    row.update(kw)
    return row


def _question(**kw):
    row = {
        "question_id": "q1", "question": "what did the lamp leave unsaid?",
        "none_reason": None, "refused_reason": None, "created_at": _t(40),
    }
    row.update(kw)
    return row


def _play(**kw):
    row = {
        "session_id": "g1", "game_title": "Zelda", "kind": "leisure",
        "ended_at": _t(15),
    }
    row.update(kw)
    return row


def _attempt(**kw):
    row = {
        "attempt_id": "a1", "outcome": "dream_hop", "chain_id": None,
        "result_json": {"chain_id": None},
        "stage_json": {"plan": {"context_selection": {"reverie": {"thought_id": "reverie_question:q1"}}}},
        "started_at": _t(12),
    }
    row.update(kw)
    return row


# --- mapping -----------------------------------------------------------------


def test_life_rows_map_to_citable_candidates_with_declared_weights():
    from app.replay import (
        candidate_from_painting,
        candidate_from_play,
        candidate_from_project_step,
        candidate_from_reverie_question,
        candidate_from_want,
    )

    want = candidate_from_want(_want())
    step = candidate_from_project_step(_step())
    painting = candidate_from_painting(_painting())
    question = candidate_from_reverie_question(_question())
    play = candidate_from_play(_play())

    assert want.ref_id == "want:w1" and want.source_kind == "want" and want.weight == 0.70
    assert "keep the night tray honest" in want.text
    assert step.ref_id == "project_step:s1" and step.weight == 0.70
    assert "Night tray" in step.text and "replay a lived day" in step.text
    assert painting.ref_id == "painting:c1" and painting.weight == 0.65
    assert "quiet room" in painting.text
    assert "seeded_from:reverie_question:q1" in painting.tags
    assert question.ref_id == "reverie_question:q1" and question.weight == 0.65
    assert play.ref_id == "play:g1" and play.weight == 0.60
    assert "Zelda" in play.text and "leisure" in play.text
    assert all(c.occurred_at is not None for c in (want, step, painting, question, play))


def test_unusable_life_rows_are_dropped():
    from app.replay import (
        candidate_from_painting,
        candidate_from_play,
        candidate_from_project_step,
        candidate_from_reverie_question,
        candidate_from_want,
    )

    assert candidate_from_want(_want(status="dropped")) is None
    assert candidate_from_want(_want(words="")) is None
    assert candidate_from_want(_want(action="dropped")) is None
    # A drop or meet is a later row. The spoke row stays status=active.
    assert candidate_from_want(_want(head_status="dropped")) is None
    assert candidate_from_want(_want(head_status="met")) is None
    assert candidate_from_want(_want(head_status="active")).ref_id == "want:w1"
    assert candidate_from_project_step(_step(note="", title="")) is None
    assert candidate_from_painting(_painting(terminal_reason="deferred")) is None
    assert candidate_from_painting(_painting(prior_description="")) is None
    assert candidate_from_reverie_question(_question(question="")) is None
    assert candidate_from_reverie_question(_question(none_reason="nothing asked")) is None
    assert candidate_from_reverie_question(_question(refused_reason="too close")) is None
    assert candidate_from_play(_play(kind="human_play")) is None
    assert candidate_from_play(_play(ended_at=None)) is None


def test_a_dream_hop_attempt_does_not_become_a_painting_row():
    from app.replay import candidate_from_painting, painting_candidates

    assert candidate_from_painting(_attempt()) is None
    assert painting_candidates([_attempt()], SINCE, NOW) == []
    kept = painting_candidates([_painting(), _attempt()], SINCE, NOW)
    assert [c.ref_id for c in kept] == ["painting:c1"]


def test_store_sql_reads_the_named_filters_and_never_writes():
    from app import cycle_store

    sql = " ".join(cycle_store.LIFE_SOURCE_QUERIES.values()).lower()
    assert "orion_want_event" in sql and "spoke" in sql and "changed" in sql
    assert "head_status" in sql
    assert "orion_project_step" in sql and "orion_project" in sql
    assert "reverie_visual_chain" in sql and "max_steps" in sql
    assert "prior_description" in sql
    assert "reverie_visual_attempt" not in sql
    assert "reverie_question" in sql
    assert "retro_play_sessions" in sql and "leisure" in sql and "co_play" in sql
    assert "human_play" not in sql
    assert "insert" not in sql and "update" not in sql and "delete" not in sql


def test_life_read_failure_is_empty(monkeypatch):
    from app import cycle_store

    def boom():
        raise RuntimeError("db down")

    monkeypatch.setattr(cycle_store, "_get_engine", boom)
    assert cycle_store.load_life_rows(SINCE, NOW) == {kind: [] for kind in LIFE_KINDS}


def test_one_life_kind_failure_still_loads_the_others(monkeypatch):
    from app import cycle_store

    class _Result:
        def __init__(self, rows):
            self._rows = rows

        def mappings(self):
            return self

        def all(self):
            return self._rows

    class _Conn:
        def execute(self, stmt, params=None):
            sql = str(stmt).lower()
            if "orion_want_event" in sql:
                raise RuntimeError("want table down")
            if "orion_project_step" in sql:
                return _Result([_step()])
            if "reverie_visual_chain" in sql:
                return _Result([_painting()])
            if "reverie_question" in sql:
                return _Result([_question()])
            if "retro_play_sessions" in sql:
                return _Result([_play()])
            return _Result([])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class _Engine:
        def begin(self):
            return _Conn()

    monkeypatch.setattr(cycle_store, "_get_engine", lambda: _Engine())
    rows = cycle_store.load_life_rows(SINCE, NOW)
    assert rows["want"] == []
    assert rows["project_step"][0]["step_id"] == "s1"
    assert rows["painting"][0]["chain_id"] == "c1"
    assert rows["reverie_question"][0]["question_id"] == "q1"
    assert rows["play"][0]["session_id"] == "g1"


def test_life_read_timeout_covers_five_statement_timeouts():
    from app.cycle import LIFE_READ_TIMEOUT_SEC, read_life_candidates
    from app.cycle_store import LIFE_READ_STATEMENT_TIMEOUT_MS, LIFE_SOURCE_KINDS
    import inspect

    budget = len(LIFE_SOURCE_KINDS) * (LIFE_READ_STATEMENT_TIMEOUT_MS / 1000.0)
    assert LIFE_READ_TIMEOUT_SEC >= budget + 2.0
    assert "LIFE_READ_TIMEOUT_SEC" in inspect.getsource(read_life_candidates)
    assert "ARC_READ_TIMEOUT_SEC" not in inspect.getsource(read_life_candidates)


# --- tray --------------------------------------------------------------------


def _alarm_tray():
    return (
        [_item(f"metacog:m{i}", "metacog", 1.0 - 0.01 * i) for i in range(8)]
        + [_item(f"arc:a{i}", "arc", 0.70 - 0.01 * i) for i in range(4)]
        + [_item("walkway:e1", "walkway", 0.5)]
    )


def test_default_metacog_cap_moves_a_fixture_tray_from_six_to_three():
    from app.replay import select_replay
    from app.settings import Settings

    assert Settings.model_fields["DREAM_METACOG_REPLAY_CAP"].default == 3
    items = [_item(f"metacog:m{i}", "metacog", 1.0) for i in range(10)]
    items += [_item(f"crystallization:c{i}", "crystallization", 0.5) for i in range(10)]
    today = select_replay(items, 12)
    assert sum(p.source_kind == "metacog" for p in today) == 6
    capped = select_replay(items, 12, source_caps={"metacog": 3})
    assert sum(p.source_kind == "metacog" for p in capped) == 3
    restored = select_replay(items, 12, source_caps={"metacog": 6})
    assert sum(p.source_kind == "metacog" for p in restored) == 6


def test_floors_keep_a_want_a_project_step_and_one_from_the_life_group():
    from app.cycle import life_replay_floors
    from app.replay import arc_replay_slots, select_replay, walkway_replay_floor, walkway_replay_slots

    life = [
        _item("want:w1", "want", 0.70),
        _item("project_step:s1", "project_step", 0.70),
        _item("painting:c1", "painting", 0.65, tags=["painting", "seeded_from:reverie_question:q1"]),
        _item("reverie_question:q1", "reverie_question", 0.65),
        _item("play:g1", "play", 0.60),
    ]
    floors = life_replay_floors(life)
    assert floors["want"] == 1 and floors["project_step"] == 1
    assert sum(floors.get(kind, 0) for kind in GROUP) == 1
    picked = select_replay(
        _alarm_tray() + life, 12,
        source_caps={"arc": arc_replay_slots(12), "walkway": walkway_replay_slots(12), "metacog": 3},
        source_floors={"walkway": walkway_replay_floor(12), **floors},
    )
    kinds = [p.source_kind for p in picked]
    assert kinds.count("want") >= 1
    assert kinds.count("project_step") >= 1
    assert sum(kinds.count(kind) for kind in GROUP) >= 1
    assert kinds.count("metacog") <= 3
    assert len(picked) == 12


def test_flags_ship_on():
    from app.settings import Settings

    for key in (
        "DREAM_REPLAY_WANT_ENABLED",
        "DREAM_REPLAY_PROJECT_ENABLED",
        "DREAM_REPLAY_PAINTING_ENABLED",
        "DREAM_REPLAY_REVERIE_ENABLED",
        "DREAM_REPLAY_PLAY_ENABLED",
    ):
        assert Settings.model_fields[key].default is True


# --- pairing -----------------------------------------------------------------


def test_a_painting_is_not_paired_with_the_question_that_seeded_it_on_either_arm():
    from app.recombine import control_pairs, dream_pairs

    painting = _item(
        "painting:c1", "painting", 0.95, minute=10,
        tags=["painting", "seeded_from:reverie_question:q1"],
    )
    question = _item("reverie_question:q1", "reverie_question", 0.95, minute=12)
    other = _item("want:w1", "want", 0.20, minute=11)
    tray = [painting, question, other]

    # Without the refusal, painting↔question is the heaviest coincident pair.
    dream = dream_pairs(tray, 3, window_minutes=120)
    dream_keys = {frozenset((p.a.ref_id, p.b.ref_id)) for p in dream}
    assert frozenset(("painting:c1", "reverie_question:q1")) not in dream_keys
    assert dream_keys  # the want can still pair with either fragment

    # Seed the control sampler so a naive draw would take the self-echo pair.
    refused = 0
    for seed in (f"dc-{i}" for i in range(40)):
        pairs = control_pairs(tray, 1, seed=seed)
        keys = {frozenset((p.a.ref_id, p.b.ref_id)) for p in pairs}
        if frozenset(("painting:c1", "reverie_question:q1")) in keys:
            refused += 1
    assert refused == 0
    assert control_pairs([painting, question], 1, seed="dc-only") == []


def test_a_painting_may_still_sit_in_the_tray_beside_its_question():
    from app.replay import select_replay

    painting = _item(
        "painting:c1", "painting", 0.65,
        tags=["painting", "seeded_from:reverie_question:q1"],
    )
    question = _item("reverie_question:q1", "reverie_question", 0.65)
    picked = select_replay([painting, question], 12)
    assert {p.ref_id for p in picked} == {"painting:c1", "reverie_question:q1"}


# --- cycle -------------------------------------------------------------------


def _pressure_rows():
    return {
        "metacog": [
            {"id": f"m{i}", "summary": f"alarm {i}", "severity": "critical",
             "trigger_kind": "x", "tags": [], "occurred_at": _t(10 + i)}
            for i in range(8)
        ],
        "crystallization": [
            {"crystallization_id": "c1", "subject": "night", "summary": "recurs",
             "salience": 0.8, "tags": [], "occurred_at": _t(18)},
        ],
    }


class _Fakes:
    def __init__(self, rows, life=None):
        self.rows = rows
        self.life = life or {}
        self.persisted = []

    def deps(self, *, with_life):
        from app.cycle import CycleDeps

        def load(since, limit, until=None):
            return {} if until is not None else self.rows

        def load_life(since, until):
            return {kind: list(self.life.get(kind) or []) for kind in LIFE_KINDS}

        async def complete(_prompt):
            return json.dumps({"link": False})

        return CycleDeps(
            load_source_rows=load, load_idle_minutes=lambda: 120.0,
            load_last_window_start=lambda: None, load_last_attempt_end=lambda: None,
            persist_cycle=lambda c: self.persisted.append(c) or True, complete=complete,
            load_life_rows=load_life if with_life else None,
        )


def test_a_sleep_stores_life_source_kinds_and_caps_metacog(monkeypatch):
    from app.cycle import run_cycle_once
    from app.settings import settings

    monkeypatch.setattr(settings, "DREAM_METACOG_REPLAY_CAP", 3)
    life = {
        "want": [_want()],
        "project_step": [_step()],
        "painting": [_painting()],
        "reverie_question": [_question()],
        "play": [_play()],
    }
    cycle = asyncio.run(run_cycle_once(_Fakes(_pressure_rows(), life).deps(with_life=True), force=True))
    kinds = [r.source_kind for r in cycle.replay]
    assert "want" in kinds and "project_step" in kinds
    assert any(k in kinds for k in GROUP)
    assert kinds.count("metacog") <= 3
    assert len(cycle.pair_answers) == 4
    assert cycle.pressure.counts.get("want") is None
    assert cycle.pressure.pressure == pytest.approx(
        asyncio.run(run_cycle_once(_Fakes(_pressure_rows()).deps(with_life=False), force=True)).pressure.pressure
    )


def test_cap_six_keeps_metacog_six(monkeypatch):
    from app.cycle import run_cycle_once
    from app.settings import settings

    monkeypatch.setattr(settings, "DREAM_METACOG_REPLAY_CAP", 6)
    cycle = asyncio.run(run_cycle_once(_Fakes(_pressure_rows()).deps(with_life=False), force=True))
    assert sum(r.source_kind == "metacog" for r in cycle.replay) == 6


def test_wants_alone_do_not_start_a_sleep():
    from app.cycle import read_pressure, run_cycle_once

    f = _Fakes({"metacog": [], "crystallization": []}, life={"want": [_want()]})
    pressure, candidates = read_pressure(f.deps(with_life=True), NOW, None)
    assert pressure.pressure == 0.0
    assert candidates == []
    cycle = asyncio.run(run_cycle_once(f.deps(with_life=True)))
    assert cycle is None or cycle.status == "empty"


def test_flags_off_return_todays_source_kinds(monkeypatch):
    from app.cycle import run_cycle_once
    from app.settings import settings

    monkeypatch.setattr(settings, "DREAM_METACOG_REPLAY_CAP", 6)
    for key in (
        "DREAM_REPLAY_WANT_ENABLED",
        "DREAM_REPLAY_PROJECT_ENABLED",
        "DREAM_REPLAY_PAINTING_ENABLED",
        "DREAM_REPLAY_REVERIE_ENABLED",
        "DREAM_REPLAY_PLAY_ENABLED",
    ):
        monkeypatch.setattr(settings, key, False)
    life = {"want": [_want()], "project_step": [_step()], "painting": [_painting()]}
    # Loader stays wired: the flags, not a missing loader, must drop the new kinds.
    cycle = asyncio.run(run_cycle_once(_Fakes(_pressure_rows(), life).deps(with_life=True), force=True))
    kinds = {r.source_kind for r in cycle.replay}
    assert kinds <= {"metacog", "crystallization", "arc", "walkway"}
    assert "want" not in kinds


def test_orion_dream_registry_and_role_sql_grant_select_on_the_life_tables():
    reg = yaml.safe_load((REPO / "config/integration/postgres_table_writers.yaml").read_text())
    reads = set(reg["services"]["orion-dream"]["reads"])
    assert set(LIFE_TABLES) <= reads
    role_sql = (REPO / "scripts/sql/2026-12-11_create_role_orion_dream.sql").read_text()
    grant_sql = (REPO / "scripts/sql/2027-01-01_grant_orion_dream_life_replay.sql").read_text()
    for table in LIFE_TABLES:
        assert f"GRANT SELECT ON {table} TO orion_dream;" in role_sql
        assert f"GRANT SELECT ON {table} TO orion_dream;" in grant_sql
        assert f"GRANT SELECT ON {table} TO orion_readonly;" not in grant_sql
