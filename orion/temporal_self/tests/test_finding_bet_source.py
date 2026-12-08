"""A settled finding bet becomes one temporal_self_event, and Prime hunger reads a confident miss as a surprise
need without any change to orion/prime/hunger.py (swing A, PR #4603)."""
from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path

import pytest

from orion.integration.organs import load_organs
from orion.prime.hunger import SURPRISE_BAR_NATS, is_outcome_surprisal, surprise_needs
from orion.temporal_self import sources as S

T = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
REPO = Path(__file__).resolve().parents[3]


def _row(status="not_happened", p=0.95, **kw):
    return {"bet_id": "curiosity.finding:ab12cd34", "correlation_id": "finding:ab12cd34", "faculty": "curiosity.finding",
            "status": status, "void_reason": None, "stated_p": p, "observed": 2.0, "hit": status == "happened",
            "settled_at": T, "run_id": "ab12cd34", "why": "the cabinet cools faster at night", "deadline": T,
            "expected_text": "> 5", **kw}


def _as_hunger_row(e):
    """The shape HUNGER_SURPRISES_SQL hands to Prime (services/orion-durable-runs/app/temporal_self_store.py)."""
    return {"event_id": e.event_id, "source_kind": e.source_kind, "label": e.label, "organ": "curiosity",
            "payload": e.payload, "surprise_nats": e.payload.get("surprise_nats"), "occurred_at": e.occurred_at}


def test_a_095_miss_is_ln_20_and_wakes_the_surprise_need():
    e = S.finding_bet(_row())
    assert e.source_kind == "finding_bet" and e.event_id == "finding_bet:curiosity.finding:ab12cd34"
    assert e.source_table == "prediction_turn_self_bet" and e.verdict == "missed"
    assert e.payload["surprise_nats"] == pytest.approx(math.log(20))
    assert e.payload["surprise_kind"] == "surprisal"
    assert e.correlation_id == "finding:ab12cd34"   # Orion review pt 11: joins back to the bet and its run
    assert is_outcome_surprisal(e.source_kind, e.payload)
    assert e.payload["surprise_nats"] >= SURPRISE_BAR_NATS
    needs = surprise_needs({"surprises": [_as_hunger_row(e)]})
    assert len(needs) == 1
    name, drive, content, ref, _ttl = needs[0]
    assert name == "surprise" and drive == pytest.approx(0.95)
    assert "the cabinet cools faster at night" in content and ref == f"experience:{e.event_id}"


def test_a_hit_at_the_same_chance_never_shows():
    e = S.finding_bet(_row("happened", observed=9.0))
    assert e.verdict == "held" and e.payload["surprise_nats"] == pytest.approx(-math.log(0.95))
    assert e.payload["surprise_nats"] < SURPRISE_BAR_NATS
    assert surprise_needs({"surprises": [_as_hunger_row(e)]}) == []


def test_a_weak_miss_stays_below_the_bar():
    e = S.finding_bet(_row(p=0.6))
    assert e.payload["surprise_nats"] == pytest.approx(-math.log(0.4))
    assert surprise_needs({"surprises": [_as_hunger_row(e)]}) == []


def test_a_void_bet_is_not_experience():
    """Orion review pt 11: nothing reads a void finding bet as experience, so none is emitted; the reader skips it."""
    assert S.finding_bet(_row("void", void_reason="self_graded:grammar_acts", observed=None)) is None
    reader = (REPO / "services/orion-durable-runs/app/temporal_self_sources.py").read_text()
    query = reader.split('SourceQuery("finding_bet"')[1].split("SourceQuery(")[0]
    assert "s.status IN ('happened', 'not_happened')" in query


def test_rows_that_are_not_finding_bets_or_not_settled_are_dropped():
    assert S.finding_bet(_row(faculty="turn.self.asks_question")) is None
    assert S.finding_bet(_row(settled_at=None)) is None
    assert S.finding_bet(_row(status="pending")) is None
    assert S.finding_bet(_row(stated_p=None)) is None


def test_registered_on_the_curiosity_organ_and_read_by_the_chronicle():
    organs = load_organs()
    assert organs.organ_of["finding_bet"] == "curiosity"
    assert organs.magnitude_rule["finding_bet"] == "surprise_nats"
    assert "finding_bet" in S.EXPERIENCE_ONLY_KINDS and "prediction_turn_self_bet" in S.EXPERIENCE_ONLY_TABLES
    chronicle = (REPO / "services/orion-durable-runs/app/temporal_self_sources.py").read_text()
    snippet = chronicle.split('SourceQuery("finding_bet"')[1].split("SourceQuery(")[0]
    assert "s.faculty = 'curiosity.finding'" in snippet and "s.settled_at >= %(lo)s" in snippet
    assert 'optional_table="curiosity_finding_bet"' in snippet
