"""A closed curiosity-replica act becomes one replica_thought experience (issue #4257), so Orion can see the replica's
thoughts in its now, not only their grades."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from orion.integration.organs import load_organs
from orion.schemas.temporal_self import TemporalNowItemV1
from orion.temporal_self import sources as S

T = datetime(2026, 12, 8, 9, 33, tzinfo=timezone.utc)
REPO = Path(__file__).resolve().parents[3]


def _row(actor="curiosity.replica", **kw):
    base = {"act_id": "act_a1", "actor": actor, "verb": "infer", "object_ref": "curiosity_replica_plan:548187f45c764a54",
            "correlation_id": None, "opened_at": T, "closed_at": T + timedelta(minutes=25), "outcome_value": 0.0,
            "outcome_note": "plan for run 2e37aa210bd0 | the run moved 0.005 nats in all; Orion tested 0 of my 4 picks",
            "surprise_nats": 0.01, "surprise_kind": "surprisal"}
    base.update(kw)
    return base


def test_a_closed_plan_is_one_experience_with_its_own_note():
    e = S.replica_thought(_row())
    assert e.source_kind == "replica_thought" and e.event_id == "replica_thought:act_a1"
    assert e.source_table == "grammar_acts" and e.source_ref == "act_a1"
    assert e.subject_ref == "curiosity_replica_plan:548187f45c764a54"
    assert e.related_refs == ["act:act_a1", "curiosity_replica_plan:548187f45c764a54"]
    assert e.label.startswith("plan for run 2e37aa210bd0") and e.verdict is None
    assert e.ended_at == T + timedelta(minutes=25) and e.payload["actor"] == "curiosity.replica"


def test_an_answer_to_prime_carries_its_stance_as_verdict():
    e = S.replica_thought(_row("curiosity.replica.answer", verb="ask", object_ref="curiosity_focus:ae70fb33",
                               outcome_note="support: The question addresses a concrete ambiguity"))
    assert e.verdict == "support" and e.subject_ref == "curiosity_focus:ae70fb33"
    assert S.replica_thought(_row("curiosity.replica.answer", outcome_note="unsure: x")).verdict is None


def test_open_acts_and_other_actors_are_not_replica_thoughts():
    assert S.replica_thought(_row(closed_at=None)) is None
    assert S.replica_thought(_row(actor="prime")) is None
    assert S.replica_thought(_row(outcome_note=None)) is None  # no note, no thought: never an empty experience
    assert S.replica_thought(_row(outcome_note="  ")) is None


def test_the_now_accepts_the_new_kind():
    """TemporalNowItemV1 forbids unknown kinds: the reader rebuild must carry replica_thought before the writer."""
    assert "replica_thought" in TemporalNowItemV1.model_fields["source_kind"].annotation.__args__


def test_registered_on_the_curiosity_organ_and_read_by_the_chronicle():
    organs = load_organs()
    assert organs.organ_of["replica_thought"] == "curiosity"
    assert "replica_thought" in S.EXPERIENCE_ONLY_KINDS and "grammar_acts" in S.EXPERIENCE_ONLY_TABLES
    reader = (REPO / "services/orion-durable-runs/app/temporal_self_sources.py").read_text()
    q = reader.split('SourceQuery("replica_thought"')[1].split("SourceQuery(")[0]
    assert "actor IN ('curiosity.replica', 'curiosity.replica.answer')" in q
    assert "curiosity_offer_plans" not in q  # pick reasons never reach Orion's prompt
    assert "slack=timedelta(days=1)" in q
