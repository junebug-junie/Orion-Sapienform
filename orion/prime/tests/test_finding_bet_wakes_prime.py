"""A confidently missed curiosity finding bet wakes Prime as a surprise need (PR #4603 design, item A.4).

One lifecycle, end to end in pure code: Hub's placed clause -> orion-prediction's grade (settle_row) -> the
chronicle's finding_bet experience -> the stored surprise_nats column -> the hunger read's filters -> Prime's
compute_needs and pick_wake. The SQL half of the read runs on real Postgres in
services/orion-durable-runs/tests/test_prime_hunger_sql_postgres.py.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from orion.curiosity.finding_bet import settle_row
from orion.integration.organs import load_organs
from orion.prime import hunger as hg
from orion.prime.state import PrimeStateV1
from orion.temporal_self import sources as S
from orion.temporal_self.now import now_label, stored_payload_surprise

PLACED = datetime(2026, 12, 8, 23, 1, tzinfo=timezone.utc)
DEADLINE = PLACED + timedelta(days=3)
WHY = "named walkway expectations miss more often than anonymous ones"


def placed(p: float) -> dict:
    """A curiosity_finding_bet row as Hub stores it (status placed)."""
    return {"run_id": "a3426eef9055", "placed_at": PLACED, "stated_p": p, "expected_op": ">", "expected_a": 0.4,
            "expected_b": None, "deadline": DEADLINE, "why": WHY}


def chronicle_row(bet: dict, graded: dict) -> dict:
    """The finding_bet SourceQuery's join: the graded prediction_turn_self_bet row plus the clause's fields."""
    return {**graded, "run_id": bet["run_id"], "why": bet["why"], "deadline": bet["deadline"],
            "expected_text": f"{bet['expected_op']} {bet['expected_a']}"}


def hunger_read(event) -> list[dict]:
    """What GET /temporal-self/hunger?organ=prime hands Prime for this one event: the SQL filters
    (column >= ln 10, an outcome surprisal, not Prime's own kind) and the endpoint's registered-organ filter and shape."""
    registry = load_organs()
    column = stored_payload_surprise(event.payload)
    if (column is None or column < hg.SURPRISE_BAR_FLOOR   # the bar main.py passes the SQL
            or not hg.is_outcome_surprisal(event.source_kind, event.payload)
            or event.source_kind in registry.kinds_of("prime") or event.source_kind not in registry.organ_of):
        return []
    return [{"event_id": event.event_id, "organ": registry.organ_of[event.source_kind],
             "source_kind": event.source_kind,
             "label": now_label(event.source_kind, event.label, event.verdict, event.payload),
             "occurred_at": event.occurred_at, "surprise_nats": float(column)}]


def lifecycle(p: float, value: float | None, void_reason: str | None = None):
    """Grade at the deadline, read the experience, read hunger, compute Prime's needs and its wake."""
    bet = placed(p)
    graded = settle_row(bet, DEADLINE, value=value, void_reason=void_reason)
    event = S.finding_bet(chronicle_row(bet, graded))
    surprises = hunger_read(event) if event is not None else []
    state = PrimeStateV1()
    needs = hg.compute_needs(state, DEADLINE + timedelta(minutes=5), {"surprises": surprises})
    return graded, event, needs, hg.pick_wake(needs, state, DEADLINE + timedelta(minutes=5))


def test_a_confident_miss_wakes_prime_naming_the_finding_and_citing_the_experience():
    graded, event, needs, wake = lifecycle(0.95, value=0.2)
    assert graded["status"] == "not_happened" and event.verdict == "missed"
    assert wake is not None and wake.name == "surprise"
    assert wake.drive == pytest.approx(0.95)
    assert wake.ref == f"experience:{event.event_id}" and wake.experience_id == event.event_id
    assert f"[experience:{event.event_id}]" in wake.content
    assert WHY[:60] in wake.content and "curiosity:" in wake.content
    # The chance is Orion's own stated bet, never the act ledger's estimate.
    assert "your own bet in a curiosity run gave what happened a 5.0% chance" in wake.content
    assert "act ledger" not in wake.content


def test_a_miss_at_ninety_percent_sits_on_the_bar_and_still_wakes():
    _, event, _, wake = lifecycle(0.9, value=0.2)
    assert event.payload["surprise_nats"] >= hg.SURPRISE_BAR_NATS
    assert wake is not None and wake.drive == pytest.approx(0.9)


def test_a_ninety_percent_read_back_from_the_real_column_still_wakes():
    """prediction_turn_self_bet.stated_p is real (4 bytes): 0.9 reads back as 0.8999999761581421, which would score
    just under ln 10 if a reader ever sees the raw float (psycopg's text read gives 0.9 today). The reader rounds it back."""
    bet = placed(0.9)
    graded = {**settle_row(bet, DEADLINE, value=0.2), "stated_p": 0.8999999761581421}
    event = S.finding_bet(chronicle_row(bet, graded))
    assert event.payload["stated_p"] == 0.9 and event.payload["surprise_nats"] >= hg.SURPRISE_BAR_NATS
    assert hunger_read(event)


def test_a_long_why_never_pushes_the_cite_off_the_wake_line():
    bet = {**placed(0.95), "why": "w" * 400, "expected_op": "between", "expected_a": 0.25, "expected_b": 0.75}
    graded = settle_row(bet, DEADLINE, value=0.9)
    event = S.finding_bet({**chronicle_row(bet, graded), "expected_text": "between 0.25 and 0.75"})
    [need] = hg.compute_needs(PrimeStateV1(), DEADLINE, {"surprises": hunger_read(event)})
    assert len(need.content) <= hg.CONTENT_CAP
    assert need.content.endswith(f"[experience:{event.event_id}]")
    assert "finding bet: stated between 0.25 and 0.75 at 95%, missed: www" in need.content


def test_the_bar_reads_ten_percent_or_less_with_a_float_tolerance():
    """Orion's review of PR #4819, q1: a 90% miss must not depend on the last bit of ln 10. A value 1e-12 nats under
    the bar (another float path to -ln 0.1) still wakes; 1e-9 under (a real chance just over 10%) does not."""
    assert hg.surprise_drive(math.log(10) - 1e-12) == pytest.approx(0.9)
    assert hg.surprise_drive(math.log(10) - 1e-9) == 0.0
    for p in (0.9, 0.90000, round(0.8999999761581421, 5), round(0.8999999761581421, 6)):
        assert hg.surprise_drive(-math.log(1 - p)) > 0 and hg.surprise_drive(-math.log1p(-p)) > 0


def test_a_huge_event_id_still_keeps_the_cite():
    """Orion's review of PR #4819, q5: when head and tail alone pass the cap, the explanation is cut, never the cite."""
    eid = "finding_bet:curiosity.finding:" + "x" * 100
    s = {"event_id": eid, "organ": "curiosity", "source_kind": "finding_bet", "label": "y" * 300,
         "surprise_nats": math.log(20)}
    [need] = hg.compute_needs(PrimeStateV1(), DEADLINE, {"surprises": [s]})
    assert len(need.content) <= hg.CONTENT_CAP and need.content.endswith(f"[experience:{eid}]")


def test_a_clamped_chance_is_said_as_the_bound_not_as_orions_own_number():
    """Orion's review of PR #4819, round 2, q3: a stated 0.99 is stored and scored at P_MAX (0.98). The wake line
    must not say Orion stated 98%: the label names the bound and says Orion wrote more."""
    bet = placed(0.98)
    graded = settle_row(bet, DEADLINE, value=0.2)
    event = S.finding_bet({**chronicle_row(bet, graded), "clamped": ["stated_p"]})
    assert event.payload["stated_p_clamped"] is True
    [need] = hg.compute_needs(PrimeStateV1(), DEADLINE, {"surprises": hunger_read(event)})
    assert "at 98% (the most a bet can state; you wrote more), missed" in need.content
    assert "gave what happened a 2.0% or smaller chance" in need.content   # the tail never quotes the bound as yours
    unclamped = S.finding_bet(chronicle_row(bet, graded))
    assert "stated_p_clamped" not in unclamped.payload and "you wrote" not in unclamped.label


def test_the_stock_phrase_gives_way_before_the_subject():
    """Orion's review of PR #4819, round 2, q5: Prime cannot open an experience by id, so the label is the need's
    only subject. When the line is too long, "nobody has used it yet" is dropped before the label is cut."""
    eid = "finding_bet:curiosity.finding:" + "x" * 60
    s = {"event_id": eid, "organ": "curiosity", "source_kind": "finding_bet", "label": "finding bet: " + "y" * 300,
         "surprise_nats": math.log(20)}
    [need] = hg.compute_needs(PrimeStateV1(), DEADLINE, {"surprises": [s]})
    assert len(need.content) <= hg.CONTENT_CAP and need.content.endswith(f"[experience:{eid}]")
    assert "nobody has used it yet" not in need.content
    assert "curiosity: finding bet: yyyy" in need.content
    short = {**s, "event_id": "finding_bet:1", "label": "finding bet: short"}
    [need] = hg.compute_needs(PrimeStateV1(), DEADLINE, {"surprises": [short]})
    assert "nobody has used it yet [experience:finding_bet:1]" in need.content


def test_a_seventy_percent_miss_and_a_confident_hit_wake_nothing():
    _, event, needs, wake = lifecycle(0.7, value=0.2)   # the live bet's own chance: ln(1/0.3) = 1.20 nats
    assert event is not None and event.payload["surprise_nats"] == pytest.approx(-math.log(0.3))
    assert needs == [] and wake is None
    _, event, needs, wake = lifecycle(0.95, value=0.6)
    assert event.verdict == "held" and needs == [] and wake is None


def test_an_unlikely_outcome_that_happened_also_wakes_and_is_worded_truthfully():
    """A 5% bet that held is as surprising as a 95% bet that missed; the line says what happened, not "wrong"."""
    _, event, _, wake = lifecycle(0.05, value=0.6)
    assert event.verdict == "held" and wake is not None
    assert "your own bet in a curiosity run gave what happened a 5.0% chance" in wake.content


@pytest.mark.parametrize("reason", ["self_graded:grammar_acts", "no_row", "query_failed"])
def test_a_void_or_self_graded_bet_never_wakes_anything(reason):
    graded, event, needs, wake = lifecycle(0.95, value=None, void_reason=reason)
    assert graded["status"] == "void" and event is None and needs == [] and wake is None


def test_prime_never_reads_its_own_kinds_and_finding_bet_is_curiositys():
    registry = load_organs()
    assert registry.organ_of["finding_bet"] == "curiosity"
    assert "finding_bet" not in registry.kinds_of("prime")
