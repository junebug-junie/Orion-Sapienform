"""Act surprise is -ln q(y) (shared bet primitives Patch B, docs/superpowers/specs/2026-11-25-shared-bet-primitives-design.md
Primitive 3), against real Postgres.

A graded close writes surprise_nats = -ln q(y), q = the p stated at open (``predicted``), floored at 0.01, and
surprise_kind = 'surprisal' on grammar_acts and substrate_action_outcomes. A void, unobservable or not_graded close,
and an output_used "I made it" close (deferred to the resolver), get neither. With ACT_SURPRISE set to anything else
the old KL path still runs and writes 'kl'.

Opt-in like the other DB tests: set ORION_SQL_WRITER_TEST_DATABASE_URI to a scratch database.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text

from orion.autonomy.prediction import cold_act_posterior, score_act_outcome
from orion.grammar import act_ledger
from orion.grammar.act_ledger import EXPIRY_GRACE_SEC, close_act, resolve_due_acts
from orion.grammar.acts import act_closed_event, act_opened_event, build_act
from orion.grammar.ledger import apply_grammar_trace_batch
from orion.grammar.output_used import UNOBSERVABLE_NOTE
from orion.grammar.promise_acts import PROMISE_SIGNAL, VOID_NOTE
from orion.schemas.grammar import ActOutcomeV1
from test_output_used_acts_integration import (  # noqa: F401 -- session is a fixture
    HORIZON,
    _downstream,
    _open,
    _producer_close,
    _row,
    session,
)

pytestmark = pytest.mark.integration

LN10 = math.log(10.0)


def _open_make(session, key, *, predicted=None, signal_id="artifact_produced", actor="thought.painting", verb="make"):
    act = build_act(actor=actor, verb=verb, key=key, signal_id=signal_id, horizon_sec=5400.0, basis="deadline")
    apply_grammar_trace_batch(session, [act_opened_event(act, source_service="orion-thought", source_component="t",
                                                         at=datetime.now(timezone.utc) - timedelta(minutes=5))])
    if predicted is not None:  # the p the act stated at open
        session.execute(text("UPDATE grammar_acts SET predicted = :p WHERE act_id = :a"), {"p": predicted, "a": act.act_id})
    return act


def _close(session, act, value, *, source="producer", note="", ran=None):
    outcome = ActOutcomeV1(value=value, observed_at=datetime.now(timezone.utc), source=source, note=note, ran=ran)
    return close_act(session, None, act=act, outcome=outcome, close_event_id=f"close:{act.act_id}")


def _outcome(session, act_id):
    return session.execute(text("SELECT surprise_nats, surprise_kind FROM substrate_action_outcomes WHERE dispatch_id = :a"),
                           {"a": act_id}).mappings().first()


@pytest.mark.parametrize("predicted, value, expected", [
    (0.9, 1.0, -math.log(0.9)),     # hit: q(y) = p
    (0.9, 0.0, -math.log(0.1)),     # miss: q(y) = 1 - p, exactly at the ln 10 hunger bar
    (0.12, 1.0, -math.log(0.12)),   # an unlikely act that comes true is a surprise too
    (0.999, 0.0, -math.log(0.01)),  # floor: q(y) = 0.001 -> 0.01, one miss is at most 4.6 nats
    (0.999, 1.0, -math.log(0.999)), # the floor is below only: a near-sure hit costs ~0
])
def test_graded_close_writes_surprisal_of_the_stated_p(session, predicted, value, expected):
    act = _open_make(session, f"k-{predicted}-{value}", predicted=predicted)
    result = _close(session, act, value)
    row = _row(session, act.act_id)
    assert result.closed and result.surprise_nats == pytest.approx(expected)
    assert row["surprise_nats"] == pytest.approx(expected) and row["surprise_kind"] == "surprisal"
    out = _outcome(session, act.act_id)
    assert out["surprise_nats"] == pytest.approx(expected) and out["surprise_kind"] == "surprisal"
    assert row["surprise_nats"] <= -math.log(0.01) + 1e-12


def test_a_confident_miss_passes_the_hunger_bar_and_a_hit_does_not(session):
    miss = _open_make(session, "miss", predicted=0.95)
    hit = _open_make(session, "hit", predicted=0.95)
    _close(session, miss, 0.0)
    _close(session, hit, 1.0)
    assert _row(session, miss.act_id)["surprise_nats"] >= LN10
    assert _row(session, hit.act_id)["surprise_nats"] < math.log(2.0)


def test_close_before_open_scores_the_stamped_p(session):
    # No open row: the close creates it, stamping predicted from the posterior (cold: 0.5). The surprise is -ln q(y)
    # of that same stamped p.
    act = build_act(actor="thought.painting", verb="make", key="early", signal_id="artifact_produced",
                    horizon_sec=5400.0, basis="deadline")
    apply_grammar_trace_batch(session, [act_closed_event(act, produced=False, source_service="orion-thought",
                                                         source_component="t")])
    row = _row(session, act.act_id)
    assert row["opened_at"] is None and row["predicted"] == pytest.approx(0.5)
    assert row["surprise_nats"] == pytest.approx(-math.log(1.0 - row["predicted"])) and row["surprise_kind"] == "surprisal"


def test_ledger_summary_averages_surprisal_rows_only(session):
    old = _open_make(session, "old-kl", predicted=0.9)
    _close(session, old, 1.0)
    # A row from before Patch B: KL in surprise_nats, no surprise_kind. It must not be averaged with surprisal rows.
    session.execute(text("UPDATE grammar_acts SET surprise_nats = 99.0, surprise_kind = NULL WHERE act_id = :a"),
                    {"a": old.act_id})
    new = _open_make(session, "new", predicted=0.9)
    _close(session, new, 0.0)
    rows = [r for r in act_ledger.ledger_summary(session)["by_act"] if r["actor"] == "thought.painting"]
    assert rows and rows[0]["mean_surprise_nats"] == pytest.approx(-math.log(0.1), abs=1e-4)


def test_kl_path_still_runs_when_act_surprise_is_not_surprisal(session, monkeypatch):
    monkeypatch.setattr(act_ledger, "ACT_SURPRISE", "kl")
    act = _open_make(session, "kl")  # cold: predicted 0.5 from the cold posterior
    _close(session, act, 1.0)
    _, kl, _ = score_act_outcome(cold_act_posterior(), 1.0)
    row = _row(session, act.act_id)
    assert row["surprise_kind"] == "kl" and row["surprise_nats"] == pytest.approx(kl)
    assert row["surprise_nats"] != pytest.approx(math.log(2.0))  # not the surprisal of a 50/50 bet
    assert _outcome(session, act.act_id)["surprise_kind"] == "kl"


def test_expired_close_is_graded_but_keeps_its_kl(session):
    # Orion's review of #4103, question 6: an act the clock closed at its horizon (no producer close) is still a graded
    # 0 (outcome row, posterior update), but its surprise stays the KL, so hunger and GET /act/ledger never read it.
    t0 = datetime.now(timezone.utc) - timedelta(seconds=HORIZON + EXPIRY_GRACE_SEC + 60)
    act = build_act(actor="thought.painting", verb="make", key="timeout", signal_id="artifact_produced",
                    horizon_sec=float(HORIZON), basis="deadline")
    apply_grammar_trace_batch(session, [act_opened_event(act, source_service="orion-thought", source_component="t",
                                                         at=t0)])
    session.execute(text("UPDATE grammar_acts SET predicted = 0.99 WHERE act_id = :a"), {"a": act.act_id})
    resolve_due_acts(session)
    row = _row(session, act.act_id)
    assert row["outcome_source"] == "expired" and row["outcome_value"] == 0.0
    assert row["surprise_kind"] == "kl" and row["surprise_nats"] < math.log(2.0)
    out = _outcome(session, act.act_id)
    assert out is not None and out["surprise_kind"] == "kl"


@pytest.mark.parametrize("resting", [True, False])
def test_an_act_nobody_closed_while_the_model_host_rested_is_void(session, resting, monkeypatch):
    t0 = datetime.now(timezone.utc) - timedelta(seconds=HORIZON + EXPIRY_GRACE_SEC + 60)
    act = build_act(actor="thought.painting", verb="make", key=f"rest-{resting}", signal_id="artifact_produced",
                    horizon_sec=float(HORIZON), basis="deadline")
    apply_grammar_trace_batch(session, [act_opened_event(act, source_service="orion-thought", source_component="t",
                                                         at=t0)])
    asked = []
    monkeypatch.setattr(act_ledger, "_REST_LOOKUP",
                        lambda start, end: bool(asked.append((start, end))) or resting)
    summary = resolve_due_acts(session)
    assert (asked[0][1] - asked[0][0]).total_seconds() == HORIZON
    assert summary.closed_resting_void == int(resting)
    assert (_outcome(session, act.act_id) is None) is resting


def test_a_short_rest_inside_a_long_window_excuses_nothing(session, monkeypatch):
    """Only a rest at the moment its producer said "nothing made", or over half the window, is the reason for it."""
    monkeypatch.setattr(act_ledger, "_REST_LOOKUP", lambda start, end: 0.0 if start == end else 0.3)
    act = _open_make(session, "short-rest", predicted=0.9)
    _close(session, act, 0.0)
    assert _outcome(session, act.act_id) is not None


@pytest.mark.parametrize("value,resting,graded", [(0.0, True, False), (1.0, True, True), (0.0, False, True)])
def test_a_producer_that_made_nothing_while_the_model_host_rested_is_not_graded(session, monkeypatch, value, resting,
                                                                             graded):
    """The dream, a run and a step all say "nothing made" through this one close. A made thing still counts."""
    monkeypatch.setattr(act_ledger, "_REST_LOOKUP", lambda start, end: resting)
    act = _open_make(session, f"rest-close-{value}-{resting}", predicted=0.9)
    _close(session, act, value)
    assert (_outcome(session, act.act_id) is not None) is graded
    row = _row(session, act.act_id)
    assert row["closed_at"] is not None and ("void:host_resting" in (row["outcome_note"] or "")) is not graded
    (counted,) = act_ledger.ledger_summary(session)["by_act"]
    assert counted["resting_void"] == int(not graded)


def test_a_rest_lookup_that_fails_grades_as_before(session, monkeypatch):
    def broken(start, end):
        raise RuntimeError("redis")
    monkeypatch.setattr(act_ledger, "_REST_LOOKUP", broken)
    act = _open_make(session, "rest-broken", predicted=0.9)
    _close(session, act, 0.0)
    assert _outcome(session, act.act_id) is not None


def test_void_close_gets_no_surprise(session):
    act = _open_make(session, "void", predicted=0.95)
    _close(session, act, 0.0, source="expired", note=VOID_NOTE)
    row = _row(session, act.act_id)
    assert row["closed_at"] is not None and row["surprise_nats"] is None and row["surprise_kind"] is None
    assert _outcome(session, act.act_id) is None


@pytest.mark.parametrize("case", ["shadow_signal", "ask_withdrawn"])
def test_not_graded_close_gets_no_surprise(session, case):
    if case == "shadow_signal":  # a promise act (shadow signal): on the ledger, learned from by nothing
        act = _open_make(session, "promise", signal_id=PROMISE_SIGNAL, actor="hub.chat_reply", verb="say")
        _close(session, act, 0.0, source="expired", note="no keep within horizon")
    else:  # a camera ask Orion withdrew
        act = _open_make(session, "ask", signal_id="juniper_answered", actor="orion.camera_ask", verb="ask")
        _close(session, act, 0.0, source="expired", note="withdrawn")
    row = _row(session, act.act_id)
    assert row["closed_at"] is not None and row["surprise_nats"] is None and row["surprise_kind"] is None
    assert _outcome(session, act.act_id) is None


def test_output_used_made_close_defers_with_no_surprise_and_unobservable_stays_void(session):
    t0 = datetime.now(timezone.utc) - timedelta(seconds=HORIZON + EXPIRY_GRACE_SEC + 60)
    made = _open(session, "made", at=t0, corr="c-made")
    _producer_close(session, made, produced=True, at=t0 + timedelta(seconds=30), corr="c-made")
    row = _row(session, made.act_id)
    assert row["closed_at"] is None and row["surprise_nats"] is None and row["surprise_kind"] is None

    unseen = _open(session, "unseen", at=t0, corr="c-unseen")
    _downstream(session, unseen.act_id, status="no_link_path")
    resolve_due_acts(session)
    void = _row(session, unseen.act_id)
    assert void["outcome_note"] == UNOBSERVABLE_NOTE
    assert void["surprise_nats"] is None and void["surprise_kind"] is None


def test_a_close_that_could_not_run_is_graded_but_keeps_its_kl(session):
    # #4125: the producer said the act could not run (no seat, deadline, cancel). Still a graded 0 (outcome row, posterior
    # update), but the surprise stays the KL, so Prime's hunger never wakes on it.
    act = _open_make(session, "no-seat", predicted=0.95, actor="hub.retro_watch", verb="look")
    result = _close(session, act, 0.0, note="look no_seat: pool:deadline", ran=False)
    row = _row(session, act.act_id)
    assert result.closed and row["outcome_value"] == 0.0
    assert row["surprise_kind"] == "kl" and row["surprise_nats"] < math.log(2.0)
    out = _outcome(session, act.act_id)
    assert out is not None and out["surprise_kind"] == "kl"


def test_ran_false_through_the_bus_event_keeps_kl_and_unsaid_ran_stays_surprisal(session):
    said = _open_make(session, "bus-no-run", predicted=0.95)
    unsaid = _open_make(session, "bus-miss", predicted=0.95)
    for act, ran in ((said, False), (unsaid, None)):
        apply_grammar_trace_batch(session, [act_closed_event(act, produced=False, ran=ran, source_service="orion-thought",
                                                             source_component="t")])
    assert _row(session, said.act_id)["surprise_kind"] == "kl"
    miss = _row(session, unsaid.act_id)
    assert miss["surprise_kind"] == "surprisal" and miss["surprise_nats"] >= LN10
