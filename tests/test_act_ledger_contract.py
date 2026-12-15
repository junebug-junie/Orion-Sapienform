"""Act ledger contract (rung 2, "doing on one track").

Schema: ActV1 extends the grammar (GrammarEventV1.act), closed verb set, expect
required above metabolic, binary outcomes. Grading: closed acts go through the
existing EffectPosterior with constants derived from the binary scale.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import get_args

import pytest
from pydantic import ValidationError

from orion.autonomy.prediction import (
    ACT_BINARY_OBSERVATION_VARIANCE,
    EffectPosterior,
    act_dispatch_kind,
    cold_act_posterior,
    score_act_outcome,
)
from orion.grammar.acts import (
    JUNIPER_REPLY_HORIZON_SEC,
    act_closed_event,
    act_opened_event,
    build_act,
    stable_act_id,
)
from orion.schemas.grammar import ActV1, ActVerb, GrammarEventV1, GrammarProvenanceV1
from orion.schemas.registry import resolve

NOW = datetime(2026, 10, 16, 12, 0, tzinfo=timezone.utc)


def _act(**kw):
    base = dict(actor="hub.chat_reply", verb="say", key="c1", signal_id="juniper_replied",
                horizon_sec=JUNIPER_REPLY_HORIZON_SEC, basis="test basis")
    base.update(kw)
    return build_act(**base)


def test_verb_vocabulary_is_the_closed_design_set():
    assert set(get_args(ActVerb)) == {
        "sense", "look", "recall", "infer", "predict", "say", "ask", "wait", "make", "maintain", "regulate", "play",
        "traverse"}
    with pytest.raises(ValidationError):
        ActV1(act_id="a", level="faculty", actor="x", verb="ponder")  # type: ignore[arg-type]


def test_expect_required_above_metabolic_only():
    with pytest.raises(ValidationError, match="must carry an expect"):
        ActV1(act_id="a", level="deliberate", actor="x", verb="say")
    ActV1(act_id="a", level="metabolic", actor="x", verb="maintain")


def test_expect_basis_must_not_be_empty():
    with pytest.raises(ValidationError):
        _act(basis="")


def test_act_events_require_act_and_close_requires_outcome():
    prov = GrammarProvenanceV1(source_service="orion-hub")
    with pytest.raises(ValidationError, match="requires act"):
        GrammarEventV1(event_id="e", event_kind="act_opened", trace_id="t", emitted_at=NOW, provenance=prov)
    with pytest.raises(ValidationError, match="requires act.outcome"):
        GrammarEventV1(event_id="e", event_kind="act_closed", trace_id="t", emitted_at=NOW,
                       provenance=prov, act=_act())


def test_outcome_must_be_binary():
    act = _act(signal_id="artifact_produced")
    ev = act_closed_event(act, produced=True, source_service="orion-thought", source_component="t", at=NOW)
    payload = ev.model_dump(mode="json")
    payload["act"]["outcome"]["value"] = 0.5
    with pytest.raises(ValidationError, match="must be 0 or 1"):
        GrammarEventV1.model_validate(payload)


def test_open_and_close_round_trip_and_share_a_trace():
    act = _act()
    opened = act_opened_event(act, source_service="orion-hub", source_component="t", correlation_id="c1", at=NOW)
    closed = act_closed_event(act, produced=False, source_service="orion-hub", source_component="t", at=NOW)
    for ev in (opened, closed):
        again = GrammarEventV1.model_validate(ev.model_dump(mode="json"))
        assert again.act.act_id == act.act_id
    assert opened.trace_id == closed.trace_id == f"act:{act.act_id}"
    assert opened.act.expect.predicted is None, "producers never type the magnitude"
    assert closed.act.outcome.value == 0.0 and closed.act.outcome.source == "producer"


def test_act_id_is_deterministic_per_actor_verb_key():
    assert stable_act_id("a", "say", "k") == stable_act_id("a", "say", "k")
    assert stable_act_id("a", "say", "k") != stable_act_id("a", "ask", "k")


def test_unregistered_producer_identity_is_refused():
    with pytest.raises(ValueError, match="unregistered act producer"):
        act_opened_event(_act(), source_service="orion-somebody-else", source_component="t")


def test_registry_resolves_act_and_grammar_event():
    assert resolve("ActV1") is ActV1
    assert resolve("GrammarEventV1") is GrammarEventV1


def test_act_grading_uses_effect_posterior_on_binary_scale():
    prior = cold_act_posterior()
    assert prior.mean == 0.5 and prior.n == 0
    post, nats, err = score_act_outcome(prior, 1.0)
    assert post.n == 1 and post.mean > 0.5 and nats > 0
    assert err == pytest.approx(0.5)
    # Conjugate update with the binary variance, no new learner.
    precision = 1 / prior.variance + 1 / ACT_BINARY_OBSERVATION_VARIANCE
    assert post.variance == pytest.approx(1 / precision)


def test_repeated_identical_outcomes_stop_paying():
    belief = cold_act_posterior()
    first_nats = None
    for _ in range(200):
        belief, nats, _ = score_act_outcome(belief, 1.0)
        first_nats = nats if first_nats is None else first_nats
    assert nats < first_nats / 50


def test_non_binary_outcome_refused_by_grader():
    with pytest.raises(ValueError):
        score_act_outcome(EffectPosterior(0.5, 0.25, 0), 0.3)


def test_act_dispatch_kind_cannot_collide_with_template_kinds():
    assert act_dispatch_kind("say") == "act:say"


# --- body economy Patch A2: ActCostV2, consumer-first ------------------------------------------------

def test_act_cost_v1_payload_still_parses_as_v1():
    from orion.schemas.grammar import ActCostV1

    closed = act_closed_event(_act(), produced=True, source_service="orion-hub", source_component="t",
                              cost=ActCostV1(seconds=3.0))
    again = GrammarEventV1.model_validate(closed.model_dump(mode="json"))
    assert type(again.act.cost) is ActCostV1 and again.act.cost.seconds == 3.0


def test_act_cost_v2_payload_round_trips_with_new_fields():
    from orion.schemas.grammar import ActCostV2

    cost = ActCostV2(seconds=1.0, gpu_slot_s_by_lane={"fast": 2.5}, wh_by_host={"athena": 0.4},
                     juniper_msgs=1, claude_limit_events=0)
    closed = act_closed_event(_act(), produced=True, source_service="orion-hub", source_component="t", cost=cost)
    again = GrammarEventV1.model_validate(closed.model_dump(mode="json"))
    assert again.act.cost == cost


def test_act_cost_v2_rejects_negative_and_unknown_fields():
    from orion.schemas.grammar import ActCostV2

    with pytest.raises(ValidationError):
        ActCostV2(gpu_slot_s_by_lane={"fast": -1.0})
    with pytest.raises(ValidationError):
        ActV1.model_validate({**_act().model_dump(mode="json"), "cost": {"seconds": 1.0, "dollars": 3}})


def test_act_cost_v2_energy_fields_round_trip_and_reject_negatives():
    """Act energy cost (2026-10-29): the fields the physiology report reads from cost_json."""
    from orion.schemas.grammar import ActCostV2

    cost = ActCostV2(wh_by_host={"circe": 0.25}, usd=0.0000314, heat_c_by_host={"circe": 0.00078},
                     basis={"wh": "GPU watts above idle", "cpu": "not charged per act"})
    assert ActCostV2.model_validate(cost.model_dump(mode="json")) == cost
    with pytest.raises(ValidationError):
        ActCostV2(usd=-0.01)
    with pytest.raises(ValidationError):
        ActCostV2(heat_c_by_host={"circe": -0.1})


def test_a_want_with_no_cost_carries_no_new_cost_keys_on_the_wire():
    """Consumer-first: WantV1.cost is ActCostV2, and no producer sets it, so the new fields never
    reach an older durable-runs reader (extra="forbid")."""
    import json

    from orion.schemas.physiology_want import WantV1

    want = WantV1(want_id="w", family="thought.painting", producer="p", verb="make", tier=2)
    assert json.loads(want.model_dump_json())["cost"] is None


def test_act_cost_v2_from_v1_keeps_every_v1_field_and_unknown_stays_none():
    from orion.schemas.grammar import ActCostV1, ActCostV2

    v2 = ActCostV2.from_any(ActCostV1(seconds=1.0, gpu_seconds=2.0, tokens=3, watts=4.0))
    assert (v2.seconds, v2.gpu_seconds, v2.tokens, v2.watts) == (1.0, 2.0, 3, 4.0)
    assert v2.gpu_slot_s_by_lane is None and v2.juniper_msgs is None
    assert ActCostV2.from_any(None) is None


def test_v1_reader_model_rejects_v2_fields_which_is_why_producers_wait():
    """The consumer-first hazard, pinned: V1 alone is extra="forbid"."""
    from orion.schemas.grammar import ActCostV1

    with pytest.raises(ValidationError):
        ActCostV1.model_validate({"seconds": 1.0, "gpu_slot_s_by_lane": {"fast": 1.0}})


# --- shared bet primitives Patch B: act surprise is -ln q(y) -----------------------------------------------


def test_act_surprise_is_the_surprisal_of_the_stated_p():
    import math

    from orion.grammar import act_ledger

    assert act_ledger.ACT_SURPRISE == "surprisal" and act_ledger.ACT_SURPRISE_Q_FLOOR == 0.01
    assert act_ledger.act_surprise_nats(0.9, 1.0, kl_nats=0.3) == (-math.log(0.9), "surprisal")
    s, kind = act_ledger.act_surprise_nats(0.9, 0.0, kl_nats=0.3)
    assert s == pytest.approx(-math.log(0.1)) and kind == "surprisal"
    # Floor: one miss costs at most -ln 0.01 = 4.6 nats; the floor is below only, so a sure hit costs 0.
    assert act_ledger.act_surprise_nats(1.0, 0.0, kl_nats=0.3)[0] == -math.log(0.01)
    assert act_ledger.act_surprise_nats(1.0, 1.0, kl_nats=0.3)[0] == 0.0


def test_an_expired_close_keeps_its_kl_and_never_reads_as_surprisal():
    # Orion's review of #4103, question 6: the clock closed it at the horizon, nobody reported an outcome. -ln q(y)
    # of that 0 at p = 0.99 would be a 4.6-nat surprise about an outcome nobody saw.
    import math

    from orion.grammar import act_ledger

    assert act_ledger.act_surprise_nats(0.99, 0.0, kl_nats=0.02, source="expired") == (0.02, "kl")
    for source in ("producer", "resolver"):
        assert act_ledger.act_surprise_nats(0.99, 0.0, kl_nats=0.02, source=source)[1] == "surprisal"
    # An expired output_used close is observed (the resolver looked: made, and nobody used it), so it is surprisal.
    s, kind = act_ledger.act_surprise_nats(0.99, 0.0, kl_nats=0.02, source="expired", signal_id="output_used")
    assert kind == "surprisal" and s == pytest.approx(-math.log(0.01))
    assert act_ledger.act_surprise_nats(0.99, 0.0, kl_nats=0.02, source="expired",
                                        signal_id="artifact_produced") == (0.02, "kl")


def test_kl_path_still_exists_when_act_surprise_is_not_surprisal(monkeypatch):
    from orion.grammar import act_ledger

    monkeypatch.setattr(act_ledger, "ACT_SURPRISE", "kl")
    assert act_ledger.act_surprise_nats(0.9, 0.0, kl_nats=0.3) == (0.3, "kl")


# --- #4125: a close can say the act could not run -----------------------------------------------------------------


def test_a_close_that_could_not_run_keeps_its_kl_and_never_reads_as_surprisal():
    from orion.grammar import act_ledger

    # A confident act that never got to run (no GPU seat, run deadline, cancel): the 0 stays the grade, the unit is KL.
    assert act_ledger.act_surprise_nats(0.95, 0.0, kl_nats=0.02, source="producer", ran=False) == (0.02, "kl")
    # Not said (None) is today's behaviour: a producer miss is surprisal.
    s, kind = act_ledger.act_surprise_nats(0.95, 0.0, kl_nats=0.02, source="producer", ran=None)
    assert kind == "surprisal" and s == pytest.approx(-__import__("math").log(0.05))


def test_ran_false_needs_value_zero_and_unsaid_ran_is_not_on_the_wire():
    from datetime import datetime, timezone

    from pydantic import ValidationError

    from orion.schemas.grammar import ActOutcomeV1

    at = datetime(2026, 12, 1, tzinfo=timezone.utc)
    with pytest.raises(ValidationError):
        ActOutcomeV1(value=1.0, observed_at=at, ran=False)
    # Consumer-first: a close that does not say ran dumps exactly as before the field existed.
    assert "ran" not in ActOutcomeV1(value=0.0, observed_at=at).model_dump(mode="json")
    said = ActOutcomeV1(value=0.0, observed_at=at, ran=False)
    assert said.model_dump(mode="json")["ran"] is False
    assert ActOutcomeV1.model_validate(said.model_dump(mode="json")).ran is False


class _CloseRows:
    def __init__(self, row):
        self.row = row

    def first(self):
        return self.row


class _CloseConn:
    """Just enough connection for one producer close: the open-row SELECT, then the close UPDATE."""

    def __init__(self, row):
        self.row = row
        self.updates: list[tuple[str, dict]] = []

    def execute(self, stmt, params=None):
        sql = str(stmt)
        if "outcome_value = :value" in sql:
            self.updates.append((sql, params or {}))
            return _CloseRows(None)
        return _CloseRows(self.row)


def test_close_fills_a_null_test_before_and_does_not_replace_one_set_at_open():
    """Issue #4882: a reply act learns holdback:<arm> only at close. COALESCE keeps an answer act's open value."""
    from orion.grammar.act_ledger import close_act
    from orion.schemas.grammar import ActOutcomeV1, ActV1

    opened = datetime(2026, 12, 11, 6, 0, tzinfo=timezone.utc)
    outcome = ActOutcomeV1(value=1.0, observed_at=opened, source="producer",
                           note="answered Prime's focus f1: challenge")
    # closed_at, predicted, opened_at, horizon_at, workspace_ref, correlation_id, cost_json, signal_id
    row = (None, None, opened, None, None, None, None, None)
    act = ActV1(act_id="act_reply", level="metabolic", actor="curiosity.replica", verb="infer",
                object_ref="curiosity_replica_reply:abc", test_before="holdback:control")
    conn = _CloseConn(row)
    result = close_act(conn, None, act=act, outcome=outcome, close_event_id="close:1")
    assert result.closed is True and result.reason == "closed"
    sql, params = conn.updates[-1]
    assert "test_before = COALESCE(test_before, :close_test_before)" in sql
    from orion.grammar import act_ledger
    assert "COALESCE(grammar_acts.test_before, EXCLUDED.test_before)" in str(act_ledger._INSERT_OPEN_SQL)
    assert params["close_test_before"] == "holdback:control"

    bare = act.model_copy(update={"act_id": "act_reply_bare", "test_before": None})
    conn2 = _CloseConn(row)
    close_act(conn2, None, act=bare, outcome=outcome, close_event_id="close:2")
    assert conn2.updates[-1][1]["close_test_before"] is None


def test_act_closed_event_carries_ran_only_when_false():
    from orion.grammar.acts import act_closed_event, build_act

    act = build_act(actor="hub.retro_watch", verb="look", key="w1", signal_id="artifact_produced", horizon_sec=60.0,
                    basis="artifact_produced")
    no_seat = act_closed_event(act, produced=False, ran=False, source_service="orion-hub", source_component="t")
    assert no_seat.act.outcome.ran is False and no_seat.act.outcome.value == 0.0
    plain = act_closed_event(act, produced=False, source_service="orion-hub", source_component="t")
    assert plain.act.outcome.ran is None
    assert "ran" not in plain.model_dump(mode="json")["act"]["outcome"]
