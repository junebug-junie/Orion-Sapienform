"""needs-not-cost Patch 1 (M1 + M2): the need vector and its drive, from hunger.py's own drives."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from orion.physiology import needs as nd
from orion.prime.state import PrimeConcernV1, PrimeStateV1
from orion.schemas.physiology import NEED_IDS, PhysiologyConstraintReadingV1

NOW = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)


def concern(cid, *, hours_ago=0.0, text="something I hold", event_ref=None, family=None, who=None, graded=None):
    t = NOW - timedelta(hours=hours_ago)
    return PrimeConcernV1(concern_id=cid, text=text, opened_at=t, last_evidence_at=t, event_ref=event_ref,
                          event_family=family, turn_who=who, graded=graded)


def heat(level, line=31.0):
    if level is None:
        return PhysiologyConstraintReadingV1(constraint="heat", unit="c", budget=line, no_reading="stale:cabinet")
    return PhysiologyConstraintReadingV1(constraint="heat", unit="c", level=level, budget=line, source_at=NOW)


def energy(forecast=None, allowance=30.0):
    detail = {}
    if forecast is not None:
        detail["activity_forecast_usd"] = forecast
    if allowance is not None:
        detail["activity_allowance_usd"] = allowance
    return PhysiologyConstraintReadingV1(constraint="energy", unit="usd", level=55.0, budget=100.0,
                                         source_at=NOW, detail=detail)


def gaps_times(n_gaps=30, gap_h=10.0, last_h_ago=1.0):
    """Juniper's message times: n_gaps conversation gaps of gap_h hours, the last message last_h_ago before NOW."""
    end = NOW - timedelta(hours=last_h_ago)
    return [end - timedelta(hours=gap_h * i) for i in range(n_gaps, -1, -1)]


def test_drive_is_the_p3_norm_and_unknown_is_left_out():
    assert nd.drive([0.0, 0.0]) == 0.0
    assert nd.drive([None, None]) is None
    assert nd.drive([1.0, None, 0.0]) == pytest.approx(1.0)
    # Two deep needs add, but less than a sum: (0.8^3 + 0.8^3)^(1/3) = 0.8 * 2^(1/3).
    assert nd.drive([0.8, 0.8]) == pytest.approx(0.8 * 2 ** (1 / 3))
    # Convex: the deepest need dominates six weak ones (P = 1 would read 1.2 here).
    assert nd.drive([0.2] * 6) < 0.4


def test_connection_rest_point_fix():
    assert nd.connection_deficit(0.5) == 0.0
    assert nd.connection_deficit(0.3) == 0.0
    assert nd.connection_deficit(0.75) == pytest.approx(0.5)
    assert nd.connection_deficit(1.0) == 1.0


def test_connection_at_her_median_gap_reads_zero_and_no_history_is_not_calm():
    times = gaps_times(n_gaps=30, gap_h=10.0, last_h_ago=9.0)       # 9 h < every 10 h gap: p = 0
    n = nd.connection_need({"juniper": {"message_times": times}}, NOW)
    assert n.deficit == 0.0 and n.raw == 0.0
    long = nd.connection_need({"juniper": {"message_times": gaps_times(30, 10.0, last_h_ago=11.0)}}, NOW)
    assert long.raw == 1.0 and long.deficit == 1.0
    few = nd.connection_need({"juniper": {"message_times": gaps_times(5, 10.0)}}, NOW)
    assert few.deficit is None and few.no_reading == "no_history"
    assert nd.connection_need(None, NOW).no_reading == "unread"


def test_horizon_uses_hungers_raw_drive_and_unread_state_is_unread():
    st = PrimeStateV1(concerns=[concern("a", hours_ago=18.0), concern("b", hours_ago=2.0)])
    n = nd.horizon_need(st, NOW)
    assert n.deficit == pytest.approx(0.5)          # 18 h of a 24 h horizon: three quarters -> 0.5
    assert nd.horizon_need(PrimeStateV1(), NOW).deficit == 0.0
    assert nd.horizon_need(None, NOW).no_reading == "unread"
    # A concern taken on (its run is open) has nothing left to decide.
    assert nd.horizon_need(st, NOW, taken_on={"a"}).deficit == 0.0


def test_surprise_and_learning_rest_at_zero():
    assert nd.surprise_need({"surprises": []}).deficit == 0.0
    s = nd.surprise_need({"surprises": [{"surprise_nats": math.log(20.0)}, {"surprise_nats": 1.0}]})
    assert s.deficit == pytest.approx(0.95)
    assert nd.surprise_need(None).no_reading == "unread"
    flat = {"as_of": "2026-12-09", "series": [{"series_id": "office.temp_c", "direction": "flat", "p_value": 0.4}]}
    assert nd.learning_need(flat).deficit == 0.0
    worse = {"series": [{"series_id": "office.temp_c", "direction": "worse", "p_value": 0.001}]}
    assert nd.learning_need(worse).deficit == pytest.approx(0.999)
    assert nd.learning_need(None).no_reading == "unread"


def test_energy_is_zero_under_the_allowance_and_grows_past_it():
    assert nd.energy_need(energy(20.0)).deficit == 0.0
    assert nd.energy_need(energy(45.0)).deficit == pytest.approx(0.5)
    assert nd.energy_need(energy(90.0)).deficit == 1.0
    assert nd.energy_need(energy(None)).no_reading == "no_price"
    assert nd.energy_need(energy(45.0, allowance=None)).no_reading == "no_allowance"
    assert nd.energy_need(None).no_reading == "no_reading"


def test_heat_is_zero_below_the_soft_line_and_one_at_the_reflex():
    assert nd.heat_need(heat(29.0)).deficit == 0.0
    assert nd.heat_need(heat(32.5)).deficit == pytest.approx(0.5)
    assert nd.heat_need(heat(35.0)).deficit == 1.0
    assert nd.heat_need(heat(None)).no_reading == "no_reading"


def test_concern_origins_read_typed_fields_never_text():
    st = PrimeStateV1(concerns=[
        concern("p1", event_ref="turn:c1", who="chat_juniper"),
        concern("p2", event_ref="turn:c2", who="curiosity"),
        # Text says chat with Juniper, but the typed field is absent: origin unknown, never parsed.
        concern("p3", event_ref="turn:c3", text="a promise I made in a chat with Juniper (x)"),
        concern("e1", event_ref="reading:abc", family="hub.world_pulse_read"),
        concern("l1", event_ref="orion_day_letter:2026-12-08#thread1"),
        concern("o1"),
        concern("done", graded="settled"),
    ])
    assert nd.concern_origins(st) == {
        "event:orion_day_letter": 1, "event_want:hub.world_pulse_read": 1, "own_prose": 1,
        "promise:chat_juniper": 1, "promise:curiosity": 1, "promise:origin_unknown": 1}
    assert nd.concern_origins(None) is None


def test_need_vector_order_unread_count_and_drive():
    v = nd.need_vector(NOW, [heat(32.5), energy(20.0)], prime_state=None, hunger_inputs=None, learning=None)
    assert tuple(n.need for n in v.needs) == NEED_IDS
    assert v.unread == 4 and v.concern_origins is None
    assert v.drive == pytest.approx(0.5)            # only heat (0.5) and energy (0) were read
    calm = nd.need_vector(NOW, [heat(29.0), energy(10.0)], prime_state=PrimeStateV1(),
                          hunger_inputs={"surprises": [], "juniper": {"message_times": gaps_times(30, 10.0, 1.0)}},
                          learning={"series": []})
    assert calm.unread == 0 and calm.drive == 0.0   # every need can rest at 0
    assert nd.deficits(calm) == {n: 0.0 for n in NEED_IDS}


def test_learning_is_a_deficit_only_when_worse_and_stays_out_of_the_drive():
    """Orion's review of PR #4852, question 1: an improvement is rest, not a deficit; learning is kept out of D
    until it passes the metric gate (issue #4845)."""
    from datetime import datetime, timezone

    from orion.physiology import needs as nd

    better = {"as_of": "2026-12-09", "series": [{"direction": "better", "p_value": 0.001}]}
    worse = {"as_of": "2026-12-09", "series": [{"direction": "worse", "p_value": 0.02}]}
    assert nd.learning_need(better).deficit == 0.0
    assert abs(nd.learning_need(worse).deficit - 0.98) < 1e-9
    v = nd.need_vector(datetime(2026, 12, 9, tzinfo=timezone.utc), [], prime_state=None, hunger_inputs=None,
                       learning=worse)
    assert v.excluded_from_drive == {"learning": "metric_gate_pending"}
    assert v.drive is None          # learning is the only read need, and it is excluded


def test_energy_first_hours_of_a_month_read_no_history_not_no_price():
    from orion.physiology import needs as nd
    from orion.schemas.physiology import PhysiologyConstraintReadingV1 as R

    r = R(constraint="energy", unit="usd", level=0.4, budget=100.0, budget_kind="envelope",
          detail={"activity_no_reading": "forecast_needs_24h"})
    assert nd.energy_need(r).no_reading == "no_history"
    r2 = R(constraint="energy", unit="usd", level=0.4, budget=100.0, budget_kind="envelope")
    assert nd.energy_need(r2).no_reading == "no_price"
