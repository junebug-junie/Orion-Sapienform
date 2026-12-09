"""needs-not-cost Patch 2 (M5): energy charged honestly, per family, from measured wh_by_host (issue #4717)."""

from __future__ import annotations

import dataclasses
from datetime import timedelta

import pytest

from orion.physiology.appetite import ActRecord, act_wh, build_family_appetite, wh_summary
from orion.physiology.choice import ReservationBook, decide, energy_charge_item
from orion.physiology.tests.test_choice import FAMS, NOW, body, ctx_for, lane, price, want
from orion.schemas.physiology import PhysiologyConstraintReadingV1 as R


def energy_reading(p=0.5, *, allowance=30.0, tariff=0.12, horizon=21600.0):
    detail = {"latest_rate_usd_per_kwh": tariff}
    if allowance is not None:
        detail["activity_allowance_usd"] = allowance
    return R(constraint="energy", unit="usd", level=40.0, budget=100.0, budget_kind="envelope",
             detail=detail, price=price(p, horizon=horizon))


def acts(family, whs, *, slot=None):
    out = []
    for i, wh in enumerate(whs):
        closed = NOW - timedelta(hours=3 + 2 * i)
        cost = {"seconds": 1000.0, "gpu_slot_s_by_lane": slot or {"agent": 1800.0}}
        if wh is not ...:
            cost["wh_by_host"] = wh
        out.append(ActRecord(act_id=f"{family}{i}", family=family, opened_at=closed - timedelta(seconds=60),
                             closed_at=closed, outcome_value=1.0, outcome_source="producer", cost=cost))
    return out


def test_act_wh_sums_hosts_and_reads_null_and_slot_zero_as_unmeasured():
    assert act_wh({"wh_by_host": {"circe": 13.6, "athena": 1.4}}) == pytest.approx(15.0)
    assert act_wh({"wh_by_host": None}) is None
    assert act_wh({"wh_by_host": {}}) is None
    assert act_wh({}) is None and act_wh(None) is None
    assert act_wh({"wh_by_host": {"circe": float("nan")}}) is None
    # 0.0 on an act that held a GPU slot is a missed fill, never "free".
    assert act_wh({"wh_by_host": {"circe": 0.0}, "gpu_slot_s_by_lane": {"agent": 120.0}}) is None
    # 0.0 on an act that held no slot is a real 0.
    assert act_wh({"wh_by_host": {"athena": 0.0}, "gpu_slot_s_by_lane": {}}) == 0.0


def test_family_wh_p90_skips_nulls_and_summary_counts_them():
    fam = "durable.self_inquiry"
    # (... = an act with no wh_by_host key at all; every act here held an agent slot)
    history = acts(fam, [{"circe": 10.0}, {"circe": 20.0}, None, ..., {"circe": 0.0}] + [{"circe": 30.0}] * 3)
    app = build_family_appetite(FAMS.get(fam), history, NOW)
    assert app.n_wh == 5                                    # 10, 20, 30, 30, 30: null, absent, slot-zero skipped
    assert app.wh_q == pytest.approx(30.0)
    s = wh_summary(history)[fam]
    assert s["acts"] == 8 and s["measured"] == 5 and s["wh_p90"] == pytest.approx(30.0)


def test_charge_is_wh_dollars_over_the_horizons_share_of_the_allowance():
    item, warn = energy_charge_item(energy_reading(), 20.0)
    assert warn is None
    share = 30.0 * 6.0 / 730.0                              # $30/month over a 6 h horizon
    assert item[0] == pytest.approx((20.0 / 1000.0 * 0.12) / share) and item[1] == 20.0 and item[2] is None
    assert energy_charge_item(energy_reading(), None)[1] == "unpriced:energy:wh_by_host_unmeasured"
    assert energy_charge_item(energy_reading(allowance=None), 20.0)[1] == "unpriced:energy:no_activity_allowance"
    assert energy_charge_item(None, 20.0)[1] == "unpriced:energy:no_energy_price"
    assert energy_charge_item(energy_reading(), 20.0, enabled=False)[1] == "unpriced:energy:charge_off"


def test_a_measured_family_is_charged_at_the_posted_price_and_carries_no_unpriced_energy():
    fam = "durable.self_inquiry"
    history = acts(fam, [{"circe": 40.0}] * 12)
    st = body(lane("agent"), energy_reading(p=0.5))
    d = decide(want(fam), st, ctx_for(history, st), ReservationBook(), NOW)
    frac = (40.0 / 1000.0 * 0.12) / (30.0 * 6.0 / 730.0)
    assert d.cost_frac["energy"] == pytest.approx(frac, rel=1e-4)
    assert d.charge == pytest.approx(0.5 * frac, rel=1e-3)
    assert not any(w.startswith("unpriced:energy") for w in d.warnings)
    # Heat is still not measured per act: said, never charged at 0.
    assert "unpriced:heat:heat_c_by_host_unmeasured" in d.warnings
    # Energy is not a capacity line: nothing reserved against it.
    assert "energy" not in (d.reserved or {})


def test_a_family_with_no_measured_act_is_unpriced_on_that_decision_only():
    st = body(lane("agent"), energy_reading(p=0.5))
    bare = acts("durable.self_inquiry", [None] * 12)
    d = decide(want("durable.self_inquiry"), st, ctx_for(bare, st), ReservationBook(), NOW)
    assert "unpriced:energy:wh_by_host_unmeasured" in d.warnings and "energy" not in d.cost_frac


def test_charge_off_puts_energy_back_to_unpriced():
    fam = "durable.self_inquiry"
    st = body(lane("agent"), energy_reading(p=0.5))
    ctx = dataclasses.replace(ctx_for(acts(fam, [{"circe": 40.0}] * 12), st), energy_charge=False)
    d = decide(want(fam), st, ctx, ReservationBook(), NOW)
    assert "unpriced:energy:charge_off" in d.warnings and "energy" not in d.cost_frac
