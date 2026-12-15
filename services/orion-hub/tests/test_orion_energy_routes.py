"""Hub Orion energy API (/api/energy/orion): Orion's own kWh against the house."""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[3]
HUB_ROOT = Path(__file__).resolve().parents[1]

for _key, _val in (
    ("CHANNEL_VOICE_TRANSCRIPT", "orion:voice:transcript"),
    ("CHANNEL_VOICE_LLM", "orion:voice:llm"),
    ("CHANNEL_VOICE_TTS", "orion:voice:tts"),
    ("CHANNEL_COLLAPSE_INTAKE", "orion:collapse:intake"),
    ("CHANNEL_COLLAPSE_TRIAGE", "orion:collapse:triage"),
):
    os.environ.setdefault(_key, _val)

for _key in list(sys.modules):
    if _key in ("scripts", "app") or _key.startswith(("scripts.", "app.")):
        del sys.modules[_key]
for _path in (str(REPO_ROOT), str(HUB_ROOT)):
    while _path in sys.path:
        sys.path.remove(_path)
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HUB_ROOT))

from scripts import energy_routes  # noqa: E402

DENVER = ZoneInfo("America/Denver")


def utc(*a) -> datetime:
    return datetime(*a, tzinfo=timezone.utc)


def orion(hour, source, kwh, covered=3600.0):
    return {"hour_start": hour, "source": source, "kwh": kwh, "covered_sec": covered}


def agg(orion_rows=(), house_rows=(), price_rows=(), grain="day", periods=2, now=utc(2026, 10, 22, 18),
        source_spans=()):
    return energy_routes.aggregate_orion_energy(
        orion_rows=orion_rows, house_rows=house_rows, price_rows=price_rows,
        grain=grain, periods=periods, tz=DENVER, now=now, source_spans=source_spans)


def test_share_uses_only_hours_where_both_exist() -> None:
    h1, h2 = utc(2026, 10, 22, 14), utc(2026, 10, 22, 15)
    out = agg(
        orion_rows=[orion(h1, "athena", 0.4), orion(h1, "cooling", 0.6), orion(h2, "athena", 0.5)],
        house_rows=[{"hour_start": h1, "kwh": 4.0}],  # RMP has not delivered h2 yet
        periods=1,
    )
    b = out["buckets"][0]
    assert b["orion_kwh"] == pytest.approx(1.5)
    assert b["house_kwh"] == pytest.approx(4.0)
    assert b["overlap_hours"] == 1
    assert b["orion_share"] == pytest.approx(0.25)  # 1.0 of 4.0, not 1.5 of 4.0
    assert out["sources"] == ["athena", "cooling"]


def test_partly_measured_hour_is_left_out_of_the_share_and_counted() -> None:
    h1, h2 = utc(2026, 10, 22, 14), utc(2026, 10, 22, 15)
    out = agg(
        orion_rows=[orion(h1, "athena", 0.5), orion(h1, "circe", 0.9),
                    orion(h2, "athena", 0.5), orion(h2, "circe", 0.15, covered=600.0)],  # circe feed dropped
        house_rows=[{"hour_start": h1, "kwh": 4.0}, {"hour_start": h2, "kwh": 4.0}],
        periods=1,
    )
    b = out["buckets"][0]
    assert b["overlap_hours"] == 1 and b["partial_hours"] == 1
    assert b["orion_share"] == pytest.approx(1.4 / 4.0)
    assert b["orion_kwh"] == pytest.approx(2.05)  # the bars still show what was measured


def test_priced_hours_with_zero_kwh_cost_zero_not_unknown() -> None:
    h1 = utc(2026, 10, 22, 14)
    out = agg(orion_rows=[orion(h1, "hecate", 0.0)],
              price_rows=[{"hour_start": h1, "usd": 0.3, "marginal_usd_per_kwh": 0.16}], periods=1)
    assert out["buckets"][0]["orion_usd"] == 0.0


def test_unknown_is_null_not_zero() -> None:
    out = agg(periods=2)
    for b in out["buckets"]:
        assert b["orion_kwh"] is None and b["house_kwh"] is None
        assert b["orion_share"] is None and b["orion_usd"] is None and b["house_usd"] is None


def test_day_buckets_follow_local_midnight() -> None:
    # 05:00 UTC Oct 22 is 23:00 MDT Oct 21: yesterday's bucket.
    out = agg(orion_rows=[orion(utc(2026, 10, 22, 5), "circe", 0.9), orion(utc(2026, 10, 22, 6), "circe", 0.8)])
    yesterday, today = out["buckets"]
    assert yesterday["label"] == "Wed Oct 21" and yesterday["orion_kwh"] == pytest.approx(0.9)
    assert today["orion_kwh"] == pytest.approx(0.8)
    assert today["complete"] is False and yesterday["complete"] is True


def test_dst_fall_back_day_has_25_hours() -> None:
    out = agg(grain="day", periods=1, now=utc(2026, 11, 2, 12))  # Nov 1 2026: DST ends
    day = agg(grain="day", periods=2, now=utc(2026, 11, 2, 12))["buckets"][0]
    assert day["label"] == "Sun Nov 1" and day["hours_elapsed"] == 25.0
    assert out["buckets"][0]["label"] == "Mon Nov 2"


@pytest.mark.parametrize("grain,labels", [
    ("week", ["Week of Oct 12", "Week of Oct 19"]),
    ("month", ["Sep 2026", "Oct 2026"]),
    ("quarter", ["Q3 2026", "Q4 2026"]),
    ("year", ["2025", "2026"]),
])
def test_calendar_grains(grain, labels) -> None:
    assert [b["label"] for b in agg(grain=grain)["buckets"]] == labels


def test_quarter_rolls_over_year() -> None:
    out = agg(grain="quarter", periods=3, now=utc(2026, 2, 1, 12))
    assert [b["label"] for b in out["buckets"]] == ["Q3 2025", "Q4 2025", "Q1 2026"]


def test_orion_dollars_at_marginal_rate_and_partial_pricing_is_visible() -> None:
    h1, h2 = utc(2026, 10, 22, 14), utc(2026, 10, 22, 15)
    out = agg(
        orion_rows=[orion(h1, "athena", 1.0), orion(h2, "athena", 2.0)],
        house_rows=[{"hour_start": h1, "kwh": 3.0}],
        price_rows=[{"hour_start": h1, "usd": 0.30, "marginal_usd_per_kwh": 0.16}],
        periods=1,
    )
    b = out["buckets"][0]
    assert b["orion_usd"] == pytest.approx(0.16)
    assert b["orion_priced_kwh"] == pytest.approx(1.0)  # h2 has no price: shown, not guessed
    assert b["house_usd"] == pytest.approx(0.30)


def test_dollars_split_by_source_sum_to_orion_dollars() -> None:
    h1, h2 = utc(2026, 10, 22, 14), utc(2026, 10, 22, 15)
    out = agg(
        orion_rows=[orion(h1, "athena", 1.0), orion(h1, "circe", 3.0), orion(h2, "athena", 2.0),
                    orion(h2, "cooling", 0.5)],
        house_rows=[{"hour_start": h1, "kwh": 6.0}],
        price_rows=[{"hour_start": h1, "usd": 0.9, "marginal_usd_per_kwh": 0.15}],  # h2 has no price
        periods=1,
    )
    b = out["buckets"][0]
    assert b["usd_by_source"] == {"athena": pytest.approx(0.15), "circe": pytest.approx(0.45)}
    assert "cooling" not in b["usd_by_source"]  # never priced: unknown, not $0
    assert sum(b["usd_by_source"].values()) == pytest.approx(b["orion_usd"])
    assert b["priced_kwh_by_source"] == {"athena": 1.0, "circe": 3.0}


def test_overlap_dollars_cover_the_share_hours_only() -> None:
    h1, h2 = utc(2026, 10, 22, 14), utc(2026, 10, 22, 15)
    price = {"usd": 0.9, "marginal_usd_per_kwh": 0.15}
    b = agg(orion_rows=[orion(h1, "athena", 1.0)],  # h2: the house was metered, Orion was not
            house_rows=[{"hour_start": h1, "kwh": 6.0}, {"hour_start": h2, "kwh": 6.0}],
            price_rows=[{"hour_start": h1, **price}, {"hour_start": h2, **price}], periods=1)["buckets"][0]
    assert b["house_usd"] == pytest.approx(1.8)
    assert b["house_usd_overlap"] == pytest.approx(0.9) and b["orion_usd_overlap"] == pytest.approx(0.15)
    assert b["overlap_priced_hours"] == 1
    assert b["overlap_first_day"] and b["overlap_first_day"] == b["overlap_last_day"]


def span(source, first, last=None):
    return {"source": source, "first_hour": first, "last_hour": last}


def test_left_out_hours_skip_the_running_hour_and_count_blackouts() -> None:
    start = utc(2026, 10, 22, 6)  # local midnight
    rows = [orion(start + timedelta(hours=n), "athena", 0.5) for n in range(12) if n not in (3, 4)]
    rows.append(orion(start + timedelta(hours=12), "athena", 0.2, covered=1500.0))
    spans = [span("athena", utc(2026, 9, 22), utc(2026, 10, 22, 18))]
    b = agg(orion_rows=rows, periods=1, now=utc(2026, 10, 22, 18, 25), source_spans=spans)["buckets"][0]
    assert (b["left_out_hours"], b["partial_hours"]) == (2, 1)  # two blackout hours; the running hour is no gap
    full = [orion(start + timedelta(hours=n), "athena", 0.5) for n in range(11)] + [
        orion(start + timedelta(hours=11), "athena", 0.4, covered=3000.0)]  # the rollup is still finishing it
    assert agg(orion_rows=full, periods=1, now=utc(2026, 10, 22, 18, 5), source_spans=spans)["buckets"][0]["left_out_hours"] == 0


def test_hours_before_the_first_reading_are_not_left_out() -> None:
    first, now = utc(2026, 9, 22), utc(2026, 9, 24, 12, 30)
    rows = [orion(first + timedelta(hours=n), "athena", 0.5) for n in range(60) if n not in (10, 11)]
    year, month = (agg(orion_rows=rows, grain=g, periods=1, now=now, source_spans=[span("athena", first, now)])["buckets"][0]
                   for g in ("year", "month"))
    for b in (year, month):  # two lost hours, not the months before there was a meter
        assert (b["left_out_hours"], b["readings_start_day"]) == (2, "Sep 21")
    before, after = agg(orion_rows=rows, grain="day", periods=4, now=now, source_spans=[span("athena", first, now)])["buckets"][::3]
    assert (before["left_out_hours"], after["readings_start_day"]) == (0, None)


def test_silence_counts_from_the_end_of_the_last_hour_and_a_stopped_rollup_is_not_a_machine() -> None:
    started, last = utc(2026, 9, 22), utc(2026, 12, 13, 8)
    spans = [span("hecate", started, last), span("athena", started, utc(2026, 12, 13, 12))]
    assert agg(now=utc(2026, 12, 13, 12), source_spans=spans)["silent_sources"] == []
    late = agg(now=utc(2026, 12, 13, 12, 1), source_spans=spans)
    assert [s["source"] for s in late["silent_sources"]] == ["hecate"] and late["totals_stopped"] is False
    assert agg(now=utc(2026, 12, 14), source_spans=spans)["totals_stopped"] is True


def test_a_machine_whose_rows_stopped_is_named_with_its_last_hour(monkeypatch) -> None:
    now, started = utc(2026, 12, 15, 5, 30), utc(2026, 9, 22)
    spans = [span("cooling", started, utc(2026, 12, 15, 5)), span("hecate", started, utc(2026, 12, 13, 8)),
             span("athena", started, utc(2026, 12, 15, 3))]  # athena: the rollup is only a little late
    assert agg(now=now, source_spans=spans)["silent_sources"] == [
        {"source": "hecate", "last_hour": "2026-12-13T08:00:00Z", "last_label": "Dec 13 1am"}]
    monkeypatch.setattr(energy_routes, "_RETIRED_FROM", {"hecate": utc(2026, 12, 13, 9)})
    assert agg(now=now, source_spans=spans)["silent_sources"] == []


def test_machine_with_no_row_is_unmeasured_not_zero() -> None:
    h1, h2 = utc(2026, 10, 22, 14), utc(2026, 10, 22, 15)
    started = utc(2026, 9, 22)
    b = agg(orion_rows=[orion(h1, "athena", 0.5), orion(h1, "circe", 0.9), orion(h2, "athena", 0.5)],  # h2: no circe row
            house_rows=[{"hour_start": h1, "kwh": 4.0}, {"hour_start": h2, "kwh": 4.0}], periods=1,
            price_rows=[{"hour_start": h1, "usd": 0.4, "marginal_usd_per_kwh": 0.10}],
            source_spans=[span("athena", started), span("circe", started)])["buckets"][0]
    assert (b["overlap_hours"], b["partial_hours"], b["measured_hours"]) == (1, 1, 1)
    assert b["orion_share"] == pytest.approx(0.35)  # 1.4 of 4.0, never 1.9 of 8.0
    assert b["orion_usd_carried"] == pytest.approx(0.19)
    assert b["orion_usd_measured"] == pytest.approx(0.14)  # the average hour comes from whole hours only


@pytest.mark.parametrize("silent_days", [5, 9, 40])
def test_a_long_silent_machine_never_becomes_zero(silent_days) -> None:
    now = utc(2026, 12, 14)
    hours = [now - timedelta(hours=n) for n in range(1, 24 * 12)]
    cut = now - timedelta(days=silent_days)
    rows = [orion(h, "athena", 0.5) for h in hours] + [orion(h, "circe", 1.0) for h in hours if h < cut]
    b = agg(orion_rows=rows, house_rows=[{"hour_start": h, "kwh": 3.0} for h in hours], grain="month", periods=1, now=now,
            source_spans=[span("athena", utc(2026, 9, 22)), span("circe", utc(2026, 9, 22))])["buckets"][0]
    assert b["partial_hours"] == min(silent_days * 24, len(hours))
    assert b["orion_share"] == (pytest.approx(0.5) if silent_days < 12 else None)


def test_source_is_expected_from_its_first_reading_until_it_is_retired(monkeypatch) -> None:
    h = utc(2026, 10, 22, 14)
    rows = dict(orion_rows=[orion(h, "athena", 1.0)], house_rows=[{"hour_start": h, "kwh": 4.0}], periods=1)
    athena = span("athena", utc(2026, 9, 22))
    assert agg(**rows, source_spans=[athena, span("hecate", utc(2026, 10, 22, 15))])["buckets"][0]["overlap_hours"] == 1
    gone = span("atlas", utc(2026, 9, 22))
    assert agg(**rows, source_spans=[athena, gone])["buckets"][0]["overlap_hours"] == 0
    monkeypatch.setattr(energy_routes, "_RETIRED_FROM", {"atlas": utc(2026, 10, 10)})
    assert agg(**rows, source_spans=[athena, gone])["buckets"][0]["overlap_hours"] == 1


def test_carried_dollars_match_the_body_economy_rule() -> None:
    from orion.physiology.body import EnergyHour, EnergyPrice, priced_hours

    hours = [utc(2026, 10, 22, h) for h in range(8, 14)]
    prices = {hours[1]: 0.10, hours[3]: 0.13}
    rows = [orion(h, "athena", 1.0 + i) for i, h in enumerate(hours)]
    price_rows = [{"hour_start": h, "usd": 1.0, "marginal_usd_per_kwh": r} for h, r in prices.items()]
    b = agg(orion_rows=rows[1:], price_rows=price_rows, periods=1)["buckets"][0]
    dig = priced_hours([EnergyHour(h, 1.0 + i) for i, h in enumerate(hours)][1:],
                       [EnergyPrice(h, r) for h, r in prices.items()])
    assert b["orion_usd_carried"] == pytest.approx(sum(h.kwh * rate for h, rate, _ in dig))
    assert b["carried_hours"] == sum(how == "carried" for _, _, how in dig) == 3
    # hours[0] has no rate at or before it: unknown, not a smaller bill
    assert agg(orion_rows=rows, price_rows=price_rows, periods=1)["buckets"][0]["orion_usd_carried"] is None


def test_money_check_script_tells_agreement_from_mismatch_and_from_no_answer() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("check_energy_tab_money", REPO_ROOT / "scripts/check_energy_tab_money.py")
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    h = utc(2026, 10, 22, 14)
    tab = agg(orion_rows=[orion(h, "athena", 10.0)], price_rows=[{"hour_start": h, "usd": 2.0, "marginal_usd_per_kwh": 0.1}],
              grain="month", periods=1)
    body = lambda level, at="2026-10-22T18:00:00Z": {"generated_at": at, "limits": [{"constraint": "energy", "now": {"level": level}}]}  # noqa: E731
    assert [check.compare(tab, body(v), 0.10)[0] for v in (1.05, 1.2, None)] == [0, 1, 2]
    assert check.compare(tab, body(99.0, "2026-10-01T06:05:00Z"), 0.10)[0] == 2  # still last month's total
    assert check.compare({"ok": False}, body(1.0), 0.10)[0] == 2
    assert check.compare({"ok": True, "buckets": [{}]}, body(1.0), 0.10)[0] == 2  # a Hub older than this tab


def test_hour_grain_labels_and_window() -> None:
    out = agg(grain="hour", periods=3, now=utc(2026, 10, 22, 18, 30))
    assert [b["label"] for b in out["buckets"]] == ["Oct 22 10am", "Oct 22 11am", "Oct 22 12pm"]
    assert out["window_start"] == "2026-10-22T16:00:00Z" and out["window_end"] == "2026-10-22T19:00:00Z"


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(energy_routes.router)
    return TestClient(app)


def test_route_caps_periods_and_rejects_unknown_grain(client, monkeypatch) -> None:
    seen = {}

    async def fake_query(start, end):
        seen["span"] = end - start
        return [], [], [], []

    monkeypatch.setattr(energy_routes, "_orion_query", fake_query)
    body = client.get("/api/energy/orion", params={"grain": "year", "periods": 500}).json()
    assert body["ok"] is True and body["periods"] == 10 and len(body["buckets"]) == 10
    assert seen["span"] > timedelta(days=9 * 365)
    assert client.get("/api/energy/orion", params={"grain": "fortnight"}).status_code == 422


def test_route_reports_unavailable_without_inventing_numbers(client, monkeypatch) -> None:
    async def broken(start, end):
        raise RuntimeError("db down")

    monkeypatch.setattr(energy_routes, "_orion_query", broken)
    body = client.get("/api/energy/orion").json()
    assert body["ok"] is False and body["buckets"] == []
