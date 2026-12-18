"""The public forecast becomes one of four town spells, or nothing."""
from __future__ import annotations

from orion.embodiment.town_weather import (
    STORM_CODES,
    condition_from_current,
    observation_from_forecast,
)


def test_storm_beats_temperature():
    assert condition_from_current({"weather_code": 95, "temperature_2m": 90}) == "storm"
    assert condition_from_current({"weather_code": 95, "temperature_2m": 20}) == "storm"


def test_clear_hot_and_cold():
    assert condition_from_current({"weather_code": 0, "temperature_2m": 90}) == "hot"
    assert condition_from_current({"weather_code": 1, "temperature_2m": 40}) == "cold"
    assert condition_from_current({"weather_code": 0, "temperature_2m": 80}) == "hot"
    assert condition_from_current({"weather_code": 0, "temperature_2m": 55}) == "cold"


def test_mild_hour_is_not_a_spell():
    assert condition_from_current({"weather_code": 1, "temperature_2m": 70}) is None
    assert condition_from_current({"weather_code": 61, "temperature_2m": 60}) is None
    assert condition_from_current({"weather_code": 0, "temperature_2m": 55.1}) is None
    assert condition_from_current({"weather_code": 0, "temperature_2m": 79.9}) is None


def test_heavy_rain_is_a_storm():
    assert 65 in STORM_CODES
    assert condition_from_current({"weather_code": 65, "temperature_2m": 60}) == "storm"


def test_bad_current_is_not_a_spell():
    assert condition_from_current({}) is None
    assert condition_from_current({"weather_code": "nope", "temperature_2m": 90}) is None


def test_this_path_never_emits_smoke():
    for code in range(100):
        for temp in (10, 40, 55, 70, 80, 100):
            assert condition_from_current(
                {"weather_code": code, "temperature_2m": temp}
            ) != "smoke"


def test_live_forecast_minute_is_read_as_utc():
    """Open-Meteo with timezone=UTC returns timezone GMT and a naive minute."""
    out = observation_from_forecast(
        {
            "timezone": "GMT",
            "current": {
                "time": "2026-12-18T08:15",
                "interval": 900,
                "weather_code": 0,
                "temperature_2m": 90.0,
            },
        }
    )
    assert out == {
        "observed_at": "2026-12-18T08:15:00+00:00",
        "condition": "hot",
    }


def test_reject_reason_names_future_and_stale():
    from datetime import datetime, timedelta, timezone

    from orion.embodiment.town_weather import reject_reason

    future = (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat()
    stale = (datetime.now(timezone.utc) - timedelta(hours=7)).isoformat()
    assert reject_reason({"observed_at": future, "condition": "hot"}) == "future"
    assert reject_reason({"observed_at": stale, "condition": "cold"}) == "stale"
    assert reject_reason({"observed_at": "2026-12-18T08:15", "condition": "hot"}) == "naive_time"
    assert reject_reason({"observed_at": datetime.now(timezone.utc).isoformat(), "condition": "hot"}) is None


def test_naive_time_is_read_as_utc():
    out = observation_from_forecast(
        {
            "current": {
                "time": "2026-12-18T07:00:00",
                "weather_code": 0,
                "temperature_2m": 90,
            }
        }
    )
    assert out == {
        "observed_at": "2026-12-18T07:00:00+00:00",
        "condition": "hot",
    }


def test_offset_time_is_shifted_to_utc():
    out = observation_from_forecast(
        {
            "current": {
                "time": "2026-12-18T00:00:00-07:00",
                "weather_code": 0,
                "temperature_2m": 40,
            }
        }
    )
    assert out["observed_at"].startswith("2026-12-18T07:00:00")
    assert out["condition"] == "cold"


def test_missing_current_is_nothing():
    assert observation_from_forecast({}) is None
    assert observation_from_forecast({"current": "no"}) is None
    assert observation_from_forecast(
        {"current": {"weather_code": 0, "temperature_2m": 90}}
    ) is None


def test_mild_forecast_publishes_no_observation():
    assert observation_from_forecast(
        {
            "current": {
                "time": "2026-12-18T07:00:00Z",
                "weather_code": 1,
                "temperature_2m": 70,
            }
        }
    ) is None
