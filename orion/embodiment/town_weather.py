"""Map the public Open-Meteo forecast into a town weather spell.

Chat already calls this feed (``orion/weather/openmeteo.py``) with
``ORION_SITUATION_WEATHER_LAT`` and ``ORION_SITUATION_WEATHER_LON``.
This module reads that same response. It does not read the house
situation brief.

The town only has four spells. Mild weather is not one of them, so it
returns nothing. Smoke is not in this forecast, so this path never emits it.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

# Same cuts the chat prompt uses for "take a jacket" and "hot car".
# services/orion-cortex-exec/app/settings.py
COLD_F = 55
HOT_F = 80

# WMO codes for a real storm: heavy rain, heavy snow, violent showers,
# thunderstorm. Light rain and ordinary cloud are not a storm.
STORM_CODES = frozenset({65, 67, 75, 82, 86, 95, 96, 99})


def _as_utc(raw: Any) -> Optional[datetime]:
    text = str(raw or "").strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def condition_from_current(current: dict[str, Any]) -> Optional[str]:
    """hot, cold, storm, or None when the hour is mild."""
    try:
        code = int(current["weather_code"])
        temp_f = float(current["temperature_2m"])
    except (KeyError, TypeError, ValueError):
        return None
    if code in STORM_CODES:
        return "storm"
    if temp_f >= HOT_F:
        return "hot"
    if temp_f <= COLD_F:
        return "cold"
    return None


def observation_from_forecast(payload: dict[str, Any]) -> Optional[dict[str, str]]:
    """The town's public observation, or None when there is no spell."""
    current = payload.get("current") if isinstance(payload, dict) else None
    if not isinstance(current, dict):
        return None
    observed = _as_utc(current.get("time"))
    condition = condition_from_current(current)
    if observed is None or condition is None:
        return None
    return {"observed_at": observed.isoformat(), "condition": condition}
