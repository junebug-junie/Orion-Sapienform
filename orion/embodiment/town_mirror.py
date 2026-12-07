"""Public feed → closed town templates (living-world design §5).

Never imports Juniper private situational context. Weather polls only an
operator-configured public provider URL + town region. Digest titles/summaries
never become town speech; only fixed template titles are used (LLM paraphrase
deferred — fixed titles always clear personal-terms / entity checks).
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from typing import Any

from pathlib import Path

from orion.privacy import personal_terms as _pt
from orion.privacy.personal_terms import line_hits, load_denylist

_DENY = Path(__file__).resolve().parents[2] / _pt.DENYLIST_REL
from orion.schemas.town_sim import TownEffectV1, TownSimEventRequestV1, TownSourceRefV1

log = logging.getLogger(__name__)

# Real digest categories → template. Politics/crime deliberately absent.
CATEGORY_MAP = {
    "economy": "economy",
    "business": "business",
    "science": "science",
    "space": "space",
    "health": "health",
    # Live world-pulse category ids
    "science_climate_energy": "science",
    "healthcare_mental_health": "health",
    "ai_technology": "science",
    "hardware_compute_gpu": "business",
}

TEMPLATES: dict[str, tuple[str, str, list[dict[str, Any]]]] = {
    "economy": (
        "late_shipment",
        "A parts shipment is running late.",
        [{"op": "fact_set", "target": "shipment.cancelled", "value": True}],
    ),
    "business": (
        "price_shift",
        "Supplies at the diner are running low.",
        [{"op": "stock_delta", "target": "diner.coffee", "value": -1}],
    ),
    "science": (
        "rumor",
        "There is a new idea to discuss in the square.",
        [],
    ),
    "space": (
        "rumor",
        "There is news from the sky to discuss in the square.",
        [],
    ),
    "health": (
        "bug_going_around",
        "The town is taking a quiet rest day.",
        [{"op": "need_delta", "target": "cam_lin.rest", "value": -0.05}],
    ),
}

WEATHER_EFFECTS = {
    "hot": [
        {"op": "place_flag", "target": "square|hot", "value": True},
        {"op": "stock_delta", "target": "diner.coffee", "value": -1},
    ],
    "cold": [
        {"op": "place_flag", "target": "square|cold", "value": True},
        {"op": "need_delta", "target": "cam_lin.rest", "value": -0.05},
    ],
    "storm": [
        {"op": "place_flag", "target": "square|storm", "value": True},
        {"op": "need_delta", "target": "sofia_bell.social", "value": -0.05},
    ],
    "smoke": [
        {"op": "place_flag", "target": "square|smoke", "value": True},
        {"op": "need_delta", "target": "mara_vale.rest", "value": -0.05},
    ],
}


def _title_clean(title: str) -> bool:
    """True when the title has no personal-term hits."""
    hashes, _allow = load_denylist(_DENY)
    return not line_hits(title, hashes)


def digest_request(item: dict[str, Any], world_id: str) -> TownSimEventRequestV1 | None:
    """Map a digest item to a mirror event, or None if category is blocked/unknown."""
    raw = str(item.get("category") or "").lower().strip()
    mapped = CATEGORY_MAP.get(raw)
    if mapped is None or mapped not in TEMPLATES:
        return None
    item_id = str(item.get("item_id") or "").strip()
    if not item_id:
        return None
    kind, title, effects = TEMPLATES[mapped]
    if not _title_clean(title):
        log.warning("mirror digest template title failed personal-terms gate")
        return None
    key = hashlib.sha256(f"digest:{item_id}".encode()).hexdigest()
    return TownSimEventRequestV1(
        correlation_id=key,
        world_id=world_id,
        source="mirror",
        kind=kind,
        title=title,
        effects=[TownEffectV1(**e) for e in effects],
        source_ref=TownSourceRefV1(kind="digest", id=item_id),
        requested_by="town_mirror",
    )


def weather_request(
    observation: dict[str, Any],
    world_id: str,
    provider: str,
    region: str,
) -> tuple[TownSimEventRequestV1, dict[str, Any]] | None:
    """Build a weather mirror request + immutable snapshot fields.

    Observation contract (public JSON only):
      observed_at: ISO-8601 with timezone
      condition: hot | cold | storm | smoke
    Missing/stale/future observations return None. Never accepts private fields
    into the snapshot beyond the allow-list.
    """
    provider = (provider or "").strip()
    region = (region or "").strip()
    if not provider or not region:
        return None
    try:
        observed = datetime.fromisoformat(str(observation["observed_at"]).replace("Z", "+00:00"))
        if observed.tzinfo is None:
            return None
        age = (datetime.now(timezone.utc) - observed).total_seconds()
        if age < 0 or age > 21600:
            return None
        condition = str(observation["condition"])
        if condition not in WEATHER_EFFECTS:
            return None
    except (KeyError, TypeError, ValueError):
        return None

    fields = {
        "provider": provider,
        "region": region,
        "observed_at": observed.isoformat(),
        "condition": condition,
    }
    sid = hashlib.sha256(
        json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    title = f"The town has {condition} weather."
    if not _title_clean(title):
        return None
    request = TownSimEventRequestV1(
        correlation_id=sid,
        world_id=world_id,
        source="mirror",
        kind="weather_spell",
        title=title,
        effects=[TownEffectV1(**e) for e in WEATHER_EFFECTS[condition]],
        source_ref=TownSourceRefV1(kind="weather", id=sid),
        requested_by="town_mirror",
    )
    snapshot = {
        **fields,
        "snapshot_id": sid,
        "acquired_at": datetime.now(timezone.utc).isoformat(),
        "provider_url": provider,
    }
    return request, snapshot
