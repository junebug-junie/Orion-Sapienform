"""`GET /api/embodiment/map`: the car's house map for the embodiment panel. Read-only.

Spec: docs/superpowers/specs/2026-12-29-body-house-map-design.md (parts 2, 3, 7 and 9).
Page: static/js/embodiment-map.js, drawn inside static/js/embodiment-panel.js.

One answer, and each part names its own state, so one part that is down never hides or zeroes another:

- places: from body_place. Never the embedding.
- routes: from body_place_route, the live version only.
- refused: how many places Orion refused. The count only: a refusal is not described, not even by its id.
- where: the newest belief of the running roam, or of the last one.
- minutes: how much driving the map may still write for. The planner's own /health says it (HUB_BODY_ROAM_URL).
  When it does not answer the minutes are unknown. They are never worked out here.

Reading is open to Orion too, like the panel's other reads.
"""
from __future__ import annotations

import asyncio
import math
from typing import Any, Dict, List, Optional

from fastapi import APIRouter

from . import embodiment_panel_routes as panel

router = APIRouter(prefix="/api/embodiment", tags=["embodiment"])

ROUTE_VERSION = "live"
PLACES_MAX = 60      # the most looked-at ones. More dots than this can not be read on a phone
ROUTES_MAX = 400
LOOKS_READ = 40      # about two minutes of looks
HEALTH_TIMEOUT_S = 2.0
RUNNING_PHASES = ("cruising", "avoiding", "escaping", "holding")
MAP_STATES = ("writing", "ended", "unknown")

PLACES_SQL = """
SELECT place_id, first_seen_at, last_seen_at, visits, caption
FROM body_place
ORDER BY visits DESC, place_id
LIMIT :limit
"""

ROUTES_SQL = """
SELECT from_place, did, did_from, to_place, tries, troubles, seconds_p50, last_at
FROM body_place_route
WHERE map_version = :version
ORDER BY tries DESC, from_place, did, to_place
LIMIT :limit
"""

LOOKS_SQL = """
SELECT decision_id, roam_id, decided_at, place_id, place_sure, belief, place_refused, map_state
FROM body_roam_decision
WHERE roam_id = COALESCE(CAST(:roam_id AS text),
                         (SELECT roam_id FROM body_roam_decision ORDER BY decided_at DESC LIMIT 1))
ORDER BY decided_at DESC
LIMIT :limit
"""


def _planner_url() -> str:
    from scripts.settings import settings

    return str(settings.HUB_BODY_ROAM_URL or "").strip().rstrip("/")


def _count(table: str) -> Dict[str, Any]:
    read = panel._read(table, f"SELECT count(*) AS n FROM {table}", {})
    return {**panel._part(read), "n": int(read["rows"][0]["n"]) if read["state"] == "ok" and read["rows"] else None}


def read_places() -> Dict[str, Any]:
    read = panel._read("body_place", PLACES_SQL, {"limit": PLACES_MAX})
    rows = [{**r, "visits": int(r.get("visits") or 0), "first_seen_at": panel._iso(r.get("first_seen_at")),
             "last_seen_at": panel._iso(r.get("last_seen_at"))} for r in read["rows"]]
    return {**panel._part(read), "count": _count("body_place")["n"], "places": rows}


def read_routes() -> Dict[str, Any]:
    read = panel._read("body_place_route", ROUTES_SQL, {"version": ROUTE_VERSION, "limit": ROUTES_MAX})
    return {**panel._part(read), "routes": [{**r, "last_at": panel._iso(r.get("last_at"))} for r in read["rows"]]}


def belief_view(value: Any) -> Optional[Dict[str, float]]:
    """Place -> chance, likeliest first. None when the row holds none."""
    value = panel._json(value)
    if not isinstance(value, dict):
        return None
    chances = {str(k): float(v) for k, v in value.items()
               if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0.0 <= v <= 1.0}
    return dict(sorted(chances.items(), key=lambda kv: (-kv[1], kv[0]))) or None


def running_roam_id() -> Optional[str]:
    """The roam the car says is running now, or None."""
    roam = panel.roam_panel_cache.snapshot()["roam"]
    status = roam.get("status") or {}
    return status.get("roam_id") if roam["state"] == "live" and status.get("phase") in RUNNING_PHASES else None


def read_where(*, running: Optional[str]) -> Dict[str, Any]:
    """The newest belief of the running roam, else of the last one, and what the newest look says about the map."""
    read = panel._read("body_roam_decision", LOOKS_SQL, {"roam_id": running, "limit": LOOKS_READ})
    if read["state"] != "ok" and running is None:
        return {**panel._part(read), "roam_id": None, "running": False, "look": None, "last_look_refused": False,
                "map_state": None}
    rows = {r["decision_id"]: r for r in read["rows"]}
    if running is not None:
        # The stored row can come a moment later. Only while a roam runs: a place can not be forgotten then, so a
        # belief the Hub still holds in memory never brings a forgotten one back.
        for d in panel.roam_panel_cache.decisions():
            if d["roam_id"] == running:
                rows.setdefault(d["decision_id"], d)
    looks = sorted(rows.values(), key=lambda r: panel._iso(r.get("decided_at")) or "", reverse=True)
    newest = next((r for r in looks if belief_view(r.get("belief"))), None)
    # A look with no place at all (no frame, vision down) says nothing about a refusal.
    placed = next((r for r in looks if r.get("place_refused") or r.get("place_id")), None)
    return {
        "state": "ok", "roam_id": looks[0]["roam_id"] if looks else running, "running": running is not None,
        "look": None if newest is None else {
            "decided_at": panel._iso(newest.get("decided_at")),
            "age_s": panel._age_s(panel._ts(newest.get("decided_at")), panel._utcnow()),
            "place_id": newest.get("place_id"), "belief": belief_view(newest.get("belief")),
            "place_sure": None if newest.get("place_sure") is None else bool(newest["place_sure"]),
        },
        "last_look_refused": bool(placed and placed.get("place_refused")),
        "map_state": next((r["map_state"] for r in looks if r.get("map_state") in ("writing", "ended")), None),
    }


def minutes_view(health: Any) -> Dict[str, Any]:
    """The "map" part of the planner's /health, checked. Anything missing stays missing."""
    said = health.get("map") if isinstance(health, dict) else None
    if not isinstance(said, dict) or said.get("state") not in MAP_STATES:
        return _minutes_unknown("the planner does not say: it runs a version from before the map")

    def number(key: str) -> Optional[float]:
        v = said.get(key)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None

    return {"state": said["state"], "used": number("minutes_used"), "allowed": number("minutes_allowed"),
            "left": number("minutes_left"), "ends_at": panel._iso(said.get("ends_at")),
            "reason": str(said["why_unknown"])[:200] if said.get("why_unknown") else None}


def _minutes_unknown(reason: str) -> Dict[str, Any]:
    return {"state": "unknown", "used": None, "allowed": None, "left": None, "ends_at": None, "reason": reason}


async def read_minutes() -> Dict[str, Any]:
    url = _planner_url()
    if not url:
        return _minutes_unknown("the Hub has no address for the planner (HUB_BODY_ROAM_URL is empty)")
    try:
        resp = await asyncio.wait_for(panel._http().get(f"{url}/health"), timeout=HEALTH_TIMEOUT_S)
        if resp.status_code != 200:
            return _minutes_unknown(f"the planner answered HTTP {resp.status_code}")
        return minutes_view(resp.json())
    except Exception as exc:  # noqa: BLE001 - the planner is down or slow: say so, keep the rest of the map
        return _minutes_unknown(f"the planner did not answer ({type(exc).__name__})")


def read_stored() -> Dict[str, Any]:
    routes = read_routes()
    if routes["state"] == "not_there_yet":
        # The same migration makes the routes table and the belief columns.
        where: Dict[str, Any] = {"state": "not_there_yet", "reason": routes["reason"], "roam_id": None, "running": False,
                                 "look": None, "last_look_refused": False, "map_state": None}
    else:
        where = read_where(running=running_roam_id())
    return {"places": read_places(), "routes": routes, "refused": _count("body_place_refused"), "where": where}


@router.get("/map")
async def embodiment_map() -> Dict[str, Any]:
    stored, minutes = await asyncio.gather(asyncio.to_thread(read_stored), read_minutes())
    return {**stored, "minutes": minutes}


__all__: List[str] = ["router"]
