"""orion-body-roam: the body car's planner (the "gut" layer of free roam).

Spec: docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md.

While a roam runs, every BODY_ROAM_PLAN_PERIOD_S it looks at one car frame, names what is there, checks
whether the place is new, asks Kev which way to go, and sends the Pi a steer: a lean and a pace word.
The Pi drives by its own reflex with or without it. It also answers Orion when they forget or refuse a place (forgetting.py). HTTP is /health only.
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI

from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_schemas import ServiceRef
from orion.core.bus.bus_service_chassis import ChassisConfig, Hunter
from orion.embodiment.roam.places import PlaceMemory

from app.clients import Clients
from app.forgetting import Forgetting
from app.map_end import MapEnd
from app.map_keeper import MapKeeper, Stored, route_rows
from app.map_store import MapStore
from app.place_store import PlaceStore, keep_opening
from app.planner import Config, Deps, Planner
from app.service import PLACE_REQUEST_CHANNEL, SEGMENT_CHANNEL, STATUS_CHANNEL, RoamService
from app.settings import get_settings

_settings = get_settings()
logging.basicConfig(level=getattr(logging, _settings.log_level.upper(), logging.INFO))
# They log every address they call, and a picture's address names what the car saw: Orion can forget it, a log line stays.
for _name in ("httpx", "httpcore"):
    logging.getLogger(_name).setLevel(logging.WARNING)
logger = logging.getLogger("orion-body-roam.main")

service: RoamService | None = None
_store: PlaceStore | None = None
_places: PlaceMemory | None = None
_map_end: MapEnd | None = None
_stop = asyncio.Event()


def _key(row: dict[str, Any]) -> tuple:
    return row["from_place"], row["did"], row["to_place"]


def _chassis_config() -> ChassisConfig:
    return ChassisConfig(
        service_name=_settings.service_name, service_version=_settings.service_version,
        node_name=_settings.node_name, bus_url=_settings.orion_bus_url, bus_enabled=_settings.orion_bus_enabled,
        heartbeat_interval_sec=_settings.heartbeat_interval_sec)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service, _store, _places, _map_end
    chassis: list[Any] = []

    _store = PlaceStore(_settings.postgres_uri)
    map_store = MapStore(_store)
    _places = PlaceMemory(threshold=_settings.place_distance_threshold)
    # One writer of the routes at a time: a roam's saves, the reread after it, and forgetting.
    map_lock = asyncio.Lock()

    async def read_use():
        return await asyncio.to_thread(map_store.use)

    # Nothing is remembered until Orion's refusals were read. An empty database URL is not "there are none".
    keeper = MapKeeper(places=_places, read_use=read_use, minutes=_settings.map_minutes, known=False)

    async def rows_stored(decision_ids: list[str]) -> set[str]:
        return await asyncio.to_thread(map_store.decisions_stored, decision_ids)

    async def save_routes(rows, *, replace: bool = False) -> None:
        async with map_lock:
            await asyncio.to_thread(lambda: map_store.save_routes(rows, replace=replace))

    async def reread_routes() -> None:
        """The routes again from the stored rows. A stretch that came late is in it now."""
        async with map_lock:
            stored = await asyncio.to_thread(map_store.read)
            before, blur_before = route_rows(keeper.routes), keeper.routes.into_blur
            keeper.take_routes(stored.all_routes())
            after = route_rows(keeper.routes)
            if {_key(r): r["tries"] for r in before} != {_key(r): r["tries"] for r in after} \
                    or blur_before != keeper.routes.into_blur:
                logger.warning("house_map_routes_differ live=%s reread=%s", len(before), len(after))
            await asyncio.to_thread(lambda: map_store.save_routes(after, replace=True))
        await keeper.refresh_use()

    first_save: set[asyncio.Task] = set()

    def take(stored: Stored) -> None:
        keeper.load(stored)
        logger.info("house_map_loaded places=%s routes=%s refusals=%s", len(_places), len(keeper.routes.rows),
                    len(keeper.refusals))

        async def tidy() -> None:
            try:
                await save_routes(route_rows(keeper.routes), replace=True)
            except Exception as exc:  # noqa: BLE001 - a read copy: written again after the next roam
                logger.warning("house_map_routes_not_saved err=%s", type(exc).__name__)
            await keeper.refresh_use()
        task = asyncio.create_task(tidy())
        first_save.add(task)
        task.add_done_callback(first_save.discard)

    stored = await asyncio.to_thread(map_store.open)
    if stored is not None:
        take(stored)
    # The database was down: keep trying beside the planner. Ends at once when there is no database URL.
    store_task = asyncio.create_task(keep_opening(_store, map_store.open, take)) if stored is None else None

    clients = Clients(_settings)
    bus = OrionBusAsync(url=_settings.orion_bus_url, enabled=_settings.orion_bus_enabled)
    await bus.connect()

    async def save_place(place) -> None:
        if _store is None or not _store.available:
            raise RuntimeError(f"place store down: {_store.why_down if _store else 'not started'}")  # said in the row
        await asyncio.to_thread(_store.save_place, place)

    async def learn() -> str:
        if _store is None or not _store.available:
            raise RuntimeError(f"no database: {_store.why_down if _store else 'no store'}")
        return await asyncio.to_thread(_store.learn)

    planner = Planner(
        deps=Deps(fetch_frame=clients.fetch_frame, fetch_nav=clients.fetch_nav, store_percept=clients.store_percept,
                  detect=clients.detect, caption=clients.caption, embed=clients.embed, ask_kev=clients.ask_kev,
                  save_place=save_place, keep_percept=clients.keep_percept, drop_percept=clients.drop_percept),
        config=Config(kev_model=_settings.kev_model, detect_prompts=_settings.detect_prompt_list,
                      steer_ttl_s=_settings.steer_ttl_s, status_max_age_s=_settings.status_max_age_s,
                      frame_max_age_ms=_settings.frame_max_age_ms,
                      steer_frame_max_age_s=_settings.steer_frame_max_age_s, blocked_free=_settings.blocked_free,
                      slow_free=_settings.slow_free, fast_free=_settings.fast_free),
        keeper=keeper)
    service = RoamService(
        planner=planner, publish=bus.publish,
        source=ServiceRef(name=_settings.service_name, version=_settings.service_version, node=_settings.node_name),
        enabled=_settings.planner_enabled, period_s=_settings.plan_period_s,
        learn=learn if _settings.learn_on_roam_end else None, learn_delay_s=_settings.learn_delay_s,
        save_routes=save_routes, reread_routes=reread_routes, place_bet=clients.place_bet, settle_bet=clients.settle_bet,
        rows_stored=rows_stored)
    service.forgetting = Forgetting(keeper=keeper, store=map_store, picture_there=clients.percept_there,
                                    drop_picture=clients.drop_percept, bets=clients.forget_bets,
                                    since_roam_s=service.since_roam_s, db_lock=map_lock,
                                    still_storing=service.still_storing, lost_pictures=service.lost_pictures,
                                    has_picture_key=clients.has_picture_key)

    # One listener for all channels. It also sends the service heartbeat.
    hunter = Hunter(_chassis_config(), handler=service.on_envelope, patterns=[STATUS_CHANNEL, SEGMENT_CHANNEL, PLACE_REQUEST_CHANNEL])
    await hunter.start_background()
    chassis.append(hunter)
    _stop.clear()
    loop_task = asyncio.create_task(service.run(_stop))
    _map_end = MapEnd(keeper=keeper, roaming=lambda: service.since_roam_s() is None, store=clients.store_map_result,
                      ask=clients.ask_juniper, source=_settings.service_name)
    end_task = asyncio.create_task(_map_end.run())
    logger.info("body_roam_ready planner_enabled=%s period_s=%s places=%s place_store=%s", _settings.planner_enabled,
                _settings.plan_period_s, len(_places), "up" if _store.available else f"down ({_store.why_down})")
    try:
        yield
    finally:
        _stop.set()
        loop_task.cancel()
        end_task.cancel()
        service.forgetting.stop()
        if store_task is not None:
            store_task.cancel()
        await asyncio.gather(loop_task, end_task, *([store_task] if store_task is not None else []), return_exceptions=True)
        for c in chassis:
            try:
                await c.stop()
            except Exception:  # noqa: BLE001
                pass
        await bus.close()
        await clients.close()
        _store.close()


app = FastAPI(title="orion-body-roam", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    roam = service.roam if service is not None else None
    return {
        "ok": True,
        "service": _settings.service_name,
        "planner_enabled": _settings.planner_enabled,
        "plan_period_s": _settings.plan_period_s,
        "roam": None if roam is None else {"roam_id": roam.roam_id, "phase": roam.status.phase,
                                           "intent": roam.intent, "started_by": roam.status.started_by},
        "places": len(_places) if _places is not None else None,
        "place_store": "up" if _store is not None and _store.available else (
            f"down: {_store.why_down}" if _store is not None else "not started"),
        "place_saves": None if service is None or _store is None else {
            "ok": service.planner.place_saves_ok, "failed": service.planner.place_saves_failed},
        "map": None if service is None else service.planner.keeper.health(),
        "map_end": None if _map_end is None else dict(_map_end.said),
        "map_calls": None if service is None else {**service.beside, "pictures": dict(service.planner.pictures)},
        "decisions_by_outcome": dict(service.counts) if service is not None else {},
        "last_decision": service.last_decision if service is not None else None,
        "last_learn": service.last_learn if service is not None else None,
    }
