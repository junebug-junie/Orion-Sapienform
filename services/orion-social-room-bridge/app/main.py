from __future__ import annotations

import hashlib
import hmac
import logging
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

from fastapi import FastAPI, Header, HTTPException, Request

from orion.core.bus.bus_service_chassis import ChassisConfig, HeartbeatOnly

from .service import SocialRoomBridgeService
from .settings import settings

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="[SOCIAL_BRIDGE] %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger("orion-social-room-bridge")

service = SocialRoomBridgeService(settings=settings)
heartbeat_chassis: HeartbeatOnly | None = None


def build_heartbeat_chassis() -> HeartbeatOnly:
    """Own, independent bus connection publishing SystemHealthV1 to orion:system:health
    every heartbeat_interval_sec. Deliberately separate from `service`'s own bus
    connection (see docs/superpowers/specs/2026-07-24-service-heartbeat-node-telemetry-design.md)."""
    return HeartbeatOnly(
        ChassisConfig(
            service_name=settings.service_name,
            service_version=settings.service_version,
            node_name=settings.node_name,
            bus_url=settings.orion_bus_url,
            bus_enabled=settings.orion_bus_enabled,
            heartbeat_interval_sec=settings.heartbeat_interval_sec,
        )
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    global heartbeat_chassis
    await service.start()
    try:
        heartbeat_chassis = build_heartbeat_chassis()
        await heartbeat_chassis.start_background()
        logger.info(
            "system_health_heartbeat_started service=%s interval_sec=%s",
            settings.service_name,
            settings.heartbeat_interval_sec,
        )
    except Exception as exc:
        logger.warning("system_health_heartbeat_start_failed error=%s", exc)
        heartbeat_chassis = None
    try:
        yield
    finally:
        if heartbeat_chassis is not None:
            try:
                await heartbeat_chassis.stop()
            except Exception as exc:
                logger.warning("system_health_heartbeat_stop_error error=%s", exc)
            heartbeat_chassis = None
        await service.stop()


app = FastAPI(title=settings.app_name, lifespan=lifespan)


def _normalize_signature(value: str | None, *, prefix: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    normalized_prefix = str(prefix or "").strip().lower()
    if normalized_prefix and raw.lower().startswith(normalized_prefix):
        return raw[len(normalized_prefix) :].strip()
    return raw


def _verify_webhook_hmac_signature(payload: bytes, *, secret: str, signature: str | None, prefix: str) -> bool:
    secret_value = str(secret or "").strip()
    if not secret_value:
        return True
    provided = _normalize_signature(signature, prefix=prefix)
    if not provided:
        return False
    expected = hmac.new(secret_value.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    return hmac.compare_digest(provided, expected)


@app.get("/health")
async def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "service": settings.service_name,
        "version": settings.service_version,
        "platform": settings.social_bridge_platform,
    }


@app.get("/ledger")
async def ledger() -> Dict[str, Any]:
    """Each thread, who waits in it, since when, and which lane has it. No message text. ``became_since_start``: what became of
    Orion's turns, so that a silence they chose can be told from a check that could not run."""
    return {"answering": settings.social_bridge_enabled, "dry_run": settings.social_bridge_dry_run, "rebuilt": service.answers.ready,
            "became_since_start": dict(service.answers.became), "checks_failing_in_a_row": service.answers.checks_failing,
            "threads": service.ledger.snapshot()}


@app.post("/webhooks/callsyne/room-message")
async def callsyne_room_message(
    request: Request,
    payload: Dict[str, Any],
    x_callsyne_webhook_token: Optional[str] = Header(None),
) -> Dict[str, Any]:
    if settings.callsyne_webhook_token and x_callsyne_webhook_token != settings.callsyne_webhook_token:
        raise HTTPException(status_code=401, detail="invalid_callsyne_webhook_token")
    signature_header = request.headers.get(settings.callsyne_webhook_signature_header)
    raw_body = await request.body()
    if not _verify_webhook_hmac_signature(
        raw_body,
        secret=settings.callsyne_webhook_hmac_secret,
        signature=signature_header,
        prefix=settings.callsyne_webhook_signature_prefix,
    ):
        raise HTTPException(status_code=401, detail="invalid_callsyne_webhook_signature")
    return await service.accept(payload)
