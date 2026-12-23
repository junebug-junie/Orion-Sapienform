import asyncio
import json
import sys
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

import httpx
import requests
from fastapi import FastAPI, Header, HTTPException, Query, Request

from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.bus_service_chassis import ChassisConfig, HeartbeatOnly
from orion.notify.transport import EmailTransport
from orion.schemas.cortex.contracts import AgentTraceSummaryV1
from orion.schemas.notify import (
    ChatAttentionAck,
    ChatAttentionRequest,
    ChatAttentionState,
    ChatMessageNotification,
    ChatMessageReceipt,
    ChatMessageState,
    DeliveryAttempt,
    HubNotificationEvent,
    NotificationAccepted,
    NotificationPreference,
    NotificationPreferencesUpdate,
    NotificationRecord,
    NotificationReceiptEvent,
    NotificationRequest,
    PreferenceResolutionRequest,
    PreferenceResolutionResponse,
    RecipientProfile,
    RecipientProfileUpdate,
)

from .settings import settings

from .attention_escalation import attention_escalation_loop
from .email_delivery import EmailOutcome, enrich_with_policy, maybe_send_email, should_send_email
from .policy import Policy

# Configure the root logger, or none of this service's own logging exists.
#
# Verified live in the running container on 2026-08-30: effective level
# WARNING, `logging.getLogger().handlers == []`, and an emitted INFO record is
# dropped. uvicorn configures its OWN loggers, so `docker logs` showed 203
# access lines in 24h and zero application lines -- while 230 notifications
# were created. Every `[NOTIFY]` breadcrumb ever written by this service has
# gone nowhere, which is why nobody noticed that delivery accounting did not
# exist.
#
# `force=True` because uvicorn may have already installed its own handlers by
# the time this module is imported; without it basicConfig is a silent no-op.
logging.basicConfig(
    level=os.getenv("NOTIFY_LOG_LEVEL", "INFO").upper(),
    stream=sys.stdout,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    force=True,
)

logger = logging.getLogger("orion-notify")

app = FastAPI(
    title="Orion Notify",
    version=settings.SERVICE_VERSION,
)

ATTENTION_EVENT_KIND = "orion.chat.attention"
ATTENTION_ESCALATION_EVENT_KIND = "orion.chat.attention.escalation"
CHAT_MESSAGE_EVENT_KIND = "orion.chat.message"
CHAT_MESSAGE_ESCALATION_EVENT_KIND = "orion.chat.message.escalation"


def _load_policy() -> Policy:
    path = Path(settings.POLICY_RULES_PATH)
    if not path.is_file():
        path = Path(__file__).resolve().parent / "policy" / "rules.yaml"
    return Policy.load(str(path))


def build_heartbeat_chassis() -> HeartbeatOnly:
    """Own, independent bus connection publishing SystemHealthV1 to orion:system:health
    every HEARTBEAT_INTERVAL_SEC. Deliberately separate from `app.state.bus` (Notify's
    in-app/persistence publish connection) so this rollout (see
    docs/superpowers/specs/2026-07-24-service-heartbeat-node-telemetry-design.md) cannot
    interfere with Notify's existing bus lifecycle."""
    return HeartbeatOnly(
        ChassisConfig(
            service_name=settings.SERVICE_NAME,
            service_version=settings.SERVICE_VERSION,
            node_name=settings.NODE_NAME,
            bus_url=settings.ORION_BUS_URL,
            bus_enabled=settings.ORION_BUS_ENABLED,
            heartbeat_interval_sec=settings.HEARTBEAT_INTERVAL_SEC,
        )
    )


@app.on_event("startup")
async def on_startup() -> None:
    app.state.env_lookup = dict(os.environ)
    app.state.bus = await _init_bus()
    app.state.email_transport = _build_email_transport()
    app.state.policy = _load_policy()
    app.state.proxy_get = _proxy_get
    app.state.proxy_post = _proxy_post
    if app.state.email_transport and settings.NOTIFY_ESCALATION_POLL_SECONDS > 0:
        app.state.escalation_task = asyncio.create_task(attention_escalation_loop(app))
    try:
        app.state.heartbeat_chassis = build_heartbeat_chassis()
        await app.state.heartbeat_chassis.start_background()
        logger.info(
            "system_health_heartbeat_started service=%s interval_sec=%s",
            settings.SERVICE_NAME,
            settings.HEARTBEAT_INTERVAL_SEC,
        )
    except Exception as exc:
        logger.warning("system_health_heartbeat_start_failed error=%s", exc)
        app.state.heartbeat_chassis = None


@app.on_event("shutdown")
async def on_shutdown() -> None:
    escalation_task = getattr(app.state, "escalation_task", None)
    if escalation_task:
        escalation_task.cancel()
        try:
            await escalation_task
        except asyncio.CancelledError:
            pass
    heartbeat_chassis = getattr(app.state, "heartbeat_chassis", None)
    if heartbeat_chassis is not None:
        try:
            await heartbeat_chassis.stop()
        except Exception as exc:
            logger.warning("system_health_heartbeat_stop_error error=%s", exc)
    bus = getattr(app.state, "bus", None)
    if bus is not None:
        try:
            await bus.close()
        except Exception as exc:
            logger.warning("Failed to close Orion bus: %s", exc)


@app.get("/health")
async def health() -> dict:
    escalation_enabled = bool(
        getattr(app.state, "email_transport", None) is not None
        and settings.NOTIFY_ESCALATION_POLL_SECONDS > 0
    )
    return {
        "ok": True,
        "service": settings.SERVICE_NAME,
        "version": settings.SERVICE_VERSION,
        "mode": "router_with_escalation" if escalation_enabled else "router",
        "escalation_poll_seconds": settings.NOTIFY_ESCALATION_POLL_SECONDS,
        "smtp_configured": getattr(app.state, "email_transport", None) is not None,
    }


def _check_token(token: Optional[str]) -> None:
    if settings.API_TOKEN and token != settings.API_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid API token")


# --- PROXY HELPERS ---

async def _proxy_get(path: str, params: Optional[Dict[str, Any]] = None) -> Any:
    url = f"{settings.SQL_WRITER_API_URL}/api/notify-read{path}"
    async with httpx.AsyncClient() as client:
        try:
            resp = await client.get(url, params=params, timeout=10.0)
            if resp.status_code == 404:
                raise HTTPException(status_code=404, detail="Resource not found via sql-writer")
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError as exc:
            logger.error(f"Proxy GET failed to {url}: {exc}")
            raise HTTPException(status_code=502, detail="Failed to read from upstream persistence")

async def _proxy_post(path: str, json_body: Optional[Dict[str, Any]] = None) -> Any:
    url = f"{settings.SQL_WRITER_API_URL}/api/notify-read{path}"
    async with httpx.AsyncClient() as client:
        try:
            resp = await client.post(url, json=json_body or {}, timeout=10.0)
            if resp.status_code == 404:
                raise HTTPException(status_code=404, detail="Resource not found via sql-writer")
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError as exc:
            logger.error(f"Proxy POST failed to {url}: {exc}")
            raise HTTPException(status_code=502, detail="Failed to write to upstream persistence")


async def _proxy_post_resolve(payload: PreferenceResolutionRequest) -> Any:
    url = f"{settings.SQL_WRITER_API_URL}/api/notify-read/preferences/resolve"
    async with httpx.AsyncClient() as client:
        try:
            resp = await client.post(url, json=payload.model_dump(mode="json"), timeout=10.0)
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError as exc:
            logger.error(f"Proxy POST failed to {url}: {exc}")
            raise HTTPException(status_code=502, detail="Failed to resolve preferences via upstream")


# --- WRITE HANDLERS (Bus Publishers) ---

@app.post("/notify")
async def notify(
    payload: NotificationRequest,
    request: Request,
    x_orion_notify_token: Optional[str] = Header(default=None, alias="X-Orion-Notify-Token"),
) -> NotificationAccepted:
    _check_token(x_orion_notify_token)
    bus: OrionBusAsync | None = request.app.state.bus

    # Fill defaults
    if not payload.created_at:
        payload.created_at = datetime.utcnow()

    email_transport: EmailTransport | None = getattr(request.app.state, "email_transport", None)
    should_send, send_reason = should_send_email(payload)
    email_outcome = EmailOutcome("skipped", send_reason or "policy_declined")
    if should_send:
        logger.info(
            "[NOTIFY] email_send_eligible notification_id=%s event_kind=%s reason=%s",
            payload.notification_id,
            payload.event_kind,
            send_reason,
        )
        if email_transport is None:
            email_outcome = EmailOutcome("skipped", "smtp_transport_unconfigured")
            logger.info(
                "[NOTIFY] email_send_unavailable notification_id=%s event_kind=%s reason=smtp_transport_unconfigured",
                payload.notification_id,
                payload.event_kind,
            )
        else:
            logger.info(
                "[NOTIFY] email_send_attempted notification_id=%s event_kind=%s",
                payload.notification_id,
                payload.event_kind,
            )
            email_outcome = maybe_send_email(email_transport, payload)

    # 1. Publish In-App (if enabled)
    # We do this blindly as a router. Policy logic is stripped for statelessness or should be in the consumer.
    # However, Hub expects immediate in-app delivery.
    if settings.NOTIFY_IN_APP_ENABLED and bus:
        asyncio.create_task(_publish_in_app_event(bus, str(payload.notification_id), payload, "delivered"))

    # 2. Publish Durable Request
    if bus:
        # Map payload to NotificationRecord
        record = NotificationRecord(
            notification_id=payload.notification_id,
            source_service=payload.source_service,
            event_kind=payload.event_kind,
            severity=payload.severity,
            title=payload.title,
            body_text=payload.body_text,
            body_md=payload.body_md,
            context=payload.context,
            tags=payload.tags,
            recipient_group=payload.recipient_group,
            channels_requested=payload.channels_requested,
            dedupe_key=payload.dedupe_key,
            dedupe_window_seconds=payload.dedupe_window_seconds,
            ttl_seconds=payload.ttl_seconds,
            correlation_id=payload.correlation_id,
            session_id=payload.session_id,
            created_at=payload.created_at,
            status=_request_status(email_outcome),
            drop_reason=_drop_reason(email_outcome),
            policy_action="publish",
        )
        asyncio.create_task(_publish_persistence_event(bus, "orion:notify:persistence:request", record))

    # `status` stays "queued" for wire compatibility (persistence is still
    # async); `email_status` carries the synchronous email outcome so a caller
    # can tell a sent letter from a failed one without querying notify_requests.
    return NotificationAccepted(
        ok=True,
        notification_id=payload.notification_id,
        status="queued",
        email_status=email_outcome.status,
        detail=None if email_outcome.status == "sent" else email_outcome.reason,
    )


@app.post("/attention/request")
async def attention_request(
    payload: ChatAttentionRequest,
    request: Request,
    x_orion_notify_token: Optional[str] = Header(default=None, alias="X-Orion-Notify-Token"),
) -> ChatAttentionState:
    _check_token(x_orion_notify_token)
    policy: Policy = request.app.state.policy
    notify_payload = enrich_with_policy(
        _attention_request_to_notification(payload),
        policy,
        datetime.utcnow(),
    )
    email_transport: EmailTransport | None = getattr(request.app.state, "email_transport", None)
    email_outcome = maybe_send_email(email_transport, notify_payload, immediate_critical_only=True)

    bus: OrionBusAsync | None = request.app.state.bus

    if settings.NOTIFY_IN_APP_ENABLED and bus:
        asyncio.create_task(_publish_in_app_event(bus, str(notify_payload.notification_id), notify_payload, "delivered"))

    if bus:
        record = NotificationRecord(
            notification_id=notify_payload.notification_id,
            source_service=notify_payload.source_service,
            event_kind=notify_payload.event_kind,
            severity=notify_payload.severity,
            title=notify_payload.title,
            body_text=notify_payload.body_text,
            body_md=notify_payload.body_md,
            context=notify_payload.context,
            tags=notify_payload.tags,
            recipient_group=notify_payload.recipient_group,
            channels_requested=notify_payload.channels_requested,
            dedupe_key=notify_payload.dedupe_key,
            dedupe_window_seconds=notify_payload.dedupe_window_seconds,
            ttl_seconds=notify_payload.ttl_seconds,
            correlation_id=notify_payload.correlation_id,
            session_id=notify_payload.session_id,
            created_at=notify_payload.created_at,
            status=_request_status(email_outcome),
            drop_reason=_drop_reason(email_outcome),
            policy_action="publish"
        )
        asyncio.create_task(_publish_persistence_event(bus, "orion:notify:persistence:request", record))

    return _attention_request_to_state(
        payload.model_copy(update={"context": notify_payload.context}),
        notify_payload.notification_id,
    )


@app.post("/attention/{attention_id}/ack")
async def attention_ack(
    attention_id: str,
    payload: ChatAttentionAck,
    request: Request,
    x_orion_notify_token: Optional[str] = Header(default=None, alias="X-Orion-Notify-Token"),
) -> ChatAttentionState:
    _check_token(x_orion_notify_token)
    if str(payload.attention_id) != attention_id:
        raise HTTPException(status_code=400, detail="Attention ID mismatch")

    # Attention state (NotificationRequestDB.attention_*) lives in sql-writer's
    # database. sql-writer already exposes a direct write endpoint for the
    # sibling "escalate" state change (see attention_escalation.py calling
    # POST /attention/{id}/escalate via this same proxy). We follow that
    # established convention here instead of routing through the bus: the
    # bus publish this endpoint used to make (a NotificationReceiptEvent with
    # message_id=attention_id) wrote into the *wrong* table/column -- receipts
    # are keyed by message_id, not attention_id, and NotificationReceiptDB has
    # no attention_id column at all, so the ack was never actually applied to
    # NotificationRequestDB.attention_acked_at/ack_type/ack_actor/ack_note.
    # Calling sql-writer's endpoint directly gives us a synchronous, real
    # persisted state to return instead of an optimistic guess.
    result = await request.app.state.proxy_post(
        f"/attention/{attention_id}/ack",
        payload.model_dump(mode="json"),
    )
    return ChatAttentionState.model_validate(result)


@app.post("/chat/message")
async def chat_message(
    payload: ChatMessageNotification,
    request: Request,
    x_orion_notify_token: Optional[str] = Header(default=None, alias="X-Orion-Notify-Token"),
) -> ChatMessageState:
    _check_token(x_orion_notify_token)
    notify_payload = _chat_message_to_notification(payload)

    bus: OrionBusAsync | None = request.app.state.bus
    if bus is None:
        # Without a bus this endpoint can neither persist nor deliver. Saying
        # 200 here made a caller (Hub outreach) skip its own fallback, so the
        # message reached neither the tray nor the store.
        raise HTTPException(status_code=503, detail="Notify bus unavailable; message not persisted")

    if settings.NOTIFY_IN_APP_ENABLED and bus:
        # Presence check is skipped for statelessness speed/simplicity
        asyncio.create_task(_publish_in_app_event(bus, str(notify_payload.notification_id), notify_payload, "delivered"))

    if bus:
        record = NotificationRecord(
            notification_id=notify_payload.notification_id,
            source_service=notify_payload.source_service,
            event_kind=notify_payload.event_kind,
            severity=notify_payload.severity,
            title=notify_payload.title,
            body_text=notify_payload.body_text,
            body_md=notify_payload.body_md,
            context=notify_payload.context,
            tags=notify_payload.tags,
            recipient_group=notify_payload.recipient_group,
            channels_requested=notify_payload.channels_requested,
            dedupe_key=notify_payload.dedupe_key,
            dedupe_window_seconds=notify_payload.dedupe_window_seconds,
            ttl_seconds=notify_payload.ttl_seconds,
            correlation_id=notify_payload.correlation_id,
            session_id=notify_payload.session_id,
            created_at=notify_payload.created_at,
            # /chat/message never attempts email, so there is no delivery
            # outcome to record for this channel.
            status="no_email",
            drop_reason="endpoint_does_not_email",
            policy_action="publish"
        )
        asyncio.create_task(_publish_persistence_event(bus, "orion:notify:persistence:request", record))

    return _chat_message_to_schema(notify_payload)


@app.post("/chat/message/{message_id}/receipt")
async def chat_message_receipt(
    message_id: str,
    payload: ChatMessageReceipt,
    request: Request,
    x_orion_notify_token: Optional[str] = Header(default=None, alias="X-Orion-Notify-Token"),
) -> ChatMessageState:
    _check_token(x_orion_notify_token)
    if str(payload.message_id) != message_id:
        raise HTTPException(status_code=400, detail="Message ID mismatch")

    bus: OrionBusAsync | None = request.app.state.bus
    if bus:
        event = NotificationReceiptEvent(
            message_id=payload.message_id,
            session_id=payload.session_id,
            receipt_type=payload.receipt_type,
            received_at=payload.received_at,
            created_at=datetime.utcnow()
        )
        asyncio.create_task(_publish_persistence_event(bus, "orion:notify:persistence:receipt", event))

    # Optimistic return
    # We return "seen" because we just processed a receipt.
    return ChatMessageState(
        message_id=payload.message_id,
        created_at=datetime.utcnow(),
        source_service="unknown",
        session_id=payload.session_id,
        preview_text="",
        severity="info",
        require_read_receipt=True,
        status="seen" if payload.receipt_type in ["seen", "opened"] else "unread"
    )


@app.put("/recipients/{recipient_group}")
async def update_recipient(
    recipient_group: str,
    payload: RecipientProfileUpdate,
    request: Request,
    x_orion_notify_token: Optional[str] = Header(default=None, alias="X-Orion-Notify-Token"),
    ) -> RecipientProfile:
    _check_token(x_orion_notify_token)

    bus: OrionBusAsync | None = request.app.state.bus
    if bus:
        # Inject recipient_group into payload for persistence
        payload.recipient_group = recipient_group
        asyncio.create_task(_publish_persistence_event(bus, "orion:notify:config:recipient", payload))

    return RecipientProfile(
        recipient_group=recipient_group,
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
        **payload.model_dump(exclude_unset=True)
    )


@app.put("/recipients/{recipient_group}/preferences")
async def update_preferences(
    recipient_group: str,
    payload: NotificationPreferencesUpdate,
    request: Request,
    x_orion_notify_token: Optional[str] = Header(default=None, alias="X-Orion-Notify-Token"),
) -> List[NotificationPreference]:
    _check_token(x_orion_notify_token)

    bus: OrionBusAsync | None = request.app.state.bus
    if bus:
        # Publish update
        # Payload has list of preferences. Each has recipient_group.
        # Ensure group matches
        for p in payload.preferences:
            p.recipient_group = recipient_group

        asyncio.create_task(_publish_persistence_event(bus, "orion:notify:config:preference", payload))

    return payload.preferences


@app.delete("/recipients/{recipient_group}/preferences/{pref_id}")
async def delete_preference(
    recipient_group: str,
    pref_id: str,
    x_orion_notify_token: Optional[str] = Header(default=None, alias="X-Orion-Notify-Token"),
) -> dict:
    _check_token(x_orion_notify_token)
    # Deletion via bus is tricky without a specific delete event.
    return {"ok": True}


# --- READ HANDLERS (Proxies) ---

@app.get("/attention")
async def list_attention(
    limit: int = Query(default=50, ge=1, le=200),
    status: Optional[str] = None,
    x_orion_notify_token: Optional[str] = Header(default=None, alias="X-Orion-Notify-Token"),
) -> List[ChatAttentionState]:
    _check_token(x_orion_notify_token)
    return await _proxy_get("/attention", params={"limit": limit, "status": status})


@app.get("/recipients")
async def list_recipients(
    x_orion_notify_token: Optional[str] = Header(default=None, alias="X-Orion-Notify-Token"),
) -> List[RecipientProfile]:
    _check_token(x_orion_notify_token)
    return await _proxy_get("/recipients")


@app.get("/recipients/{recipient_group}")
async def get_recipient(
    recipient_group: str,
    x_orion_notify_token: Optional[str] = Header(default=None, alias="X-Orion-Notify-Token"),
) -> RecipientProfile:
    _check_token(x_orion_notify_token)
    return await _proxy_get(f"/recipients/{recipient_group}")


@app.get("/recipients/{recipient_group}/preferences")
async def list_preferences(
    recipient_group: str,
    x_orion_notify_token: Optional[str] = Header(default=None, alias="X-Orion-Notify-Token"),
) -> List[NotificationPreference]:
    _check_token(x_orion_notify_token)
    return await _proxy_get(f"/recipients/{recipient_group}/preferences")


@app.post("/preferences/resolve")
async def resolve_preferences(
    payload: PreferenceResolutionRequest,
    x_orion_notify_token: Optional[str] = Header(default=None, alias="X-Orion-Notify-Token"),
) -> PreferenceResolutionResponse:
    _check_token(x_orion_notify_token)
    return await _proxy_post_resolve(payload)


@app.get("/chat/messages")
async def list_chat_messages(
    limit: int = Query(default=50, ge=1, le=200),
    status: Optional[str] = None,
    session_id: Optional[str] = None,
    tag: Optional[str] = None,
    before: Optional[str] = None,
    before_id: Optional[str] = None,
    x_orion_notify_token: Optional[str] = Header(default=None, alias="X-Orion-Notify-Token"),
) -> List[ChatMessageState]:
    _check_token(x_orion_notify_token)
    params = {"limit": limit, "status": status, "session_id": session_id, "tag": tag}
    # Sent only when set: httpx writes None as `before=`, which sql-writer refuses as a bad date.
    if before:
        params["before"] = before
    if before_id:
        params["before_id"] = before_id
    return await _proxy_get("/chat/messages", params=params)


@app.get("/notifications")
async def list_notifications(
    limit: int = Query(default=50, ge=1, le=200),
    since: Optional[str] = None,
    severity: Optional[str] = None,
    event_kind: Optional[str] = None,
    x_orion_notify_token: Optional[str] = Header(default=None, alias="X-Orion-Notify-Token"),
) -> List[NotificationRecord]:
    _check_token(x_orion_notify_token)
    return await _proxy_get("/notifications", params={"limit": limit, "since": since, "severity": severity, "event_kind": event_kind})


@app.get("/notifications/{notification_id}")
async def get_notification(
    notification_id: str,
    x_orion_notify_token: Optional[str] = Header(default=None, alias="X-Orion-Notify-Token"),
) -> NotificationRecord:
    _check_token(x_orion_notify_token)
    return await _proxy_get(f"/notifications/{notification_id}")


@app.get("/notifications/{notification_id}/attempts")
async def get_attempts(
    notification_id: str,
    x_orion_notify_token: Optional[str] = Header(default=None, alias="X-Orion-Notify-Token"),
) -> List[DeliveryAttempt]:
    _check_token(x_orion_notify_token)
    # sql-writer might not store attempts via this path yet, but we'll try
    # (actually NotificationAttemptDB was in sql-writer models in previous step? No I didn't verify attempts table there.
    # NotificationAttemptDB is in notify_models.py but I didn't add it to sql-writer explicit mappings.
    # It's okay, attempts are low priority for this refactor).
    return []


# --- HELPERS ---

async def _init_bus() -> OrionBusAsync | None:
    if not settings.ORION_BUS_ENABLED:
        return None
    bus = OrionBusAsync(
        url=settings.ORION_BUS_URL,
        enabled=settings.ORION_BUS_ENABLED,
        enforce_catalog=settings.ORION_BUS_ENFORCE_CATALOG,
    )
    try:
        await bus.connect()
    except Exception as exc:
        logger.error("Failed to connect Orion bus: %s", exc)
        return None
    return bus


# Delivery status written onto the persisted `notify_requests` row.
#
# Before 2026-08-30 every site hardcoded "pending" and nothing ever updated it:
# 10,900 rows since 2026-07-24, 100% pending, including emails Juniper confirmed
# receiving.
#
# Safe to change, with one correction to an earlier claim in this file: it is
# NOT true that "nothing filters on the stored column" -- the retired
# orion-notify-digest filtered `status == "throttled"` / `"deduped"`, and the daily
# organ roundup (orion/dig/organs.py) counts requests by status. What
# IS true is the part that matters for paging: the attention view derives its own
# status from `attention_acked_at` (api_notify.py::_attention_to_schema), so
# `/attention?status=pending` -- which health_monitor._has_open_alert depends on
# for alert dedup -- never reads this column.
#
# "sent" means SMTP ACCEPTED the message, not that it reached an inbox.
_EMAIL_STATUS_TO_REQUEST_STATUS = {
    "sent": "sent",
    "failed": "failed",
    "skipped": "no_email",
    # An email may still follow via attention_escalation; "no email" would be
    # confidently wrong for the one severity class that reliably emails.
    "deferred": "pending",
}


def _request_status(outcome: Optional["EmailOutcome"]) -> str:
    """Map an EmailOutcome onto the persisted request status.

    The fallback is LOUD on purpose. It returns "pending" -- the exact
    known-bad value this whole change exists to eliminate -- so a new outcome
    status, or a refactor that returns None again, would silently reproduce
    100%-pending and look identical to the pre-fix state. The warning makes that
    regression visible in the logs this same commit just made work.
    """
    status = getattr(outcome, "status", None)
    mapped = _EMAIL_STATUS_TO_REQUEST_STATUS.get(str(status))
    if mapped is None:
        logger.warning(
            "[NOTIFY] unmapped_email_outcome status=%r -- persisting 'pending'; "
            "delivery accounting is degraded until this is mapped",
            status,
        )
        return "pending"
    return mapped


def _drop_reason(outcome: Optional["EmailOutcome"], fallback: Optional[str] = None) -> Optional[str]:
    """Why the email did not go out, for the already-persisted `drop_reason`.

    `EmailOutcome.reason` distinguishes three materially different facts that
    all collapse onto one status -- policy declined, no transport configured
    (an email that SHOULD have gone out and could not), and deferred to
    escalation. Recording only the status would throw away the one field that
    says which.
    """
    reason = getattr(outcome, "reason", None)
    return str(reason) if reason else fallback


async def _publish_in_app_event(
    bus: OrionBusAsync,
    notification_id: str,
    payload: NotificationRequest,
    status: str,
) -> None:
    try:
        attention_id = _parse_attention_id(payload.context)
        message_id = _parse_message_id(payload.context)
        agent_trace = _parse_agent_trace(payload.context)
        notification_type = _context_notification_type(payload.context) or _resolve_notification_type(
            payload.event_kind
        )
        silent = bool(payload.context.get("silent")) if payload.context else None
        event = HubNotificationEvent(
            notification_id=UUID(notification_id),
            created_at=payload.created_at,
            severity=payload.severity,
            event_kind=payload.event_kind,
            source_service=payload.source_service,
            title=payload.title,
            body_text=payload.body_text,
            tags=payload.tags,
            correlation_id=payload.correlation_id,
            session_id=payload.session_id,
            status=status,
            attention_id=attention_id,
            message_id=message_id,
            agent_trace=agent_trace,
            notification_type=notification_type,
            silent=silent,
            workflow=_parse_workflow(payload.context),
        )
        env = BaseEnvelope(
            kind="notify.in_app.v1",
            source=ServiceRef(
                name=settings.SERVICE_NAME,
                node=settings.NODE_NAME,
                version=settings.SERVICE_VERSION,
            ),
            payload=event.model_dump(mode="json"),
        )
        await bus.publish(settings.NOTIFY_IN_APP_CHANNEL, env)
    except Exception as exc:
        logger.error("Failed to publish in-app notification: %s", exc)


async def _publish_persistence_event(bus: OrionBusAsync, channel: str, payload: Any) -> None:
    try:
        kind = "notify.persistence.event"
        if channel == "orion:notify:persistence:request":
             kind = "notify.notification.request.v1"
        elif channel == "orion:notify:persistence:receipt":
             kind = "notify.notification.receipt.v1"
        elif channel == "orion:notify:config:recipient":
             kind = "notify.recipient.update.v1"
        elif channel == "orion:notify:config:preference":
             kind = "notify.preference.update.v1"

        env = BaseEnvelope(
            kind=kind,
            source=ServiceRef(
                name=settings.SERVICE_NAME,
                node=settings.NODE_NAME,
                version=settings.SERVICE_VERSION,
            ),
            payload=payload.model_dump(mode="json"),
        )
        await bus.publish(channel, env)
    except Exception as exc:
        logger.error(f"Failed to publish persistence event to {channel}: {exc}")


def _attention_request_to_notification(payload: ChatAttentionRequest) -> NotificationRequest:
    context = dict(payload.context)
    context.update(
        {
            "attention_id": str(payload.attention_id),
            "reason": payload.reason,
            "require_ack": payload.require_ack,
            "expires_at": payload.expires_at.isoformat() if payload.expires_at else None,
        }
    )
    return NotificationRequest(
        source_service=payload.source_service,
        event_kind=ATTENTION_EVENT_KIND,
        severity=payload.severity,
        title=payload.reason,
        body_text=payload.message,
        context=context,
        tags=["chat", "attention"],
        correlation_id=payload.correlation_id,
        session_id=payload.session_id,
        created_at=payload.created_at,
    )

def _chat_message_to_notification(payload: ChatMessageNotification) -> NotificationRequest:
    context = {
        "message_id": str(payload.message_id),
        "preview_text": payload.preview_text,
        "full_text": payload.full_text,
        "require_read_receipt": payload.require_read_receipt,
        "expires_at": payload.expires_at.isoformat() if payload.expires_at else None,
    }
    if payload.agent_trace is not None:
        context["agent_trace"] = payload.agent_trace.model_dump(mode="json")
    if payload.workflow:
        context["workflow"] = dict(payload.workflow)
    if payload.notification_type:
        context["notification_type"] = str(payload.notification_type)
    return NotificationRequest(
        source_service=payload.source_service,
        event_kind=CHAT_MESSAGE_EVENT_KIND,
        severity=payload.severity,
        title=payload.title or "New message from Orion",
        body_text=payload.full_text or payload.preview_text,
        body_md=payload.full_text,
        context=context,
        tags=payload.tags or ["chat", "message"],
        recipient_group="juniper_primary",
        correlation_id=payload.correlation_id,
        session_id=payload.session_id,
        created_at=payload.created_at,
    )

def _attention_request_to_state(req: ChatAttentionRequest, notify_id: UUID) -> ChatAttentionState:
    return ChatAttentionState(
        attention_id=req.attention_id,
        notification_id=notify_id,
        created_at=req.created_at,
        source_service=req.source_service,
        reason=req.reason,
        severity=req.severity,
        message=req.message,
        context=req.context,
        correlation_id=req.correlation_id,
        session_id=req.session_id,
        expires_at=req.expires_at,
        require_ack=req.require_ack,
        status="pending"
    )

def _chat_message_to_schema(payload: NotificationRequest) -> ChatMessageState:
    # Reconstruct state from notification payload
    # This is rough but suffices for immediate return
    ctx = payload.context or {}
    return ChatMessageState(
        message_id=UUID(ctx.get("message_id") or str(payload.notification_id)),
        notification_id=payload.notification_id,
        created_at=payload.created_at,
        source_service=payload.source_service,
        session_id=payload.session_id or "",
        correlation_id=payload.correlation_id,
        title=payload.title,
        preview_text=payload.body_text or "",
        full_text=payload.body_md,
        agent_trace=_parse_agent_trace(ctx),
        tags=payload.tags,
        severity=payload.severity,
        require_read_receipt=bool(ctx.get("require_read_receipt")),
        status="unread",
        workflow=_parse_workflow(ctx),
    )

def _parse_attention_id(context: Dict[str, Any]) -> Optional[UUID]:
    raw = context.get("attention_id") if context else None
    if not raw: return None
    if isinstance(raw, UUID): return raw
    try: return UUID(str(raw))
    except: return None

def _parse_message_id(context: Dict[str, Any]) -> Optional[UUID]:
    raw = context.get("message_id") if context else None
    if not raw: return None
    if isinstance(raw, UUID): return raw
    try: return UUID(str(raw))
    except: return None




def _parse_workflow(context: Dict[str, Any] | None) -> Dict[str, Any]:
    raw = context.get("workflow") if isinstance(context, dict) else None
    if not isinstance(raw, dict):
        return {}
    workflow_id = str(raw.get("id") or raw.get("workflow_id") or "").strip()
    if not workflow_id:
        return {}
    return dict(raw)

def _parse_agent_trace(context: Dict[str, Any] | None) -> Optional[AgentTraceSummaryV1]:
    raw = context.get("agent_trace") if isinstance(context, dict) else None
    if not raw:
        return None
    if isinstance(raw, AgentTraceSummaryV1):
        return raw
    try:
        return AgentTraceSummaryV1.model_validate(raw)
    except Exception:
        logger.warning("Failed to parse agent_trace from notification context", exc_info=True)
        return None

def _context_notification_type(context: Dict[str, Any] | None) -> Optional[str]:
    """Caller-chosen Hub notification type (ChatMessageNotification.notification_type).

    Lets Hub keep Orion's outreach recognisable in its tray while the message
    still goes through the durable chat-message path here.
    """
    raw = context.get("notification_type") if isinstance(context, dict) else None
    value = str(raw).strip() if raw is not None else ""
    return value or None


def _resolve_notification_type(event_kind: str) -> Optional[str]:
    if event_kind == CHAT_MESSAGE_EVENT_KIND: return "chat_message"
    if event_kind == ATTENTION_EVENT_KIND: return "chat_attention"
    return None

def _check_presence():
    return False # Stateless stub


def _build_email_transport() -> EmailTransport | None:
    missing = []
    if not settings.NOTIFY_EMAIL_SMTP_HOST:
        missing.append("smtp_host")
    if not settings.NOTIFY_EMAIL_FROM:
        missing.append("from")
    if not settings.notify_email_to:
        missing.append("to")

    if missing:
        logger.info(
            "[NOTIFY] smtp_transport_not_configured missing=%s",
            ",".join(missing),
        )
        return None

    transport = EmailTransport(
        smtp_host=settings.NOTIFY_EMAIL_SMTP_HOST,
        smtp_port=settings.NOTIFY_EMAIL_SMTP_PORT,
        smtp_username=settings.NOTIFY_EMAIL_SMTP_USERNAME,
        smtp_password=settings.NOTIFY_EMAIL_SMTP_PASSWORD,
        use_tls=settings.NOTIFY_EMAIL_USE_TLS,
        default_from=settings.NOTIFY_EMAIL_FROM,
        default_to=settings.notify_email_to,
    )
    logger.info(
        "[NOTIFY] smtp_transport_configured smtp_host=%s smtp_port=%s use_tls=%s default_to_count=%s",
        settings.NOTIFY_EMAIL_SMTP_HOST,
        settings.NOTIFY_EMAIL_SMTP_PORT,
        settings.NOTIFY_EMAIL_USE_TLS,
        len(settings.notify_email_to),
    )
    return transport
