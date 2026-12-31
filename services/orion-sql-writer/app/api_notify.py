from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from sqlalchemy import and_, or_

from app.db import get_session, remove_session
from app.models.notify_models import (
    NotificationRequestDB,
    NotificationReceiptDB,
)
from orion.schemas.cortex.contracts import AgentTraceSummaryV1
from orion.schemas.notify import (
    ChatAttentionAck,
    ChatAttentionState,
    ChatMessageState,
)

router = APIRouter()

# Schema Conversion Helpers

def _attention_to_schema(row: NotificationRequestDB) -> ChatAttentionState:
    context = row.context or {}
    reason = context.get("reason") or row.title
    status = "pending" if row.attention_require_ack and row.attention_acked_at is None else "acked"
    return ChatAttentionState(
        attention_id=row.attention_id,
        notification_id=row.notification_id,
        created_at=row.created_at,
        source_service=row.source_service,
        reason=reason,
        severity=row.severity,
        message=row.body_text or "",
        context=context,
        correlation_id=row.correlation_id,
        session_id=row.session_id,
        expires_at=row.attention_expires_at,
        require_ack=row.attention_require_ack,
        ack_deadline_minutes=row.attention_ack_deadline_minutes,
        acked_at=row.attention_acked_at,
        ack_type=row.attention_ack_type,
        ack_actor=row.attention_ack_actor,
        ack_note=row.attention_ack_note,
        escalated_at=row.attention_escalated_at,
        status=status,
    )

def _chat_message_to_schema(row: NotificationRequestDB, receipts: List[NotificationReceiptDB] = None) -> ChatMessageState:
    context = row.context or {}
    first_seen_at = row.message_first_seen_at
    opened_at = row.message_opened_at
    dismissed_at = row.message_dismissed_at

    if receipts:
        for r in receipts:
            if r.receipt_type == "seen" and (not first_seen_at or r.received_at < first_seen_at):
                first_seen_at = r.received_at
            elif r.receipt_type == "opened":
                if not opened_at or r.received_at < opened_at:
                    opened_at = r.received_at
                # Opened implies seen
                if not first_seen_at or r.received_at < first_seen_at:
                    first_seen_at = r.received_at
            elif r.receipt_type == "dismissed":
                if not dismissed_at or r.received_at < dismissed_at:
                    dismissed_at = r.received_at
                # Dismissed implies seen
                if not first_seen_at or r.received_at < first_seen_at:
                    first_seen_at = r.received_at

    status = "unread"
    if opened_at or dismissed_at or first_seen_at:
        status = "seen"

    return ChatMessageState(
        message_id=row.message_id,
        notification_id=row.notification_id,
        created_at=row.created_at,
        source_service=row.source_service,
        session_id=row.message_session_id or row.session_id or "",
        correlation_id=row.correlation_id,
        title=row.title,
        preview_text=row.message_preview_text or row.body_text or "",
        full_text=row.message_full_text or row.body_md,
        agent_trace=_parse_agent_trace(context),
        tags=row.tags or [],
        severity=row.severity,
        require_read_receipt=row.message_require_read_receipt,
        expires_at=row.message_expires_at,
        first_seen_at=first_seen_at,
        opened_at=opened_at,
        dismissed_at=dismissed_at,
        escalated_at=row.message_escalated_at,
        status=status,
        workflow=_parse_workflow(context),
    )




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
        return None

@router.get("/attention")
async def list_attention(limit: int = 50, status: Optional[str] = None):
    db = get_session()
    try:
        query = db.query(NotificationRequestDB).filter(NotificationRequestDB.attention_id.isnot(None))
        if status == "pending":
            query = query.filter(
                NotificationRequestDB.attention_require_ack.is_(True),
                NotificationRequestDB.attention_acked_at.is_(None),
            )
        elif status == "acked":
            query = query.filter(NotificationRequestDB.attention_acked_at.isnot(None))
        rows = query.order_by(NotificationRequestDB.created_at.desc()).limit(limit).all()
        return [_attention_to_schema(row) for row in rows]
    finally:
        remove_session()


@router.post("/attention/{attention_id}/ack")
async def mark_attention_acked(attention_id: str, payload: ChatAttentionAck) -> ChatAttentionState:
    db = get_session()
    try:
        row = (
            db.query(NotificationRequestDB)
            .filter(NotificationRequestDB.attention_id == attention_id)
            .first()
        )
        if row is None:
            raise HTTPException(status_code=404, detail="attention_not_found")
        if row.attention_acked_at is None:
            row.attention_acked_at = payload.acked_at
            row.attention_ack_type = payload.ack_type
            row.attention_ack_actor = payload.actor
            row.attention_ack_note = payload.note
            db.commit()
            db.refresh(row)
        return _attention_to_schema(row)
    finally:
        remove_session()


@router.post("/attention/{attention_id}/escalate")
async def mark_attention_escalated(attention_id: str):
    db = get_session()
    try:
        row = (
            db.query(NotificationRequestDB)
            .filter(NotificationRequestDB.attention_id == attention_id)
            .first()
        )
        if row is None:
            raise HTTPException(status_code=404, detail="attention_not_found")
        if row.attention_escalated_at is not None:
            return {
                "attention_id": attention_id,
                "escalated_at": row.attention_escalated_at.isoformat(),
                "status": "already_escalated",
            }
        now = datetime.utcnow()
        row.attention_escalated_at = now
        db.commit()
        return {
            "attention_id": attention_id,
            "escalated_at": now.isoformat(),
            "status": "escalated",
        }
    finally:
        remove_session()


def _not_dismissed_clauses(db):
    """A message is "open" until Juniper dismisses it.

    Dismissal arrives as a `dismissed` row in notify_receipts (the receipt
    path Hub uses); the request row's own message_dismissed_at column is
    honoured too. Seen/opened receipts do NOT close a message -- Hub sends
    `seen` automatically when one arrives, so "unread" cannot mean "still
    waiting for Juniper".
    """
    return [
        NotificationRequestDB.message_dismissed_at.is_(None),
        ~db.query(NotificationReceiptDB)
        .filter(
            NotificationReceiptDB.message_id == NotificationRequestDB.message_id,
            NotificationReceiptDB.receipt_type == "dismissed",
        )
        .exists(),
    ]


def _older_than(before: datetime, before_id: Optional[str]):
    """Rows after the cursor row in (created_at, message_id) order, newest first.

    Two messages can share one created_at. With `before_id` the message id breaks
    the tie, so a page boundary between them loses neither. Without it, rows at
    exactly `before` are left out.
    """
    if before.tzinfo is not None:  # the column is naive UTC
        before = before.astimezone(timezone.utc).replace(tzinfo=None)
    older = NotificationRequestDB.created_at < before
    if not before_id:
        return older
    return or_(
        older,
        and_(NotificationRequestDB.created_at == before, NotificationRequestDB.message_id < before_id),
    )


@router.get("/chat/messages")
async def list_chat_messages(
    limit: int = 50,
    status: Optional[str] = None,
    session_id: Optional[str] = None,
    tag: Optional[str] = None,
    before: Optional[datetime] = None,
    before_id: Optional[str] = None,
):
    """Newest first. For the next (older) page, send the last row's created_at as
    `before` and its message_id as `before_id`."""
    if before_id and before is None:
        raise HTTPException(status_code=422, detail="before_id_needs_before")
    db = get_session()
    try:
        query = db.query(NotificationRequestDB).filter(NotificationRequestDB.message_id.isnot(None))

        if session_id:
            query = query.filter(NotificationRequestDB.message_session_id == session_id)

        if tag:
            # tags is a JSONB array; @> keeps rows whose array holds this tag.
            query = query.filter(NotificationRequestDB.tags.contains([tag]))

        if before is not None:
            query = query.filter(_older_than(before, before_id))

        if status == "open":
            query = query.filter(*_not_dismissed_clauses(db))

        if status == "unread":
            query = query.filter(
                NotificationRequestDB.message_first_seen_at.is_(None),
                NotificationRequestDB.message_opened_at.is_(None),
                NotificationRequestDB.message_dismissed_at.is_(None),
                ~db.query(NotificationReceiptDB).filter(
                    NotificationReceiptDB.message_id == NotificationRequestDB.message_id
                ).exists()
            )
        elif status == "seen":
            query = query.filter(
                or_(
                    NotificationRequestDB.message_first_seen_at.isnot(None),
                    NotificationRequestDB.message_opened_at.isnot(None),
                    NotificationRequestDB.message_dismissed_at.isnot(None),
                    db.query(NotificationReceiptDB).filter(
                        NotificationReceiptDB.message_id == NotificationRequestDB.message_id
                    ).exists()
                )
            )

        rows = (
            query.order_by(NotificationRequestDB.created_at.desc(), NotificationRequestDB.message_id.desc())
            .limit(limit)
            .all()
        )

        if not rows:
            return []

        msg_ids = [r.message_id for r in rows if r.message_id]
        receipts_map = {}
        if msg_ids:
            receipts = db.query(NotificationReceiptDB).filter(NotificationReceiptDB.message_id.in_(msg_ids)).all()
            for r in receipts:
                if r.message_id not in receipts_map:
                    receipts_map[r.message_id] = []
                receipts_map[r.message_id].append(r)

        return [_chat_message_to_schema(row, receipts_map.get(row.message_id)) for row in rows]
    finally:
        remove_session()
