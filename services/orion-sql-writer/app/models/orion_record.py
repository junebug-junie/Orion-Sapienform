"""Postgres mirror of the Docker door record (safe-sandbox A2). Host JSONL is the copy of record."""
from __future__ import annotations

from sqlalchemy import JSON, Column, DateTime, Index, Integer, String, Text
from sqlalchemy.sql import func

from app.db import Base


class OrionDockerCallSQL(Base):
    __tablename__ = "orion_docker_call"

    call_id = Column(String, primary_key=True)
    ts = Column(DateTime(timezone=True), nullable=False)
    method = Column(String, nullable=False, default="")
    path = Column(String, nullable=False, default="")
    target = Column(String, nullable=False, default="")
    exec_cmd = Column(JSON, nullable=True)
    exec_user = Column(String, nullable=False, default="")
    decision = Column(String, nullable=False)
    reason = Column(String, nullable=False, default="")
    caller = Column(String, nullable=False, default="")
    claimed_turn = Column(String, nullable=False, default="")
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        Index("idx_orion_docker_call_ts", "ts"),
        Index("idx_orion_docker_call_turn", "claimed_turn"),
        Index("idx_orion_docker_call_decision", "decision"),
    )


class OrionTurnStepSQL(Base):
    __tablename__ = "orion_turn_step"

    correlation_id = Column(String, primary_key=True)
    step_index = Column(Integer, primary_key=True)
    kind = Column(String, nullable=False, default="step")
    summary = Column(Text, nullable=False, default="")
    step = Column(JSON, nullable=False)
    recorded_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        Index("idx_orion_turn_step_recorded", "recorded_at"),
    )


def orion_docker_call_row(call) -> dict:
    as_json = call.model_dump(mode="json")
    return dict(
        call_id=call.call_id,
        ts=call.ts,
        method=call.method,
        path=call.path,
        target=call.target,
        exec_cmd=as_json.get("exec_cmd"),
        exec_user=call.exec_user,
        decision=call.decision,
        reason=call.reason,
        caller=call.caller,
        claimed_turn=call.claimed_turn,
    )


def _tool_name(body: dict) -> str:
    raw = body.get("raw") if isinstance(body.get("raw"), dict) else body
    if not isinstance(raw, dict):
        return ""
    message = raw.get("message") if isinstance(raw.get("message"), dict) else {}
    content = message.get("content")
    if not isinstance(content, list):
        return ""
    for block in content:
        if isinstance(block, dict) and block.get("name"):
            return str(block["name"])
    return ""


def orion_turn_step_row(step) -> dict | None:
    """Build a SQL row. Returns None for cockpit markers (step_index < 0)."""
    payload = step.model_dump(mode="json") if hasattr(step, "model_dump") else dict(step)
    try:
        idx = int(payload.get("step_index"))
    except (TypeError, ValueError):
        idx = 0
    if idx < 0:
        return None
    body = payload.get("step") if isinstance(payload.get("step"), dict) else {}
    kind = (
        _tool_name(body)
        or body.get("type")
        or body.get("kind")
        or body.get("tool")
        or "step"
    )
    summary = body.get("summary") or body.get("text") or body.get("name") or ""
    return dict(
        correlation_id=str(payload.get("correlation_id") or ""),
        step_index=idx,
        kind=str(kind),
        summary=str(summary)[:2000],
        step=body,
    )
