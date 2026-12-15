"""Postgres mirror of the Docker door record (safe-sandbox A2/D3). Host JSONL is the copy of record."""
from __future__ import annotations

from sqlalchemy import Boolean, JSON, Column, DateTime, Index, Integer, String, Text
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


class OrionHostReachCensusSQL(Base):
    __tablename__ = "orion_host_reach_census"

    row_id = Column(String, primary_key=True)
    run_id = Column(String, nullable=False)
    run_at = Column(DateTime(timezone=True), nullable=False)
    status = Column(String, nullable=False)
    error = Column(Text, nullable=False, default="")
    container = Column(String, nullable=False, default="")
    service = Column(String, nullable=False, default="")
    compose_key = Column(String, nullable=False, default="")
    reason = Column(String, nullable=False, default="")
    registry_status = Column(String, nullable=False, default="")
    matched_registry_reason = Column(String, nullable=False, default="")
    drift = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        Index("idx_orion_host_reach_census_run_at", "run_at"),
        Index("idx_orion_host_reach_census_run_id", "run_id"),
        Index("idx_orion_host_reach_census_drift", "drift"),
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


_MAX_STRING = 4096
_MAX_LIST = 64
_MAX_DEPTH = 6


def _bound_step(value, *, depth: int = 0):
    """Same caps as the door JSONL mirror — Postgres must not keep unbounded tool output."""
    if depth >= _MAX_DEPTH:
        return "<max-depth>"
    if isinstance(value, str):
        if len(value) <= _MAX_STRING:
            return value
        return value[:_MAX_STRING] + f"…(+{len(value) - _MAX_STRING} chars)"
    if isinstance(value, list):
        head = [_bound_step(v, depth=depth + 1) for v in value[:_MAX_LIST]]
        if len(value) > _MAX_LIST:
            head.append(f"<+{len(value) - _MAX_LIST} items>")
        return head
    if isinstance(value, dict):
        return {str(k): _bound_step(v, depth=depth + 1) for k, v in list(value.items())[:128]}
    return value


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
        step=_bound_step(body),
    )


def orion_host_reach_census_row(row) -> dict:
    as_json = row.model_dump(mode="json") if hasattr(row, "model_dump") else dict(row)
    return dict(
        row_id=as_json.get("row_id") or "",
        run_id=as_json.get("run_id") or "",
        run_at=row.run_at if hasattr(row, "run_at") else as_json.get("run_at"),
        status=as_json.get("status") or "",
        error=as_json.get("error") or "",
        container=as_json.get("container") or "",
        service=as_json.get("service") or "",
        compose_key=as_json.get("compose_key") or "",
        reason=as_json.get("reason") or "",
        registry_status=as_json.get("registry_status") or "",
        matched_registry_reason=as_json.get("matched_registry_reason") or "",
        drift=bool(as_json.get("drift")),
    )
