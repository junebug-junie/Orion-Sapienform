"""Room-arrival look: still -> identity_face -> foveal probe -> named_scene (issue #4537)."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.async_service import OrionBusAsync
from orion.grammar.acts import act_closed_event, act_opened_event, build_act
from orion.grammar.publish import publish_grammar_event
from orion.schemas.vision import NamedSceneEntitiesV1, RoomArrivalLookRequestV1, VisionEventBundleItem, VisionEventPayload
from orion.vision.named_scene_grounding import ground_named_scene
from orion.dig.look import is_complete_jpeg, newest_frames
from orion.vision.room_arrival_look import (
    LOOK_ACTOR,
    LOOK_BASIS,
    LOOK_HORIZON_SEC,
    LOOK_OBJECT_REF,
    LOOK_SIGNAL_ID,
    LookRateLimiter,
    format_foveal_question,
    format_named_scene_opening,
    hedged_person_hint,
    parse_face_candidate,
)

from .foveal_probe import run_foveal_probe_on_path

# cam0 lives on orion-vision-retina-office (2026-11-04); vision-edge is not in use.
_LOOK_FRAME_MAX_AGE_SEC = 30.0
_LOOK_FRAME_CANDIDATES = 3

logger = logging.getLogger(__name__)

NAMED_SCENE_EVENT_TYPE = "named_scene"
FaceRpc = Callable[[str, str], Awaitable[dict[str, Any]]]
DetectRpc = Callable[[str, str], Awaitable[set[str]]]


@dataclass
class LookExecutorDeps:
    run_face: FaceRpc
    run_detect_labels: DetectRpc
    run_foveal: Callable[[str, str], Awaitable[str]]


async def default_face_rpc(bus: OrionBusAsync, settings: Any, image_path: str, stream_id: str) -> dict[str, Any]:
    corr = uuid.uuid4()
    reply_to = f"{settings.look_host_reply_prefix}:{corr}"
    payload = {
        "task_type": "identity_face",
        "request": {
            "image_path": image_path,
            "stream_id": stream_id,
            "image_source": "hires_still",
        },
    }
    env = BaseEnvelope(
        kind="vision.task.request",
        source=ServiceRef(name=settings.SERVICE_NAME, version=settings.SERVICE_VERSION),
        payload=payload,
        reply_to=reply_to,
        correlation_id=corr,
    )
    msg = await bus.rpc_request(
        settings.look_host_request_channel,
        env,
        reply_channel=reply_to,
        timeout_sec=float(settings.look_host_timeout_sec),
    )
    decoded = bus.codec.decode(msg.get("data"))
    if not decoded.ok:
        return {}
    body = decoded.envelope.payload or {}
    if isinstance(body, dict) and body.get("artifact"):
        art = body["artifact"]
        outputs = art.get("outputs") if isinstance(art, dict) else None
        if isinstance(outputs, dict):
            return outputs
    return body if isinstance(body, dict) else {}


async def default_detect_labels(bus: OrionBusAsync, settings: Any, image_path: str, stream_id: str) -> set[str]:
    corr = uuid.uuid4()
    reply_to = f"{settings.look_host_reply_prefix}:detect:{corr}"
    payload = {
        "task_type": "host_detect",
        "request": {"image_path": image_path, "stream_id": stream_id},
    }
    env = BaseEnvelope(
        kind="vision.task.request",
        source=ServiceRef(name=settings.SERVICE_NAME, version=settings.SERVICE_VERSION),
        payload=payload,
        reply_to=reply_to,
        correlation_id=corr,
    )
    try:
        msg = await bus.rpc_request(
            settings.look_host_request_channel,
            env,
            reply_channel=reply_to,
            timeout_sec=float(settings.look_host_timeout_sec),
        )
    except Exception:  # noqa: BLE001
        return set()
    decoded = bus.codec.decode(msg.get("data"))
    if not decoded.ok:
        return set()
    body = decoded.envelope.payload or {}
    art = body.get("artifact") if isinstance(body, dict) else None
    outputs = art.get("outputs") if isinstance(art, dict) else None
    objs = outputs.get("objects") if isinstance(outputs, dict) else None
    labels: set[str] = set()
    if isinstance(objs, list):
        for o in objs:
            if isinstance(o, dict) and o.get("label"):
                labels.add(str(o["label"]).lower())
    return labels


def build_named_scene_item(
    *,
    arrival_event_id: str,
    act_id: str,
    still_id: str,
    narrative: str,
    meta: NamedSceneEntitiesV1,
    stream_id: str,
) -> VisionEventBundleItem:
    return VisionEventBundleItem(
        event_id=hashlib.sha256(f"named_scene:{arrival_event_id}:{act_id}".encode()).hexdigest()[:32],
        event_type=NAMED_SCENE_EVENT_TYPE,
        narrative=narrative,
        entities=meta.model_dump(mode="json"),
        tags=[NAMED_SCENE_EVENT_TYPE, f"stream:{stream_id}"],
        confidence=0.75 if meta.grounded else 0.35,
        salience=0.9,
        evidence_refs=[f"still:{still_id}", f"act:{act_id}", f"arrival:{arrival_event_id}"],
        stream_id=stream_id,
    )


async def run_room_arrival_look(
    bus: OrionBusAsync,
    settings: Any,
    req: RoomArrivalLookRequestV1,
    *,
    deps: LookExecutorDeps | None = None,
    rate_limiter: LookRateLimiter | None = None,
) -> dict[str, Any]:
    if not bool(getattr(settings, "look_cam0_enabled", True)):
        return {"skipped": True, "reason": "disabled"}

    if req.decline_reason:
        return {"skipped": True, "reason": req.decline_reason}

    lim = rate_limiter or LookRateLimiter(
        max_per_day=int(settings.look_cam0_max_per_day),
        cooldown_sec=float(settings.look_cam0_cooldown_sec),
    )
    cap = lim.check()
    if not cap.allowed:
        return {"skipped": True, "reason": cap.reason}

    enrolled = str(getattr(settings, "look_enrolled_subject", "juniper") or "juniper")
    frames_dir = Path(str(getattr(settings, "FOVEAL_FRAMES_DIR", "") or "/mnt/telemetry/vision/frames"))

    act = build_act(
        actor=LOOK_ACTOR,
        verb="look",
        key=req.arrival_event_id,
        signal_id=LOOK_SIGNAL_ID,
        horizon_sec=LOOK_HORIZON_SEC,
        basis=LOOK_BASIS,
        object_ref=LOOK_OBJECT_REF,
        parent_act_id=None,
    )

    if deps is None:

        async def _face(path: str, stream: str) -> dict[str, Any]:
            return await default_face_rpc(bus, settings, path, stream)

        async def _detect(path: str, stream: str) -> set[str]:
            return await default_detect_labels(bus, settings, path, stream)

        async def _foveal(path: str, question: str) -> str:
            out = await run_foveal_probe_on_path(bus, settings, image_path=path, question=question)
            return str(out.get("caption") or "")

        deps = LookExecutorDeps(run_face=_face, run_detect_labels=_detect, run_foveal=_foveal)

    await publish_grammar_event(
        bus,
        act_opened_event(
            act,
            source_service="orion-vision-council",
            source_component="room_arrival_look",
            correlation_id=req.correlation_id,
        ),
        source_name=settings.SERVICE_NAME,
    )

    image_path = ""
    still_id = ""
    try:
        image_path = await asyncio.to_thread(
            _newest_live_cam0_frame, frames_dir, str(req.stream_id or "cam0")
        )
        still_id = hashlib.sha256(image_path.encode()).hexdigest()[:32]
    except Exception as exc:  # noqa: BLE001
        note = f"declined:frame_unavailable:{type(exc).__name__}"
        await _close_act(bus, settings, act, produced=False, note=note, correlation_id=req.correlation_id)
        return {"ok": False, "reason": note}

    face_raw = await deps.run_face(image_path, req.stream_id)
    subject, state, score = parse_face_candidate(face_raw)
    hint = hedged_person_hint(state=state, subject=subject, score=score, enrolled_subject=enrolled)
    # Identity-blind foveal first; hedge is only appended after the caption
    # (Orion PR #4627 r2 q8). Score stays in entities, not prose (q9).
    question = format_foveal_question()
    try:
        scene_body = (await deps.run_foveal(image_path, question)).strip()
    except Exception as exc:  # noqa: BLE001
        note = f"declined:foveal_failed:{type(exc).__name__}"
        await _close_act(bus, settings, act, produced=False, note=note, correlation_id=req.correlation_id)
        return {"ok": False, "reason": note}

    labels = await deps.run_detect_labels(image_path, req.stream_id)
    # Do not let a weak face match satisfy grounding by itself (r2 q8).
    person_in_frame = "person" in labels
    grounded_body, grounded, g_reason = ground_named_scene(
        scene_body, hard_labels=frozenset(labels), person_in_frame=person_in_frame
    )
    opening = format_named_scene_opening(hint)
    narrative = f"{opening} {grounded_body}".strip()
    observed_at = datetime.now(timezone.utc)
    meta = NamedSceneEntitiesV1(
        arrival_event_id=req.arrival_event_id,
        act_id=act.act_id,
        still_id=still_id,
        face_label=subject,
        face_strength=state,
        face_score=score,
        model=str(getattr(settings, "FOVEAL_LLM_ROUTE", "")),
        lane="foveal",
        grounded=grounded,
        grounding_reason=g_reason,
        observed_at=observed_at,
    )
    item = build_named_scene_item(
        arrival_event_id=req.arrival_event_id,
        act_id=act.act_id,
        still_id=still_id,
        narrative=narrative,
        meta=meta,
        stream_id=req.stream_id,
    )
    out_env = BaseEnvelope(
        kind="vision.event.v1",
        source=ServiceRef(name=settings.SERVICE_NAME, version=settings.SERVICE_VERSION),
        payload=VisionEventPayload(events=[item]).model_dump(mode="json"),
        correlation_id=req.correlation_id,
    )
    await bus.publish(settings.CHANNEL_COUNCIL_PUB, out_env)

    # Act success = grounded named_scene stored, not face band alone (r2 q10).
    expect_met = bool(grounded)
    lim.record()
    note = f"face={state} grounded={grounded} expect_met={expect_met}"
    await _close_act(
        bus,
        settings,
        act,
        produced=expect_met,
        note=note,
        correlation_id=req.correlation_id,
    )
    return {
        "ok": True,
        "act_id": act.act_id,
        "face_state": state,
        "grounded": grounded,
        "expect_met": expect_met,
        "named_scene_event_id": item.event_id,
    }


def _newest_live_cam0_frame(frames_dir: Path, stream_id: str) -> str:
    """Newest complete retina frame for the stream (same path as ``dig look``).

    vision-edge POST /still is retired for cam0; retina-office writes
    ``cam0_cam0_<epoch>_<sha8>.jpg`` under FOVEAL_FRAMES_DIR every ~0.5 s.
    """
    import time

    now_ms = int(time.time() * 1000)
    for frame in newest_frames(frames_dir, stream_id, limit=_LOOK_FRAME_CANDIDATES):
        age_sec = max(0.0, (now_ms - frame.epoch_ms) / 1000.0)
        if age_sec > _LOOK_FRAME_MAX_AGE_SEC:
            continue
        try:
            data = frame.path.read_bytes()
        except OSError:
            continue
        if not is_complete_jpeg(data):
            continue
        return str(frame.path)
    raise FileNotFoundError(f"no live complete frame for {stream_id} under {frames_dir}")


async def _close_act(
    bus: OrionBusAsync,
    settings: Any,
    act: Any,
    *,
    produced: bool,
    note: str,
    correlation_id: str,
) -> None:
    await publish_grammar_event(
        bus,
        act_closed_event(
            act,
            produced=produced,
            source_service="orion-vision-council",
            source_component="room_arrival_look",
            note=note,
            correlation_id=correlation_id,
        ),
        source_name=settings.SERVICE_NAME,
    )