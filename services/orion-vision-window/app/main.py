import asyncio
import time
from datetime import datetime, timezone
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Tuple, Union
from uuid import UUID

from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse
from loguru import logger
from pydantic import ValidationError

from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.resilience import run_subscription
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.schemas.vision_sighting import IDENTITY_SIGHTING_KIND, IdentitySightingV1
from orion.core.bus.bus_service_chassis import ChassisConfig, HeartbeatOnly
from orion.schemas.vision import (
    VisionEventPayload,
    VisionSceneInventoryV1,
    VisionArtifactPayload,
    VisionWindowPayload,
    VisionWindowRequestPayload,
    VisionWindowResultPayload,
)

from orion.vision.stream_ids import BODY_CAR_STREAM_ID
from .projection import (
    build_window_payload,
    is_caption_only,
    envelope_to_http_dict,
    identity_confidence_from_artifact,
    identity_hint_from_artifact,
    identity_verdict_summary,
    stream_key_from_artifact,
)
from .crops import build_crop_observation
from .caption_events import build_caption_event
from .caption_gate import CaptionGate
from .fixtures import FixtureTracker
from .recovery_store import RecoveryStore
from .presence import PresenceRegistry, write_snapshot_to_postgres, write_transitions_to_postgres
from .room_arrival_coordinator import RoomArrivalCoordinator
from .room_arrival_events import build_room_arrival_bundle_item
from .scene_belief import SceneBeliefRegistry
from .settings import Settings

settings = Settings()


def _source_ref() -> ServiceRef:
    return ServiceRef(name=settings.SERVICE_NAME, version=settings.SERVICE_VERSION)


def _person_boxes(items: List[Tuple[VisionArtifactPayload, float]]) -> List[Tuple[float, List[List[float]], List[bool]]]:
    """(artifact time, [person box, ...], [has a face, ...]) per artifact, for
    app/fixtures.py. A face restarts a prop run on a room camera."""
    out: List[Tuple[float, List[List[float]], List[bool]]] = []
    for art, ts in items:
        objs = (art.outputs.objects or []) if art.outputs else []
        people = [o for o in objs if str(o.label or "").strip().lower() == "person" and len(o.box_xyxy or []) == 4]
        out.append((float(ts), [[float(v) for v in o.box_xyxy] for o in people],
                    [o.face_score is not None or bool(o.face_embedding) for o in people]))
    return out


# Additive VisionCropV1 keys, dropped while None so a writer whose schema
# predates them (extra="forbid") keeps accepting every crop it can store.
_OPTIONAL_CROP_KEYS = ("face_embedding", "face_score", "face_thumb_ref",
                       "embedding_model_id", "osnet_embedding", "osnet_model_id",
                       "adaface_embedding", "adaface_model_id", "adaface_norm", "adaface_face_px", "adaface_face_prob")


def _crop_payload(obs: Any) -> Dict[str, Any]:
    """The crop observation as JSON, with additive keys dropped where empty."""
    data = obs.model_dump(mode="json")
    for crop in data.get("crops") or []:
        for k in _OPTIONAL_CROP_KEYS:
            if crop.get(k) is None:
                crop.pop(k, None)
    return data


def _corr_uuid(value: Optional[Union[str, UUID]]) -> UUID:
    if value is None:
        return uuid.uuid4()
    if isinstance(value, UUID):
        return value
    return UUID(str(value))


def _should_ignore_uncertain_reading(
    existing: Optional[Dict[str, Any]],
    new_confidence: Optional[str],
    *,
    now: float,
    max_age_sec: float,
) -> bool:
    """True when a new "uncertain" identity reading should be dropped rather
    than overwrite `_identity_by_stream`'s existing entry for this stream.

    Pure decision logic, split out of `_consume_identity`'s loop (2026-08-26
    review) so this can be tested directly rather than only through the bus
    subscription. A still-fresh CONFIRMED reading wins over a single
    flickery "unsure" frame (a bad angle, a turned head) -- one unsure frame
    moments after Orion has already settled on "this is Juniper" must not
    flip presence's `identity_uncertain` back on and trigger an awkward
    "is that you?" a beat later. Only "uncertain" readings are ever
    subject to this hold-off; a new "confirmed" reading always overwrites
    (see `_consume_identity` -- this function is only consulted for
    `new_confidence == "uncertain"`).
    """
    if new_confidence != "uncertain" or existing is None:
        return False
    if existing.get("confidence") != "confirmed":
        return False
    age = now - existing.get("ts", 0.0)
    return age <= max_age_sec


class WindowService:
    def __init__(self) -> None:
        self.bus = OrionBusAsync(
            url=settings.ORION_BUS_URL,
            enforce_catalog=settings.ORION_BUS_ENFORCE_CATALOG,
        )
        self._consumer_task: Optional[asyncio.Task] = None
        self._identity_consumer_task: Optional[asyncio.Task] = None
        self._rpc_task: Optional[asyncio.Task] = None
        self._emitter_task: Optional[asyncio.Task] = None
        self._shutdown_event = asyncio.Event()

        # Per-stream ingest buffers: list of {artifact, ts, env}
        self._buffers: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self._buffer_lock = asyncio.Lock()

        # Latest identity_face hint per stream: {"hint": {...}, "ts": float}.
        # Separate from _buffers -- identity arrives on its own dedicated
        # channel (CHANNEL_WINDOW_IDENTITY_INTAKE), at its own (rate-
        # limited, opportunistic) cadence, not once per artifact like the
        # detection buffer. Read-then-gate-by-age in _flush_and_publish;
        # never grows unbounded (one entry per stream_id, overwritten).
        self._identity_by_stream: Dict[str, Dict[str, Any]] = {}
        self._last_sighting_at: Dict[str, float] = {}
        self._match_at: Dict[Tuple[str, str], List[float]] = {}
        self._identity_lock = asyncio.Lock()
        # Running count of identity_face verdicts by outcome (trace only).
        self._identity_checks: Dict[str, int] = defaultdict(int)

        self._live_lock = asyncio.Lock()
        self._live_by_stream: Dict[str, VisionWindowPayload] = {}
        self._live_global: Optional[VisionWindowPayload] = None
        self._recent_by_stream: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=settings.VISION_WINDOW_RECOVERY_MAX_N)
        )
        self._recent_global: deque = deque(maxlen=settings.VISION_WINDOW_RECOVERY_MAX_N)

        self._recovery: Optional[RecoveryStore] = None
        self._recovery_ok = False
        self._bus_ready = False

        self._cursor_i = 0
        self._belief_registry = SceneBeliefRegistry(
            vote_n=settings.WINDOW_BELIEF_VOTE_N,
            enter_votes=settings.WINDOW_BELIEF_ENTER_VOTES,
            exit_votes=settings.WINDOW_BELIEF_EXIT_VOTES,
        )
        self._fixtures = FixtureTracker(
            streams=[x for x in str(settings.WINDOW_STATIONARY_STREAMS or "").split(",")],
            min_sec=settings.VISION_STATIONARY_MIN_SEC,
            iou=settings.VISION_STATIONARY_IOU,
            max_gap_sec=settings.VISION_STATIONARY_MAX_GAP_SEC,
            room_streams=settings.VISION_STATIONARY_ROOM_STREAMS,
            room_min_sec=settings.VISION_STATIONARY_ROOM_MIN_SEC,
        )
        self._caption_gate = CaptionGate(
            streams=settings.WINDOW_CAPTION_GATE_STREAMS,
            labels=settings.WINDOW_CAPTION_GATE_LABELS,
            min_score=settings.WINDOW_CAPTION_GATE_MIN_SCORE,
            max_age_sec=settings.WINDOW_CAPTION_MAX_AGE_SEC,
            stationary_min_sec=settings.VISION_STATIONARY_MIN_SEC,
            stationary_iou=settings.VISION_STATIONARY_IOU,
            stationary_max_gap_sec=settings.VISION_STATIONARY_MAX_GAP_SEC,
            stationary_streams=settings.WINDOW_STATIONARY_STREAMS,
            stationary_room_streams=settings.VISION_STATIONARY_ROOM_STREAMS,
            stationary_room_min_sec=settings.VISION_STATIONARY_ROOM_MIN_SEC,
        )
        self._presence_registry = PresenceRegistry(
            grace_sec=settings.WINDOW_PRESENCE_GRACE_SEC,
            write_min_interval_sec=settings.WINDOW_PRESENCE_WRITE_MIN_INTERVAL_SEC,
            transitions_enabled=settings.WINDOW_PRESENCE_ENABLED and settings.VISION_PRESENCE_TRANSITIONS_ENABLED,
            # A stream with no window for longer than a window is considered
            # stale is dark: the service's own staleness contract, not a new knob.
            unknown_after_sec=settings.STALE_AFTER_MS / 1000.0,
            keepalive_sec=settings.VISION_PRESENCE_KEEPALIVE_SEC,
        )
        self._room_arrival = RoomArrivalCoordinator.from_settings(settings)
        # Background presence writes, tracked so they cannot be GC'd mid-flight
        # (asyncio.create_task holds only a weak reference -- same reasoning
        # as orion-vision-host's liveness alert task).
        self._presence_write_tasks: set = set()

        # Metrics counters (§12)
        self._m_ingest = 0
        self._m_snapshots = 0
        self._m_inventory_published = 0
        self._m_inventory_failed = 0
        self._m_crop_obs_published = 0
        self._m_crop_obs_failed = 0
        self._m_recovery_ok = 0
        self._m_recovery_fail = 0
        self._m_catchup_expired = 0
        self._m_caption_gate_accepted = 0
        self._m_caption_gate_rejected: Dict[str, int] = {}
        self._m_caption_events_published = 0
        self._m_caption_events_failed = 0
        self._m_room_arrival_published = 0
        self._m_room_arrival_failed = 0

    def _recovery_url(self) -> str:
        return (settings.VISION_WINDOW_RECOVERY_REDIS_URL or settings.ORION_BUS_URL).strip()

    def _next_cursor(self) -> str:
        self._cursor_i += 1
        return f"vw:{self._cursor_i:012d}:{uuid.uuid4().hex[:6]}"

    async def start(self) -> None:
        logger.remove()
        logger.add(lambda m: print(m, end=""), level=settings.LOG_LEVEL)

        logger.info(
            f"[WINDOW] Startup config: recovery_enabled={settings.VISION_WINDOW_RECOVERY_ENABLED} "
            f"redis_url_redacted=yes max_n={settings.VISION_WINDOW_RECOVERY_MAX_N} "
            f"ttl_sec={settings.VISION_WINDOW_RECOVERY_TTL_SEC} "
            f"flush_interval_ms={settings.FLUSH_INTERVAL_MS} "
            f"ready_requires_recovery={settings.VISION_WINDOW_READY_REQUIRES_RECOVERY}"
        )

        await self.bus.connect()
        self._bus_ready = True

        if settings.VISION_WINDOW_RECOVERY_ENABLED:
            self._recovery = RecoveryStore(
                self._recovery_url(),
                ttl_sec=settings.VISION_WINDOW_RECOVERY_TTL_SEC,
                max_n=settings.VISION_WINDOW_RECOVERY_MAX_N,
            )
            self._recovery_ok = await self._recovery.connect()
            if not self._recovery_ok:
                logger.warning("[WINDOW] Recovery disabled at runtime (connection failed)")
        else:
            self._recovery = None
            self._recovery_ok = False

        self._consumer_task = asyncio.create_task(self._consume())
        # WINDOW_IDENTITY_ENABLED alone is not sufficient (review finding,
        # 2026-08-26): the identity hint is only ever READ inside the
        # WINDOW_BELIEF_ENABLED branch of _flush_and_publish (presence and
        # council evidence both derive from belief's output). An operator
        # disabling belief (e.g. to debug scene-belief flapping) while
        # leaving identity's own flag at its true default would otherwise
        # get a consumer that keeps subscribing, keeps triggering real GPU
        # dispatch upstream, keeps writing _identity_by_stream -- and never
        # has any of it read by anything. CLAUDE.md section 0A names this
        # failure shape directly: "reducers alive but cursors stale."
        # Refusing to start the consumer is the deterministic gate instead
        # of a comment nobody reads.
        identity_consumer_enabled = settings.WINDOW_IDENTITY_ENABLED and settings.WINDOW_BELIEF_ENABLED
        if settings.WINDOW_IDENTITY_ENABLED and not settings.WINDOW_BELIEF_ENABLED:
            logger.warning(
                "[WINDOW] WINDOW_IDENTITY_ENABLED=true but WINDOW_BELIEF_ENABLED=false -- "
                "identity consumer NOT started (its output is only ever read inside the belief "
                "branch of _flush_and_publish; running it anyway would be pure waste)."
            )
        if identity_consumer_enabled:
            self._identity_consumer_task = asyncio.create_task(self._consume_identity())
        self._rpc_task = asyncio.create_task(self._consume_rpc())
        self._emitter_task = asyncio.create_task(self._emit_loop())
        logger.info(
            f"[WINDOW] Started. intake={settings.CHANNEL_WINDOW_INTAKE} "
            f"identity_intake={settings.CHANNEL_WINDOW_IDENTITY_INTAKE if identity_consumer_enabled else 'disabled'} "
            f"pub={settings.CHANNEL_WINDOW_PUB} rpc={settings.CHANNEL_WINDOW_REQUEST}"
        )

    async def stop(self) -> None:
        self._shutdown_event.set()
        for t in [self._consumer_task, self._identity_consumer_task, self._rpc_task, self._emitter_task]:
            if t:
                try:
                    t.cancel()
                    await t
                except asyncio.CancelledError:
                    pass
        await self._close_presence_transitions()
        await self.bus.close()
        self._bus_ready = False
        if self._recovery:
            await self._recovery.close()
            self._recovery = None

    def _should_flush_stream(self, stream_id: str, now: float) -> bool:
        buf = self._buffers.get(stream_id) or []
        if not buf:
            return False
        first_ts = buf[0]["ts"]
        age_ms = (now - first_ts) * 1000.0
        if len(buf) >= settings.MAX_ARTIFACTS_PER_WINDOW:
            return True
        if age_ms >= float(settings.FLUSH_INTERVAL_MS):
            return True
        if age_ms >= float(settings.MAX_WINDOW_AGE_MS):
            return True
        if age_ms >= settings.WINDOW_SIZE_SEC * 1000.0 and len(buf) > 0:
            return True
        return False

    async def _consume(self) -> None:
        await run_subscription(
            self.bus,
            settings.CHANNEL_WINDOW_INTAKE,
            self._on_intake,
            stop_event=self._shutdown_event,
            name="vision-window.consume",
        )

    async def _on_intake(self, msg: dict) -> None:
        data = msg.get("data")
        decoded = self.bus.codec.decode(data)
        if not decoded.ok:
            return
        env = decoded.envelope
        try:
            if isinstance(env.payload, dict):
                payload = VisionArtifactPayload(**env.payload)
            else:
                payload = env.payload
        except Exception as e:
            logger.warning(f"[WINDOW] Invalid artifact payload: {e}")
            return
        sk = stream_key_from_artifact(payload)
        # The body car's own view: orion-body-roam already reads it, and what is in it changes because Orion
        # drives. It is not a room, so no window, scene inventory, presence or person crop comes from it.
        if sk == BODY_CAR_STREAM_ID:
            logger.debug(f"[WINDOW] body_car_artifact skip artifact={payload.artifact_id}")
            return
        logger.debug(f"[WINDOW] ingest accepted stream={sk} artifact={payload.artifact_id}")
        self._m_ingest += 1
        async with self._buffer_lock:
            self._buffers[sk].append({"artifact": payload, "ts": time.time(), "env": env})
        await self._publish_crop_observation(payload, env)

    async def _consume_identity(self) -> None:
        """Separate loop, separate channel from _consume() above --
        identity_face artifacts arrive on their own dedicated,
        single-consumer lane (CHANNEL_WINDOW_IDENTITY_INTAKE, see
        settings.py's docstring for why it is not the general
        CHANNEL_WINDOW_INTAKE broadcast). Stores the latest usable reading
        per stream -- this is presence-shaped state (what does the LATEST
        evidence say), not a window buffer, so it never accumulates and
        never needs a size cap.

        NOT an unconditional overwrite as of 2026-08-26 (doc fixed per
        review finding -- this used to claim it was): a fresh "uncertain"
        reading is dropped instead of overwriting when a still-fresh
        "confirmed" entry already holds the slot -- see
        `_should_ignore_uncertain_reading`'s own docstring for the full
        sticky-confirmed-vs-flicker reasoning. A fresh "confirmed" reading
        is never subject to that hold-off and always overwrites.
        """
        await run_subscription(
            self.bus,
            settings.CHANNEL_WINDOW_IDENTITY_INTAKE,
            self._on_identity,
            stop_event=self._shutdown_event,
            name="vision-window.consume_identity",
        )

    async def _on_identity(self, msg: dict) -> None:
        data = msg.get("data")
        decoded = self.bus.codec.decode(data)
        if not decoded.ok:
            return
        env = decoded.envelope
        try:
            if isinstance(env.payload, dict):
                payload = VisionArtifactPayload(**env.payload)
            else:
                payload = env.payload
        except Exception as e:
            logger.warning(f"[WINDOW] Invalid identity artifact payload: {e}")
            return
        try:
            verdict = identity_verdict_summary(payload)
            self._identity_checks[verdict["outcome"]] += 1
            logger.info(
                f"[WINDOW] identity_check stream={stream_key_from_artifact(payload)} "
                f"outcome={verdict['outcome']} faces={verdict['faces']} "
                f"similarity={verdict['similarity']} detect_conf={verdict['detect_confidence']} "
                f"corr={payload.correlation_id} totals={dict(self._identity_checks)}"
            )
        except Exception as e:  # the trace must never kill the identity loop
            logger.warning(f"[WINDOW] identity_check trace failed: {e}")
        hint = identity_hint_from_artifact(payload)
        confidence = identity_confidence_from_artifact(payload)
        try:
            await self._maybe_publish_sighting(payload, hint)
        except Exception as e:  # a sighting must never kill the identity loop
            logger.warning(f"[WINDOW] identity sighting publish failed: {e}")
        if hint is None and confidence is None:
            # No usable signal at all (no face detected, or a
            # gallery-misconfig candidate) -- nothing to store.
            # Never clears a still-fresh prior reading either way;
            # the freshness gate in _flush_and_publish is what
            # decides whether an older reading is still usable, not
            # this arrival.
            return
        sk = stream_key_from_artifact(payload)
        async with self._identity_lock:
            existing = self._identity_by_stream.get(sk)
            if _should_ignore_uncertain_reading(
                existing, confidence, now=time.time(), max_age_sec=settings.WINDOW_IDENTITY_MAX_AGE_SEC
            ):
                logger.debug(
                    f"[WINDOW] identity_hint stream={sk} unsure_reading_ignored "
                    f"still_fresh_confirmed=true"
                )
                return
            self._identity_by_stream[sk] = {"hint": hint, "confidence": confidence, "ts": time.time()}
        logger.debug(
            f"[WINDOW] identity_hint stream={sk} "
            f"subject={hint['subject'] if hint else None} confidence={confidence}"
        )

    async def _consume_rpc(self) -> None:
        await run_subscription(
            self.bus,
            settings.CHANNEL_WINDOW_REQUEST,
            self._on_rpc,
            stop_event=self._shutdown_event,
            name="vision-window.consume_rpc",
        )

    def _on_rpc(self, msg: dict) -> None:
        # Starts its own task and returns None so the stream is not held up.
        decoded = self.bus.codec.decode(msg.get("data"))
        if not decoded.ok:
            return
        asyncio.create_task(self._handle_rpc(decoded.envelope))

    async def _handle_rpc(self, env: BaseEnvelope) -> None:
        try:
            if isinstance(env.payload, dict):
                req = VisionWindowRequestPayload(**env.payload)
            else:
                req = env.payload
        except Exception as e:
            logger.error(f"[WINDOW] RPC invalid payload: {e}")
            return
        art = req.artifact
        sk = stream_key_from_artifact(art)
        now = time.time()
        entry = {"artifact": art, "ts": now, "env": env}
        # Single projection path: same flush/materialize as streaming (§3.3)
        await self._flush_and_publish(
            stream_id=sk,
            buffered=[entry],
            correlation_id=env.correlation_id,
            causality_chain=list(env.causality_chain),
        )
        async with self._live_lock:
            window_payload = self._live_by_stream.get(sk) or self._live_global
        if window_payload is None:
            return
        res_payload = VisionWindowResultPayload(window=window_payload)
        reply_env = BaseEnvelope(
            kind="vision.window.result",
            source=_source_ref(),
            correlation_id=env.correlation_id,
            causality_chain=[*env.causality_chain],
            payload=res_payload.model_dump(mode="json"),
            reply_to=None,
        )
        if env.reply_to:
            await self.bus.publish(env.reply_to, reply_env)

    async def _emit_loop(self) -> None:
        while not self._shutdown_event.is_set():
            now = time.time()
            async with self._buffer_lock:
                stream_ids = list(self._buffers.keys())
            for sid in stream_ids:
                flush = False
                async with self._buffer_lock:
                    if self._should_flush_stream(sid, now):
                        flush = True
                if flush:
                    await self._drain_stream(sid)
            if self._presence_registry.sweep_stale(now) or self._presence_registry.has_pending():
                self._flush_presence_transitions()
            await asyncio.sleep(0.25)

    async def _maybe_publish_room_arrival(
        self,
        stream_id: str,
        *,
        identity_hint: Optional[Dict[str, Any]],
        now: float,
        correlation_id: UUID,
        causality_chain: List[Any],
    ) -> None:
        if not settings.VISION_ROOM_ARRIVAL_EVENTS_ENABLED:
            return
        snapshot = self._presence_registry.current_snapshot(stream_id)
        if snapshot is None:
            return
        tracker = self._presence_registry.tracker(stream_id)
        try:
            event, narrative, verdict = self._room_arrival.maybe_fire(
                stream_id,
                snapshot,
                tracker,
                now=now,
                identity_hint=identity_hint,
                correlation_id=str(correlation_id),
            )
            if event is None:
                if verdict.reason not in ("ok",):
                    logger.debug(
                        f"[WINDOW] room_arrival_gate stream={stream_id} reason={verdict.reason}"
                    )
                return
            env_room = BaseEnvelope(
                kind="vision.room.arrival.v1",
                source=_source_ref(),
                correlation_id=correlation_id,
                causality_chain=[*causality_chain],
                payload=event.model_dump(mode="json"),
            )
            await self.bus.publish(settings.CHANNEL_ROOM_ARRIVAL_EVENTS_PUB, env_room)
            item = build_room_arrival_bundle_item(event, narrative=narrative or "someone came into the room")
            env_ve = BaseEnvelope(
                kind="vision.event.bundle",
                source=_source_ref(),
                correlation_id=correlation_id,
                causality_chain=[*causality_chain],
                payload=VisionEventPayload(events=[item]).model_dump(mode="json"),
            )
            await self.bus.publish(settings.CHANNEL_CAPTION_EVENTS_PUB, env_ve)
            self._m_room_arrival_published += 1
            logger.info(
                f"[WINDOW] room_arrival_published stream={stream_id} event_id={event.event_id} "
                f"channel={settings.CHANNEL_ROOM_ARRIVAL_EVENTS_PUB} reason={verdict.reason}"
            )
        except Exception as exc:  # noqa: BLE001
            self._m_room_arrival_failed += 1
            logger.warning(f"[WINDOW] room_arrival_publish_failed stream={stream_id} err={exc}")

    async def _publish_caption_events(
        self,
        accepted: List[Dict[str, Any]],
        stream_id: str,
        correlation_id: UUID,
        causality_chain: List[Any],
    ) -> None:
        """Each accepted caption -> one `camera_caption` vision_events row via
        the scribe (app/caption_events.py). The council cannot carry it: its
        transition gate skips windows whose labels did not change, and that
        skipped the first accepted caption live (2026-10-16). Never raises:
        a failed publish is counted, never a failed flush."""
        if not settings.WINDOW_CAPTION_EVENTS_ENABLED:
            return
        for record in accepted:
            try:
                item = build_caption_event(record, stream_id=stream_id)
                if item is None:
                    continue
                env = BaseEnvelope(
                    kind="vision.event.bundle",
                    source=_source_ref(),
                    correlation_id=correlation_id,
                    causality_chain=[*causality_chain],
                    payload=VisionEventPayload(events=[item]).model_dump(mode="json"),
                )
                await self.bus.publish(settings.CHANNEL_CAPTION_EVENTS_PUB, env)
                self._m_caption_events_published += 1
                logger.info(
                    f"[WINDOW] caption_event_published stream={stream_id} event_id={item.event_id} "
                    f"artifact={record.get('artifact_id')} channel={settings.CHANNEL_CAPTION_EVENTS_PUB}"
                )
            except Exception as exc:  # noqa: BLE001 -- never fail the window flush
                self._m_caption_events_failed += 1
                logger.warning(
                    f"[WINDOW] caption_event_publish_failed stream={stream_id} "
                    f"artifact={record.get('artifact_id')} err={exc}"
                )

    async def _drain_stream(self, stream_id: str) -> None:
        async with self._buffer_lock:
            buf = self._buffers.get(stream_id)
            if not buf:
                return
            items = list(buf)
            buf.clear()
        await self._flush_and_publish(
            stream_id=stream_id,
            buffered=items,
            correlation_id=uuid.uuid4(),
            causality_chain=[],
        )

    async def _flush_and_publish(
        self,
        *,
        stream_id: str,
        buffered: List[Dict[str, Any]],
        correlation_id: Optional[Union[str, UUID]],
        causality_chain: List[Any],
    ) -> None:
        if not buffered:
            return
        items: List[Tuple[VisionArtifactPayload, float]] = [(b["artifact"], b["ts"]) for b in buffered]
        # Detector-agreement gate (app/caption_gate.py): before the summary is
        # built, so a rejected caption never reaches summary.captions.
        accepted_captions: List[Dict[str, Any]] = []
        items, caption_gate_stats, caption_rejections = self._caption_gate.apply(
            stream_id, items, accepted_out=accepted_captions
        )
        if caption_gate_stats:
            self._m_caption_gate_accepted += caption_gate_stats["accepted"]
            for reason, n in caption_gate_stats["rejected"].items():
                self._m_caption_gate_rejected[reason] = self._m_caption_gate_rejected.get(reason, 0) + n
        for rej in caption_rejections:
            logger.info(
                f"[WINDOW] caption_rejected stream={stream_id} reason={rej['reason']} "
                f"artifact={rej['artifact_id']} text={rej['text']!r}"
            )
        for acc in accepted_captions:
            logger.info(
                f"[WINDOW] caption_accepted stream={stream_id} artifact={acc['artifact_id']} "
                f"labels={','.join(acc['labels']) or '-'} frame_ts={acc.get('frame_ts')} "
                f"text={str(acc['text'])[:160]!r}"
            )
        # Skip missing envelopes (direct test calls); production ingest always attaches env.
        envs: List[BaseEnvelope] = [b["env"] for b in buffered if b["env"] is not None]
        window_start = min(b["ts"] for b in buffered)
        window_end = time.time()
        cursor = self._next_cursor()
        payload = build_window_payload(
            stream_id=stream_id,
            items=items,
            envs=envs,
            window_start=window_start,
            window_end=window_end,
            cursor=cursor,
            stale_after_ms=settings.STALE_AFTER_MS,
        )
        if caption_gate_stats:
            payload = payload.model_copy(
                update={"summary": {**(payload.summary or {}), "caption_gate": caption_gate_stats}}
            )
        fixture_only = self._caption_gate.fixture_only_labels(stream_id)
        if fixture_only:
            summary = dict(payload.summary or {})
            summary["evidence"] = {**(summary.get("evidence") or {}), "fixture_only_labels": fixture_only}
            payload = payload.model_copy(update={"summary": summary})
        identity_hint: Optional[Dict[str, Any]] = None
        identity_confidence: Optional[str] = None
        if settings.WINDOW_BELIEF_ENABLED and settings.WINDOW_IDENTITY_ENABLED:
            # Fetched HERE, before the belief block below, not inside it
            # (review finding, 2026-08-26): this is the one await in this
            # method, and inserting it between SceneBeliefRegistry.observe()
            # and _note_presence() broke what was previously an atomic
            # (no-await) stretch. _flush_and_publish is genuinely reachable
            # concurrently for the same stream_id (unserialized
            # asyncio.create_task per RPC message in _handle_rpc, plus the
            # independent periodic emit loop's _drain_stream), so two
            # flushes could interleave exactly at that await point and apply
            # belief/presence updates out of order. Fetching first keeps the
            # belief block itself await-free, exactly as it was before this
            # field existed. hint and confidence are fetched TOGETHER via one
            # locked read (review finding, 2026-08-26): two separate
            # lock-acquiring calls left a window where the concurrently
            # running _consume_identity() task could overwrite
            # _identity_by_stream[sk] between them, pairing an OLDER hint
            # with a NEWER confidence (or vice versa) for the same flush --
            # e.g. a confirmed name from one artifact alongside
            # identity_uncertain=True from a later, different artifact.
            identity_hint, identity_confidence = await self._get_fresh_identity_reading(
                stream_id, now=window_end
            )

        # A window holding only a late caption (no detection pass) is not a
        # look at the scene: it must not vote "saw nobody" into the belief
        # tracker or presence.
        looked = any(not is_caption_only(a) for a, _ in items)
        if settings.WINDOW_BELIEF_ENABLED and looked:
            summary = dict(payload.summary or {})
            evidence = dict(summary.get("evidence") or {})
            observed = frozenset(str(x).strip().lower() for x in evidence.get("hard_labels") or [] if str(x).strip())
            result = self._belief_registry.observe(stream_id, observed)
            summary["evidence"] = self._belief_registry.enrich_evidence(stream_id, evidence)

            if identity_hint and "person" in observed:
                # Code-enforced, not just prompt-trusted (review finding,
                # 2026-08-26): council's hedging rule for this field
                # (interpretation.py) is a prompt instruction, not a
                # guarantee, and an identity hint can outlive the person it
                # was about by up to WINDOW_IDENTITY_MAX_AGE_SEC (default
                # 90s). Gating on THIS window's own raw hard_labels (not
                # believed_labels, which lags behind by design -- and
                # matches the existing "Activity verbs require person in
                # hard_labels" rule's own semantics one line below) means a
                # person-less window structurally cannot carry an
                # identity_hypothesis, regardless of what the LLM does with
                # a stray one. Only ever ADDS the key -- an absent/stale/
                # unpersoned hint means no identity_hypothesis field at all,
                # not a field asserting "unsure"/"unknown".
                summary["evidence"] = {**summary["evidence"], "identity_hypothesis": identity_hint}

            payload = payload.model_copy(update={"summary": summary})
            if settings.WINDOW_PRESENCE_ENABLED:
                # A person who has not moved for VISION_STATIONARY_MIN_SEC (a
                # prop) does not make the stream present (app/fixtures.py).
                self._fixtures.observe_window(stream_id, _person_boxes(items))
                self._note_presence(
                    stream_id,
                    self._fixtures.presence_labels(stream_id, result.believed_labels),
                    identity_hint=identity_hint,
                    identity_confidence=identity_confidence,
                )
            if result.added or result.removed:
                added = ",".join(sorted(result.added)) or "-"
                removed = ",".join(sorted(result.removed)) or "-"
                believed = ",".join(sorted(result.believed_labels)) or "-"
                logger.info(
                    f"[WINDOW] belief_transition stream={stream_id} "
                    f"added={added} removed={removed} believed={believed}"
                )
        env_dump = payload.model_dump(mode="json")

        async with self._live_lock:
            self._live_by_stream[stream_id] = payload
            self._live_global = payload
            self._recent_by_stream[stream_id].appendleft(env_dump)
            self._recent_global.appendleft(env_dump)

        if self._recovery and self._recovery.enabled:
            ok = await self._recovery.persist_snapshot(stream_id, env_dump, cursor)
            if ok:
                self._m_recovery_ok += 1
            else:
                self._m_recovery_fail += 1

        cid = _corr_uuid(correlation_id)
        if settings.WINDOW_BELIEF_ENABLED and looked and settings.WINDOW_PRESENCE_ENABLED:
            await self._maybe_publish_room_arrival(
                stream_id,
                identity_hint=identity_hint,
                now=window_end,
                correlation_id=cid,
                causality_chain=causality_chain,
            )
        envelope = BaseEnvelope(
            kind="vision.window",
            source=_source_ref(),
            correlation_id=cid,
            causality_chain=[*causality_chain],
            payload=payload.model_dump(mode="json"),
        )
        await self.bus.publish(settings.CHANNEL_WINDOW_PUB, envelope)
        self._m_snapshots += 1
        if accepted_captions:
            await self._publish_caption_events(accepted_captions, stream_id, cid, causality_chain)
        await self._publish_scene_inventory(payload, stream_id, cid, causality_chain)
        logger.info(
            f"[WINDOW] flush snapshot_id={payload.window_id} stream={stream_id} "
            f"artifacts={len(buffered)} cursor={cursor}"
        )

    async def _publish_scene_inventory(
        self,
        payload: VisionWindowPayload,
        stream_id: str,
        correlation_id: str,
        causality_chain: List[str],
    ) -> None:
        """Emit this window's scene census. Best effort; never blocks a flush.

        Written on EVERY window, deliberately unlike `vision_events`. The
        council only re-interprets when the observed label SET changes and logs
        `reason=stable_scene` otherwise, so a pure count change (two boxes
        become one) emits no event at all -- and a departure is a non-event by
        nature, since nothing fires when a thing stops being there. Object
        permanence needs a continuous record, so this one is unconditional and
        a timer-driven reducer reads it later.

        A failure here must never cost a window: the snapshot is already
        published and cached by the time this runs.
        """
        if not settings.WINDOW_SCENE_INVENTORY_ENABLED or not self.bus:
            return
        try:
            summary = payload.summary or {}
            evidence = summary.get("evidence") or {}
            inventory = VisionSceneInventoryV1(
                window_id=payload.window_id,
                stream_id=payload.stream_id or stream_id,
                camera_id=payload.camera_id,
                window_start_ts=payload.start_ts,
                window_end_ts=payload.end_ts,
                frame_count=int(summary.get("item_count") or 0),
                counts={str(k): int(v) for k, v in (summary.get("object_counts") or {}).items()},
                detections={
                    str(k): int(v) for k, v in (summary.get("label_detections") or {}).items()
                },
                believed_labels=[str(x) for x in (evidence.get("believed_hard_labels") or [])],
            )
            await self.bus.publish(
                settings.CHANNEL_SCENE_INVENTORY_PUB,
                BaseEnvelope(
                    kind="vision.scene.inventory.v1",
                    source=_source_ref(),
                    correlation_id=correlation_id,
                    causality_chain=[*causality_chain],
                    payload=inventory.model_dump(mode="json"),
                ),
            )
            self._m_inventory_published += 1
        except Exception as exc:
            self._m_inventory_failed += 1
            logger.warning(f"[WINDOW] scene inventory publish failed: {exc}")

    async def _maybe_publish_sighting(self, payload: VisionArtifactPayload, hint: Optional[dict]) -> bool:
        """One IdentitySightingV1 per home camera per sitting: on one "probable" match, or on
        WINDOW_SIGHTING_MIN_MATCHES "possible"-or-better matches within the window. Rate-limited
        per stream (WINDOW_SIGHTING_MIN_INTERVAL_SEC). True when published."""
        state = (hint or {}).get("state")
        if not settings.WINDOW_SIGHTING_ENABLED or not self.bus or state not in ("probable", "possible"):
            return False
        stream = stream_key_from_artifact(payload)
        homes = {x.strip() for x in settings.WINDOW_SIGHTING_HOME_STREAMS.split(",") if x.strip()}
        if stream not in homes:
            return False
        now = time.time()
        # Keyed by (camera, person): matches for different gallery subjects never corroborate.
        key = (stream, str((hint or {}).get("subject") or ""))
        recent = [t for t in self._match_at.get(key, []) if now - t <= settings.WINDOW_SIGHTING_MATCH_WINDOW_SEC]
        recent.append(now)
        self._match_at[key] = recent[-20:]
        # One "probable" is enough on its own; "possible" needs company (2026-10-10 loosening).
        if state == "probable":
            outcome = "probable"
        elif len(recent) >= max(1, int(settings.WINDOW_SIGHTING_MIN_MATCHES)):
            outcome = "corroborated"
        else:
            return False
        last = self._last_sighting_at.get(stream)
        if last is not None and now - last < settings.WINDOW_SIGHTING_MIN_INTERVAL_SEC:
            return False
        sim = hint.get("similarity")
        frame_ts = (payload.inputs or {}).get("frame_ts") if isinstance(payload.inputs, dict) else None
        seen_at = (datetime.fromtimestamp(float(frame_ts), tz=timezone.utc)
                   if isinstance(frame_ts, (int, float)) else datetime.now(timezone.utc))
        sighting = IdentitySightingV1(
            subject=str(hint.get("subject") or ""), stream_id=stream,
            seen_at=seen_at, similarity=float(sim) if isinstance(sim, (int, float)) else 0.0,
            correlation_id=str(payload.correlation_id or ""), outcome=outcome,
        )
        await self.bus.publish(settings.CHANNEL_IDENTITY_SIGHTING_PUB, BaseEnvelope(
            kind=IDENTITY_SIGHTING_KIND, source=_source_ref(), payload=sighting.model_dump(mode="json")))
        self._last_sighting_at[stream] = now
        logger.info(f"[WINDOW] identity_sighting stream={stream} outcome={outcome} "
                    f"similarity={sighting.similarity:.3f} matches_in_window={len(recent)}")
        return True

    async def _publish_crop_observation(self, artifact: VisionArtifactPayload, env: BaseEnvelope) -> None:
        """Per-artifact, not per-window: every tracked-label box the host
        zoned/embedded (walkway individuals, idea 1) goes to the individuals
        reducer with its own frame time (patio boxes included, with vectors
        and faces since 2026-10-15). Empty face keys are left out so a
        not-yet-redeployed sql-writer (VisionCropV1 is extra="forbid") still
        accepts face-less crops. Best effort, like the inventory:
        a failure here must never cost ingest."""
        if not settings.WINDOW_CROP_OBSERVATIONS_ENABLED or not self.bus:
            return
        try:
            obs = build_crop_observation(artifact)
            if obs is None:
                return
            try:
                cid = _corr_uuid(getattr(env, "correlation_id", None))
            except ValueError:
                cid = uuid.uuid4()
            await self.bus.publish(
                settings.CHANNEL_CROP_OBSERVATIONS_PUB,
                BaseEnvelope(
                    kind="vision.crop.observation.v1",
                    source=_source_ref(),
                    correlation_id=cid,
                    causality_chain=[*(getattr(env, "causality_chain", None) or [])],
                    payload=_crop_payload(obs),
                ),
            )
            self._m_crop_obs_published += 1
        except Exception as exc:
            self._m_crop_obs_failed += 1
            logger.warning(f"[WINDOW] crop observation publish failed: {exc}")

    async def _get_fresh_identity_reading(
        self, stream_id: str, *, now: float
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """The latest identity_face (hint, confidence) pair for this stream,
        or (None, None) if there isn't one or it is too old to speak to
        "now" -- same staleness discipline as orion/situational/context.py's
        percept gate. Age is measured against ``now`` (the window's own
        end_ts), not wall-clock time.time(), so a slow flush cannot make an
        otherwise-fresh reading read as stale relative to the window it is
        being folded into.

        Returns BOTH fields from ONE lock acquisition (review finding,
        2026-08-26: two separate getters, each with its own lock
        acquisition, left a window where the concurrently-running
        _consume_identity() task could overwrite the entry between them --
        pairing an older hint with a newer confidence, or vice versa, for
        the same flush). `hint` and `confidence` are independently either
        present or None per their own producing functions' own contracts
        (identity_hint_from_artifact / identity_confidence_from_artifact in
        projection.py) -- this method does not otherwise couple them.
        """
        async with self._identity_lock:
            entry = self._identity_by_stream.get(stream_id)
        if entry is None:
            return None, None
        age = now - entry["ts"]
        if age > settings.WINDOW_IDENTITY_MAX_AGE_SEC:
            return None, None
        return entry.get("hint"), entry.get("confidence")

    def _note_presence(
        self,
        stream_id: str,
        believed_labels: frozenset[str],
        *,
        identity_hint: Optional[Dict[str, Any]] = None,
        identity_confidence: Optional[str] = None,
    ) -> None:
        """Update presence and, if due, fire a best-effort Postgres write.

        Best-effort end to end: `PresenceRegistry.record` never raises, and a
        failed or slow write cannot delay this window's flush -- the same
        contract as the scene-belief transition it rides alongside.
        """
        snapshot = self._presence_registry.record(
            stream_id, believed_labels, identity_hint=identity_hint, identity_confidence=identity_confidence
        )
        self._flush_presence_transitions()
        if snapshot is None:
            return
        if not settings.POSTGRES_URI:
            return
        task = asyncio.create_task(
            asyncio.to_thread(
                write_snapshot_to_postgres,
                stream_id,
                snapshot,
                postgres_uri=settings.POSTGRES_URI,
            )
        )
        self._presence_write_tasks.add(task)
        task.add_done_callback(self._presence_write_tasks.discard)

    async def _close_presence_transitions(self) -> None:
        """A graceful stop closes every company stretch: after this nothing is known. The
        registry refuses later transitions (an in-flight RPC flush cannot write after it)."""
        self._presence_registry.close(time.time())
        pending = list(self._presence_write_tasks)
        if pending:  # let the last real transitions land first (bounded)
            await asyncio.wait(pending, timeout=5.0)
        rows = self._presence_registry.drain_transitions()
        if rows and settings.POSTGRES_URI:
            try:
                await asyncio.wait_for(
                    asyncio.to_thread(write_transitions_to_postgres, rows, postgres_uri=settings.POSTGRES_URI),
                    timeout=5.0,
                )
            except Exception as exc:
                logger.warning(f"[WINDOW] presence_transition_shutdown_write_failed error={exc}")

    async def _write_transitions(self, rows: List[Dict[str, Any]]) -> None:
        written = await asyncio.to_thread(write_transitions_to_postgres, rows, postgres_uri=settings.POSTGRES_URI)
        if not written:
            # Retried with the next flush or sweep; a lost closing row would otherwise merge
            # two visits (the reducer also guards against that).
            self._presence_registry.requeue(rows)

    def _flush_presence_transitions(self) -> None:
        """Fire-and-forget append of any queued presence transition rows.
        Always drains (so the queue never grows when Postgres is unset); a
        failed write is logged inside write_transitions_to_postgres and never
        reaches the state machine or this flush."""
        rows = self._presence_registry.drain_transitions()
        if not rows or not settings.POSTGRES_URI:
            return
        for r in rows:
            logger.info(
                f"[WINDOW] presence_transition stream={r['presence_id']} "
                f"{r['from_state'] or '-'}->{r['to_state']} confirmed={r['identity_confirmed']}"
            )
        task = asyncio.create_task(self._write_transitions(rows))
        self._presence_write_tasks.add(task)
        task.add_done_callback(self._presence_write_tasks.discard)

    async def health_live(self) -> Dict[str, Any]:
        return {"status": "ok", "service": settings.SERVICE_NAME, "version": settings.SERVICE_VERSION}

    async def ready_probe(self) -> Tuple[bool, str]:
        if not self._bus_ready:
            return False, "bus_not_connected"
        if settings.VISION_WINDOW_READY_REQUIRES_RECOVERY:
            if not self._recovery or not self._recovery.enabled:
                return False, "recovery_required_unavailable"
            if not await self._recovery.ping():
                return False, "recovery_ping_failed"
        elif self._recovery and self._recovery.enabled:
            if not await self._recovery.ping():
                return True, "degraded_recovery_unavailable"
        return True, "ok"

    def _cap_limit(self, limit: Optional[int]) -> int:
        raw = limit or 20
        return max(1, min(int(raw), settings.VISION_WINDOW_HTTP_MAX_LIMIT))

    async def http_current(self, stream_id: Optional[str]) -> Dict[str, Any]:
        async with self._live_lock:
            if stream_id:
                live = self._live_by_stream.get(stream_id)
            else:
                live = self._live_global
        if live:
            body = envelope_to_http_dict(live, source="live_state")
            body["status"] = "ok"
            return body
        if self._recovery and self._recovery.enabled:
            data = await self._recovery.read_latest(stream_id)
            if data:
                try:
                    p = VisionWindowPayload(**data)
                    body = envelope_to_http_dict(p, source="recovery_state")
                    body["status"] = "ok"
                    return body
                except ValidationError:
                    pass
        return {
            "status": "empty",
            "source": "none",
            "snapshot_id": None,
            "stream_id": stream_id,
            "generated_at": None,
            "cursor": None,
            "age_ms": None,
            "envelope": None,
        }

    async def http_current_stale_check(self, stream_id: Optional[str]) -> Dict[str, Any]:
        body = await self.http_current(stream_id)
        if body.get("status") == "empty":
            return body
        env = body.get("envelope") or {}
        end_ts = float(env.get("end_ts") or 0)
        age_ms = int(max(0.0, (time.time() - end_ts) * 1000))
        stale_after = int((env.get("freshness") or {}).get("stale_after_ms") or settings.STALE_AFTER_MS)
        if age_ms > stale_after:
            body["status"] = "stale"
        return body

    async def http_recent(self, stream_id: Optional[str], limit: int) -> Dict[str, Any]:
        lim = self._cap_limit(limit)
        recovery_ok = bool(self._recovery and self._recovery.enabled and await self._recovery.ping())
        rows: List[Dict[str, Any]] = []
        if recovery_ok:
            rows = await self._recovery.read_last_n(stream_id, lim)
        if not rows:
            async with self._live_lock:
                dq = self._recent_by_stream[stream_id] if stream_id else self._recent_global
                rows = list(dq)[:lim]
        degraded = settings.VISION_WINDOW_RECOVERY_ENABLED and not recovery_ok
        return {"items": rows, "recovery_degraded": degraded, "limit": lim}

    async def http_catchup(
        self, stream_id: Optional[str], after_cursor: Optional[str], limit: int
    ) -> Any:
        lim = self._cap_limit(limit)
        recovery_ok = bool(self._recovery and self._recovery.enabled and await self._recovery.ping())
        rows: List[Dict[str, Any]] = []
        if recovery_ok:
            rows = await self._recovery.read_last_n(stream_id, settings.VISION_WINDOW_RECOVERY_MAX_N)
        if not rows:
            async with self._live_lock:
                dq = self._recent_by_stream[stream_id] if stream_id else self._recent_global
                rows = list(dq)
        degraded = settings.VISION_WINDOW_RECOVERY_ENABLED and not recovery_ok
        if not after_cursor:
            return {"items": rows[:lim], "recovery_degraded": degraded}
        sorted_rows = sorted(rows, key=lambda r: str(r.get("cursor") or ""))
        cursors = [str(r.get("cursor") or "") for r in sorted_rows if r.get("cursor")]
        if not cursors:
            return {"items": [], "recovery_degraded": degraded}
        earliest = min(cursors)
        latest = max(cursors)
        if after_cursor < earliest:
            self._m_catchup_expired += 1
            logger.info(f"[WINDOW] catch-up cursor_expired after={after_cursor}")
            return JSONResponse(
                status_code=200,
                content={
                    "status": "cursor_expired",
                    "message": "Requested cursor is outside the bounded recovery window.",
                    "latest_cursor": latest,
                    "earliest_available_cursor": earliest,
                },
            )
        out: List[Dict[str, Any]] = []
        for r in sorted_rows:
            c = str(r.get("cursor") or "")
            if c and c > after_cursor:
                out.append(r)
            if len(out) >= lim:
                break
        return {"items": out[:lim], "recovery_degraded": degraded}


service = WindowService()
heartbeat_chassis: HeartbeatOnly | None = None


def build_heartbeat_chassis() -> HeartbeatOnly:
    """Own, independent bus connection publishing SystemHealthV1 to orion:system:health
    every heartbeat_interval_sec. Deliberately separate from `service.bus` above (see
    docs/superpowers/specs/2026-07-24-service-heartbeat-node-telemetry-design.md)."""
    return HeartbeatOnly(
        ChassisConfig(
            service_name=settings.SERVICE_NAME,
            service_version=settings.SERVICE_VERSION,
            node_name=settings.NODE_NAME,
            bus_url=settings.ORION_BUS_URL,
            bus_enabled=True,
            heartbeat_interval_sec=settings.HEARTBEAT_INTERVAL_SEC,
        )
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    global heartbeat_chassis
    from orion.postgres.dsn import require_nonempty

    require_nonempty(settings.POSTGRES_URI, "VISION_WINDOW_PG_DSN", "orion_vision_window")
    from app.presence import assert_service_login

    await asyncio.to_thread(assert_service_login, settings.POSTGRES_URI, "orion_vision_window")
    await service.start()
    try:
        heartbeat_chassis = build_heartbeat_chassis()
        await heartbeat_chassis.start_background()
        logger.info(
            f"[WINDOW] system_health_heartbeat_started service={settings.SERVICE_NAME} "
            f"interval_sec={settings.HEARTBEAT_INTERVAL_SEC}"
        )
    except Exception as exc:
        logger.warning(f"[WINDOW] system_health_heartbeat_start_failed error={exc}")
        heartbeat_chassis = None
    yield
    if heartbeat_chassis is not None:
        try:
            await heartbeat_chassis.stop()
        except Exception as exc:
            logger.warning(f"[WINDOW] system_health_heartbeat_stop_error error={exc}")
        heartbeat_chassis = None
    await service.stop()


app = FastAPI(title="Orion Vision Window", version="0.1.0", lifespan=lifespan)


@app.get("/healthz")
async def healthz() -> Dict[str, Any]:
    return await service.health_live()


@app.get("/readyz")
async def readyz() -> JSONResponse:
    ok, reason = await service.ready_probe()
    code = 200 if ok else 503
    return JSONResponse(status_code=code, content={"status": "ready" if ok else "not_ready", "detail": reason})


@app.get("/api/vision-window/current")
async def api_current() -> Dict[str, Any]:
    return await service.http_current_stale_check(None)


@app.get("/api/vision-window/streams/{stream_id}/current")
async def api_current_stream(stream_id: str) -> Dict[str, Any]:
    return await service.http_current_stale_check(stream_id)


@app.get("/api/vision-window/recent")
async def api_recent(limit: int = Query(default=20, ge=1, le=500)) -> Dict[str, Any]:
    return await service.http_recent(None, limit)


@app.get("/api/vision-window/streams/{stream_id}/recent")
async def api_recent_stream(stream_id: str, limit: int = Query(default=20, ge=1, le=500)) -> Dict[str, Any]:
    return await service.http_recent(stream_id, limit)


@app.get("/api/vision-window/catch-up")
async def api_catchup(
    after_cursor: Optional[str] = Query(default=None),
    limit: int = Query(default=20, ge=1, le=500),
):
    return await service.http_catchup(None, after_cursor, limit)


@app.get("/api/vision-window/streams/{stream_id}/catch-up")
async def api_catchup_stream(
    stream_id: str,
    after_cursor: Optional[str] = Query(default=None),
    limit: int = Query(default=20, ge=1, le=500),
):
    return await service.http_catchup(stream_id, after_cursor, limit)


@app.get("/api/vision-window/metrics")
async def api_metrics() -> Dict[str, Any]:
    return {
        "vision_window_ingest_events_total": service._m_ingest,
        "vision_window_snapshots_published_total": service._m_snapshots,
        "vision_window_recovery_writes_total": service._m_recovery_ok,
        "vision_window_recovery_write_failures_total": service._m_recovery_fail,
        "vision_window_cursor_expired_total": service._m_catchup_expired,
        "vision_window_crop_observations_published_total": service._m_crop_obs_published,
        "vision_window_crop_observations_failed_total": service._m_crop_obs_failed,
        "vision_window_caption_gate_accepted_total": service._m_caption_gate_accepted,
        "vision_window_caption_gate_rejected_total": dict(service._m_caption_gate_rejected),
        "vision_window_caption_events_published_total": service._m_caption_events_published,
        "vision_window_caption_events_failed_total": service._m_caption_events_failed,
    }
