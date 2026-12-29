import asyncio
import contextvars
import json
import time
import uuid
from typing import Optional

from contextlib import asynccontextmanager
from dataclasses import replace

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse
from loguru import logger

from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.resilience import run_subscription
from orion.core.bus.bus_service_chassis import ChassisConfig, HeartbeatOnly
from orion.cognition.cortex_payload_extract import (
    cortex_exec_failure_detail,
    cortex_payload_truncated,
    gateway_chat_fields_from_cortex_payload,
)
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef, LLMMessage
from orion.schemas.cortex.contracts import CortexClientContext, CortexClientRequest, RecallDirective
from orion.schemas.prime_look import LOOK_PATH, PrimeLookAskV1, PrimeLookResultV1
from orion.schemas.vision import (
    VisionWindowPayload,
    VisionEventPayload,
    VisionCouncilRequestPayload,
    VisionCouncilResultPayload,
    VisionSceneInterpretationV1,
    RoomArrivalLookRequestV1,
)

from .evidence_grounding import (
    build_person_presence_fallback,
    ensure_grounded_person_presence,
    host_person_hits,
    enforce_evidence_grounding,
)
from .evidence_transition import (
    EvidenceTransitionTracker,
    snapshot_from_window,
    stream_key_from_window,
)
from .foveal_probe import (
    FovealNotConfiguredError,
    FovealReplyDecodeError,
    FovealTaskFailedError,
    NoFrameAvailableError,
    PerceptUploadError,
    run_foveal_probe,
)
from .interpretation import (
    InterpretationParseOutcome,
    apply_detector_confidence,
    build_interpretation_llm_options,
    build_interpretation_prompt,
    parse_llm_content,
    project_interpretation_to_events,
)
from .caption_policy import (
    is_caption_only_after_strip,
    parse_caption_streams,
    window_for_council,
)
from orion.vision.stream_ids import BODY_CAR_STREAM_ID
from .llm_reply import (
    completion_finish_reason,
    extract_chat_result_text as _extract_chat_result_text,
)
from orion.gpu_pool.shed_backoff import ShedBackoff, gateway_error_reason as _gateway_error_reason, gateway_shed_refusal
from .unresolved import UnresolvedRateLimiter, build_unresolved

_MAX_DEBUG_INTERPRETATIONS = 20
# The model the gateway says served the last LLM call made in this task
# (ChatResultPayload.model_used). A ContextVar, not an attribute: each window
# is processed in its own task, so one stream's reply can never be read as
# another's. The council names a route, never a model: the route decides what answers.
_SERVED_MODEL: contextvars.ContextVar[str | None] = contextvars.ContextVar("council_served_model", default=None)

# Each layer outlives the one below it, so the council hears the named failure
# (gateway budget, exec timeout) instead of its own blank timeout. The gateway stops
# the decode itself at COUNCIL_LLM_TIMEOUT_SEC; nothing sends it a cancel. In between
# sits exec's step timeout: timeout_ms in orion/cognition/verbs/vision_council_interpret.yaml.
ORCH_WAIT_MARGIN_SEC = 8.0
COUNCIL_WAIT_MARGIN_SEC = 10.0


def _model_used_from_reply(payload) -> str | None:
    if hasattr(payload, "model_dump"):
        payload = payload.model_dump(mode="json")
    if not isinstance(payload, dict):
        return None
    value = payload.get("model_used")
    if not (isinstance(value, str) and value.strip()):
        raw = payload.get("raw")
        value = raw.get("model") if isinstance(raw, dict) else None
    return value.strip() if isinstance(value, str) and value.strip() else None
from .prime_look import PrimeLooker


def _model_used_from_gateway_block(body: dict) -> str | None:
    steps = body.get("steps") or body.get("step_results") or []
    if not isinstance(steps, list):
        return None
    for step in reversed(steps):
        if not isinstance(step, dict):
            continue
        result = step.get("result")
        if not isinstance(result, dict):
            continue
        block = result.get("LLMGatewayService")
        if isinstance(block, dict):
            found = _model_used_from_reply(block)
            if found:
                return found
    return None


from .settings import Settings

settings = Settings()
CAPTION_STREAMS = parse_caption_streams(settings.COUNCIL_CAPTION_STREAMS)


class CouncilService:
    def __init__(self):
        self.bus = OrionBusAsync(url=settings.ORION_BUS_URL)
        self._rpc_bus: OrionBusAsync | None = None
        self._consumer_task: Optional[asyncio.Task] = None
        self._rpc_task: Optional[asyncio.Task] = None
        self._shutdown_event = asyncio.Event()
        self._recent_interpretations: list[dict] = []
        self._llm_semaphore = asyncio.Semaphore(1)
        self._evidence_transition = EvidenceTransitionTracker()
        self._evidence_transition_lock = asyncio.Lock()
        self._unresolved_limiter = UnresolvedRateLimiter(settings.COUNCIL_UNRESOLVED_MIN_INTERVAL_SEC)
        self._look_task: Optional[asyncio.Task] = None
        from orion.vision.room_arrival_look import LookRateLimiter

        self._look_rate_limiter = LookRateLimiter(
            max_per_day=int(settings.look_cam0_max_per_day),
            cooldown_sec=float(settings.look_cam0_cooldown_sec),
        )
        # While the GPU pool sheds this route (shed:cabinet_hot), skip the LLM call per window
        # instead of asking again every ~6 s; one log line per episode (orion/gpu_pool/shed_backoff.py).
        self._shed_backoff = ShedBackoff(name="vision-council", log=logger.warning)

    def _record_interpretation(
        self,
        interpretation: VisionSceneInterpretationV1,
        outcome: InterpretationParseOutcome,
    ) -> None:
        record = interpretation.model_dump()
        record["parse_mode"] = outcome.parse_mode
        if outcome.salvage_warnings:
            record["salvage_warnings"] = list(outcome.salvage_warnings)
        self._recent_interpretations.append(record)
        if len(self._recent_interpretations) > _MAX_DEBUG_INTERPRETATIONS:
            self._recent_interpretations = self._recent_interpretations[-_MAX_DEBUG_INTERPRETATIONS:]

    async def start(self):
        logger.remove()
        logger.add(lambda m: print(m, end=""), level=settings.LOG_LEVEL)

        await self.bus.connect()
        from orion.core.bus.rpc_fork import fork_rpc_client

        self._rpc_bus = await fork_rpc_client(self.bus)
        self._consumer_task = asyncio.create_task(self._consume())
        self._rpc_task = asyncio.create_task(self._consume_rpc())
        self._look_task = asyncio.create_task(self._consume_room_look())
        logger.info(f"[COUNCIL] Started. Listening on {settings.CHANNEL_COUNCIL_INTAKE} and {settings.CHANNEL_COUNCIL_REQUEST}")
        logger.info(f"[COUNCIL] caption_streams={','.join(sorted(CAPTION_STREAMS)) or '(none)'}")

    async def stop(self):
        self._shutdown_event.set()
        for t in [self._consumer_task, self._rpc_task, self._look_task]:
            if t:
                try:
                    t.cancel()
                    await t
                except asyncio.CancelledError:
                    pass
        if self._rpc_bus is not None:
            await self._rpc_bus.close()
            self._rpc_bus = None
        await self.bus.close()

    async def _consume(self):
        await run_subscription(
            self.bus,
            settings.CHANNEL_COUNCIL_INTAKE,
            self._on_intake,
            stop_event=self._shutdown_event,
            name="vision-council.consume",
        )

    def _on_intake(self, msg):
        # Starts its own task and returns None so the stream is not held up.
        decoded = self.bus.codec.decode(msg.get("data"))
        if not decoded.ok:
            return
        asyncio.create_task(self._process_window(decoded.envelope, is_rpc=False))

    async def _consume_rpc(self):
        await run_subscription(
            self.bus,
            settings.CHANNEL_COUNCIL_REQUEST,
            self._on_rpc,
            stop_event=self._shutdown_event,
            name="vision-council.consume_rpc",
        )

    async def _consume_room_look(self):
        await run_subscription(
            self.bus,
            settings.room_look_request_channel,
            self._on_room_look,
            stop_event=self._shutdown_event,
            name="vision-council.consume_room_look",
        )

    def _on_room_look(self, msg):
        decoded = self.bus.codec.decode(msg.get("data"))
        if not decoded.ok:
            return
        asyncio.create_task(self._handle_room_look(decoded.envelope))

    async def _handle_room_look(self, env: BaseEnvelope) -> None:
        from .look_executor import run_room_arrival_look

        try:
            req = RoomArrivalLookRequestV1.model_validate(env.payload or {})
        except Exception as exc:  # noqa: BLE001
            logger.error("[COUNCIL] room look invalid payload: %s", exc)
            return
        if self._rpc_bus is None:
            logger.warning("[COUNCIL] room look skipped: rpc bus not ready")
            return
        try:
            outcome = await run_room_arrival_look(
                self._rpc_bus,
                settings,
                req,
                rate_limiter=self._look_rate_limiter,
            )
            logger.info("[COUNCIL] room_arrival_look outcome=%s", outcome)
        except Exception:
            logger.exception("[COUNCIL] room_arrival_look_failed")

    def _on_rpc(self, msg):
        decoded = self.bus.codec.decode(msg.get("data"))
        if not decoded.ok:
            return
        asyncio.create_task(self._handle_rpc(decoded.envelope))

    async def _handle_rpc(self, env: BaseEnvelope):
        try:
            if isinstance(env.payload, dict):
                req = VisionCouncilRequestPayload(**env.payload)
            else:
                req = env.payload
        except Exception as e:
            logger.error(f"[COUNCIL] RPC invalid payload: {e}")
            return

        window = window_for_council(req.window, CAPTION_STREAMS)
        interpretation, parse_outcome = await self._generate_interpretation(
            window, env, allow_transition_gate=False
        )
        interpretation, parse_outcome = self._finalize_interpretation(
            interpretation, parse_outcome, window
        )
        if interpretation is not None:
            self._record_interpretation(interpretation, parse_outcome)

        event_payload = (
            self._project_interpretation_to_events(
                interpretation, window, model_used=parse_outcome.model_used
            )
            if interpretation is not None
            else None
        )
        if not event_payload:
            return

        # 1. Reply to caller
        res_payload = VisionCouncilResultPayload(events=event_payload)

        reply_env = env.derive_child(
            kind="vision.council.result",
            source=ServiceRef(name=settings.SERVICE_NAME, version=settings.SERVICE_VERSION),
            payload=res_payload,
            reply_to=None
        )

        if env.reply_to:
            await self.bus.publish(env.reply_to, reply_env)

        # 2. Broadcast for consistency
        broadcast_env = env.derive_child(
            kind="vision.event.bundle",
            source=ServiceRef(name=settings.SERVICE_NAME, version=settings.SERVICE_VERSION),
            payload=event_payload
        )
        await self.bus.publish(settings.CHANNEL_COUNCIL_PUB, broadcast_env)

    async def _process_window(self, env: BaseEnvelope, is_rpc: bool = False):
        try:
            if isinstance(env.payload, dict):
                payload = VisionWindowPayload(**env.payload)
            else:
                payload = env.payload
        except Exception as e:
            logger.error(f"[COUNCIL] Invalid payload: {e}")
            return

        # The body car's own view: orion-body-roam already reads it, and what is
        # in it changes because Orion drives. No model call, no event, no percept.
        if stream_key_from_window(payload) == BODY_CAR_STREAM_ID:
            logger.debug(f"[COUNCIL] body_car_window skip window_id={payload.window_id}")
            return

        # Captions leave the council's input for streams not in
        # COUNCIL_CAPTION_STREAMS (app/caption_policy.py). The unresolved
        # percept keeps the full window: it names the caption as "caption
        # model said: ...", attributed, never as the council's own fact.
        council_window = window_for_council(payload, CAPTION_STREAMS)
        if is_caption_only_after_strip(council_window):
            # Only a caption artifact, no detector pass: nothing left to
            # interpret once the caption is withheld.
            logger.info(
                f"[COUNCIL] caption_only_window skip stream={stream_key_from_window(payload)} "
                f"window_id={payload.window_id}"
            )
            await self._maybe_publish_unresolved(payload, None, env)
            return
        interpretation, parse_outcome = await self._generate_interpretation(council_window, env)
        if parse_outcome.parse_mode == "stable_scene":
            logger.info(
                f"[COUNCIL] evidence_transition noop stream={stream_key_from_window(payload)} "
                f"reason={parse_outcome.salvage_warnings[0] if parse_outcome.salvage_warnings else 'stable_scene'} "
                f"window_id={payload.window_id}"
            )
            # A stable scene of unnameable boxes never changes the label set,
            # so the gate would hide it forever; no_label is checked anyway.
            await self._maybe_publish_unresolved(payload, None, env)
            return

        interpretation, parse_outcome = self._finalize_interpretation(
            interpretation, parse_outcome, council_window
        )
        await self._maybe_publish_unresolved(payload, interpretation, env, model_used=parse_outcome.model_used)

        if interpretation is not None:
            self._record_interpretation(interpretation, parse_outcome)

        event_payload = (
            self._project_interpretation_to_events(
                interpretation, council_window, model_used=parse_outcome.model_used
            )
            if interpretation is not None
            else None
        )
        if not event_payload:
            return

        out_env = env.derive_child(
            kind="vision.event.bundle",
            source=ServiceRef(name=settings.SERVICE_NAME, version=settings.SERVICE_VERSION),
            payload=event_payload
        )

        await self.bus.publish(settings.CHANNEL_COUNCIL_PUB, out_env)
        logger.info(f"[COUNCIL] Published {len(event_payload.events)} events")

    async def _maybe_publish_unresolved(
        self,
        window: VisionWindowPayload,
        interpretation: VisionSceneInterpretationV1 | None,
        source_env: BaseEnvelope,
        *,
        model_used: str | None = None,
        now: float | None = None,
    ) -> bool:
        """Publish a VisionUnresolvedV1 if this window left something unnamed.

        Fail-open: never raises into the window pipeline. Returns True only
        when a message was actually published.
        """
        if not settings.COUNCIL_UNRESOLVED_ENABLED:
            return False
        try:
            item = build_unresolved(
                window,
                interpretation,
                council_model=model_used,
                council_route=settings.COUNCIL_LLM_ROUTE,
            )
            if item is None:
                return False
            stream_key = stream_key_from_window(window)
            ts = time.time() if now is None else now
            if not self._unresolved_limiter.allow(stream_key, ts):
                logger.debug(
                    f"[COUNCIL] unresolved rate_limited stream={stream_key} reason={item.reason}"
                )
                return False
            out_env = source_env.derive_child(
                kind="vision.unresolved.v1",
                source=ServiceRef(name=settings.SERVICE_NAME, version=settings.SERVICE_VERSION),
                payload=item.model_dump(mode="json"),
            )
            await self.bus.publish(settings.CHANNEL_VISION_UNRESOLVED, out_env)
            self._unresolved_limiter.mark(stream_key, ts)
            logger.info(
                f"[COUNCIL] unresolved published stream={stream_key} reason={item.reason} "
                f"unresolved_id={item.unresolved_id} window_id={window.window_id}"
            )
            return True
        except Exception as exc:
            logger.warning(f"[COUNCIL] unresolved publish failed window_id={window.window_id} error={exc}")
            return False

    def _finalize_interpretation(
        self,
        interpretation: VisionSceneInterpretationV1 | None,
        parse_outcome: InterpretationParseOutcome,
        window: VisionWindowPayload,
    ) -> tuple[VisionSceneInterpretationV1 | None, InterpretationParseOutcome]:
        if interpretation is not None:
            # First, so the grounding caps below act on the measured number.
            interpretation = apply_detector_confidence(interpretation, window)
            interpretation, grounding_notes = enforce_evidence_grounding(interpretation, window)
            for note in grounding_notes:
                logger.info(f"[COUNCIL] grounding {note}")
            interpretation, inject_notes = ensure_grounded_person_presence(interpretation, window)
            for note in inject_notes:
                logger.info(f"[COUNCIL] grounding {note}")
            if not interpretation.event_candidates and host_person_hits(window) > 0:
                interpretation = build_person_presence_fallback(window)
                warnings = list(parse_outcome.salvage_warnings)
                warnings.append("host_fallback_after_grounding")
                # model_used is left None: no model wrote the fallback row.
                parse_outcome = InterpretationParseOutcome(
                    interpretation=interpretation,
                    parse_mode=parse_outcome.parse_mode,
                    salvage_warnings=warnings,
                )
        elif host_person_hits(window) > 0:
            interpretation = build_person_presence_fallback(window)
            parse_outcome = InterpretationParseOutcome(
                interpretation=interpretation,
                parse_mode="host_fallback",
            )
        return interpretation, parse_outcome

    def _transition_gate_decision(
        self, window: VisionWindowPayload, *, allow_transition_gate: bool
    ):
        if not allow_transition_gate or not settings.COUNCIL_TRANSITION_GATE_ENABLED:
            return None
        stream_key = stream_key_from_window(window)
        snapshot = snapshot_from_window(window)
        decision = self._evidence_transition.evaluate(
            stream_key=stream_key,
            snapshot=snapshot,
            now=time.time(),
            max_refresh_sec=settings.COUNCIL_TRANSITION_REFRESH_SEC,
        )
        return stream_key, snapshot, decision

    async def _generate_interpretation(
        self,
        window: VisionWindowPayload,
        source_env: BaseEnvelope,
        *,
        allow_transition_gate: bool = True,
    ) -> tuple[VisionSceneInterpretationV1 | None, InterpretationParseOutcome]:
        gate_ctx = None
        if allow_transition_gate and settings.COUNCIL_TRANSITION_GATE_ENABLED:
            async with self._evidence_transition_lock:
                gate_ctx = self._transition_gate_decision(window, allow_transition_gate=True)
                if gate_ctx is not None:
                    stream_key, snapshot, decision = gate_ctx
                    if not decision.interpret:
                        logger.info(
                            f"[COUNCIL] evidence_transition skip stream={stream_key} "
                            f"reason={decision.reason} "
                            f"labels={EvidenceTransitionTracker.labels_summary(snapshot)}"
                        )
                        return None, InterpretationParseOutcome(
                            interpretation=None,
                            parse_mode="stable_scene",
                            salvage_warnings=[decision.reason],
                        )
                    logger.info(
                        f"[COUNCIL] evidence_transition interpret stream={stream_key} "
                        f"reason={decision.reason} "
                        f"labels={EvidenceTransitionTracker.labels_summary(snapshot)}"
                    )
                    self._evidence_transition.begin_interpretation(stream_key=stream_key)

        try:
            prompt = build_interpretation_prompt(window)
            _SERVED_MODEL.set(None)
            content = await self._call_llm_raw(prompt, source_env)
            if not content:
                return None, InterpretationParseOutcome(interpretation=None, parse_mode="parse_failed")

            outcome = parse_llm_content(content, window)
            outcome = replace(outcome, model_used=_SERVED_MODEL.get())
            if gate_ctx is not None:
                stream_key, snapshot, _ = gate_ctx
                async with self._evidence_transition_lock:
                    if outcome.interpretation is not None:
                        self._evidence_transition.record_interpretation(
                            stream_key=stream_key,
                            snapshot=snapshot,
                        )
                    else:
                        self._evidence_transition.abort_interpretation(stream_key=stream_key)
                gate_ctx = None
            return outcome.interpretation, outcome
        finally:
            if gate_ctx is not None:
                stream_key, _, _ = gate_ctx
                async with self._evidence_transition_lock:
                    self._evidence_transition.abort_interpretation(stream_key=stream_key)

    def _project_interpretation_to_events(
        self,
        interpretation: VisionSceneInterpretationV1,
        window: VisionWindowPayload,
        *,
        model_used: str | None = None,
    ) -> VisionEventPayload | None:
        payload = project_interpretation_to_events(interpretation, window, model_used=model_used)
        if not payload.events:
            return None
        return payload

    async def _call_llm_raw(self, prompt: str, source_env: BaseEnvelope) -> str | None:
        req_id = str(uuid.uuid4())
        reply_to = f"{settings.CHANNEL_CORTEX_RESULT_PREFIX}:{req_id}"
        timeout_sec = float(settings.COUNCIL_LLM_TIMEOUT_SEC)
        rpc_timeout = timeout_sec + COUNCIL_WAIT_MARGIN_SEC

        options = build_interpretation_llm_options(
            structured_output_method=settings.COUNCIL_STRUCTURED_OUTPUT_METHOD,
            max_tokens=settings.COUNCIL_LLM_MAX_TOKENS,
        )
        options.update(
            {
                "llm_route": settings.COUNCIL_LLM_ROUTE,
                "execution_lane": "background",  # which exec container runs it
                # Named, because exec would derive "background", and the gateway sends every
                # call on that lane to metacog_background, which the heat reflex sheds. The
                # chat lane keeps the caller's own route; it does not mean the chat GPU.
                "llm_lane": "chat",
                "allow_chat_fallback": False,
                "caller_messages_verbatim": True,
                "skip_brain_reply_context": True,
                "skip_unified_beliefs": True,
                "skip_autonomy_context": True,
                "skip_chat_stance_inputs": True,
                "no_write": True,
                "purpose": "vision_council_interpret",
                "skip_spark_candidate_publish": True,
                "gateway_read_timeout_sec": timeout_sec,
                "timeout_sec": timeout_sec + ORCH_WAIT_MARGIN_SEC,  # orch -> exec wait; orch's default is 900 s
            }
        )
        payload = CortexClientRequest(
            mode="brain",
            route_intent="none",
            verb="vision_council_interpret",
            packs=[],
            options=options,
            recall=RecallDirective(enabled=False),
            context=CortexClientContext(
                messages=[
                    LLMMessage(role="system", content="You are a visual analysis AI. Output strict JSON."),
                    LLMMessage(role="user", content=prompt),
                ],
                trace_id=req_id,
                metadata={"purpose": "vision_council_interpret"},
            ),
        )
        envelope = source_env.derive_child(
            kind="cortex.orch.request",
            source=ServiceRef(name=settings.SERVICE_NAME, version=settings.SERVICE_VERSION),
            payload=payload.model_dump(mode="json"),
            reply_to=reply_to,
        )

        if self._rpc_bus is None:
            logger.error("[COUNCIL] RPC bus not initialized; cannot call cortex")
            return None

        shed_key = str(settings.COUNCIL_LLM_ROUTE or "llm")
        wait, probe = self._shed_backoff.admit(shed_key)
        if wait is not None:
            # Counted and reported by the backoff's episode-end log line.
            logger.debug(f"[COUNCIL] LLM call skipped: GPU pool shedding ({self._shed_backoff.reason(shed_key)})")
            return None

        try:
            async with self._llm_semaphore:
                reply = await self._rpc_bus.rpc_request(
                    settings.CHANNEL_CORTEX_REQUEST,
                    envelope,
                    reply_channel=reply_to,
                    timeout_sec=rpc_timeout,
                )

            decoded = self._rpc_bus.codec.decode(reply.get("data"))
            if not decoded.ok:
                self._shed_backoff.abandon(shed_key, token=probe)
                logger.error(f"[COUNCIL] LLM decode error: {decoded.error}")
                return None

            body = decoded.envelope.payload
            if isinstance(body, str):
                body = json.loads(body)
            if not isinstance(body, dict):
                self._shed_backoff.abandon(shed_key, token=probe)
                logger.error("[COUNCIL] cortex reply was not an object")
                return None
            fields = gateway_chat_fields_from_cortex_payload(body)
            if not fields["content"] and not fields["raw"]:
                # Orch or exec failed before any gateway answer (a timeout, a refused plan).
                # That says nothing about the pool, so a probe is released and the shed
                # episode stays open; resolve(None) here would read as "the pool granted".
                self._shed_backoff.abandon(shed_key, token=probe)
                logger.warning(
                    f"[COUNCIL] cortex hop failed correlation_id={envelope.correlation_id} "
                    f"detail={(cortex_exec_failure_detail(body) or 'no gateway answer')[:240]}"
                )
                return None
            gateway_payload = {"content": fields["content"], "raw": fields["raw"]}
            shed = gateway_shed_refusal(gateway_payload)
            if shed is not None:
                self._shed_backoff.resolve(shed_key, shed[0], token=probe, hint_sec=shed[1])
                return None
            self._shed_backoff.resolve(shed_key, _gateway_error_reason(gateway_payload), token=probe)
            if completion_finish_reason(gateway_payload) == "length" or cortex_payload_truncated(body):
                logger.warning(
                    f"[COUNCIL] LLM incomplete correlation_id={envelope.correlation_id} "
                    f"finish_reason=length max_tokens={settings.COUNCIL_LLM_MAX_TOKENS}"
                )
                return None
            content = _extract_chat_result_text(gateway_payload)
            served = _model_used_from_gateway_block(body) or _model_used_from_reply(gateway_payload)
            _SERVED_MODEL.set(served)

            if not content:
                logger.warning(
                    f"[COUNCIL] Empty LLM response correlation_id={envelope.correlation_id} "
                    f"detail={(cortex_exec_failure_detail(body) or 'empty content')[:240]}"
                )
                return None
            if content.startswith("[Error:"):
                logger.error(f"[COUNCIL] LLM gateway error response: {content[:240]}")
                return None

            return content

        except TimeoutError:
            self._shed_backoff.abandon(shed_key, token=probe)
            # No reply at all: orch is down, or something in front of exec's wait hung.
            logger.warning(
                f"[COUNCIL] cortex hop failed correlation_id={envelope.correlation_id} "
                f"detail=no reply in {rpc_timeout:.0f}s"
            )
            return None
        except Exception as e:
            self._shed_backoff.abandon(shed_key, token=probe)
            logger.error(f"[COUNCIL] LLM error: {e}")
            return None
        except BaseException:
            self._shed_backoff.abandon(shed_key, token=probe)
            raise


service = CouncilService()
prime_looker = PrimeLooker(settings)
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
    await service.start()
    try:
        heartbeat_chassis = build_heartbeat_chassis()
        await heartbeat_chassis.start_background()
        logger.info(
            f"[COUNCIL] system_health_heartbeat_started service={settings.SERVICE_NAME} "
            f"interval_sec={settings.HEARTBEAT_INTERVAL_SEC}"
        )
    except Exception as exc:
        logger.warning(f"[COUNCIL] system_health_heartbeat_start_failed error={exc}")
        heartbeat_chassis = None
    yield
    if heartbeat_chassis is not None:
        try:
            await heartbeat_chassis.stop()
        except Exception as exc:
            logger.warning(f"[COUNCIL] system_health_heartbeat_stop_error error={exc}")
        heartbeat_chassis = None
    await service.stop()

app = FastAPI(title="Orion Vision Council", version="0.1.0", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/debug/last-interpretation")
async def debug_last_interpretation():
    if not service._recent_interpretations:
        return {"interpretation": None}
    return {"interpretation": service._recent_interpretations[-1]}


@app.get("/debug/recent-interpretations")
async def debug_recent_interpretations(limit: int = 10):
    limit = min(max(1, limit), _MAX_DEBUG_INTERPRETATIONS)
    return {"interpretations": service._recent_interpretations[-limit:]}


def _looks_are_on() -> None:
    if not settings.PRIME_LOOK_ENABLED:
        raise HTTPException(404, "PRIME_LOOK_ENABLED is false in orion-vision-council")


@app.post(LOOK_PATH, response_model=PrimeLookResultV1, dependencies=[Depends(_looks_are_on)])
async def prime_look(ask: PrimeLookAskV1) -> PrimeLookResultV1:
    """One question Prime asked a camera (app/prime_look.py). Asked by the cortex verb skills.perception.prime_look.v1 only, which checks
    that Prime's own thought sent it. Always 200 with what became of it: a look that failed is an answer too. 404 while PRIME_LOOK_ENABLED is false."""
    return await prime_looker.answer(service._rpc_bus, ask)


@app.post("/debug/foveal-probe")
async def debug_foveal_probe(question: Optional[str] = None):
    """Manual trigger for the Foveal tier (docs/superpowers/specs/2026-08-12-
    perception-frontier-design.md) -- reads the newest local frame, uploads
    it to the percept store, and asks orion-llm-gateway's vision-capable
    `chat` route for a real caption or, with ?question=, a real VQA answer.
    Not on any automatic cadence yet; this endpoint exists to prove the lane
    end-to-end.
    """
    if service._rpc_bus is None:
        return JSONResponse({"ok": False, "error": "rpc bus not initialized"}, status_code=503)
    try:
        # Shares the same semaphore _call_llm_raw uses to serialize this
        # process's outbound model calls. Main interpretation now goes
        # through cortex; the foveal probe still calls the gateway. The
        # semaphore still keeps those two from overlapping on the GPU.
        async with service._llm_semaphore:
            result = await run_foveal_probe(service._rpc_bus, settings, question=question)
    except FovealNotConfiguredError as exc:
        return JSONResponse({"ok": False, "error_code": "not_configured", "error": str(exc)}, status_code=503)
    except NoFrameAvailableError as exc:
        return JSONResponse({"ok": False, "error_code": "no_frame", "error": str(exc)}, status_code=503)
    except PerceptUploadError as exc:
        return JSONResponse({"ok": False, "error_code": "upload_failed", "error": str(exc)}, status_code=502)
    except FovealReplyDecodeError as exc:
        return JSONResponse({"ok": False, "error_code": "reply_decode_failed", "error": str(exc)}, status_code=502)
    except FovealTaskFailedError as exc:
        return JSONResponse(
            {"ok": False, "error_code": exc.error_code, "error": exc.detail},
            status_code=502,
        )
    except TimeoutError as exc:
        return JSONResponse({"ok": False, "error_code": "timeout", "error": str(exc)}, status_code=504)
    return {"ok": True, **result}
