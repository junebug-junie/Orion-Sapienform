from __future__ import annotations

import asyncio
import collections
import logging
import uuid
from time import perf_counter
from typing import Callable, Optional

from orion.common_ground.fence import FENCED_RUN_REQUEST_CHANNEL, NobodyRunsFencedTurns, is_fenced
from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.llm.routes import is_agent_route_model_label
from orion.observability.otel_ids import valid_span_id, valid_trace_id
from orion.schemas.harness_finalize import HarnessRunCancelV1, HarnessRunRequestV1, HarnessRunV1
from scripts.settings import settings

logger = logging.getLogger("hub.bus.harness_governor")

LivenessCheckFn = Callable[[float], bool]

# A governor restart (a deploy) leaves its request channels with no subscriber for about 30 s
# plus start-up. A request published then reaches nobody, and Hub would wait out its whole RPC
# timeout (8300 s live) for a reply that cannot come (issue #5363). So Hub publishes again until
# a governor hears it, for at most this long, then gives up at once.
NO_LISTENER_WAIT_SEC = 120.0
NO_LISTENER_RETRY_SEC = 3.0
# For a turn somebody other than Juniper hears: that person stands at the car. Long enough for a governor that restarts.
FENCED_NO_LISTENER_WAIT_SEC = 45.0
# Turns Juniper stopped (cancel()) while their request waited for a governor: never sent again,
# or the new governor would run a stopped turn. Bounded; oldest dropped first.
_STOPPED: "collections.OrderedDict[str, None]" = collections.OrderedDict()
_STOPPED_MAX = 512


async def _get_message_within(pubsub, timeout: float) -> dict | None:
    """pubsub.get_message() performs exactly one read per call: if that single read
    consumes a non-publish message (most commonly the subscribe confirmation, which
    arrives immediately after pubsub.subscribe()), it returns None almost instantly
    instead of waiting out `timeout`. Loop on the remaining budget so a spurious single
    read can't cut the wait short.
    """
    deadline = perf_counter() + timeout
    while True:
        remaining = deadline - perf_counter()
        if remaining <= 0:
            return None
        msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=remaining)
        if msg is not None:
            return msg


def governor_hop_key(request: HarnessRunRequestV1) -> str:
    """RPC-health hop key ``governor:<mode>`` (orion/core/bus/rpc_health.py hop
    conventions). ``mode`` is the Hub chat mode that initiated the run ("orion",
    "agent"); ``unknown`` when unset."""
    mode = str(getattr(request, "mode", None) or "").strip() or "unknown"
    return f"governor:{mode}"


def _record_governor_hop(bus: OrionBusAsync, hop: str, elapsed_ms: float, *, timed_out: bool) -> None:
    """Never raises: telemetry must not change a turn's outcome."""
    try:
        if timed_out:
            bus.record_hop_timeout(hop, elapsed_ms)
        else:
            bus.record_hop_success(hop, elapsed_ms)
    except Exception:
        logger.debug("governor_hop_record_failed hop=%s", hop, exc_info=True)


async def _emit_governor_timeout_grammar(
    bus: OrionBusAsync,
    *,
    request_channel: str,
    reply_channel: str,
    corr: str,
    elapsed_ms: float,
) -> None:
    # timeout_sec is the REAL wait, not the configured ceiling: the governor wait can end
    # early on a failed liveness check, well before HUB_HARNESS_GOVERNOR_RPC_MAX_WAIT_SEC.
    emit = getattr(bus, "emit_rpc_timeout_grammar", None)
    if emit is None:
        return
    try:
        await emit(
            request_channel=request_channel,
            reply_channel=reply_channel,
            corr=corr,
            timeout_sec=elapsed_ms / 1000.0,
            timeout_elapsed_ms=elapsed_ms,
        )
    except Exception:
        logger.debug("governor_timeout_grammar_failed corr=%s", corr, exc_info=True)


class HarnessGovernorClient:
    def __init__(self, bus: OrionBusAsync):
        self.bus = bus
        self._source = ServiceRef(name=settings.SERVICE_NAME, version=settings.SERVICE_VERSION)

    def _liveness_alive(
        self,
        liveness_check: LivenessCheckFn | None,
        liveness_window_sec: float,
        correlation_id: str,
    ) -> bool:
        if liveness_check is None:
            return False
        try:
            return bool(liveness_check(liveness_window_sec))
        except Exception:
            logger.warning(
                "[%s] liveness_check raised, treating as not-alive",
                correlation_id,
                exc_info=True,
            )
            return False

    async def run(
        self,
        request: HarnessRunRequestV1,
        *,
        correlation_id: Optional[str] = None,
        timeout_sec: float | None = None,
        liveness_check: LivenessCheckFn | None = None,
        otel_trace_id: Optional[str] = None,
        otel_span_id: Optional[str] = None,
    ) -> HarnessRunV1 | None:
        """Dispatch a harness run and wait for its reply.

        Which governor dispatch queue the request goes out on
        (CHANNEL_HARNESS_RUN_REQUEST vs CHANNEL_HARNESS_RUN_REQUEST_AGENT) is
        derived here from `request.fcc_model_label` -- the SAME field that
        already picked the turn's model -- via
        `orion.llm.routes.is_agent_route_model_label`, not passed in
        separately. That is deliberate: it is the one fact every caller
        already has to set correctly (the model would be wrong otherwise), so
        there is nothing left for a second, independently-computed flag to
        get out of sync with. Both queues are consumed by the same governor
        code (two independent loops, see bus_listener.run_bus_worker) -- this
        only changes which queue a turn waits in, never how it runs. See
        is_agent_route_model_label's own docstring for why curiosity and a
        manual Mode=Agent+Compute=Agent chat turn both land on the agent
        queue (they already share one physical GPU) while ordinary chat keeps
        its own queue untouched by either.
        """
        correlation_id = correlation_id or request.correlation_id or str(uuid.uuid4())
        reply_to = f"{settings.CHANNEL_HARNESS_RESULT_PREFIX}{correlation_id}"
        is_agent_lane = is_agent_route_model_label(request.fcc_model_label)
        request_channel = (
            FENCED_RUN_REQUEST_CHANNEL if is_fenced(request.listener)
            else settings.CHANNEL_HARNESS_RUN_REQUEST_AGENT if is_agent_lane else settings.CHANNEL_HARNESS_RUN_REQUEST
        )
        poll_sec = max(
            0.1,
            float(
                timeout_sec
                if timeout_sec is not None
                else settings.HUB_HARNESS_GOVERNOR_RPC_TIMEOUT_SEC
            ),
        )
        # HUB_HARNESS_GOVERNOR_RPC_MAX_WAIT_SEC is a hard ceiling: clamp the poll size down
        # to it rather than letting an oversized poll_sec silently expand the ceiling.
        max_wait_sec = float(settings.HUB_HARNESS_GOVERNOR_RPC_MAX_WAIT_SEC)
        poll_sec = min(poll_sec, max_wait_sec)
        # Fixed recency threshold for "is the governor still active" — deliberately NOT
        # poll_sec, which shrinks over the loop for reasons unrelated to step cadence and
        # would otherwise make the check either too lenient (early, large poll_sec) or too
        # strict (late, poll_sec shrunk toward the ceiling).
        liveness_window_sec = max(0.1, float(settings.HUB_HARNESS_GOVERNOR_LIVENESS_WINDOW_SEC))
        # Both ids, or neither. The span id is the Hub span so the governor can
        # start a child. It does not continue onto the cortex-exec request.
        trace_id = valid_trace_id(otel_trace_id)
        span_id = valid_span_id(otel_span_id)
        envelope_kwargs = {}
        if trace_id and span_id:
            envelope_kwargs["trace"] = {"otel_trace_id": trace_id, "otel_span_id": span_id}
        envelope = BaseEnvelope(
            kind="harness.run.request.v1",
            source=self._source,
            correlation_id=correlation_id,
            reply_to=reply_to,
            payload=request.model_dump(mode="json"),
            **envelope_kwargs,
        )

        started = perf_counter()
        worker_task = getattr(self.bus, "_rpc_worker_task", None)
        if worker_task is not None and not worker_task.done():
            # Reuse the bus's shared, pooled RPC-worker connection (fork_rpc_client /
            # start_rpc_worker=True) instead of opening a dedicated ad-hoc pubsub
            # connection per turn — with many concurrent long-running turns, ad-hoc
            # connections held open for up to max_wait_sec risk exhausting Redis
            # maxclients / hub file descriptors.
            msg = await self._run_via_worker(
                envelope,
                request_channel=request_channel,
                reply_to=reply_to,
                poll_sec=poll_sec,
                max_wait_sec=max_wait_sec,
                liveness_window_sec=liveness_window_sec,
                liveness_check=liveness_check,
                correlation_id=correlation_id,
                started=started,
            )
        else:
            msg = await self._run_via_ad_hoc_subscribe(
                envelope,
                request_channel=request_channel,
                reply_to=reply_to,
                poll_sec=poll_sec,
                max_wait_sec=max_wait_sec,
                liveness_window_sec=liveness_window_sec,
                liveness_check=liveness_check,
                correlation_id=correlation_id,
                started=started,
            )
        elapsed_ms = (perf_counter() - started) * 1000.0
        hop = governor_hop_key(request)
        if msg is None:
            # Same two signals rpc_request() gives every other bus RPC on timeout: a
            # per-hop timeout in this bus's RPC-health aggregator, and the mesh-wide
            # rpc_transport_timeout grammar atom (equilibrium's transport trigger).
            _record_governor_hop(self.bus, hop, elapsed_ms, timed_out=True)
            # The grammar atom fires equilibrium's transport metacog trigger directly
            # (no gate, only a cooldown), msg=None also covers a failed liveness check
            # on a long run, and a timed-out turn already reports via exec_turn_timeout.
            # So it has its own switch, off by default -- independent of RPC-health
            # publishing, which only feeds the log-only per-hop baseline gate.
            if bool(getattr(settings, "HUB_GOVERNOR_TIMEOUT_GRAMMAR_ENABLED", False)):
                await _emit_governor_timeout_grammar(
                    self.bus,
                    request_channel=request_channel,
                    reply_channel=reply_to,
                    corr=correlation_id,
                    elapsed_ms=elapsed_ms,
                )
            return None
        # A reply is a completed round trip even if its payload carries an error:
        # transport health measures the hop, not the run's outcome.
        _record_governor_hop(self.bus, hop, elapsed_ms, timed_out=False)
        logger.info(
            "[%s] harness governor reply received elapsed_sec=%.1f",
            correlation_id,
            perf_counter() - started,
        )
        decoded = self.bus.codec.decode(msg.get("data"))
        if not decoded.ok:
            return None
        payload = decoded.envelope.payload
        if isinstance(payload, dict) and payload.get("error"):
            logger.warning(
                "[%s] harness governor RPC error payload=%s",
                correlation_id,
                payload.get("error"),
            )
            return None
        if isinstance(payload, dict):
            return HarnessRunV1.model_validate(payload)
        return None

    async def _publish_until_heard(self, request_channel: str, envelope: BaseEnvelope, correlation_id: str) -> bool:
        """Publish the request; while no governor is subscribed, publish it again every few seconds.
        False when none heard it within NO_LISTENER_WAIT_SEC. A request that reached nobody is safe to
        send again: no governor holds it."""
        publish_counting = getattr(self.bus, "_publish_counting_listeners", None)
        if publish_counting is None:
            await self.bus.publish(request_channel, envelope)
            return True
        fenced = request_channel == FENCED_RUN_REQUEST_CHANNEL
        wait_sec = FENCED_NO_LISTENER_WAIT_SEC if fenced else NO_LISTENER_WAIT_SEC
        older = 0
        started = perf_counter()
        while True:
            try:
                heard = await publish_counting(request_channel, envelope)
            except Exception:  # noqa: BLE001
                # Same rule as OrionBusAsync._listener_count: a failed check counts as heard. The
                # PUBLISH may already have run, so never publish again on this path.
                logger.warning("[%s] governor listener count failed; treating the request as heard",
                               correlation_id, exc_info=True)
                return True
            # None: the bus cannot count (disabled), so trust the publish as before.
            if not isinstance(heard, int) or heard > 0:
                return True
            waited = perf_counter() - started
            if fenced:
                # A governor that hears Juniper's turns and not these is from before the fence: waiting does not help. Seen twice, because
                # one that starts opens its channels one after the other.
                older = older + 1 if await self.bus._listener_count(settings.CHANNEL_HARNESS_RUN_REQUEST) else 0
                if older >= 2:
                    raise NobodyRunsFencedTurns("the governor that runs is from before the listener fence")
            if waited >= wait_sec:
                logger.error(
                    "[%s] harness governor not listening on %s after %.0fs: giving up on this turn",
                    correlation_id, request_channel, waited,
                )
                if fenced:
                    raise NobodyRunsFencedTurns(f"no governor listened for {waited:.0f} s")
                return False
            logger.warning(
                "[%s] harness governor not listening on %s (restarting?): publishing again in %.0fs",
                correlation_id, request_channel, NO_LISTENER_RETRY_SEC,
            )
            await asyncio.sleep(NO_LISTENER_RETRY_SEC)
            if str(correlation_id) in _STOPPED:
                logger.info("[%s] turn stopped while waiting for a governor: not sent again", correlation_id)
                return False

    async def _run_via_worker(
        self,
        envelope: BaseEnvelope,
        *,
        request_channel: str,
        reply_to: str,
        poll_sec: float,
        max_wait_sec: float,
        liveness_window_sec: float,
        liveness_check: LivenessCheckFn | None,
        correlation_id: str,
        started: float,
    ) -> dict | None:
        corr = str(envelope.correlation_id)
        key = (reply_to, corr)
        fut = asyncio.get_running_loop().create_future()
        self.bus._pending_rpc[key] = fut
        try:
            async with self.bus._rpc_lock:
                await self.bus._rpc_subscribe(reply_to)
            if not await self._publish_until_heard(request_channel, envelope, correlation_id):
                return None
            wait = poll_sec
            while True:
                try:
                    # shield: a per-chunk timeout must not cancel `fut` itself — the
                    # worker's dispatcher (_handle_rpc_result) may still resolve it on
                    # a later retry.
                    return await asyncio.wait_for(asyncio.shield(fut), timeout=wait)
                except asyncio.TimeoutError:
                    elapsed = perf_counter() - started
                    remaining = max_wait_sec - elapsed
                    alive = self._liveness_alive(liveness_check, liveness_window_sec, correlation_id)
                    if remaining <= 0 or not alive:
                        logger.warning(
                            "[%s] harness governor RPC timeout elapsed_sec=%.1f alive=%s path=worker",
                            correlation_id,
                            elapsed,
                            alive,
                        )
                        return None
                    logger.info(
                        "[%s] harness governor still active after %.1fs, extending wait "
                        "(remaining_sec=%.1f) path=worker",
                        correlation_id,
                        elapsed,
                        remaining,
                    )
                    wait = min(poll_sec, remaining)
        finally:
            self.bus._pending_rpc.pop(key, None)
            # Same shared-worker subscription as rpc_request(): release it or the
            # per-turn reply channel stays subscribed on the bus forever.
            await self.bus.rpc_release_reply_channel(reply_to)

    async def _run_via_ad_hoc_subscribe(
        self,
        envelope: BaseEnvelope,
        *,
        request_channel: str,
        reply_to: str,
        poll_sec: float,
        max_wait_sec: float,
        liveness_window_sec: float,
        liveness_check: LivenessCheckFn | None,
        correlation_id: str,
        started: float,
    ) -> dict | None:
        async with self.bus.subscribe(reply_to) as pubsub:
            if not await self._publish_until_heard(request_channel, envelope, correlation_id):
                return None
            wait = poll_sec
            while True:
                # _get_message_within's own timeout (not asyncio.wait_for cancelling an
                # in-flight read) so a reply landing right at the poll boundary can't be
                # silently dropped by task cancellation racing message delivery.
                msg = await _get_message_within(pubsub, wait)
                if msg is not None:
                    return msg
                elapsed = perf_counter() - started
                remaining = max_wait_sec - elapsed
                alive = self._liveness_alive(liveness_check, liveness_window_sec, correlation_id)
                if remaining <= 0 or not alive:
                    logger.warning(
                        "[%s] harness governor RPC timeout elapsed_sec=%.1f alive=%s path=inline",
                        correlation_id,
                        elapsed,
                        alive,
                    )
                    return None
                logger.info(
                    "[%s] harness governor still active after %.1fs, extending wait "
                    "(remaining_sec=%.1f) path=inline",
                    correlation_id,
                    elapsed,
                    remaining,
                )
                wait = min(poll_sec, remaining)

    async def cancel(
        self,
        *,
        correlation_id: str,
        reason: str = "client_disconnect",
    ) -> None:
        """Fire-and-forget cancel for an in-flight FCC motor (no reply expected)."""
        channel = str(
            getattr(settings, "CHANNEL_HARNESS_RUN_CANCEL", None) or "orion:harness:run:cancel"
        )
        cancel = HarnessRunCancelV1(correlation_id=str(correlation_id), reason=str(reason or "client_disconnect"))
        # A request still waiting for a governor (_publish_until_heard) must not be sent after this.
        _STOPPED[str(correlation_id)] = None
        while len(_STOPPED) > _STOPPED_MAX:
            _STOPPED.popitem(last=False)
        envelope = BaseEnvelope(
            kind="harness.run.cancel.v1",
            source=self._source,
            correlation_id=str(correlation_id),
            payload=cancel.model_dump(mode="json"),
        )
        try:
            await self.bus.publish(channel, envelope)
            logger.info("[%s] harness run cancel published reason=%s", correlation_id, cancel.reason)
        except Exception:
            logger.warning("[%s] harness run cancel publish failed", correlation_id, exc_info=True)
