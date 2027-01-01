# orion/core/bus/async_service.py
from __future__ import annotations

import asyncio
import logging
import os
import uuid
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timezone
from time import monotonic, perf_counter
from typing import Any, AsyncIterator, Dict, Optional

from pydantic import BaseModel, ValidationError
from redis import asyncio as aioredis

from orion.schemas.platform import SystemErrorV1
from orion.schemas.registry import resolve as resolve_schema_id
from .bus_schemas import BaseEnvelope, SYSTEM_ERROR_KINDS
from .codec import OrionCodec
from .enforce import enforcer
from .not_kept import marked
from .rpc_degraded import degraded_reason
from .rpc_health import RpcHealthAggregator, RpcHealthSnapshot
from .velocity_keys import DEFAULT_BUCKET_TTL_SEC, velocity_key

logger = logging.getLogger("orion.bus.async")


class RpcNoListener(ConnectionError):
    """An RPC request with nobody subscribed to hear it, at publish or while its reply is awaited.

    Pub/sub keeps nothing: a request published with no subscriber is gone, and waiting out a long
    timeout for its reply only keeps whatever the caller holds. Live 2026-10-31: durable-runs
    published two curiosity turns at 00:52:26, the restarted Hub subscribed at 00:53:38, and one run
    held a GPU lane for 35 minutes waiting on a 2.5 h RPC timeout before it was cancelled by hand."""


class RpcPublishedToNobody(RpcNoListener):
    """The RpcNoListener raised at publish: PUBSUB NUMSUB read 0 plain subscribers in the same
    MULTI as the PUBLISH, so no worker received the request and none can have acted on it.
    Re-sending it cannot duplicate work. The other RpcNoListener ("while awaiting its reply") was
    delivered: its listener may have started the work before it went away."""


# Pub/sub liveness (see OrionBusAsync.iter_messages). A quiet channel costs one PING per
# idle_ping_sec; a dead socket is detected within idle_ping_sec + pong_deadline_sec.
PUBSUB_IDLE_PING_SEC = 30.0
PUBSUB_PONG_DEADLINE_SEC = 15.0
PUBSUB_POLL_SEC = 1.0


class PubSubSilentError(aioredis.ConnectionError):
    """A pub/sub connection that stopped answering its idle PING (presumed half-open)."""


class PubSubWatchdog:
    """Notices a pub/sub connection the server already dropped.

    A half-open socket returns "nothing yet" on every timed read, on time, forever
    (2026-11-02: circe's gpu-lane controller sat deaf for 13 h). Read timeouts never
    fire on it, so every pub/sub read loop needs this check:

    - call ``heard()`` whenever a read returns anything (pongs included);
    - call ``idle(pubsub)`` whenever a read returns nothing.

    ``idle`` PINGs after ``idle_ping_sec`` of silence and raises PubSubSilentError
    when nothing at all arrives within ``pong_deadline_sec`` of the PING. If a
    buffered reply is found by one last zero-timeout drain at the deadline, ``idle``
    returns it, and the caller handles it like any read result.
    """

    def __init__(
        self,
        *,
        idle_ping_sec: Optional[float] = None,
        pong_deadline_sec: Optional[float] = None,
    ) -> None:
        # Module constants are read here, not at def time, so tests can shorten them.
        self.idle_ping_sec = PUBSUB_IDLE_PING_SEC if idle_ping_sec is None else idle_ping_sec
        self.pong_deadline_sec = (
            PUBSUB_PONG_DEADLINE_SEC if pong_deadline_sec is None else pong_deadline_sec
        )
        self._last_rx = self._now()
        self._ping_sent_at: Optional[float] = None

    @staticmethod
    def _now() -> float:
        return monotonic()

    def heard(self) -> None:
        self._last_rx = self._now()
        self._ping_sent_at = None

    def io_due(self) -> bool:
        """True when ``idle`` would PING or drain now (it does nothing otherwise)."""
        now = self._now()
        if self._ping_sent_at is None:
            return now - self._last_rx >= self.idle_ping_sec
        return now - self._ping_sent_at >= self.pong_deadline_sec

    async def idle(self, pubsub: Any) -> Optional[dict]:
        now = self._now()
        if self._ping_sent_at is None:
            if now - self._last_rx >= self.idle_ping_sec:
                await pubsub.ping()
                self._ping_sent_at = now
            return None
        if now - self._ping_sent_at < self.pong_deadline_sec:
            return None
        # An event-loop stall can expire the read timeout before a buffered pong is
        # consumed; drain once so a live line is never declared dead.
        late = await pubsub.get_message(timeout=0)
        if late is not None:
            self.heard()
            return late
        raise PubSubSilentError(
            f"pubsub silent: no pong {now - self._ping_sent_at:.0f}s after idle ping "
            f"(last traffic {now - self._last_rx:.0f}s ago); connection presumed dead"
        )


class OrionBusAsync:
    """
    Async Redis bus client.
    """

    def __init__(
        self,
        url: str,
        *,
        enabled: bool = True,
        codec: Optional[OrionCodec] = None,
        enforce_catalog: bool | None = None,
        track_velocity: bool | None = None,
    ):
        self.url = url
        self.enabled = enabled
        self.codec = codec or OrionCodec()
        self._redis: Optional[aioredis.Redis] = None
        self._rpc_pubsub: Optional[aioredis.client.PubSub] = None
        self._rpc_worker_task: Optional[asyncio.Task] = None
        self._rpc_worker_running = False
        self._rpc_lock = asyncio.Lock()
        self._rpc_subscribed: set[str] = set()
        # Permanent per-worker subscription that nothing publishes to. Keeps the
        # worker pubsub's `subscribed` flag True after every reply channel has been
        # released: redis-py 5 PubSub.execute_command() runs a health-check PING +
        # read_response() when `not self.subscribed`, which races the worker's own
        # blocked get_message() read on the same socket ("read() called while
        # another coroutine is already waiting") and tears the connection down.
        self._rpc_anchor_channel = f"orion:rpc:worker-anchor:{uuid.uuid4().hex}"
        self._pending_rpc: dict[tuple[str, str], asyncio.Future] = {}
        # Worker path: the reply envelope _handle_rpc_result already decoded, kept just
        # long enough for rpc_request() to classify it (degraded or a real answer)
        # without decoding the reply a second time. Popped by rpc_request() always.
        self._rpc_reply_envelopes: dict[tuple[str, str], Any] = {}
        # Keys rpc_request() itself is waiting on. Other code registers futures in
        # _pending_rpc directly (orion-hub's harness_governor_client) and never pops
        # the stash, so only these keys are stashed -- otherwise every such reply
        # (often a large agent payload) would be held for the life of the process.
        self._rpc_classify_keys: set[tuple[str, str]] = set()
        # docs/superpowers/specs/2026-07-23-transport-domain-rpc-health-redesign.md
        # step 2: in-process only, not shared across fork() children, same as every
        # other per-instance RPC state above. No periodic self-publish wired yet --
        # see rpc_health.py's own module docstring for why that's a separate,
        # deliberately deferred decision.
        self._rpc_health = RpcHealthAggregator()
        if enforce_catalog is None:
            enforce_catalog = os.getenv("ORION_BUS_ENFORCE_CATALOG", "false").lower() == "true"
        self.enforce_catalog = bool(enforce_catalog)
        enforcer.enforce = enforce_catalog
        if track_velocity is None:
            track_velocity = (
                os.getenv("ORION_BUS_VELOCITY_TRACKING_ENABLED", "false").lower() == "true"
            )
        self.track_velocity = bool(track_velocity)

    def _pubsub_redis_kwargs(self) -> dict[str, Any]:
        """Pub/sub reads wait indefinitely between messages; socket_timeout must be disabled
        (iter_messages does its own idle-ping liveness check)."""
        return {
            "decode_responses": False,
            "socket_timeout": None,
            "socket_connect_timeout": 10.0,
            "health_check_interval": 30,
        }

    def _command_redis_kwargs(self) -> dict[str, Any]:
        return {
            "decode_responses": False,
            "socket_timeout": 60.0,
            "socket_connect_timeout": 10.0,
            "retry_on_timeout": True,
            "health_check_interval": 30,
        }

    def _create_pubsub_redis(self) -> aioredis.Redis:
        return aioredis.from_url(self.url, **self._pubsub_redis_kwargs())

    async def reconnect(self) -> None:
        """Drop and re-open the command Redis connection after transport errors."""
        if self._redis is not None:
            with suppress(Exception):
                await self._redis.close()
            self._redis = None
        await self.connect()

    async def fork(self, *, start_rpc_worker: bool = False) -> "OrionBusAsync":
        """
        Create an independent bus client sharing config/codec with a fresh Redis connection.

        Useful for nested RPC in services that already maintain a long-lived subscriber on
        another bus instance.
        """
        child = OrionBusAsync(
            url=self.url,
            enabled=self.enabled,
            codec=self.codec,
            enforce_catalog=self.enforce_catalog,
        )
        if start_rpc_worker:
            await child.connect()
            child.start_rpc_worker()
        return child

    def get_rpc_health_snapshot(self) -> RpcHealthSnapshot:
        """Drain this instance's accumulated real rpc_request() outcomes since the
        last call (or since construction). Read-only w.r.t. the bus itself -- no I/O,
        no publish. No automatic periodic caller exists yet; see rpc_health.py's
        module docstring for why that's a separate, deliberately deferred decision."""
        return self._rpc_health.snapshot_and_reset()

    def take_rpc_health_aggregator(self) -> RpcHealthAggregator:
        """Hand over this bus's raw accumulated window and start a fresh one. For
        short-lived buses folding into a process-wide ``SharedRpcHealthSink`` (see
        rpc_health.py) before being discarded; the publish loop's own bus uses
        ``get_rpc_health_snapshot()`` instead."""
        taken, self._rpc_health = self._rpc_health, RpcHealthAggregator()
        return taken

    def absorb_rpc_health(self, other: RpcHealthAggregator) -> None:
        """Fold another aggregator's raw window into this bus's (see
        ``RpcHealthAggregator.absorb``). Call on this bus's event-loop thread."""
        self._rpc_health.absorb(other)

    def record_hop_success(self, hop: str, elapsed_ms: float) -> None:
        """Record a successful round trip for a hop that does NOT go through
        rpc_request() -- hand-rolled bus RPC, HTTP, a subprocess -- into this bus's
        RPC-health aggregator, so rpc_health_publish_loop reports it in
        ``RpcHealthSnapshotV1.channel_latency[hop]``. Pooled fields are untouched.
        Hop key conventions: see orion/core/bus/rpc_health.py's module docstring
        (``verb:<name>``, ``governor:<mode>``, ``http:<host><path>``,
        ``fcc:<role>``). In-memory only, never raises."""
        self._rpc_health.record_hop_success(hop, elapsed_ms)

    def record_hop_timeout(self, hop: str, elapsed_ms: Optional[float] = None) -> None:
        """Timeout counterpart of record_hop_success(). In-memory only, never raises.
        Does NOT emit the rpc_transport_timeout grammar atom; call
        emit_rpc_timeout_grammar() separately if the hop should reach that mesh-wide
        fallback too."""
        self._rpc_health.record_hop_timeout(hop, elapsed_ms)

    def record_hop_degraded(self, hop: str, elapsed_ms: Optional[float] = None) -> None:
        """A hand-rolled hop's reply arrived but was marked degraded
        (``orion.core.bus.rpc_degraded.degraded_reason``): counted, never timed.
        In-memory only, never raises."""
        self._rpc_health.record_hop_degraded(hop, elapsed_ms)

    def _record_rpc_reply(
        self,
        *,
        request_channel: str,
        request_envelope: BaseEnvelope,
        reply_envelope: Any,
        elapsed_ms: float,
        health_label: str | None,
        corr: str,
    ) -> None:
        """Success or degraded, by the reply's own marker. Never raises: this sits on
        rpc_request()'s success path, after the real reply is in hand."""
        try:
            reason = degraded_reason(reply_envelope, request_trace=getattr(request_envelope, "trace", None))
        except Exception:
            reason = None
        if reason is None:
            self._rpc_health.record_success(
                request_channel=request_channel, latency_ms=elapsed_ms, health_label=health_label
            )
            return
        logger.info(
            "[rpc] reply degraded corr_id=%s request_channel=%s reason=%s elapsed_ms=%.1f",
            corr,
            request_channel,
            reason,
            elapsed_ms,
        )
        self._rpc_health.record_degraded(
            request_channel=request_channel,
            latency_ms=elapsed_ms,
            health_label=health_label,
            reason=reason,
        )

    async def emit_rpc_timeout_grammar(
        self,
        *,
        request_channel: str,
        reply_channel: str,
        corr: str,
        timeout_sec: float,
        timeout_elapsed_ms: float,
    ) -> None:
        """Public entry to the same bus-wide ``rpc_transport_timeout`` grammar atom that
        rpc_request() emits on every timeout, for hand-rolled RPC paths. Fire-and-forget,
        never raises."""
        await self._emit_rpc_timeout_grammar(
            request_channel=request_channel,
            reply_channel=reply_channel,
            corr=corr,
            timeout_sec=timeout_sec,
            timeout_elapsed_ms=timeout_elapsed_ms,
        )

    def start_rpc_worker(self) -> None:
        if not self.enabled:
            return
        if self._rpc_worker_task and not self._rpc_worker_task.done():
            return
        self._rpc_worker_running = True
        self._rpc_worker_task = asyncio.create_task(self._run_rpc_only())
        logger.info("[rpc-fork] worker started")

    async def _run_rpc_only(self) -> None:
        if not self.enabled:
            return
        rpc_redis = self._create_pubsub_redis()
        self._rpc_pubsub = rpc_redis.pubsub()
        # A reply line that dies silently times out every RPC this process makes until
        # restart; the watchdog turns that silence into the reconnect below.
        watchdog = PubSubWatchdog()
        try:
            while self._rpc_worker_running:
                # No reply-channel is subscribed yet (subscriptions happen lazily,
                # on-demand, from _rpc_subscribe() as RPC calls come in) — redis-py's
                # PubSub.get_message() -> parse_response() raises RuntimeError
                # ("pubsub connection not set") when self.connection is None, since a
                # subscribe()/psubscribe() call is what actually opens the underlying
                # connection. Without this guard the worker crashes on its very first
                # loop iteration, every single startup, before any turn ever runs.
                if self._rpc_pubsub.connection is None:
                    # Nothing is reading this pubsub yet, so subscribing here cannot
                    # race a read. Anchor first, so the worker never sits at zero
                    # subscriptions once it starts reading (see __init__).
                    async with self._rpc_lock:
                        if self._rpc_pubsub.connection is None:
                            try:
                                await self._rpc_pubsub.subscribe(self._rpc_anchor_channel)
                            except Exception as anchor_exc:
                                logger.warning(
                                    "[rpc-fork] anchor subscribe failed, will retry: %s", anchor_exc
                                )
                    if self._rpc_pubsub.connection is None:
                        await asyncio.sleep(0.5)
                    continue
                try:
                    msg = await self._rpc_pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
                    if msg is None and watchdog.io_due():
                        # Same lock as _rpc_subscribe(): the PING shares this connection.
                        # Only when I/O is due, so a slow lock holder does not stall
                        # reply reads every quiet second.
                        async with self._rpc_lock:
                            msg = await watchdog.idle(self._rpc_pubsub)
                    if msg is not None:
                        watchdog.heard()
                    if msg and msg.get("type") in ("message", "pmessage"):
                        # Handling (decode/dispatch) is inside the same try as the read:
                        # a bad payload must degrade to reconnect-and-retry like a
                        # transport error, not kill the worker — otherwise a malformed
                        # message reintroduces the exact "silently permanent fallback to
                        # ad-hoc subscribe" failure this fix exists to close, just via a
                        # different trigger.
                        await self._handle_rpc_result(msg)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    # Transport-level failure (e.g. a network blip severing the
                    # connection mid-read) — reconnect and re-subscribe to whatever
                    # reply channels were already registered, instead of letting the
                    # whole worker die silently and permanently degrading every future
                    # HarnessGovernorClient.run() to the ad-hoc per-turn fallback path.
                    logger.warning("[rpc-fork] pubsub read/handle failed, reconnecting: %s", exc)
                    # Hold the same lock every _rpc_subscribe() caller holds while
                    # touching self._rpc_pubsub/_rpc_subscribed — without it, a
                    # concurrent caller mid-subscribe() on the object we're about to
                    # close() can raise or land on a connection we're discarding.
                    async with self._rpc_lock:
                        with suppress(Exception):
                            await self._rpc_pubsub.close()
                        with suppress(Exception):
                            await rpc_redis.close()
                        rpc_redis = self._create_pubsub_redis()
                        self._rpc_pubsub = rpc_redis.pubsub()
                        watchdog = PubSubWatchdog()
                        # Anchor always rides along (see __init__).
                        try:
                            await self._rpc_pubsub.subscribe(
                                self._rpc_anchor_channel, *sorted(self._rpc_subscribed)
                            )
                        except Exception as resub_exc:
                            # Do not suppress-and-forget: if Redis is still down,
                            # self._rpc_pubsub.connection stays None and the
                            # top-of-loop guard above retries on its own — but log
                            # it, or a sustained outage goes completely invisible.
                            logger.warning(
                                "[rpc-fork] resubscribe failed after reconnect, will retry: %s",
                                resub_exc,
                            )
                    await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("[rpc-fork] worker crashed unexpectedly, RPC calls will fall back to ad-hoc subscribe")
            raise
        finally:
            if self._rpc_pubsub is not None:
                with suppress(Exception):
                    await self._rpc_pubsub.unsubscribe(
                        self._rpc_anchor_channel, *sorted(self._rpc_subscribed)
                    )
                with suppress(Exception):
                    await self._rpc_pubsub.close()
                self._rpc_pubsub = None
            with suppress(Exception):
                await rpc_redis.close()
            self._rpc_worker_running = False

    async def _handle_rpc_result(self, msg: dict) -> None:
        channel_raw = msg.get("channel")
        channel = channel_raw.decode("utf-8", "ignore") if isinstance(channel_raw, (bytes, bytearray)) else str(channel_raw)
        decoded = self.codec.decode(msg.get("data"))
        if not decoded.ok:
            return
        corr = str(getattr(decoded.envelope, "correlation_id", "") or "")
        logger.info("[rpc-fork] reply received corr_id=%s reply_channel=%s", corr, channel)
        key = (channel, corr)
        fut = self._pending_rpc.pop(key, None)
        if fut is not None and not fut.done():
            if key in self._rpc_classify_keys:
                self._rpc_reply_envelopes[key] = decoded.envelope
            fut.set_result(msg)
            logger.info("[rpc-fork] future resolved corr_id=%s reply_channel=%s", corr, channel)

    async def _rpc_subscribe(self, reply_channel: str) -> None:
        await self.connect()
        if self._rpc_pubsub is None and self._rpc_worker_running:
            for _ in range(50):
                if self._rpc_pubsub is not None:
                    break
                await asyncio.sleep(0.01)
        if self._rpc_pubsub is None:
            raise RuntimeError("RPC worker pubsub is not initialized")
        if reply_channel in self._rpc_subscribed:
            logger.info("[rpc] reply-listener already subscribed reply_channel=%s", reply_channel)
            return
        logger.info("[rpc] reply-listener creating reply_channel=%s", reply_channel)
        if self._rpc_pubsub.connection is None:
            # First subscribe on a fresh worker pubsub (nothing reading yet): take the
            # anchor with it so this pubsub never drops to zero subscriptions later.
            await self._rpc_pubsub.subscribe(self._rpc_anchor_channel, reply_channel)
        else:
            await self._rpc_pubsub.subscribe(reply_channel)
        self._rpc_subscribed.add(reply_channel)
        logger.info("[rpc] reply-listener ready reply_channel=%s", reply_channel)

    async def _rpc_release(self, reply_channel: str) -> None:
        """Unsubscribe ``reply_channel`` from the shared RPC-worker pubsub once no
        pending RPC is still waiting on it.

        Callers must remove their own ``(reply_channel, corr)`` entry from
        ``_pending_rpc`` BEFORE calling this; the remaining entries are the refcount.
        Without this, every per-request reply channel (``<prefix><uuid>``) stayed
        subscribed forever -- confirmed live 2026-09-25: 6,668 lingering pubsub
        channels on the bus Redis, and a worker reconnect re-subscribed all of them.

        Takes ``_rpc_lock``, the same lock ``_rpc_subscribe()`` callers and the
        worker's reconnect path hold, so a concurrent call registering the same
        channel either (a) is already in ``_pending_rpc`` and keeps it subscribed, or
        (b) takes the lock after us, sees the channel gone from ``_rpc_subscribed``
        and subscribes it again before publishing. Never raises: a failed
        UNSUBSCRIBE, or an outage (connection down: no network call is made under
        the lock), only leaves one stray server-side subscription on a connection
        the worker's reconnect replaces (it re-subscribes only the anchor plus
        ``_rpc_subscribed``); redis-py's own channel bookkeeping is cleared too.
        """
        async with self._rpc_lock:
            if any(ch == reply_channel for ch, _corr in self._pending_rpc):
                return
            if reply_channel not in self._rpc_subscribed:
                return
            self._rpc_subscribed.discard(reply_channel)
            pubsub = self._rpc_pubsub
            if pubsub is None:
                return
            conn = pubsub.connection
            if conn is None or not getattr(conn, "is_connected", True):
                # Outage / mid-reconnect: do not dial Redis while holding _rpc_lock
                # (up to socket_connect_timeout, blocking every caller and the
                # worker's reconnect). The worker's reconnect re-subscribes only
                # _rpc_subscribed, which no longer holds this channel.
                self._rpc_forget_pubsub_channel(pubsub, reply_channel)
                return
            try:
                await pubsub.unsubscribe(reply_channel)
            except Exception as exc:
                # redis-py keeps the channel in pubsub.channels until the server
                # confirms; its own on_connect() would silently re-subscribe it.
                self._rpc_forget_pubsub_channel(pubsub, reply_channel)
                logger.warning(
                    "[rpc] reply-listener unsubscribe failed reply_channel=%s: %s",
                    reply_channel,
                    exc,
                )

    @staticmethod
    def _rpc_forget_pubsub_channel(pubsub: Any, reply_channel: str) -> None:
        """Drop ``reply_channel`` from redis-py's client-side channel bookkeeping so
        a redis-py-internal reconnect (PubSub.on_connect) cannot re-subscribe it."""
        channels = getattr(pubsub, "channels", None)
        pending = getattr(pubsub, "pending_unsubscribe_channels", None)
        for key in (reply_channel, reply_channel.encode("utf-8")):
            if isinstance(channels, dict):
                channels.pop(key, None)
            if isinstance(pending, set):
                pending.discard(key)

    async def rpc_release_reply_channel(self, reply_channel: str) -> None:
        """Cancellation-safe wrapper around ``_rpc_release()`` for ``finally`` blocks
        of callers that registered in ``_pending_rpc`` and called ``_rpc_subscribe()``.

        Shielded so a caller cancelled while waiting for ``_rpc_lock`` still gets its
        channel released (the release keeps running as its own task)."""
        await asyncio.shield(self._rpc_release(reply_channel))

    async def connect(self) -> None:
        if not self.enabled:
            return
        if self._redis is None:
            self._redis = aioredis.from_url(self.url, **self._command_redis_kwargs())
            await self._redis.ping()

    async def close(self) -> None:
        self._rpc_worker_running = False
        if self._rpc_worker_task is not None:
            self._rpc_worker_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._rpc_worker_task
            self._rpc_worker_task = None
        for fut in self._pending_rpc.values():
            if not fut.done():
                fut.cancel()
        self._pending_rpc.clear()
        if self._redis is not None:
            await self._redis.close()
            self._redis = None

    @property
    def redis(self) -> aioredis.Redis:
        if self._redis is None:
            raise RuntimeError("OrionBusAsync not connected. Call await connect().")
        return self._redis

    async def publish(self, channel: str, msg: BaseEnvelope | Dict[str, Any]) -> None:
        if not self.enabled:
            return
        enforcer.validate(channel)
        self._validate_payload(channel, msg)
        data = self.codec.encode(marked(msg))  # bytes
        await self.redis.publish(channel, data)
        if self.track_velocity:
            await self._record_velocity(channel)

    async def _publish_counting_listeners(self, channel: str, msg: BaseEnvelope | Dict[str, Any]) -> int | None:
        """Publish and read the channel's plain subscribers in one transaction; None when disabled.

        PUBLISH's own receiver count includes pattern subscribers, and orion-bus-mirror (and bus-tap)
        PSUBSCRIBE ``orion:*``, so it is never 0 on an orion channel. PUBSUB NUMSUB counts only plain
        SUBSCRIBE listeners -- the workers that answer RPCs -- as of the same instant as the publish."""
        if not self.enabled:
            return None
        enforcer.validate(channel)
        self._validate_payload(channel, msg)
        data = self.codec.encode(marked(msg))
        pipe = self.redis.pipeline(transaction=True)
        pipe.publish(channel, data)
        pipe.pubsub_numsub(channel)
        _, numsub = await pipe.execute()
        if self.track_velocity:
            await self._record_velocity(channel)
        return int(numsub[0][1]) if numsub else 0

    async def _listener_count(self, channel: str) -> int:
        """Plain subscribers on ``channel`` now (PUBSUB NUMSUB). A failed check counts as one
        listener: a Redis hiccup must not fail an RPC whose worker is fine."""
        try:
            rows = await self.redis.pubsub_numsub(channel)
            return int(rows[0][1]) if rows else 0
        except Exception:  # noqa: BLE001
            return 1

    async def _await_reply(self, waitable, *, timeout_sec: float, request_channel: str,
                           require_listener: bool, check_sec: float):
        """Await the reply within ``timeout_sec``. With ``require_listener``, every ``check_sec``
        the request channel must still have a subscriber: a restarted worker loses its in-flight
        request. A listener that is only resubscribing (orion.core.bus.resilience backs off 1-60 s)
        is still running the request, so it must read 0 twice, a few seconds apart."""
        if not require_listener:
            return await asyncio.wait_for(waitable, timeout=timeout_sec)
        loop = asyncio.get_running_loop()
        task = asyncio.ensure_future(waitable)
        deadline = loop.time() + timeout_sec
        recheck_sec = min(5.0, check_sec)
        zero_seen = False
        try:
            while True:
                left = deadline - loop.time()
                if left <= 0:
                    raise asyncio.TimeoutError()
                done, _ = await asyncio.wait({task}, timeout=min(left, recheck_sec if zero_seen else check_sec))
                if done:
                    return task.result()
                if await self._listener_count(request_channel):
                    zero_seen = False
                elif zero_seen:
                    logger.error("[rpc] listener gone request_channel=%s while awaiting its reply", request_channel)
                    raise RpcNoListener(f"no listener on {request_channel} while awaiting its reply")
                else:
                    zero_seen = True
        finally:
            if not task.done():
                task.cancel()
                await asyncio.wait({task})   # never raises the inner cancel; an outer cancel still propagates

    async def _publish_rpc_request(self, request_channel: str, envelope: BaseEnvelope, require_listener: bool) -> None:
        if not require_listener:
            await self.publish(request_channel, envelope)
            return
        if await self._publish_counting_listeners(request_channel, envelope) == 0:
            logger.error("[rpc] no listener request_channel=%s: request published to nobody", request_channel)
            raise RpcPublishedToNobody(f"no listener on {request_channel}: request published to nobody")

    async def _record_rpc_unheard(self, *, request_channel: str, reply_channel: str, corr: str, timeout_sec: float,
                                  started: float, health_label: str | None) -> None:
        """A lost listener ends the wait without a reply, as a timeout would have later: counted and
        marked the same way, so it stays visible to RPC health and the transport grammar."""
        elapsed_ms = (perf_counter() - started) * 1000.0
        self._rpc_health.record_timeout(request_channel=request_channel, elapsed_ms=elapsed_ms, health_label=health_label)
        await self._emit_rpc_timeout_grammar(request_channel=request_channel, reply_channel=reply_channel, corr=corr,
                                             timeout_sec=timeout_sec, timeout_elapsed_ms=elapsed_ms)

    async def _record_velocity(self, channel: str) -> None:
        """Best-effort per-channel publish counter (see orion.bus.velocity).

        Runs after the real publish already succeeded above -- a broken
        counter must never fail or slow down an otherwise-successful
        publish, so any error here is logged and swallowed, not raised.
        """
        try:
            key = velocity_key(channel, datetime.now(timezone.utc))
            pipe = self.redis.pipeline(transaction=False)
            pipe.incr(key)
            pipe.expire(key, DEFAULT_BUCKET_TTL_SEC)
            await pipe.execute()
        except Exception:
            # WARNING, not debug: this is the only signal that Phase 1's
            # live-data gate (docs/superpowers/specs/2026-07-23-bus-channel-
            # velocity-census-design.md) would otherwise miss a persistently
            # broken counter (e.g. Redis ACL denial, eviction under memory
            # pressure) silently reading as "traffic is just quiet."
            logger.warning(
                "bus velocity tracking failed for channel=%s", channel, exc_info=True
            )

    def _validate_payload(self, channel: str, msg: BaseEnvelope | Dict[str, Any]) -> None:
        entry = enforcer.entry_for(channel)
        if not entry:
            return
        schema_id = entry.get("schema_id")
        if not schema_id:
            return
        # kind and payload are pulled from the same object in the same branch
        # (never set independently) so the system.error redirect below can't
        # see one without the other.
        kind: Optional[str] = None
        payload: Any = None
        if isinstance(msg, BaseEnvelope):
            kind, payload = msg.kind, msg.payload
        elif isinstance(msg, dict) and msg.get("schema") == "orion.envelope":
            try:
                env = BaseEnvelope.model_validate(msg)
            except ValidationError as exc:
                raise ValueError(f"Envelope validation failed for channel {channel}") from exc
            kind, payload = env.kind, env.payload
        if payload is None:
            return
        # Boundary rule: payloads on the bus must be JSON-ish.
        # If a producer passes a Pydantic model, normalize to a dict before validation.
        if isinstance(payload, BaseModel):
            payload = payload.model_dump(mode="json")

        model = resolve_schema_id(schema_id)
        # SYSTEM_ERROR_KINDS is the cross-cutting failure-signaling envelope
        # kind every RPC producer uses to report a mid-request failure on its
        # own result channel (codec.py's decode-failure envelope, whisper-tts's
        # tts_worker.py/stt_worker.py, orion-substrate-runtime's
        # finalize_appraisal_listener.py, orion-llm-gateway/app/main.py,
        # orion/harness/finalize.py's "system.error.v1" variant). Its payload
        # is SystemErrorV1-shaped, not the channel's declared success-result
        # schema, and never validates against that schema by construction --
        # redirect to SystemErrorV1 itself instead of skipping validation
        # outright, so a genuinely malformed error payload still gets caught.
        # See docs/superpowers/pr-reports/2026-08-29-tts-error-reply-schema-
        # block-pr.md for the incident this closes (whisper-tts CUDA OOM
        # error reply silently rejected here, hub burned the full 180s RPC
        # timeout with no real cause reported).
        if kind in SYSTEM_ERROR_KINDS and model is not SystemErrorV1:
            model = SystemErrorV1
        try:
            model.model_validate(payload)
        except ValidationError as exc:
            raise ValueError(
                f"Payload validation failed for channel {channel} (schema_id={schema_id})"
            ) from exc

    @asynccontextmanager
    async def subscribe(self, *channels: str, patterns: bool = False) -> AsyncIterator[aioredis.client.PubSub]:
        if not self.enabled:
            raise RuntimeError("Bus disabled")
        pubsub_redis = self._create_pubsub_redis()
        pubsub = pubsub_redis.pubsub()
        if patterns:
            await pubsub.psubscribe(*channels)
        else:
            await pubsub.subscribe(*channels)
        try:
            yield pubsub
        finally:
            try:
                if patterns:
                    await pubsub.punsubscribe(*channels)
                else:
                    await pubsub.unsubscribe(*channels)
            finally:
                with suppress(Exception):
                    await pubsub.close()
                with suppress(Exception):
                    await pubsub_redis.close()

    async def _iter_reply(self, pubsub: aioredis.client.PubSub, reply_channel: str) -> AsyncIterator[dict]:
        """iter_messages for an RPC reply wait. A reply line that went silent can never deliver
        the reply, so report it as the timeout every RPC caller already handles."""
        try:
            async for msg in self.iter_messages(pubsub):
                yield msg
        except PubSubSilentError as exc:
            raise asyncio.TimeoutError(f"reply channel {reply_channel} went silent: {exc}") from exc

    async def iter_messages(
        self,
        pubsub: aioredis.client.PubSub,
        *,
        idle_ping_sec: float = PUBSUB_IDLE_PING_SEC,
        pong_deadline_sec: float = PUBSUB_PONG_DEADLINE_SEC,
        poll_sec: float = PUBSUB_POLL_SEC,
    ) -> AsyncIterator[dict]:
        """
        Unified async message iterator. Yields dicts with fields similar to redis-py's listen().

        Detects a silently dead subscription. ``pubsub.listen()`` blocks forever on a socket
        the server has already dropped (2026-11-02: circe's gpu-lane controller sat deaf for
        13 h; its socket read ESTABLISHED, the bus had no subscriber for it). So poll in short
        slices, PING the pub/sub connection after ``idle_ping_sec`` of silence, and raise
        ConnectionError when nothing at all (pong included) arrives within
        ``pong_deadline_sec``. Callers already resubscribe on that error.
        """
        watchdog = PubSubWatchdog(idle_ping_sec=idle_ping_sec, pong_deadline_sec=pong_deadline_sec)
        while pubsub.subscribed:
            msg = await pubsub.get_message(timeout=poll_sec)
            if msg is None:
                msg = await watchdog.idle(pubsub)
                if msg is None:
                    continue
            watchdog.heard()
            if msg.get("type") in ("message", "pmessage"):
                yield msg

    async def _emit_rpc_timeout_grammar(
        self,
        *,
        request_channel: str,
        reply_channel: str,
        corr: str,
        timeout_sec: float,
        timeout_elapsed_ms: float,
    ) -> None:
        """Real, bus-wide RPC-timeout grammar marker for the transport metacog trigger
        (docs/superpowers/specs/2026-07-24-transport-metacog-trigger-design.md, Option C).

        Generalizes the existing exec_turn_timeout/stance_timeout markers
        (services/orion-hub/scripts/grammar_emit.py, scoped to one harness/thought RPC
        each) to every rpc_request() timeout across all 37+ real call sites sharing this
        one client. Same trace-lane family as the pre-existing bus.transport: grammar
        producer (services/orion-bus/app/grammar_emit.py, cataloged in channels.yaml) but a
        distinct semantic_role. The distinct role alone was NOT enough: the transport
        reducer keys on trace_id and read this as bus node "rpc_timeout" until
        2026-09-25, minting a phantom bus:rpc_timeout / node:rpc_timeout. It is now
        excluded consumer-side via orion.substrate.transport_loop.constants.
        NON_BUS_TRANSPORT_NODE_IDS -- keep the "rpc_timeout" trace segment in sync
        with that set if this format ever changes.

        Fire-and-forget, never raises past this boundary -- same guarantee as
        RpcHealthAggregator.record_timeout(), which this call always accompanies (see
        both call sites in rpc_request()). Only reached on the rare/exceptional timeout
        path, not the hot success path, so a real network publish here (vs. the
        in-memory-only aggregator) does not carry rpc_request()'s own hot-path overhead
        concern (PR #1299's benchmark scope).
        """
        try:
            from orion.grammar.publish import publish_grammar_event
            from orion.schemas.grammar import (
                GrammarAtomV1,
                GrammarEventV1,
                GrammarProvenanceV1,
            )

            now = datetime.now(timezone.utc)
            trace_id = f"bus.transport:rpc_timeout:{corr}"
            event_id = f"{trace_id}:{uuid.uuid4().hex[:12]}"
            provenance = GrammarProvenanceV1(
                source_service="orion-bus",
                source_component="rpc_request_timeout",
                source_event_id=corr,
                source_trace_id=trace_id,
            )
            atom = GrammarAtomV1(
                atom_id=event_id,
                trace_id=trace_id,
                atom_type="uncertainty_marker",
                semantic_role="rpc_transport_timeout",
                layer="transport",
                dimensions=["transport", "bus", "rpc", "liveness"],
                summary=(
                    f"RPC timeout: {request_channel} -> {reply_channel} "
                    f"after {timeout_sec:.1f}s (elapsed {timeout_elapsed_ms:.1f}ms)"
                ),
                text_value=request_channel,
                confidence=1.0,
                salience=0.9,
                source_event_id=corr,
            )
            event = GrammarEventV1(
                event_id=event_id,
                event_kind="atom_emitted",
                trace_id=trace_id,
                correlation_id=corr,
                emitted_at=now,
                layer="transport",
                dimensions=["transport", "bus", "rpc", "liveness"],
                atom=atom,
                provenance=provenance,
            )
            await publish_grammar_event(self, event, source_name="orion-bus", correlation_id=None)
        except Exception:
            logger.warning("rpc_timeout_grammar_publish_failed corr=%s", corr, exc_info=True)

    async def rpc_request(
        self,
        request_channel: str,
        envelope: BaseEnvelope,
        *,
        reply_channel: str,
        timeout_sec: float = 60.0,
        health_label: str | None = None,
        require_listener: bool = False,
        listener_check_sec: float = 30.0,
    ) -> dict:
        """
        Publish `envelope` to request_channel and await first message on reply_channel.

        `health_label` (optional) splits this call's per-hop RPC-health key from other
        traffic on the same channel: the outcome is recorded under
        ``f"{request_channel}#{health_label}"`` in ``channel_latency`` (pooled fields
        are unaffected). Used e.g. by cortex-orch's metacog dispatch
        (``log_orion_metacognition``) so a transport gate can exclude metacog's own load.

        ``require_listener``: raise RpcNoListener when the request reached no subscriber, or when
        the request channel loses every subscriber while the reply is awaited (checked every
        ``listener_check_sec``). For long RPCs whose caller holds something while it waits.
        """
        started = perf_counter()
        corr = str(envelope.correlation_id)
        if self._rpc_worker_task and not self._rpc_worker_task.done():
            key = (reply_channel, corr)
            fut = asyncio.get_running_loop().create_future()
            self._pending_rpc[key] = fut
            self._rpc_classify_keys.add(key)
            try:
                async with self._rpc_lock:
                    await self._rpc_subscribe(reply_channel)
                logger.info(
                    "[rpc] publish begin corr_id=%s request_channel=%s reply_channel=%s path=worker elapsed_ms=%.1f",
                    corr,
                    request_channel,
                    reply_channel,
                    (perf_counter() - started) * 1000.0,
                )
                await self._publish_rpc_request(request_channel, envelope, require_listener)
                logger.info(
                    "[rpc] publish success corr_id=%s request_channel=%s reply_channel=%s path=worker elapsed_ms=%.1f",
                    corr,
                    request_channel,
                    reply_channel,
                    (perf_counter() - started) * 1000.0,
                )
                logger.info(
                    "[rpc] waiting for reply corr_id=%s reply_channel=%s timeout_sec=%.2f path=worker",
                    corr,
                    reply_channel,
                    timeout_sec,
                )
                result = await self._await_reply(fut, timeout_sec=timeout_sec, request_channel=request_channel,
                                                 require_listener=require_listener, check_sec=listener_check_sec)
                # docs/superpowers/specs/2026-07-23-transport-domain-rpc-health-redesign.md:
                # the worker path previously had no completion log at all on success --
                # only the inline path (below) logged "reply received". Confirmed live
                # (2026-07-23): of 33 real worker/inline RPC calls sampled from
                # orion-cortex-orch's logs, only 6 used the inline path; the other 27
                # completed with zero observable latency, since success here just returned
                # `fut`'s result silently. This line closes that gap -- same log shape as
                # the inline path's own "reply received" line, so a parser doesn't need to
                # special-case the two RPC paths. Same log-call shape (str/str/float args,
                # %s/%.1f format) as the 4 other logger.info() calls already on this exact
                # path, so no new overhead profile is introduced -- a formal before/after
                # benchmark is scoped to the design spec's next patch step (the in-memory
                # aggregator), not this one, since that step is where a second per-call
                # code path actually gets added.
                success_elapsed_ms = (perf_counter() - started) * 1000.0
                logger.info(
                    "[rpc] reply received corr_id=%s reply_channel=%s path=worker elapsed_ms=%.1f",
                    corr,
                    reply_channel,
                    success_elapsed_ms,
                )
                self._record_rpc_reply(
                    request_channel=request_channel,
                    request_envelope=envelope,
                    reply_envelope=self._rpc_reply_envelopes.pop(key, None),
                    elapsed_ms=success_elapsed_ms,
                    health_label=health_label,
                    corr=corr,
                )
                return result
            except RpcNoListener:
                await self._record_rpc_unheard(request_channel=request_channel, reply_channel=reply_channel, corr=corr,
                                               timeout_sec=timeout_sec, started=started, health_label=health_label)
                raise
            except asyncio.TimeoutError:
                timeout_elapsed_ms = (perf_counter() - started) * 1000.0
                logger.error(
                    "[rpc] timeout waiting for reply corr_id=%s request_channel=%s reply_channel=%s timeout_sec=%.2f elapsed_ms=%.1f",
                    corr,
                    request_channel,
                    reply_channel,
                    timeout_sec,
                    timeout_elapsed_ms,
                )
                self._rpc_health.record_timeout(
                    request_channel=request_channel, elapsed_ms=timeout_elapsed_ms, health_label=health_label
                )
                await self._emit_rpc_timeout_grammar(
                    request_channel=request_channel,
                    reply_channel=reply_channel,
                    corr=corr,
                    timeout_sec=timeout_sec,
                    timeout_elapsed_ms=timeout_elapsed_ms,
                )
                raise TimeoutError(f"RPC timeout waiting on {reply_channel}")
            finally:
                self._pending_rpc.pop(key, None)
                self._rpc_classify_keys.discard(key)
                self._rpc_reply_envelopes.pop(key, None)
                # Reply, timeout, publish error, or cancellation: drop the reply
                # channel's subscription unless another pending call shares it.
                await self.rpc_release_reply_channel(reply_channel)

        async with self.subscribe(reply_channel) as pubsub:
            try:
                logger.info(
                    "[rpc] publish begin corr_id=%s request_channel=%s reply_channel=%s path=inline elapsed_ms=%.1f",
                    corr,
                    request_channel,
                    reply_channel,
                    (perf_counter() - started) * 1000.0,
                )
                await self._publish_rpc_request(request_channel, envelope, require_listener)
                logger.info(
                    "[rpc] publish success corr_id=%s request_channel=%s reply_channel=%s path=inline elapsed_ms=%.1f",
                    corr,
                    request_channel,
                    reply_channel,
                    (perf_counter() - started) * 1000.0,
                )

                async def _wait_one():
                    async for msg in self._iter_reply(pubsub, reply_channel):
                        success_elapsed_ms = (perf_counter() - started) * 1000.0
                        logger.info(
                            "[rpc] reply received corr_id=%s reply_channel=%s path=inline elapsed_ms=%.1f",
                            corr,
                            reply_channel,
                            success_elapsed_ms,
                        )
                        try:
                            decoded = self.codec.decode(msg.get("data"))
                            reply_env = decoded.envelope if decoded.ok else None
                        except Exception:
                            reply_env = None
                        self._record_rpc_reply(
                            request_channel=request_channel,
                            request_envelope=envelope,
                            reply_envelope=reply_env,
                            elapsed_ms=success_elapsed_ms,
                            health_label=health_label,
                            corr=corr,
                        )
                        return msg

                logger.info(
                    "[rpc] waiting for reply corr_id=%s reply_channel=%s timeout_sec=%.2f path=inline",
                    corr,
                    reply_channel,
                    timeout_sec,
                )
                msg = await self._await_reply(_wait_one(), timeout_sec=timeout_sec, request_channel=request_channel,
                                              require_listener=require_listener, check_sec=listener_check_sec)
                return msg
            except RpcNoListener:
                await self._record_rpc_unheard(request_channel=request_channel, reply_channel=reply_channel, corr=corr,
                                               timeout_sec=timeout_sec, started=started, health_label=health_label)
                raise
            except asyncio.TimeoutError:
                timeout_elapsed_ms = (perf_counter() - started) * 1000.0
                logger.error(
                    "[rpc] timeout waiting for reply corr_id=%s request_channel=%s reply_channel=%s timeout_sec=%.2f elapsed_ms=%.1f",
                    corr,
                    request_channel,
                    reply_channel,
                    timeout_sec,
                    timeout_elapsed_ms,
                )
                self._rpc_health.record_timeout(
                    request_channel=request_channel, elapsed_ms=timeout_elapsed_ms, health_label=health_label
                )
                await self._emit_rpc_timeout_grammar(
                    request_channel=request_channel,
                    reply_channel=reply_channel,
                    corr=corr,
                    timeout_sec=timeout_sec,
                    timeout_elapsed_ms=timeout_elapsed_ms,
                )
                raise TimeoutError(f"RPC timeout waiting on {reply_channel}")

    async def rpc_legacy_dict(
        self,
        request_channel: str,
        payload: Dict[str, Any],
        *,
        reply_prefix: str,
        timeout_sec: float = 60.0,
    ) -> Dict[str, Any]:
        """
        Compatibility RPC helper for legacy dict-style services.

        Convention:
          - caller publishes a dict that includes `reply_channel` and `correlation_id`
          - callee replies with either a Titanium envelope OR a legacy json dict
        """
        if not self.enabled:
            raise RuntimeError("Bus disabled")

        from uuid import uuid4
        corr = uuid4()
        reply_channel = f"{reply_prefix}{corr}"

        msg_payload = dict(payload)
        msg_payload.setdefault("reply_channel", reply_channel)
        msg_payload.setdefault("correlation_id", str(corr))

        async with self.subscribe(reply_channel) as pubsub:
            await self.publish(request_channel, msg_payload)
            try:
                async def _wait_one():
                    async for msg in self._iter_reply(pubsub, reply_channel):
                        return msg
                msg = await asyncio.wait_for(_wait_one(), timeout=timeout_sec)
            except asyncio.TimeoutError as te:
                raise TimeoutError(f"RPC timeout waiting on {reply_channel}") from te

        decoded = self.codec.decode(msg.get("data"))
        if decoded.ok and isinstance(decoded.envelope.payload, dict):
            return decoded.envelope.payload

        # legacy fallback: raw json dict
        data = msg.get("data")
        if isinstance(data, (bytes, bytearray)):
            try:
                import json

                return json.loads(data.decode("utf-8", "ignore"))
            except Exception:
                pass
        return {"ok": False, "error": decoded.error or "decode_failed"}
