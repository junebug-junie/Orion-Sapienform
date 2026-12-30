import asyncio
import json
import signal
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

import aiosqlite
from loguru import logger

from orion.bus.census import load_channel_catalog_names
from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.bus_service_chassis import ChassisConfig, HeartbeatOnly
from orion.core.bus.codec import DecodeResult, OrionCodec
from orion.core.bus.resilience import run_subscription, subscription_health
from orion.graph.falkor_client import RedisGraphQueryClient
from orion.schemas.bus_traffic import (
    BUS_TRACT_BATCH_KIND,
    BUS_TRACT_CHANNEL,
    BUS_TRAFFIC_ROLLUP_CHANNEL,
    BUS_TRAFFIC_ROLLUP_KIND,
    BusTractBatchV1,
    BusTrafficRollupV1,
)

from app.graph_writer import (
    BusEventFact,
    BusSynapticGraphWriter,
    ChainTracker,
    VerbStepFact,
    extract_bus_event_fact,
    extract_verb_step_facts,
    summarize_chain_shapes,
    summarize_open_chains,
)
from app.private_payloads import for_the_log
from app.rate_rollup import TrafficRollupAccumulator
from app.settings import settings
from app.tract_recorder import TractRecorder, enqueue_segments, restore_batch, take_batch


# Tries of one sqlite commit, in a row, before the mirror exits for a restart.
MIRROR_MAX_CONSECUTIVE_WRITE_FAILURES = 50
LISTENER_NAME = "bus-mirror-pattern"
# Messages that may wait for a slow store, per store: about 3.5 minutes at the 48 messages
# a second measured on 2026-12-30.
WRITE_QUEUE_MAX = 10_000
SQLITE_BATCH_MAX = 500  # rows per commit
WRITE_DROP_LOG_INTERVAL_SEC = 30.0
# A failed commit is tried again with the same rows after this pause.
WRITE_RETRY_SEC = 0.2
# A prune that takes long says how far it is this often, so one that never ends is visible too.
PRUNE_LOG_INTERVAL_SEC = 600.0
# Raw-log rows on this channel are the mirror's own: each names a hole in the log around it.
HOLE_CHANNEL = "__mirror_hole__"
# On stop, how long the waiting writes get before what is left is given up and logged.
WRITE_QUEUE_DRAIN_SEC = 5.0

# Traffic rollup: how often the flush loop checks for closed 5-minute buckets, and
# how many closed buckets it holds for retry while the bus refuses publishes (1 h).
TRAFFIC_ROLLUP_FLUSH_CHECK_SEC = 10.0
# A bucket is published this long after it ends, so a silence that began in it is known
# (longer than the rollup's silence gap) before its `partial` flag is fixed.
# The silence gap wins when it is longer.
TRAFFIC_ROLLUP_FLUSH_GRACE_SEC = 5.0
TRAFFIC_ROLLUP_MAX_PENDING = 12
# Segments per orion:bus:tract message. Not an env key.
TRACT_BATCH_LIMIT = 500


class WriteQueue:
    """Hands items from the listener to one slow store. ``put`` never waits: when the queue
    is full the new item is dropped, counted in ``dropped``, logged, and kept for
    ``take_hole``."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=WRITE_QUEUE_MAX)
        self.dropped = 0
        self._logged = 0
        self._logged_at = float("-inf")
        self._hole: Optional[dict] = None
        self._unsaved = 0

    def take_hole(self) -> Optional[dict]:
        """The drops since the last call: how many, and when the first and last happened."""
        hole, self._hole = self._hole, None
        return hole

    def put(self, item: Any) -> bool:
        """False when the item was dropped."""
        dropped = False
        try:
            self._queue.put_nowait(item)
            self._unsaved += 1
        except asyncio.QueueFull:
            dropped = True
            self.dropped += 1
            now = datetime.now(timezone.utc).isoformat()
            if self._hole is None:
                self._hole = {"reason": f"{self._name} queue full", "dropped": 0, "since": now}
            self._hole["dropped"] += 1
            self._hole["until"] = now
        if self.dropped > self._logged and time.monotonic() - self._logged_at >= WRITE_DROP_LOG_INTERVAL_SEC:
            logger.warning(
                "bus_mirror {} queue full: dropped {} writes, {} since start",
                self._name, self.dropped - self._logged, self.dropped,
            )
            self._logged, self._logged_at = self.dropped, time.monotonic()
        return not dropped

    async def run(self, write: Callable[[list], Awaitable[None]], *, batch_max: int) -> None:
        """Pass everything that waits to ``write``, at most ``batch_max`` items at a time."""
        while True:
            items = [await self._queue.get()]
            while len(items) < batch_max and not self._queue.empty():
                items.append(self._queue.get_nowait())
            try:
                await write(items)
            finally:
                for _ in items:
                    self._queue.task_done()
                self._unsaved -= len(items)

    async def drain(self) -> None:
        try:
            await asyncio.wait_for(self._queue.join(), WRITE_QUEUE_DRAIN_SEC)
        except asyncio.TimeoutError:
            logger.warning("bus_mirror {} stopped with {} writes unsaved", self._name, self._unsaved)


def _serialize_envelope(decoded: DecodeResult) -> str:
    if decoded.ok:
        parsed = decoded.envelope.model_dump(by_alias=True, mode="json")
    else:
        parsed = {"error": decoded.error, "raw": decoded.raw}
    return OrionCodec().encode(parsed).decode("utf-8")


async def _ensure_schema(conn: aiosqlite.Connection) -> None:
    # WAL: a reader (an operator's ad-hoc query, the causality audit script)
    # no longer blocks the per-message commit -- live 2026-10-02 a long read
    # crashed the mirror twice with "database is locked". synchronous=NORMAL
    # drops the per-commit fsync (WAL stays consistent; a power cut can lose
    # the last few rows of a 24h mirror log), which was most of the
    # remaining per-message cost once the graph indexes landed.
    await conn.execute("PRAGMA journal_mode=WAL")
    await conn.execute("PRAGMA synchronous=NORMAL")
    await conn.execute(
        """
        CREATE TABLE IF NOT EXISTS bus_events (
            timestamp TEXT,
            channel TEXT,
            envelope_json TEXT
        )
        """
    )
    await conn.commit()


async def _prune_old_bus_events(
    conn: aiosqlite.Connection,
    *,
    retention_hours: float,
    now: Optional[datetime] = None,
    batch_size: int = 500,
    lock: Optional[asyncio.Lock] = None,
    yield_ratio: float = 3.0,
) -> int:
    """Deletes ``bus_events`` rows older than ``retention_hours``, returns the
    number of rows deleted. Separated from the sleep-loop wrapper below so
    the actual prune logic is directly testable against a real (in-memory)
    sqlite connection, without needing to drive an infinite loop.

    ``timestamp`` is stored as ISO 8601 text (``datetime.isoformat()``),
    which sorts correctly under plain string comparison -- no parsing needed
    for the cutoff.

    Does NOT reclaim on-disk file size for already-deleted rows: SQLite
    ``DELETE`` marks pages free for reuse, it does not shrink the file on
    disk. A one-off ``VACUUM`` is a separate, deliberately-not-automated-here
    operator action (a multi-GB ``VACUUM`` rewrites the whole file and needs
    roughly 2x the file's size in free disk space during the operation --
    not something to run unattended inside this process). See README for the
    exact command.

    Deletes in ``batch_size`` chunks, committing and yielding between them:
    this shares ``conn`` with the row inserts, which wait in a bounded queue
    while a batch runs. Live 2026-12-30, on the shared spinning disk, one
    batch of 5000 took 4 to 98 s.

    Rows are inserted in time order, so the oldest rowid is the oldest row:
    each pass reads one row to decide whether to continue, instead of a
    ``WHERE timestamp < ?`` scan that (with no timestamp index) would read
    the whole remaining 24h of rows to prove nothing old is left.

    After each batch it sleeps ``yield_ratio`` times as long as the batch
    took, capping the prune at ~1/(1+yield_ratio) of the connection's time.
    Live 2026-10-02 a back-to-back prune of an 8-day backlog cut message
    throughput from ~77/s to 4.7/s and the bus lag climbed past a minute.

    Logs rows, time, the longest DELETE, the age of the oldest row and the file size at the
    end, and every ``PRUNE_LOG_INTERVAL_SEC`` on the way. README: "Is the prune keeping up?".
    """
    cutoff = ((now or datetime.now(timezone.utc)) - timedelta(hours=retention_hours)).isoformat()
    # One transaction at a time on the shared connection: without this, a commit here could
    # save half of a failing insert, and that insert's rollback could undo this delete.
    lock = lock or asyncio.Lock()
    total = deletes = 0
    longest = 0.0
    began = logged_at = time.monotonic()

    async def log_line(state: str, oldest_at: Optional[str]) -> None:
        pages, page_size, free = [
            (await (await conn.execute(f"PRAGMA {name}")).fetchone())[0]
            for name in ("page_count", "page_size", "freelist_count")
        ]
        try:
            hours = (datetime.now(timezone.utc) - datetime.fromisoformat(oldest_at)).total_seconds() / 3600
            age = f"{hours:.1f} h"
        except (TypeError, ValueError):  # no row left, or a stamp that cannot be read: never stop a prune for it
            age = "unknown"
        logger.info(
            "bus_mirror sqlite retention: {} {} rows in {:.0f} s, {} DELETEs, longest {:.2f} s, "
            "oldest row {}, file {:.2f} GB of which {:.2f} GB free",
            state, total, time.monotonic() - began, deletes, longest, age,
            pages * page_size / 1e9, free * page_size / 1e9,
        )

    while True:
        async with lock:
            started = time.monotonic()
            cursor = await conn.execute("SELECT timestamp FROM bus_events ORDER BY rowid LIMIT 1")
            oldest = await cursor.fetchone()
            if oldest is None or oldest[0] >= cutoff:
                break
            cursor = await conn.execute(
                "DELETE FROM bus_events WHERE rowid IN "
                "(SELECT rowid FROM bus_events ORDER BY rowid LIMIT ?) AND timestamp < ?",
                (batch_size, cutoff),
            )
            await conn.commit()
            took = time.monotonic() - started
        if cursor.rowcount == 0:
            break
        total += cursor.rowcount
        deletes += 1
        longest = max(longest, took)
        if time.monotonic() - logged_at >= PRUNE_LOG_INTERVAL_SEC:
            logged_at = time.monotonic()
            await log_line("still pruning,", oldest[0])
        await asyncio.sleep(took * yield_ratio)
    if total:
        await log_line("pruned", oldest[0] if oldest else None)
    return total


async def _run_sqlite_retention_loop(conn: aiosqlite.Connection, lock: Optional[asyncio.Lock] = None) -> None:
    """Bounds ``bus_events`` row growth on a ``MIRROR_SQLITE_PRUNE_INTERVAL_SEC``
    cadence. Fixes a real, live-recurring failure -- see settings.py's
    ``MIRROR_SQLITE_RETENTION_HOURS`` docstring for the incident history
    (98GB once, 4.4GB and climbing again as of this patch).
    """
    # Prune first, then sleep: with sleep-first, a process that never lives a
    # full interval never prunes. Live 2026-10-02: the mirror was restarting
    # every ~20 min against a 3600s interval, so rows dated back 8 days and
    # the file reached 30.5GB.
    while True:
        try:
            await _prune_old_bus_events(
                conn, retention_hours=settings.MIRROR_SQLITE_RETENTION_HOURS, lock=lock
            )
        except Exception as exc:  # fail-open, matching this module's other background loops:
            # an unhandled exception here would otherwise die silently (nothing
            # awaits this task directly) instead of just skipping one prune cycle.
            logger.warning("bus_mirror sqlite retention prune failed: {}", exc)
        await asyncio.sleep(settings.MIRROR_SQLITE_PRUNE_INTERVAL_SEC)


def _build_graph_writer() -> Optional[BusSynapticGraphWriter]:
    if not settings.MIRROR_GRAPH_ENABLED:
        return None
    # No fallback to ORION_BUS_URL: FALKORDB_URI is hard-defaulted in
    # settings.py to the standard FalkorDB hostname. Falling back to the bus
    # URL here would silently point GRAPH.QUERY at the pub/sub Redis instead
    # of FalkorDB if this ever went empty -- fail loud instead.
    if not settings.FALKORDB_URI:
        logger.error("MIRROR_GRAPH_ENABLED=true but FALKORDB_URI is empty -- graph writer disabled")
        return None
    # Bounded: graph writes are fail-open, so a hung FalkorDB must cost one
    # timed-out write, not freeze the message loop (or startup's
    # ensure_indexes, which runs before the subscribe) indefinitely.
    client = RedisGraphQueryClient(
        uri=settings.FALKORDB_URI,
        graph_name=settings.FALKORDB_BUS_GRAPH,
        socket_timeout=10.0,
        socket_connect_timeout=5.0,
    )
    writer = BusSynapticGraphWriter(client, alpha=settings.MIRROR_GRAPH_EWMA_ALPHA)
    writer.ensure_indexes()
    return writer


@dataclass(frozen=True)
class GraphWrite:
    """What one message adds to the graph, worked out by the listener, written later."""

    fact: BusEventFact
    prior: Optional[tuple[str, float, Optional[str]]]
    verb_facts: list[VerbStepFact]


def _note_graph_event(
    chain_tracker: ChainTracker,
    decoded: DecodeResult,
    channel: str,
    now_epoch: float,
    catalog_names: set[str],
    rollup: Optional[TrafficRollupAccumulator] = None,
) -> Optional[GraphWrite]:
    """Chain bookkeeping for one decoded envelope, in memory only. Runs in the listener, so
    the rollup's hops and a correlation id's first sighting never depend on the graph store."""
    try:
        fact = extract_bus_event_fact(
            decoded.envelope, channel=channel, now=now_epoch, catalog_names=catalog_names
        )
        if fact is None:
            return None
        prior = chain_tracker.observe(fact)
        if rollup is not None and prior is not None:
            try:
                rollup.observe_hop(prior[0], fact.organ_id, fact.observed_at_epoch - prior[1], now_epoch)
            except Exception as exc:  # fail-open: the rollup never blocks the graph path
                logger.warning("bus traffic rollup hop failed channel={} err={}", channel, exc)
        # Phase 2: per-verb latency, mined separately from the envelope-level
        # PUBLISHES/CAUSALLY_FOLLOWED_BY facts above -- most envelopes have no
        # steps[] payload at all, so this is usually an empty list. Capped via
        # max_steps so a producer sending a huge steps array can't flood the graph.
        verb_facts = list(
            extract_verb_step_facts(
                decoded.envelope, now=now_epoch, max_steps=settings.MIRROR_GRAPH_MAX_VERB_STEPS
            )
        )
        return GraphWrite(fact, prior, verb_facts)
    except Exception as exc:  # fail-open: graph bookkeeping never stops the mirror
        logger.warning("bus synaptic graph bookkeeping failed channel={} err={}", channel, exc)
        return None


def _write_graph_event(writer: BusSynapticGraphWriter, item: GraphWrite) -> None:
    """The graph writes for one message. Blocking: run it in a thread, never in the listener."""
    try:
        writer.record_publish(item.fact)
        if item.prior is not None:
            prior_organ_id, prior_epoch, prior_node = item.prior
            writer.record_causal_hop(
                prior_organ_id=prior_organ_id,
                prior_epoch=prior_epoch,
                prior_node=prior_node,
                fact=item.fact,
            )
        for verb_fact in item.verb_facts:
            writer.record_verb_step(verb_fact)
    except Exception as exc:  # fail-open: graph writes never stop the mirror
        logger.warning("bus synaptic graph write failed channel={} err={}", item.fact.channel, exc)


async def _run_inflight_chain_summary_loop(chain_tracker: ChainTracker) -> None:
    """Phase 2: periodic, read-only visibility into currently-tracked chains
    -- no bus/graph I/O, just logs. Not wired to any consumer yet (README's
    own /stats stub still doesn't exist); this is the "smallest real" step
    that makes the signal observable before deciding how it should be
    consumed. Runs independently of message processing so it keeps reporting
    even during a quiet period.
    """
    while True:
        await asyncio.sleep(settings.MIRROR_GRAPH_INFLIGHT_LOG_INTERVAL_SEC)
        try:
            now_epoch = datetime.now(timezone.utc).timestamp()
            open_chains = chain_tracker.snapshot_open_chains(now_epoch)
            summary = summarize_open_chains(
                open_chains, long_running_threshold_sec=settings.MIRROR_GRAPH_LONG_RUNNING_THRESHOLD_SEC
            )
            if summary.open_count > 0:
                logger.info(
                    "bus synaptic graph in-flight chains: open={} long_running={} max_duration_sec={:.1f}",
                    summary.open_count,
                    summary.long_running_count,
                    summary.max_duration_sec,
                )
                # Idea C: same log-only-first visibility step Phase 2 already
                # used for the in-flight signal above -- report the top
                # in-progress chain shapes before deciding how (or whether)
                # this becomes a real consumer-facing signal.
                top_shapes = summarize_chain_shapes(open_chains, top_n=5)
                if top_shapes:
                    logger.info(
                        "bus synaptic graph top in-progress chain shapes: {}",
                        [f"{'->'.join(shape)} x{count}" for shape, count in top_shapes],
                    )
        except Exception as exc:  # fail-open, matching the graph writes:
            # an unhandled exception here would otherwise die silently (nothing
            # awaits this task directly) instead of just skipping one tick.
            logger.warning("bus synaptic graph in-flight chain summary failed: {}", exc)


def _rollup_envelope(event: BusTrafficRollupV1) -> BaseEnvelope:
    return BaseEnvelope(
        kind=BUS_TRAFFIC_ROLLUP_KIND,
        source=ServiceRef(name=settings.SERVICE_NAME, version=settings.SERVICE_VERSION, node=settings.NODE_NAME),
        payload=event.model_dump(mode="json"),
    )


async def _flush_traffic_rollup_once(
    bus: OrionBusAsync,
    rollup: TrafficRollupAccumulator,
    pending: "deque[BusTrafficRollupV1]",
    now_epoch: float,
) -> int:
    """Moves closed buckets into ``pending`` and publishes them oldest first. Returns
    the number published. Fail-open: a publish error logs a warning, leaves the rest
    queued for the next tick, and never raises. ``pending`` is bounded
    (TRAFFIC_ROLLUP_MAX_PENDING), so a long bus outage drops the oldest buckets.
    """
    grace_sec = max(TRAFFIC_ROLLUP_FLUSH_GRACE_SEC, settings.MIRROR_SILENCE_GAP_SEC)
    for event in rollup.flush_closed(now_epoch, grace_sec=grace_sec):
        if pending.maxlen is not None and len(pending) == pending.maxlen:
            logger.warning("bus traffic rollup pending full; dropping bucket {}", pending[0].rollup_id)
        pending.append(event)
    published = 0
    while pending:
        event = pending[0]
        try:
            await bus.publish(BUS_TRAFFIC_ROLLUP_CHANNEL, _rollup_envelope(event))
        except Exception as exc:
            logger.warning(
                "bus traffic rollup publish failed rollup_id={} pending={} err={}",
                event.rollup_id, len(pending), exc,
            )
            break
        pending.popleft()
        published += 1
    return published


async def _run_traffic_rollup_loop(bus: OrionBusAsync, rollup: TrafficRollupAccumulator) -> None:
    """Publishes each closed 5-minute bucket on orion:bus:traffic:rollup. The mirror
    itself subscribes to orion:*, so each rollup message is also counted in the next
    bucket (one message per bucket, on that channel) -- expected, not a feedback loop."""
    pending: "deque[BusTrafficRollupV1]" = deque(maxlen=TRAFFIC_ROLLUP_MAX_PENDING)
    while True:
        await asyncio.sleep(TRAFFIC_ROLLUP_FLUSH_CHECK_SEC)
        try:
            await _flush_traffic_rollup_once(bus, rollup, pending, time.time())
        except Exception as exc:  # fail-open, like the other background loops here
            logger.warning("bus traffic rollup flush failed: {}", exc)


def _bus_fact(decoded: DecodeResult, channel: str | None, now_epoch: float, catalog_names: set[str]):
    """The organ, channel, and correlation id on one decoded envelope, or None."""
    if not decoded.ok or channel == BUS_TRACT_CHANNEL:
        return None
    try:
        return extract_bus_event_fact(
            decoded.envelope, channel=channel, now=now_epoch, catalog_names=catalog_names
        )
    except Exception as exc:
        logger.warning("bus fact extract failed channel={} err={}", channel, exc)
        return None


def note_tract_step(
    *,
    channel: str | None,
    decoded: DecodeResult,
    now_epoch: float,
    catalog_names: set[str],
    tract_recorder: Optional[TractRecorder],
) -> None:
    """Record one thought-path step. Call this from the listener, before any await.

    The idle sweep runs on another task. If this step waited, the sweep could
    close the path first and this message would start a new path with only itself.
    """
    if tract_recorder is None or channel == BUS_TRACT_CHANNEL:
        return
    fact = _bus_fact(decoded, channel, now_epoch, catalog_names)
    if fact is None:
        return
    try:
        tract_recorder.observe(
            correlation_id=fact.correlation_id,
            organ=fact.organ_id,
            channel=fact.channel,
            node=fact.node,
            now_epoch=now_epoch,
        )
    except Exception as exc:
        logger.warning("bus tract observe failed channel={} err={}", channel, exc)


def note_mirrored_traffic(
    *,
    channel: str | None,
    decoded: DecodeResult,
    now_epoch: float,
    catalog_names: set[str],
    rollup: Optional[TrafficRollupAccumulator],
) -> None:
    """Count one message on the 5-minute rollup. Call this from the listener, before any await:
    a count that waits for a store is counted late, in the wrong bucket.

    The mirror's own tract channel is skipped. Counting it would put that
    channel into the publish list.
    """
    if rollup is None or channel == BUS_TRACT_CHANNEL:
        return
    try:
        rollup.observe_message(channel, now_epoch, decode_failed=not decoded.ok)
    except Exception as exc:
        logger.warning("bus traffic rollup count failed channel={} err={}", channel, exc)
    fact = _bus_fact(decoded, channel, now_epoch, catalog_names)
    if fact is None:
        return
    try:
        rollup.observe_publish(fact.organ_id, fact.channel, now_epoch)
    except Exception as exc:
        logger.warning("bus traffic publish count failed channel={} err={}", channel, exc)


def _message_age_sec(data: Any, now: datetime) -> Optional[float]:
    """Seconds between the sender's stamp and now. None when there is no usable stamp.

    Reads the raw message: the decoded envelope says "now" for a message that has no stamp."""
    try:
        created = datetime.fromisoformat(json.loads(data)["created_at"])
    except (ValueError, TypeError, KeyError):
        return None
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    return (now - created).total_seconds()


def _tract_envelope(batch: BusTractBatchV1) -> BaseEnvelope:
    batch_uuid = uuid.UUID(batch.batch_id)
    return BaseEnvelope(
        id=batch_uuid,
        correlation_id=batch_uuid,
        kind=BUS_TRACT_BATCH_KIND,
        source=ServiceRef(name=settings.SERVICE_NAME, version=settings.SERVICE_VERSION, node=settings.NODE_NAME),
        payload=batch.model_dump(mode="json"),
    )


async def _publish_one_tract_batch(
    bus: OrionBusAsync,
    pending: "deque[BusTractV1]",
    rollup: Optional[TrafficRollupAccumulator],
) -> bool:
    """Publish one batch of up to 500 segments. On failure, put them back.

    The envelope id is a fresh uuid. It is never a correlation id from inside
    the batch. Returns True when a batch left the process.
    """
    batch = take_batch(pending, TRACT_BATCH_LIMIT)
    if not batch:
        return False
    event = BusTractBatchV1(batch_id=str(uuid.uuid4()), node=settings.NODE_NAME, tracts=batch)
    try:
        await bus.publish(BUS_TRACT_CHANNEL, _tract_envelope(event))
    except asyncio.CancelledError:
        restore_batch(pending, batch)
        raise
    except Exception as exc:
        restore_batch(pending, batch)
        logger.warning("bus tract publish failed pending={} err={}", len(pending), exc)
        return False
    if rollup is not None:
        try:
            rollup.observe_self_published(time.time(), 1)
        except Exception as exc:
            logger.warning("bus tract self_published count failed err={}", exc)
    return True


async def _run_tract_loop(
    bus: OrionBusAsync,
    recorder: TractRecorder,
    rollup: Optional[TrafficRollupAccumulator],
    pending: "deque",
) -> None:
    """Close quiet paths and publish a batch once a minute. The hot loop never awaits this."""
    last_publish = time.time()
    while True:
        await asyncio.sleep(settings.MIRROR_TRACT_SWEEP_SEC)
        try:
            now = time.time()
            closed = recorder.sweep(now)
            dropped = enqueue_segments(pending, closed, maxlen=settings.MIRROR_TRACT_MAX_PENDING)
            if dropped:
                if rollup is not None:
                    rollup.add_tracts_dropped(dropped, now)
                else:
                    logger.warning("bus tract queue dropped {} segments", dropped)
            if now - last_publish >= settings.MIRROR_TRACT_BATCH_SEC:
                await _publish_one_tract_batch(bus, pending, rollup)
                last_publish = now
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("bus tract sweep failed: {}", exc)


async def _drain_tracts(
    bus: OrionBusAsync,
    recorder: TractRecorder,
    rollup: Optional[TrafficRollupAccumulator],
    pending: "deque",
) -> None:
    """Close every live path and publish what is left. A failed publish is logged and kept unsent."""
    now = time.time()
    closed = recorder.flush_shutdown(now)
    dropped = enqueue_segments(pending, closed, maxlen=settings.MIRROR_TRACT_MAX_PENDING)
    if dropped and rollup is not None:
        try:
            rollup.add_tracts_dropped(dropped, now)
        except Exception as exc:
            logger.warning("bus tract drop count failed err={}", exc)
    elif dropped:
        logger.warning("bus tract shutdown dropped {} segments", dropped)
    published_segments = 0
    while pending:
        before = len(pending)
        published = await _publish_one_tract_batch(bus, pending, rollup)
        if not published:
            logger.warning("bus tract shutdown left {} segments unpublished", len(pending))
            break
        published_segments += before - len(pending)
    # The open 5-minute bucket is not published on stop, so self_published for
    # these batches dies with that bucket. This line is the record that the drain ran.
    logger.info("bus tract shutdown published {} segments", published_segments)


def _subscription_failures() -> int:
    """How often the listener's subscription has failed since start."""
    return sum(
        row["failures_total"] for row in subscription_health()["listeners"] if row["name"] == LISTENER_NAME
    )


def build_heartbeat_chassis() -> HeartbeatOnly:
    """Own, independent bus connection publishing SystemHealthV1 to orion:system:health
    every HEARTBEAT_INTERVAL_SEC. Deliberately separate from `bus` above (the mirror's own
    subscribe connection) so this rollout (see
    docs/superpowers/specs/2026-07-24-service-heartbeat-node-telemetry-design.md) cannot
    interfere with the mirror's message loop."""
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


def install_mirror_stop(task: asyncio.Task, loop: asyncio.AbstractEventLoop | None = None) -> None:
    """Cancel `task` on SIGTERM or SIGINT so the shutdown drain can publish.

    The mirror is PID 1 in its container. With no handler, docker stop's
    SIGTERM is ignored and the grace timer ends in SIGKILL. The `finally`
    in `mirror_bus` then never runs, and open paths die with the process.
    """
    if loop is None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

    def _request_stop() -> None:
        logger.warning("bus mirror stop requested")
        if not task.done():
            task.cancel()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _request_stop)
        except NotImplementedError:
            signal.signal(sig, lambda *_: _request_stop())


async def mirror_bus() -> None:
    task = asyncio.current_task()
    if task is not None:
        install_mirror_stop(task)
    bus = OrionBusAsync(settings.ORION_BUS_URL)
    await bus.connect()

    # Awaited (not fired concurrently) before the subscribe loop starts, matching PR #1350's
    # pilot-5 shape -- an unreachable bus can add up to connect_timeout_sec (default 10s) to
    # startup, bounded and non-fatal (caught below), not unbounded blocking.
    heartbeat_chassis: Optional[HeartbeatOnly] = None
    try:
        heartbeat_chassis = build_heartbeat_chassis()
        await heartbeat_chassis.start_background()
        logger.info(
            "system_health_heartbeat_started service={} interval_sec={}",
            settings.SERVICE_NAME,
            settings.HEARTBEAT_INTERVAL_SEC,
        )
    except Exception as exc:
        logger.warning("system_health_heartbeat_start_failed error={}", exc)
        heartbeat_chassis = None

    Path(settings.MIRROR_PARQUET_DIR).mkdir(parents=True, exist_ok=True)

    graph_writer = _build_graph_writer()
    # Loaded once at startup, not per-message: channels.yaml is static for the
    # life of this process. Used to collapse dynamic reply channels (e.g.
    # "orion:exec:result:LLMGatewayService:<uuid>") to their catalog wildcard
    # entry before they become graph nodes or rollup keys -- see
    # extract_bus_event_fact's docstring for why this matters (a real,
    # live-found ~9K-node inflation).
    catalog_names = load_channel_catalog_names()
    rollup: Optional[TrafficRollupAccumulator] = None
    if settings.MIRROR_TRAFFIC_ROLLUP_ENABLED:
        rollup = TrafficRollupAccumulator(
            node=settings.NODE_NAME, catalog_names=catalog_names, started_at_epoch=time.time(),
            silence_gap_sec=settings.MIRROR_SILENCE_GAP_SEC,
        )
        logger.info(
            "Bus traffic rollup enabled: channel={} catalog_channels={}",
            BUS_TRAFFIC_ROLLUP_CHANNEL,
            len(catalog_names),
        )
    # The rollup needs hops too, so the tracker runs when either consumer is on.
    chain_tracker = (
        ChainTracker(ttl_sec=settings.MIRROR_GRAPH_CHAIN_TTL_SEC)
        if (graph_writer is not None or rollup is not None)
        else None
    )
    if graph_writer:
        logger.info(
            "Bus synaptic graph writer enabled: graph={} alpha={} catalog_channels={}",
            settings.FALKORDB_BUS_GRAPH,
            settings.MIRROR_GRAPH_EWMA_ALPHA,
            len(catalog_names),
        )

    inflight_task: Optional[asyncio.Task] = None
    if graph_writer is not None and chain_tracker is not None:
        inflight_task = asyncio.create_task(_run_inflight_chain_summary_loop(chain_tracker))

    # The current open bucket is not published on shutdown: it is partial.
    rollup_task: Optional[asyncio.Task] = None
    if rollup is not None:
        rollup_task = asyncio.create_task(_run_traffic_rollup_loop(bus, rollup))

    tract_recorder: Optional[TractRecorder] = None
    tract_pending: deque = deque()
    if settings.MIRROR_TRACT_ENABLED:
        tract_recorder = TractRecorder(
            idle_sec=settings.MIRROR_TRACT_IDLE_SEC,
            max_steps=settings.MIRROR_TRACT_MAX_STEPS,
        )
        logger.info(
            "Bus thought-path recorder enabled: channel={} idle_sec={}",
            BUS_TRACT_CHANNEL,
            settings.MIRROR_TRACT_IDLE_SEC,
        )
    tract_task: Optional[asyncio.Task] = None
    if tract_recorder is not None:
        tract_task = asyncio.create_task(_run_tract_loop(bus, tract_recorder, rollup, tract_pending))

    retention_task: Optional[asyncio.Task] = None
    stopped = {"done": False}

    async def _stop_mirror() -> None:
        if stopped["done"]:
            return
        stopped["done"] = True
        for task in (inflight_task, rollup_task, retention_task, tract_task):
            if task is None or task.done():
                continue
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        # The tract loop is stopped, so this drain is the only publisher left.
        if tract_recorder is not None:
            try:
                await _drain_tracts(bus, tract_recorder, rollup, tract_pending)
            except asyncio.CancelledError:
                logger.warning("bus tract shutdown drain cancelled")
            except Exception as exc:
                logger.warning("bus tract shutdown drain failed: {}", exc)
        if heartbeat_chassis is not None:
            try:
                await heartbeat_chassis.stop()
            except Exception as exc:
                logger.warning("system_health_heartbeat_stop_error error={}", exc)
        try:
            await bus.close()
        except Exception as exc:
            logger.warning("bus mirror close failed: {}", exc)

    try:
        async with aiosqlite.connect(settings.MIRROR_SQLITE_PATH) as conn:
            await _ensure_schema(conn)
            logger.info(
                "Bus mirror connected: {} pattern={}",
                settings.ORION_BUS_URL,
                settings.MIRROR_PATTERN,
            )
            store_lock = asyncio.Lock()
            # Before the prune starts, so that the listener does not wait for its first batch.
            cursor = await conn.execute("SELECT timestamp FROM bus_events ORDER BY rowid DESC LIMIT 1")
            newest = await cursor.fetchone()
            retention_task = asyncio.create_task(_run_sqlite_retention_loop(conn, store_lock))
            logger.info(
                "Bus mirror sqlite retention enabled: retention_hours={} prune_interval_sec={}",
                settings.MIRROR_SQLITE_RETENTION_HOURS,
                settings.MIRROR_SQLITE_PRUNE_INTERVAL_SEC,
            )

            write_failures = 0

            async def write_rows(batch: list[tuple[str, str, str]]) -> None:
                """One commit. A failed one is tried again, so a short lock loses no row."""
                nonlocal write_failures
                holes.extend(h for q in (rows, graph_writes) if q is not None and (h := q.take_hole()))
                # Stamped like the last message saved with it, so the log stays in time order
                # and its newest time is never later than the messages still waiting.
                batch = [*batch, *((batch[-1][0], HOLE_CHANNEL, json.dumps(hole)) for hole in holes)]
                holes.clear()
                while write_failures < MIRROR_MAX_CONSECUTIVE_WRITE_FAILURES:
                    async with store_lock:
                        try:
                            await conn.executemany(
                                "INSERT INTO bus_events(timestamp, channel, envelope_json) VALUES (?, ?, ?)", batch
                            )
                            await conn.commit()
                            write_failures = 0
                            return
                        except Exception as exc:
                            write_failures += 1
                            logger.warning(
                                "bus_mirror sqlite write failed rows={} consecutive={} err={}",
                                len(batch), write_failures, exc,
                            )
                            try:
                                await conn.rollback()  # or the next try would insert the rows twice
                            except Exception as rollback_exc:
                                logger.warning("bus_mirror sqlite rollback failed: {}", rollback_exc)
                    await asyncio.sleep(WRITE_RETRY_SEC)
                logger.error("bus_mirror sqlite gave up on {} rows before the restart", len(batch))

            # Not in the queue: a full queue would drop them too.
            holes: list[dict] = []
            rows = WriteQueue("sqlite")
            writer_tasks = [asyncio.create_task(rows.run(write_rows, batch_max=SQLITE_BATCH_MAX))]
            graph_writes: Optional[WriteQueue] = None
            if graph_writer is not None:

                async def write_graph(items: list[GraphWrite]) -> None:
                    for item in items:
                        await asyncio.to_thread(_write_graph_event, graph_writer, item)

                graph_writes = WriteQueue("graph")
                writer_tasks.append(asyncio.create_task(graph_writes.run(write_graph, batch_max=1)))

            seen_failures = 0
            last_heard: Optional[str] = None

            async def mirror_one(message: dict) -> None:
                """The listener. It must never await a store: Redis messages that wait here are
                counted late, in the wrong bucket, and Redis drops a client that stays slow."""
                nonlocal seen_failures, last_heard
                if write_failures >= MIRROR_MAX_CONSECUTIVE_WRITE_FAILURES:
                    # A store that stays broken (disk full, corrupt db) must not leave a
                    # mirror that heartbeats while writing nothing: exit and let the
                    # container restart it. SystemExit is not an Exception, so
                    # run_subscription does not swallow it.
                    logger.error(
                        "bus_mirror_write_failing consecutive={}; exiting for restart", write_failures
                    )
                    raise SystemExit(1)
                now = datetime.now(timezone.utc)
                now_epoch = now.timestamp()
                channel = message.get("channel")
                if isinstance(channel, bytes):
                    channel = channel.decode("utf-8", errors="replace")
                # Pub/sub loses messages only when the subscription drops, however short the drop.
                failures = _subscription_failures()
                reconnected = failures != seen_failures
                if reconnected:
                    seen_failures = failures
                    if rollup is not None:
                        rollup.mark_gap(now_epoch)
                    if last_heard is not None:
                        holes.append(
                            {"reason": "subscription dropped", "since": last_heard, "until": now.isoformat()}
                        )
                if last_heard is None:  # the hole the last stop left, its unsaved rows included
                    since = newest[0] if newest else None
                    holes.append({"reason": "mirror restarted", "since": since, "until": now.isoformat()})
                decoded = bus.codec.decode(message.get("data", b""))
                if last_heard is not None:
                    silence = (now - datetime.fromisoformat(last_heard)).total_seconds()
                    if silence > settings.MIRROR_SILENCE_GAP_SEC:
                        age = _message_age_sec(message.get("data"), now)
                        # An old message waited while the mirror was deaf. A fresh one ends a quiet
                        # bus, unless the subscription dropped: then what came before it is lost.
                        logger.warning(
                            "bus_mirror heard nothing for {:.1f} s; the message that ended it was {} old{}",
                            silence, "an unknown time" if age is None else f"{age:.1f} s",
                            "; the subscription had dropped, messages are lost" if reconnected else "",
                        )
                last_heard = now.isoformat()
                note_tract_step(
                    channel=channel,
                    decoded=decoded,
                    now_epoch=now_epoch,
                    catalog_names=catalog_names,
                    tract_recorder=tract_recorder,
                )
                # A message on the tract channel is in the raw log. It stays out of
                # message_count, publishes, and hops. self_published counts those messages.
                # The day-after check compares hop correlation ids, not raw row totals.
                note_mirrored_traffic(
                    channel=channel,
                    decoded=decoded,
                    now_epoch=now_epoch,
                    catalog_names=catalog_names,
                    rollup=rollup,
                )
                dropped = 0
                if channel != BUS_TRACT_CHANNEL and chain_tracker is not None and decoded.ok:
                    item = _note_graph_event(
                        chain_tracker, decoded, channel, now_epoch, catalog_names, rollup
                    )
                    if graph_writes is not None and item is not None and not graph_writes.put(item):
                        dropped += 1
                if not rows.put((now.isoformat(), channel, _serialize_envelope(for_the_log(channel, decoded)))):
                    dropped += 1
                if dropped and rollup is not None:
                    rollup.add_writes_dropped(dropped, now_epoch)

            # A Redis drop resubscribes in-process with backoff instead of exiting, so
            # the retention loop and graph tracker keep running.
            try:
                await run_subscription(
                    bus, settings.MIRROR_PATTERN, mirror_one, stop_event=None,
                    name=LISTENER_NAME, patterns=True,
                )
            finally:
                # First, because it does not need sqlite: a running prune batch can hold the
                # connection, and with it the drain below and the close, past the stop grace.
                await _stop_mirror()
                await asyncio.gather(*(q.drain() for q in (rows, graph_writes) if q is not None))
                for task in writer_tasks:
                    task.cancel()
                await asyncio.gather(*writer_tasks, return_exceptions=True)
    except asyncio.CancelledError:
        # A stop cancels this task. Clear that once so the drain in finally
        # can publish, then raise again so the caller still sees the cancel.
        current = asyncio.current_task()
        if current is not None and current.cancelling():
            current.uncancel()
        raise
    finally:
        await _stop_mirror()


def main() -> None:
    asyncio.run(mirror_bus())


if __name__ == "__main__":
    main()
