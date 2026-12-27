"""Bus publish for the Pi runtime.

Plain redis PUBLISH of a BaseEnvelope (same wire shape OrionBusAsync writes),
kept sync and small so the Pi does not need the async bus chassis.
"""

from __future__ import annotations

import json
import uuid
import threading
import time
from typing import Callable, Optional

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from pydantic import BaseModel

STATE_CHANNEL = "orion:physical_body:state"
OUTCOME_CHANNEL = "orion:physical_body:outcome"
# Phase 4: sql-writer's durable ack (PhysicalBodyStoredV1) for outbox rows.
STORED_CHANNEL = "orion:physical_body:stored"
# The outbox event id rides in the envelope trace, so sql-writer acks the exact row
# (an outcome's witness follow-up shares action_id and status with its terminal row).
OUTBOX_TRACE_KEY = "outbox_event_id"
# Phase 6: one bounded move Orion asks for (PhysicalBodyActionRequestV1). Producer orion-cortex-exec;
# this runtime is the single consumer.
ACTION_REQUEST_CHANNEL = "orion:physical_body:action_request"
# A subscription can die without an error (the peer is gone, the socket still looks open). The listener asks
# Redis for a sign of life and gives the connection up when none comes: STOP arrives on one of these.
LISTEN_PING_EVERY_S = 2.0
LISTEN_SILENT_MAX_S = 6.0
_NS = uuid.UUID("6f1b8c1e-1d2a-4c8e-9a51-0b0d1e5a7c42")


def envelope_json(model: BaseModel, *, event_id: str, node: str, correlation_id: Optional[str]) -> str:
    """Envelope id is derived from event_id, so a replayed row keeps its id. The event id
    itself goes in trace[OUTBOX_TRACE_KEY]: it is the id sql-writer's ack names."""
    try:
        corr = uuid.UUID(correlation_id) if correlation_id else uuid.uuid5(_NS, "corr:" + event_id)
    except ValueError:
        corr = uuid.uuid5(_NS, "corr:" + str(correlation_id))
    payload = model.model_dump(mode="json")
    if payload.get("labelled_at", "") is None:
        # The outcome readers forbid unknown fields. A null here would make every outcome unreadable to a
        # reader built before the field existed, so only a row that carries a label time names it.
        del payload["labelled_at"]
    if payload.get("sense_trace", "") == []:
        # The same rule for a roam segment: with no readings (firmware before v2.2) the field is left out, so a
        # reader built before it existed still takes the row.
        del payload["sense_trace"]
    if payload.get("stuck_decision_id", "") is None:
        del payload["stuck_decision_id"]   # and for a roam status before the first escape
    env = BaseEnvelope(
        id=uuid.uuid5(_NS, event_id),
        correlation_id=corr,
        kind=getattr(model, "kind"),
        source=ServiceRef(name="orion-body-runtime", node=node),
        trace={OUTBOX_TRACE_KEY: event_id},
        payload=payload,
    )
    return env.model_dump_json(by_alias=True)


class BusPublisher:
    """Publishes pre-encoded envelopes. Returns False instead of raising."""

    def __init__(self, url: str) -> None:
        self.url = (url or "").strip()
        self._r = None
        if self.url:
            import redis  # imported lazily so tests without redis still import this module

            self._r = redis.Redis.from_url(self.url, socket_timeout=1.0, socket_connect_timeout=1.0)

    @property
    def enabled(self) -> bool:
        return self._r is not None

    def ping(self) -> bool:
        if self._r is None:
            return False
        try:
            return bool(self._r.ping())
        except Exception:  # noqa: BLE001
            return False

    def publish(self, channel: str, body: str) -> bool:
        if self._r is None:
            return False
        try:
            self._r.publish(channel, body)
            return True
        except Exception:  # noqa: BLE001 - any transport failure means "not sent"
            return False


def decode_payload(body: str) -> dict:
    return json.loads(body)["payload"]


def decode_stored_ack(raw) -> Optional[dict]:
    """PhysicalBodyStoredV1 payload from a raw pub/sub message, or None when it is not one."""
    from orion.schemas.physical_body import PHYSICAL_BODY_STORED_KIND, PhysicalBodyStoredV1

    try:
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8")
        env = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(env, dict) or env.get("kind") != PHYSICAL_BODY_STORED_KIND:
        return None
    try:
        return PhysicalBodyStoredV1.model_validate(env.get("payload") or {}).model_dump(mode="json")
    except Exception:  # noqa: BLE001 - a malformed ack is ignored; the row is republished later
        return None


def decode_action_request(raw) -> tuple[Optional[dict], Optional[str]]:
    """(payload dict, envelope correlation id) from a raw request message; (None, None) when it is not JSON
    with an object payload. The payload is NOT validated here: the control loop does that, so an invalid
    request with a readable action_id can still be answered (admission:request_invalid)."""
    try:
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8")
        env = json.loads(raw)
    except (ValueError, UnicodeDecodeError, TypeError, RecursionError):
        # RecursionError: a deeply nested payload. It must not leave the control loop's step.
        return None, None
    if not isinstance(env, dict) or not isinstance(env.get("payload"), dict):
        return None, None
    corr = env.get("correlation_id")
    return env["payload"], (str(corr) if corr else None)


class AckListener:
    """Background subscriber for durable acks. Never touches the control loop.

    Runs on its own thread with its own Redis connection. A down bus only means
    acks arrive later (rows keep their backoff). on_ack gets each decoded
    PhysicalBodyStoredV1 payload and must be quick (it marks outbox rows)."""

    name = "ack listener"
    thread_name = "ack-listener"

    def __init__(self, url: str, on_ack: Callable[[dict], None], *, channel: str = STORED_CHANNEL,
                 log: Callable[[str], None] = print) -> None:
        self.url = (url or "").strip()
        self.on_ack = on_ack
        self.channel = channel
        self.log = log
        self.received = 0
        # True while this thread holds a live subscription. The roam driver reads it: a roam does not
        # run while the listener that carries STOP is off the bus.
        self.connected = False

    @property
    def enabled(self) -> bool:
        return bool(self.url)

    def decode(self, raw):
        """What on_ack gets for one raw message; None skips the message."""
        return decode_stored_ack(raw)

    def start(self, stop: threading.Event) -> Optional[threading.Thread]:
        if not self.enabled:
            return None
        th = threading.Thread(target=self.run, args=(stop,), name=self.thread_name, daemon=True)
        th.start()
        return th

    def run(self, stop: threading.Event) -> None:
        import redis

        backoff = 1.0
        while not stop.is_set():
            ps = None
            try:
                r = redis.Redis.from_url(self.url, socket_timeout=5.0, socket_connect_timeout=2.0)
                ps = r.pubsub(ignore_subscribe_messages=True)
                ps.subscribe(self.channel)
                self.log(f"{self.name} subscribed {self.channel}")
                self.connected = True
                backoff = 1.0
                heard = pinged = time.monotonic()
                while not stop.is_set():
                    msg = ps.get_message(timeout=1.0)
                    now = time.monotonic()
                    if msg:
                        heard = now
                    elif now - heard > LISTEN_SILENT_MAX_S:
                        raise ConnectionError(f"no answer from the bus for {now - heard:.0f} s")
                    if now - pinged >= LISTEN_PING_EVERY_S:
                        ps.ping()
                        pinged = now
                    if not msg or msg.get("type") != "message":
                        continue
                    item = self.decode(msg.get("data"))
                    if item is None:
                        continue
                    self.received += 1
                    try:
                        self.on_ack(item)
                    except Exception as exc:  # noqa: BLE001 - one bad message must not end the listener
                        self.log(f"{self.name} handler error (listener continues): {exc!r}")
            except Exception as exc:  # noqa: BLE001 - reconnect with backoff
                self.connected = False
                self.log(f"{self.name} down: {exc!r}; retry in {backoff:.0f}s")
                stop.wait(backoff)
                backoff = min(backoff * 2, 30.0)
            finally:
                self.connected = False
                if ps is not None:
                    try:
                        ps.close()
                    except Exception:  # noqa: BLE001
                        pass


class RequestListener(AckListener):
    """Background subscriber for Orion move requests (Phase 6 spec 6.3).

    Same thread and reconnect pattern as the ack listener, on its own Redis connection. The listener thread
    only hands the raw message to on_request, which only queues it (Runtime.enqueue_action_request). The
    control loop validates and decides, so no admission runs off the loop and a hung bus cannot move the car.
    Redis pub/sub does not replay: a request sent while this runtime was not subscribed is lost, the verb
    reports outcome_unknown and never retries."""

    name = "request listener"
    thread_name = "request-listener"

    def __init__(self, url: str, on_request: Callable[[object], None], *, channel: str = ACTION_REQUEST_CHANNEL,
                 log: Callable[[str], None] = print) -> None:
        super().__init__(url, on_request, channel=channel, log=log)

    def decode(self, raw):
        return raw
