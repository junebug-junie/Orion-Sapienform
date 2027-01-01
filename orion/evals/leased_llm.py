"""Leased model calls for evals: take a GPU pool seat, call it only through the gateway.

Phase 1 of docs/superpowers/specs/2026-11-12-leased-evals-and-server-refusal-design.md (approved
2026-11-12). Before this, replay evals POSTed straight to a model server's ``/v1/chat/completions``.
The pool never saw them, so it gave the same seat to Orion's own work at the same time.

Now an eval does this::

    with operator_lane_sync("chat", holder="operator:promise-ledger-replay") as lane:
        reply = lane.chat(body)        # POST gateway /v1/chat/completions, model=operator_chat,
                                       # X-Orion-Gpu-Lease=<the hold>

What that means:

* ONE pool hold per run per lane, work class ``operator_<lane>`` (config/gpu_pool.yaml), priority
  ``background``, heartbeated. It waits in the pool's own queue behind every one of Orion's own
  background leases (GPU_POOL_OPERATOR_LAST). It never lands on chat's card or hecate unless Juniper
  has lent the card. The heat reflex sheds it on the same lines as Orion's background work.
* Every call goes to orion-llm-gateway with the hold's ref, so the gateway attaches it as a child of
  the hold (pool verb ``attach``). There is no direct-URL path and no fallback to one.
* When an owner needs the seat, the pool recalls the hold. The next call (or a call the gateway
  refuses because the hold is gone) raises ``LaneRecalled``. The eval writes a partial report and
  exits. Nothing resumes on its own (Juniper, answer 6). A run of short calls that
  sends them itself can use the pool's grace first: ``check(min_grace_sec=...)``. ``chat``/``post`` do not.
* The hold is released on every exit path: normal end, exception, Ctrl+C (the pool's heartbeat TTL
  ends it if the process is killed; it is not retryable, so it never re-queues for nobody).

A gated debug lane (orion/gpu_pool/debug_lane.py): under ``scripts/gpu_debug_lane.py run ROLE`` the lane
that runs on ROLE is asked for with the key's proof, and the calls reach the test engine. Once that session
is over the run gets no seat at all (LaneUnavailable), never a normal one. Other runs are not changed.

The pool records the hold under the eval's ``holder`` and the class ``operator_*``, so
``gpu_pool_events`` shows every eval run: ``work_class like 'operator%'``.
"""
from __future__ import annotations

import asyncio
import contextlib
import os
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Iterator, Optional

import httpx

OPERATOR_PRIORITY = "background"
# Lane name an eval asks for -> the pool's operator work class (= the gateway route of the same name).
OPERATOR_LANES: dict[str, str] = {
    "any": "operator",
    "chat": "operator_chat",
    "agent": "operator_agent",
    "agent-gpu2": "operator_agent_gpu2",
    "agent-deep": "operator_agent_deep",
    "metacog": "operator_metacog",
    "fast": "operator_fast",
}
DEFAULT_GATEWAY_URL = "http://127.0.0.1:8210"
GATEWAY_URL_ENV = "ORION_LLM_GATEWAY_URL"
BUS_URL_ENV = "ORION_BUS_URL"
# How long a run waits in the pool's queue for its seat before giving up. Operator work is last in
# line by design, so this is long; the eval says how long it waited when it gives up.
DEFAULT_QUEUE_WAIT_SEC = 6 * 3600.0
HEARTBEAT_SEC = 30.0   # the pool's hold TTL is 90 s (config/gpu_pool.yaml hold_lease_ttl_sec)
DEFAULT_CALL_TIMEOUT_SEC = 900.0
# Gateway refusals that mean the hold is gone (recalled past its grace, expired, re-granted).
_HOLD_GONE_MARKERS = ("gpu_pool_recalled", "hold_not_granted", "hold_unknown", "stale_hold_generation",
                      "not_a_hold", "debug_closed")
WAITING_NOTICE_SEC = 10.0   # say once that the run is waiting for its seat, after this long
EXIT_RECALLED = 3   # exit status an eval uses after writing its partial report
EXIT_UNAVAILABLE = 2   # the pool gave no seat (CLI)

# Model calls: only ever POSTed to the gateway, under the hold.
INFERENCE_PATHS = frozenset({"/v1/chat/completions", "/v1/messages"})
# Reads a model server answers WITHOUT running the model (no slot, no generation). An eval may send
# these to the URL the pool granted. The lane door (leased-evals Phase 2, in front of each model
# server) lets exactly these through without a lease id, in every mode; its own list must match this.
WORKER_READ_GET_PATHS = frozenset({"/health", "/props", "/slots", "/v1/models", "/models", "/metrics",
                                   "/orion/server-info"})
WORKER_READ_POST_PATHS = frozenset({"/tokenize", "/detokenize", "/apply-template"})


class LaneRecalled(RuntimeError):
    """The pool took the seat back (an owner waits, or the hold is gone). Write a partial report and
    stop; do not retry."""


class LaneUnavailable(RuntimeError):
    """The pool refused the hold or the queue wait ran out. Nothing was called."""


class LaneCallError(RuntimeError):
    """One gateway call failed for a reason that is not a recall (bad request, upstream error,
    transport). ``status`` is the HTTP status, None for a transport error."""

    def __init__(self, message: str, status: Optional[int] = None, body: Any = None):
        super().__init__(message)
        self.status, self.body = status, body


def operator_class(lane: str) -> str:
    try:
        return OPERATOR_LANES[lane]
    except KeyError:
        raise ValueError(f"unknown operator lane {lane!r}; one of {sorted(OPERATOR_LANES)}") from None


def gateway_url(url: Optional[str] = None) -> str:
    return (url or os.environ.get(GATEWAY_URL_ENV) or DEFAULT_GATEWAY_URL).rstrip("/")


def _hold_gone(body: Any) -> bool:
    text = str(body) if not isinstance(body, (bytes, bytearray)) else body.decode("utf-8", "replace")
    return any(m in text for m in _HOLD_GONE_MARKERS)


@dataclass
class OperatorLane:
    """A granted operator hold on one lane, plus the only way to call that lane."""

    lane: str
    route: str
    holder: str
    gateway: str
    lease: Any                     # orion.gpu_pool.client.Lease
    calls: int = 0
    recalled_reason: Optional[str] = None
    transport: Any = field(default=None, repr=False)   # httpx transport (tests only)
    debug_session: Optional[str] = None                # the open debug session this seat is in
    debug_key: Optional[str] = field(default=None, repr=False)
    _client: Optional[httpx.Client] = field(default=None, repr=False)

    @property
    def lease_id(self) -> str:
        return self.lease.lease_id

    @property
    def role(self) -> str:
        return self.lease.grant.role

    def ref(self) -> Any:
        from orion.schemas.gpu_pool import GpuLeaseRefV1

        g = self.lease.grant
        proof = None
        if self.debug_session is not None:
            from orion.gpu_pool.debug_lane import attach_proof

            proof = attach_proof(self.debug_key or "", hold_lease_id=g.lease_id, generation=g.generation)
        return GpuLeaseRefV1(lease_id=g.lease_id, generation=g.generation, role=g.role, holder=self.holder,
                             debug_proof=proof)

    def headers(self) -> dict[str, str]:
        from orion.llm.resource_lease import GPU_LEASE_HEADER, encode_gpu_lease_header

        return {
            "Content-Type": "application/json",
            GPU_LEASE_HEADER: encode_gpu_lease_header(self.ref()),
            OPERATOR_HOLDER_HEADER: self.holder,
            CALLER_HEADER: caller_name_from_holder(self.holder),
        }

    def summary(self) -> dict[str, Any]:
        """What an eval report records about its seat."""
        return {"lane": self.lane, "work_class": self.route, "holder": self.holder, "lease_id": self.lease_id,
                "role": self.role, "priority": OPERATOR_PRIORITY, "calls": self.calls,
                "recalled": self.recalled_reason,
                **({"debug_session": self.debug_session} if self.debug_session else {})}

    def grace_left_sec(self) -> float:
        """Seconds until the pool ends this hold: no limit before a recall, 0 for a lost hold or a recall with no time."""
        if self.lease.lost.is_set():
            return 0.0
        if not self.lease.recalled.is_set():
            return float("inf")
        if self.lease.recall_by is None:
            return 0.0
        return max(0.0, (self.lease.recall_by - datetime.now(timezone.utc)).total_seconds())

    def check(self, min_grace_sec: Optional[float] = None) -> None:
        """Raise LaneRecalled once the pool has asked for the seat back (or lost the hold). A run of short calls may pass
        ``min_grace_sec``: it then keeps a recalled seat while that much of the pool's own grace is left."""
        if self.recalled_reason is None and self.lease.recalled.is_set():
            if self.lease.lost.is_set():
                self.recalled_reason = "lost"
            elif min_grace_sec is None or self.grace_left_sec() < min_grace_sec:
                self.recalled_reason = "recalled"
        if self.recalled_reason is not None:
            self.lease.release_outcome = "cancelled"
            self.lease.release_detail = f"operator_lane_{self.recalled_reason}"
            raise LaneRecalled(f"{self.lane}: the GPU pool took the seat back ({self.recalled_reason}); "
                               f"lease {self.lease_id}")

    def _body(self, body: dict[str, Any]) -> dict[str, Any]:
        return {**body, "model": self.route}

    def _result(self, status: int, payload: Any, text: str) -> dict[str, Any]:
        if status == 200 and isinstance(payload, dict):
            return payload
        if _hold_gone(payload if payload is not None else text):
            self.recalled_reason = "hold_gone"
            self.check()
        raise LaneCallError(f"http {status} {text[:200]}", status, payload)

    @property
    def worker_url(self) -> str:
        """The model server the pool granted (for worker reads only; never for a model call)."""
        return str(self.lease.grant.url).rstrip("/")

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(transport=self.transport) if self.transport is not None else httpx.Client()
        return self._client

    # -- sync (the replay evals are plain scripts) ------------------------------------------------
    def post_raw(self, path: str, body: dict[str, Any],
                 timeout_sec: float = DEFAULT_CALL_TIMEOUT_SEC) -> httpx.Response:
        """POST ``body`` to the gateway ``path`` under this hold and return the HTTP response as it
        came (any status). A recall, or a gateway refusal that says the hold is gone, raises
        LaneRecalled. For probes that read the raw reply; evals use ``post``/``chat``."""
        if path not in INFERENCE_PATHS:
            raise ValueError(f"{path!r} is not a model call path; one of {sorted(INFERENCE_PATHS)}")
        self.check()
        self.calls += 1
        try:
            r = self._http().post(f"{self.gateway}{path}", json=self._body(body), headers=self.headers(),
                                  timeout=timeout_sec)
        except httpx.HTTPError as exc:
            self.check()
            raise LaneCallError(f"transport {type(exc).__name__}: {exc}") from exc
        if r.status_code != 200 and _hold_gone(r.text):
            self.recalled_reason = "hold_gone"
            self.check()
        return r

    def post(self, path: str, body: dict[str, Any], timeout_sec: float = DEFAULT_CALL_TIMEOUT_SEC) -> dict[str, Any]:
        """POST ``body`` to the gateway ``path`` under this hold. Never any other URL."""
        r = self.post_raw(path, body, timeout_sec)
        try:
            payload = r.json()
        except ValueError:
            payload = None
        return self._result(r.status_code, payload, r.text)

    def worker_read(self, method: str, path: str, body: Optional[dict[str, Any]] = None,
                    timeout_sec: float = 60.0) -> httpx.Response:
        """A read the granted model server answers without running the model (WORKER_READ_*_PATHS):
        /props, /slots, /tokenize, /apply-template... Anything else raises ValueError: model calls go
        through the gateway (``post``)."""
        method = method.upper()
        bare = path.split("?", 1)[0]
        allowed = WORKER_READ_GET_PATHS if method == "GET" else WORKER_READ_POST_PATHS if method == "POST" else ()
        if bare not in allowed:
            raise ValueError(f"{method} {bare} is not a worker read; model calls go through the gateway")
        self.check()
        url = f"{self.worker_url}{path}"
        try:
            if method == "GET":
                return self._http().get(url, timeout=timeout_sec)
            return self._http().post(url, json=body or {}, timeout=timeout_sec)
        except httpx.HTTPError as exc:
            raise LaneCallError(f"transport {type(exc).__name__}: {exc}") from exc

    def http_client(self) -> "LaneClient":
        """An httpx-shaped client for probes written against a worker URL: model calls go to the
        gateway under this hold, worker reads go to the granted URL, anything else is refused."""
        return LaneClient(self)

    def chat(self, body: dict[str, Any], timeout_sec: float = DEFAULT_CALL_TIMEOUT_SEC) -> dict[str, Any]:
        """OpenAI chat completions through the gateway."""
        return self.post("/v1/chat/completions", body, timeout_sec)

    def messages(self, body: dict[str, Any], timeout_sec: float = DEFAULT_CALL_TIMEOUT_SEC) -> dict[str, Any]:
        """Anthropic messages through the gateway."""
        return self.post("/v1/messages", body, timeout_sec)

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None


class LaneClient:
    """``get``/``post`` like ``httpx.Client``, routed by path (see ``OperatorLane.http_client``). The
    host part of a URL is ignored: the hold decides where a call goes."""

    def __init__(self, lane: OperatorLane):
        self.lane = lane

    @staticmethod
    def _path(url: str) -> str:
        from urllib.parse import urlsplit

        if "://" not in url:
            return url
        parts = urlsplit(url)
        return parts.path + (f"?{parts.query}" if parts.query else "")

    def get(self, url: str, timeout: float = 60.0, **_: Any) -> httpx.Response:
        return self.lane.worker_read("GET", self._path(url), timeout_sec=timeout)

    def post(self, url: str, json: Optional[dict[str, Any]] = None, timeout: float = DEFAULT_CALL_TIMEOUT_SEC,
             **_: Any) -> httpx.Response:
        path = self._path(url)
        bare = path.split("?", 1)[0]
        if bare in INFERENCE_PATHS:
            return self.lane.post_raw(bare, json or {}, timeout)   # the gateway takes no query string
        return self.lane.worker_read("POST", path, json, timeout_sec=timeout)

    def close(self) -> None:
        pass


OPERATOR_HOLDER_HEADER = "X-Orion-Operator-Holder"   # services/orion-llm-gateway/app/passthrough_proxy.py
CALLER_HEADER = "X-Orion-Caller"   # issue #4260: names the program on the HTTP doors


def caller_name_from_holder(holder: str) -> str:
    """Turn ``operator:<eval>`` into a valid ``X-Orion-Caller`` name.

    The gateway stores a valid name as ``http:openai/<name>``. A colon is not allowed, so the
    ``operator:`` prefix is dropped. Other illegal characters become ``-``.
    """
    raw = holder.split(":", 1)[1] if holder.startswith("operator:") else holder
    cleaned = "".join(ch if (ch.isalnum() or ch in "._-") else "-" for ch in raw).strip("-._")
    if not cleaned or not cleaned[0].isalnum():
        cleaned = "eval"
    return cleaned[:64]


def gateway_call(lane: str, body: dict[str, Any], *, holder: str, gateway: Optional[str] = None,
                 path: str = "/v1/chat/completions", timeout_sec: float = DEFAULT_CALL_TIMEOUT_SEC,
                 transport: Any = None) -> httpx.Response:
    """ONE model call through the gateway on ``lane``'s operator route, with no hold: the gateway takes
    a lease for this call alone (class ``operator_<lane>``, ``background``) and releases it when the
    reply is done. For parallel load only, where one hold would run the calls one at a time in its
    single slot. Each call waits in the pool's queue on its own (the gateway's passthrough wait), so a
    busy lane answers 503 ``gpu_pool_unavailable`` rather than a reply. ``holder`` (``operator:<eval>``)
    is what gpu_pool_events records for the call. Returns the HTTP response."""
    if path not in INFERENCE_PATHS:
        raise ValueError(f"{path!r} is not a model call path")
    if not holder.startswith("operator:"):
        raise ValueError(f"holder must start with 'operator:' (got {holder!r})")
    route = operator_class(lane)
    client = httpx.Client(transport=transport) if transport is not None else httpx.Client()
    try:
        return client.post(f"{gateway_url(gateway)}{path}", json={**body, "model": route},
                           headers={"Content-Type": "application/json", OPERATOR_HOLDER_HEADER: holder,
                                    CALLER_HEADER: caller_name_from_holder(holder)},
                           timeout=timeout_sec)
    finally:
        client.close()


async def _connect_bus(bus_url: Optional[str]) -> Any:
    from orion.core.bus.async_service import OrionBusAsync

    url = bus_url or os.environ.get(BUS_URL_ENV)
    if not url:
        raise LaneUnavailable(f"{BUS_URL_ENV} is not set: the eval cannot ask the GPU pool for a seat")
    bus = OrionBusAsync(url=url)
    await bus.connect()
    return bus


_debug_lane: Optional[tuple[str, str]] = None   # (key, role), once this process has taken them
_debug_session: Optional[str] = None            # the session its first seat was in


def _take_debug_lane() -> Optional[tuple[str, str]]:
    """The debug lane this run is for, moved out of the environment on first use: nothing an eval starts afterwards (a
    coding agent under test, say) inherits the key. None = an ordinary run. Half a pair is an error, not an ordinary run."""
    global _debug_lane
    from orion.gpu_pool.debug_lane import KEY_ENV, ROLE_ENV, key_ready

    key, role = os.environ.pop(KEY_ENV, None), os.environ.pop(ROLE_ENV, None)
    if key or role:
        if not key_ready(key) or not role:
            raise LaneUnavailable(f"{KEY_ENV} and {ROLE_ENV} must both be set: start the test with "
                                  "scripts/gpu_debug_lane.py run")
        _debug_lane = (key, role)
    return _debug_lane


async def _open_debug_session(bus: Any, lane: str, route: str, role: str) -> Optional[str]:
    """The id of the session open on ``role``, or None when ``route`` never runs there (a judge on another lane: a normal
    seat). No open session, another one than this run began in, or a pool that does not answer is an error. A normal seat
    instead would test Orion's model under the test engine's name, on Orion's cards."""
    global _debug_session
    from orion.gpu_pool.config import load_pool_config
    from orion.gpu_pool.placement import fetch_pool_state

    if role not in load_pool_config().classes[route].roles:
        return None
    state = await fetch_pool_state(bus, source="operator:leased-llm", timeout_sec=10.0)
    if state is None:
        raise LaneUnavailable(f"{lane}: the GPU pool did not say whether a debug lane is open")
    session = ((state.get("shed") or {}).get("debug_sessions") or {}).get(role) or {}
    if session.get("state") != "open":
        raise LaneUnavailable(f"{lane}: no debug session is open on {role} any more")
    found = str(session["session_id"])
    if _debug_session not in (None, found):
        raise LaneUnavailable(f"{lane}: the debug session on {role} is not the one this run began in")
    _debug_session = found
    return found


@contextlib.asynccontextmanager
async def operator_lane(lane: str, *, holder: str, bus: Any = None, bus_url: Optional[str] = None,
                        gateway: Optional[str] = None, queue_wait_sec: float = DEFAULT_QUEUE_WAIT_SEC,
                        heartbeat_sec: float = HEARTBEAT_SEC, http_transport: Any = None
                        ) -> AsyncIterator[OperatorLane]:
    """Hold an operator seat on ``lane`` for the block. ``holder`` should be ``operator:<eval-name>``."""
    from orion.gpu_pool.client import LeaseUnavailable, gpu_lease

    if not holder.startswith("operator:"):
        raise ValueError(f"holder must start with 'operator:' (got {holder!r})")
    route = operator_class(lane)
    own_bus = bus is None
    if own_bus:
        bus = await _connect_bus(bus_url)
    try:
        key, role = _take_debug_lane() or (None, None)
        session = await _open_debug_session(bus, lane, route, role) if key else None
        request_id, seat = f"{holder}:{uuid.uuid4().hex}", {}
        if session is not None:
            from orion.gpu_pool.debug_lane import acquire_proof

            seat["debug"] = (session, acquire_proof(key, session_id=session, request_id=request_id, holder=holder,
                                                    work_class=route))
        try:
            cm = gpu_lease(bus, work_class=route, holder=holder, priority=OPERATOR_PRIORITY, kind="hold",
                           deadline_sec=queue_wait_sec, heartbeat_sec=heartbeat_sec,
                           request_id=request_id, **seat)
            lease = await cm.__aenter__()
        except LeaseUnavailable as exc:
            raise LaneUnavailable(f"{lane}: the GPU pool did not grant {route} ({exc.reason})") from exc
        handle = OperatorLane(lane=lane, route=route, holder=holder, gateway=gateway_url(gateway), lease=lease,
                              transport=http_transport, debug_session=session, debug_key=key if session else None)
        exc_info: tuple = (None, None, None)
        try:
            yield handle
        except BaseException as exc:  # noqa: BLE001 -- re-raised below after the release
            exc_info = (type(exc), exc, exc.__traceback__)
            raise
        finally:
            handle.close()
            if isinstance(exc_info[1], LaneRecalled) and lease.release_outcome is None:
                lease.release_outcome = "cancelled"
            await cm.__aexit__(*exc_info)
    finally:
        if own_bus:
            with contextlib.suppress(Exception):
                await bus.close()


_ready_event = threading.Event   # test seam: the caller's wait for its seat


@contextlib.contextmanager
def operator_lane_sync(lane: str, *, holder: str, bus_url: Optional[str] = None, gateway: Optional[str] = None,
                       queue_wait_sec: float = DEFAULT_QUEUE_WAIT_SEC, heartbeat_sec: float = HEARTBEAT_SEC,
                       http_transport: Any = None) -> Iterator[OperatorLane]:
    """``operator_lane`` for a plain (non-async) script: the hold and its heartbeat live on a
    background event loop thread; calls are made from the caller's thread."""
    ready = _ready_event()
    box: dict[str, Any] = {}
    loop = asyncio.new_event_loop()

    async def keep() -> None:
        box["task"] = asyncio.current_task()
        box["stop"] = asyncio.Event()
        try:
            async with operator_lane(lane, holder=holder, bus_url=bus_url, gateway=gateway,
                                     queue_wait_sec=queue_wait_sec, heartbeat_sec=heartbeat_sec,
                                     http_transport=http_transport) as handle:
                box["lane"] = handle
                ready.set()
                await box["stop"].wait()
                if box.get("raise_recalled"):
                    raise LaneRecalled(box["raise_recalled"])
        except LaneRecalled:
            pass   # the caller already has it; this only marks the release "cancelled"
        except BaseException as exc:  # noqa: BLE001 -- handed to the caller's thread
            box["error"] = exc
        finally:
            ready.set()

    thread = threading.Thread(target=lambda: loop.run_until_complete(keep()), name=f"operator-lane-{lane}",
                              daemon=True)
    thread.start()
    try:
        if not ready.wait(WAITING_NOTICE_SEC):
            import sys

            print(f"operator lane {lane}: waiting in the GPU pool's queue for {operator_class(lane)} "
                  f"(behind all of Orion's own work; up to {queue_wait_sec / 3600:.1f} h)", file=sys.stderr, flush=True)
            ready.wait()
    except BaseException:
        # Ctrl+C while queued: cancel the wait so gpu_lease withdraws the queued hold, then stop.
        task = box.get("task")
        if task is not None:
            loop.call_soon_threadsafe(task.cancel)
        thread.join(timeout=15.0)
        if not thread.is_alive():
            loop.close()
        raise
    if "lane" not in box:
        thread.join()
        loop.close()
        raise box.get("error") or LaneUnavailable(f"{lane}: no seat")
    handle: OperatorLane = box["lane"]
    try:
        yield handle
    except LaneRecalled as exc:
        box["raise_recalled"] = str(exc)
        raise
    except BaseException as exc:
        # The eval failed in this thread: upstream_error, like the async form; a Ctrl+C is cancelled.
        if handle.lease.release_outcome is None:
            interrupted = isinstance(exc, (KeyboardInterrupt, asyncio.CancelledError))
            handle.lease.release_outcome = "cancelled" if interrupted else "upstream_error"
            handle.lease.release_detail = f"{type(exc).__name__}: {exc}"[:2000]
        raise
    finally:
        loop.call_soon_threadsafe(box["stop"].set)
        thread.join()
        loop.close()
        if "error" in box and box["error"] is not None and not isinstance(box["error"], LaneRecalled):
            # The release itself failed; the eval's own outcome stands, but say so.
            import logging

            logging.getLogger(__name__).warning("operator_lane_release_failed lane=%s lease=%s err=%r",
                                                lane, handle.lease_id, box["error"])


class OperatorLanes:
    """Several lanes for one run (``with OperatorLanes(holder=...) as lanes: lanes.get("agent")``).
    Each lane's hold is taken on its first use and kept for the run: one hold per run per lane. A lane
    the run never uses is never asked for (chat's card waits until Juniper lends it, so an eval that
    does not need it must not block on it). Every hold is released when the block ends."""

    def __init__(self, *, holder: str, **lane_kw: Any):
        self.holder, self.lane_kw = holder, lane_kw
        self._stack = contextlib.ExitStack()
        self._lanes: dict[str, OperatorLane] = {}

    def __enter__(self) -> "OperatorLanes":
        self._stack.__enter__()
        return self

    def __exit__(self, *exc: Any) -> Any:
        return self._stack.__exit__(*exc)

    def get(self, lane: str) -> OperatorLane:
        if lane not in self._lanes:
            self._lanes[lane] = self._stack.enter_context(
                operator_lane_sync(lane, holder=self.holder, **self.lane_kw))
        return self._lanes[lane]

    def summary(self) -> list[dict[str, Any]]:
        return [h.summary() for h in self._lanes.values()]


def _cli_chat(args: Any) -> int:
    import json
    import sys

    body = json.load(sys.stdin)
    try:
        with operator_lane_sync(args.lane, holder=args.holder, queue_wait_sec=args.queue_wait_sec) as lane:
            r = lane.post_raw(args.path, body, args.timeout_sec)
            sys.stdout.write(r.text)
            sys.stdout.flush()
            print(f"lease {lane.lease_id} ({lane.route}) http {r.status_code}", file=sys.stderr)
            return 0 if r.status_code == 200 else 1
    except LaneRecalled as exc:
        print(f"RECALLED: {exc}", file=sys.stderr)
        return EXIT_RECALLED
    except LaneUnavailable as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return EXIT_UNAVAILABLE
    except LaneCallError as exc:
        print(f"CALL FAILED: {exc}", file=sys.stderr)
        return 1


def _stop(proc: Any, grace_sec: float = 30.0) -> None:
    import signal
    import subprocess

    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=grace_sec)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _cli_hold(args: Any, poll_sec: float = 1.0) -> int:
    """Hold an operator seat while a command runs. A recall stops the command (SIGTERM, then SIGKILL
    after 30 s) and exits 3; so does Ctrl+C (the command is stopped before the hold is released). For
    work that uses a card without calling a model server (a throwaway test container on that card).
    Exit: the command's own status (128+N if a signal N ended it), 2 no seat, 3 recalled. A command that
    itself exits 2 or 3 reads the same; the RECALLED/REFUSED line on stderr tells them apart."""
    import subprocess
    import sys
    import time

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("hold: give the command after --", file=sys.stderr)
        return 2
    try:
        with operator_lane_sync(args.lane, holder=args.holder, queue_wait_sec=args.queue_wait_sec) as lane:
            print(f"holding {lane.route} lease {lane.lease_id} on {lane.role} while: {' '.join(cmd)}",
                  file=sys.stderr, flush=True)
            proc = subprocess.Popen(cmd)
            try:
                while proc.poll() is None:
                    lane.check()
                    time.sleep(poll_sec)
            except BaseException:
                _stop(proc)   # recall, Ctrl+C or any error: the command never outlives the hold
                raise
            rc = int(proc.returncode)
            return 128 - rc if rc < 0 else rc
    except LaneRecalled as exc:
        print(f"RECALLED: {exc}; the command was stopped", file=sys.stderr)
        return EXIT_RECALLED
    except LaneUnavailable as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return EXIT_UNAVAILABLE


def main(argv: Optional[list[str]] = None) -> int:
    """``python -m orion.evals.leased_llm chat|hold``: the helper for shell scripts.

    chat: read one request body (JSON) on stdin, send it through the gateway under an operator hold,
          print the reply body on stdout. Exit 0 ok, 1 call failed, 2 no seat, 3 recalled.
    hold: hold an operator seat while ``-- <command>`` runs; a recall stops the command, exit 3.
    Needs ORION_BUS_URL (the pool) and, for chat, the gateway (ORION_LLM_GATEWAY_URL, default
    http://127.0.0.1:8210)."""
    import argparse

    parser = argparse.ArgumentParser(prog="python -m orion.evals.leased_llm", description=main.__doc__)
    sub = parser.add_subparsers(dest="verb", required=True)
    for name in ("chat", "hold"):
        p = sub.add_parser(name)
        p.add_argument("--lane", required=True, choices=sorted(OPERATOR_LANES))
        p.add_argument("--holder", required=True, help="operator:<script-name>")
        p.add_argument("--queue-wait-sec", type=float, default=DEFAULT_QUEUE_WAIT_SEC)
        if name == "chat":
            p.add_argument("--path", default="/v1/chat/completions", choices=sorted(INFERENCE_PATHS))
            p.add_argument("--timeout-sec", type=float, default=DEFAULT_CALL_TIMEOUT_SEC)
        else:
            p.add_argument("cmd", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    return _cli_chat(args) if args.verb == "chat" else _cli_hold(args)


__all__ = ["CALLER_HEADER", "DEFAULT_GATEWAY_URL", "EXIT_RECALLED", "EXIT_UNAVAILABLE", "INFERENCE_PATHS", "LaneCallError",
           "LaneClient", "LaneRecalled", "LaneUnavailable", "OPERATOR_HOLDER_HEADER", "OPERATOR_LANES", "OPERATOR_PRIORITY", "OperatorLane",
           "OperatorLanes", "WORKER_READ_GET_PATHS", "WORKER_READ_POST_PATHS", "caller_name_from_holder", "gateway_call", "gateway_url",
           "operator_class", "operator_lane", "operator_lane_sync"]


if __name__ == "__main__":
    raise SystemExit(main())
