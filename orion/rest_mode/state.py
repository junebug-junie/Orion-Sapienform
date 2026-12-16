"""Rest mode rules. Pure: no I/O, no clock of its own.

The rule that keeps this safe: unknown means awake. A missing key, an unreadable key or an unknown host never hides an
alarm. A rest also ends by itself: when the host's heartbeats come back, when it never stopped sending them, or when a
wake has taken too long.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Iterable, Mapping, Optional, get_args

from orion.schemas.rest_mode import (
    MAX_REST_TRANSITIONS,
    HostRestStatus,
    HostRestV1,
    RestableHost,
    RestModeStateV1,
    RestTransitionV1,
)

RESTABLE_HOSTS: tuple[str, ...] = get_args(RestableHost)

# The host that serves every chat, fast and metacog lane (config/gpu_pool.yaml; pinned by
# orion/rest_mode/tests/test_rest_mode_state.py). While it rests there is no model to answer, so a failed turn or a
# timed-out model call says nothing new. hecate serves only agent-deep: its rest excuses no chat failure.
LLM_HOST = "circe"
# Where the AI Town stack runs (mesh-utilities/common/include_services_circe.txt).
AITOWN_HOST = "circe"

# Heartbeat ``node`` values that are not a host name. orion-llamacpp-host hard-codes "llamacpp-node"
# (services/orion-llamacpp-host/app/main.py) and runs on circe only (live equilibrium:state, 2026-12-15).
NODE_HOST_ALIASES: dict[str, str] = {"llamacpp-node": "circe"}

# RPC channels and hop labels whose answer needs a model on LLM_HOST, as prefixes. Anything not listed still alarms.
LLM_HOP_PREFIXES: tuple[str, ...] = (
    "orion:exec:request:LLMGatewayService", "orion:cortex:", "orion:thought:request", "orion:gpu_pool:lease:request",
    "orion:curiosity:turn:request", "orion:curiosity:replica:", "orion:reading:turn:request",
    "orion:reverie:visual:step:request", "orion:dream:carry:step:request", "orion:substrate:finalize_appraisal:request",
    "gpu_pool:", "fcc:", "governor:", "http:mind:",
)

QUIET_AFTER = timedelta(seconds=120)  # no heartbeat this long (producers beat every 10-30 s): the host has stopped
NEVER_QUIET_AFTER = timedelta(minutes=30)  # marked resting, still beating: nobody shut it down
WAKE_GRACE = timedelta(minutes=20)  # a wake with no heartbeat by then has failed, and the alarms come back
SETTLE = timedelta(minutes=10)  # after the first heartbeat back, the host's other services get this long to start


def host_of(node: Optional[str]) -> Optional[str]:
    """The restable host behind a heartbeat's node name ("circe", "circe.tail348bbe.ts.net", an alias), or None."""
    key = (node or "").strip().lower()
    key = NODE_HOST_ALIASES.get(key, key.split(".", 1)[0])
    return key if key in RESTABLE_HOSTS else None


def needs_llm_host(channel: Optional[str]) -> bool:
    return str(channel or "").startswith(LLM_HOP_PREFIXES)


def status_of(state: Optional[RestModeStateV1], host: str) -> HostRestStatus:
    entry = state.hosts.get(host) if state is not None else None
    return entry.status if entry is not None else "awake"


def resting_hosts(state: Optional[RestModeStateV1], now: datetime) -> frozenset[str]:
    """Hosts whose silence is planned right now: resting, waking inside WAKE_GRACE, or awake again for less than
    SETTLE (its services are still starting)."""
    if state is None:
        return frozenset()
    out = set()
    for host, e in state.hosts.items():
        age = now - e.since
        if (
            e.status == "resting"
            or (e.status == "waking" and age < WAKE_GRACE)
            or (e.status == "awake" and e.by == "heartbeat" and e.quiet_at is not None and age < SETTLE)
        ):
            out.add(host)
    return frozenset(out)


def set_status(
    state: RestModeStateV1, host: str, to: HostRestStatus, *, now: datetime, by: str, reason: str = "",
    quiet_at: Optional[datetime] = None, correlation_id: Optional[str] = None,
) -> RestModeStateV1:
    """The state after one change. The same status again changes nothing (a double click is not a second rest)."""
    if host not in RESTABLE_HOSTS:
        raise ValueError(f"{host!r} cannot rest (one of {', '.join(RESTABLE_HOSTS)})")
    before = status_of(state, host)
    if before == to:
        return state
    entry = HostRestV1(status=to, since=now, by=by, reason=reason[:300], quiet_at=quiet_at)
    step = RestTransitionV1(host=host, from_status=before, to_status=to, at=now, by=by, reason=reason[:300],
                            correlation_id=correlation_id)
    return state.model_copy(update={
        "hosts": {**state.hosts, host: entry},
        "transitions": [*state.transitions, step][-MAX_REST_TRANSITIONS:],
        "updated_at": now,
    })


def observe_heartbeats(
    state: RestModeStateV1, last_heard: Mapping[str, datetime], *, now: datetime
) -> RestModeStateV1:
    """Fold each host's newest heartbeat into its rest, so the record cannot keep saying "resting" about a host that
    is up. Returns the same object when nothing changed."""
    for host, e in list(state.hosts.items()):
        if e.status == "awake":
            continue
        heard = last_heard.get(host)
        if e.quiet_at is None:
            # A wake keeps the rest's quiet_at (request_wake). None here: the host was never seen to stop.
            if now - max(heard or e.since, e.since) >= QUIET_AFTER:
                entry = e.model_copy(update={"quiet_at": now})
                state = state.model_copy(update={"hosts": {**state.hosts, host: entry}, "updated_at": now})
            elif e.status == "waking" and heard is not None and heard > e.since:
                state = set_status(state, host, "awake", now=now, by="heartbeat", reason="it had not shut down")
            elif e.status == "resting" and now - e.since >= NEVER_QUIET_AFTER:
                state = set_status(state, host, "awake", now=now, by="heartbeat",
                                   reason="marked resting but never shut down")
            continue
        if heard is not None and heard > e.quiet_at:
            state = set_status(state, host, "awake", now=now, by="heartbeat", reason="its heartbeats came back",
                               quiet_at=e.quiet_at)
        elif e.status == "waking" and now - e.since >= WAKE_GRACE:
            state = set_status(state, host, "awake", now=now, by="timeout",
                               reason="asked to wake, no heartbeat within 20 min")
    return state


def request_wake(state: RestModeStateV1, host: str, *, now: datetime, by: str, reason: str = "",
                 correlation_id: Optional[str] = None) -> RestModeStateV1:
    """Juniper asked for the host. Only a resting host can start waking."""
    if status_of(state, host) != "resting":
        return state
    return set_status(state, host, "waking", now=now, by=by, reason=reason, quiet_at=state.hosts[host].quiet_at,
                      correlation_id=correlation_id)


def rest_windows(state: Optional[RestModeStateV1], host: str) -> list[tuple[datetime, Optional[datetime]]]:
    """(start, end) of each kept rest, from asked-to-rest to awake. End None: still going."""
    out: list[tuple[datetime, Optional[datetime]]] = []
    began: Optional[datetime] = None
    for t in state.transitions if state is not None else ():
        if t.host != host:
            continue
        if t.to_status == "awake":
            # A dropped oldest transition leaves an end with no start. When it began is unknown, and unknown means
            # awake: that rest excuses nothing.
            if began is not None:
                out.append((began, t.at))
            began = None
        elif began is None:
            began = t.at
    if began is not None:
        out.append((began, None))
    return out


def rested_during(state: Optional[RestModeStateV1], host: str, start: datetime, end: datetime) -> bool:
    """Was the host resting (or waking) at any time in [start, end]?"""
    return any(b <= end and (e is None or e >= start) for b, e in rest_windows(state, host))


def rest_share(state: Optional[RestModeStateV1], host: str, start: datetime, end: datetime) -> float:
    """How much of [start, end] the host rested, 0 to 1. A single moment is 1 inside a rest, else 0."""
    if end <= start:
        return float(rested_during(state, host, end, end))
    rested = sum((max(min(e or end, end) - max(b, start), timedelta(0)) for b, e in rest_windows(state, host)),
                 timedelta(0))
    return rested / (end - start)


def changed_during(state: Optional[RestModeStateV1], start: datetime, end: datetime) -> bool:
    """Did any host go to rest or wake in [start, end]? Counted from NEVER_QUIET_AFTER before the start: a host marked
    as resting may shut down that much later."""
    return state is not None and any(start - NEVER_QUIET_AFTER <= t.at <= end for t in state.transitions)


def newest_heartbeats(rows: Iterable[tuple[Optional[str], Optional[datetime]]]) -> dict[str, datetime]:
    """(node, last_seen) pairs -> the newest heartbeat per restable host."""
    out: dict[str, datetime] = {}
    for node, seen in rows:
        host = host_of(node)
        if host is not None and seen is not None and (host not in out or seen > out[host]):
            out[host] = seen
    return out
