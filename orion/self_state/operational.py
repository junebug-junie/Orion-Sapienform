"""Orion's live operational self-state: build it from stored rows, read it, print it (Patch 6).

Spec: docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md, part 8.

* ``build_state`` is pure: rows in, ``OperationalSelfStateV1`` out. orion-durable-runs
  (``app/operational_self.py``) reads the rows and writes the Redis key; losing the key loses nothing.
* ``read_operational_payload`` is the reader's side: one short, cached Redis GET.
* ``operational_lines`` prints it. The age is judged when it is printed, so an old snapshot is said to be
  old. A source that is missing or old prints one "Not known: ..." line about the record, never a claim
  that things are fine, and never silence.

It never touches ``self:definition``: that is what Orion wrote, this is what code measured.
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Optional, Sequence, Union

from orion.schemas.operational_self import (
    OperationalCarLinkV1, OperationalFacultyV1, OperationalHostV1, OperationalRouteV1, OperationalSelfStateV1,
    OperationalSourceV1, OperationalTransitionV1,
)
from orion.self_monitor.cue import NOTABLE, plain_name, ranked_notable, sentence
from orion.self_monitor.view import DEFAULT_MAX_AGE_SEC, parse_state

logger = logging.getLogger("orion.self_state.operational")

OPERATIONAL_SELF_REDIS_KEY = "orion:self:operational:latest"
OPERATIONAL_SELF_CTX_KEY = "orion_operational_self"
# A snapshot older than this is not shown as current: three missed hourly self-monitor evaluations.
MAX_AGE_SEC = DEFAULT_MAX_AGE_SEC
# The key outlives MAX_AGE_SEC on purpose. With the same limit, an old record would already be gone and
# read as "absent", and nothing could say since when.
KEY_TTL_SEC = 24 * 3600
TRANSITION_WINDOW = timedelta(hours=24)
MAX_TRANSITIONS = 48
HOST_WINDOW = timedelta(days=7)      # a machine with no reading in this long is not listed
HOST_SILENT_SEC = 900.0
# Machines, models and the change list describe this moment, so they are old much sooner. The chronicle
# reads 5 minutes behind on a 2-minute tick and the snapshot is rebuilt every 10, so 30 means it stopped.
LIVE_MAX_AGE_SEC = 1800.0
TRANSITION_KINDS: Mapping[str, str] = {
    "faculty_status_changed": "faculty", "rest_transition": "host", "embodied_body_event": "car"}
CAR_LINK_KINDS = ("link_lost", "link_restored", "fault")

SHOWN_FACULTIES = 3
SHOWN_TRANSITIONS = 3
SHOWN_ROUTES = ("chat", "agent", "quick", "metacog")

Rows = Union[Sequence[Mapping[str, Any]], Exception]
_SHARD = re.compile(r"(?:-\d{5}-of-\d{5})?\.gguf$", re.IGNORECASE)


def _utc(value: Any) -> Optional[datetime]:
    if isinstance(value, str) and value.strip():
        try:
            value = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)


def _unknown(reason: str, as_of: Optional[datetime] = None) -> OperationalSourceV1:
    return OperationalSourceV1(known=False, reason=reason, as_of=as_of)


def _fresh(as_of: datetime) -> OperationalSourceV1:
    return OperationalSourceV1(known=True, reason="fresh", as_of=as_of)


def _transition(row: Mapping[str, Any]) -> Optional[OperationalTransitionV1]:
    kind = TRANSITION_KINDS.get(str(row.get("source_kind") or ""))
    at, ref = _utc(row.get("occurred_at")), str(row.get("event_id") or "")
    payload = row.get("payload_json")
    payload = payload if isinstance(payload, Mapping) else {}
    label = str(row.get("label") or "")
    if kind is None or at is None or not ref:
        return None
    if kind == "faculty":
        if payload.get("keepalive") or not payload.get("faculty") or not payload.get("to"):
            return None   # a keepalive says "still so", not "changed"
        subject, frm, to = str(payload["faculty"]), payload.get("from"), str(payload["to"])
    elif kind == "host":
        if not payload.get("host") or not payload.get("to"):
            return None
        subject, frm, to = str(payload["host"]), payload.get("from"), str(payload["to"])
    else:
        if payload.get("kind") not in CAR_LINK_KINDS:
            return None   # an RC takeover is an act, not a change in what Orion is made of
        subject, frm, to = "car", payload.get("from_value"), str(payload["kind"])
    return OperationalTransitionV1(at=at, kind=kind, subject=subject, from_status=str(frm) if frm else None,
                                   to_status=to, label=label, evidence_ref=ref)


def _capabilities(rows: Rows, flips: Mapping[str, int], now: datetime,
                  ) -> tuple[OperationalSourceV1, list[OperationalFacultyV1]]:
    if isinstance(rows, Exception):
        return _unknown("read_failed"), []
    if not rows:
        return _unknown("absent"), []
    as_of = _utc(rows[0].get("computed_at"))
    state = parse_state(rows[0].get("state_json"))
    if state is None or as_of is None:
        return _unknown("unparseable", as_of), []
    if (now - as_of).total_seconds() > MAX_AGE_SEC:
        return _unknown("stale", as_of), []
    return _fresh(as_of), [
        OperationalFacultyV1(faculty=r.faculty, name=plain_name(r.faculty), status=r.status, since=_utc(r.status_since),
                             sentence=sentence(r), flips_24h=flips.get(r.faculty, 0))
        for r in ranked_notable(state.faculties)]


def _hosts(rows: Rows, rest_rows: Rows, rest_current: bool, now: datetime) -> tuple[OperationalSourceV1, list[OperationalHostV1]]:
    if isinstance(rows, Exception):
        return _unknown("read_failed"), []
    seen = {str(r["node"]): at for r in rows if r.get("node") and (at := _utc(r.get("last_seen")))}
    if not seen:
        return _unknown("absent"), []
    newest = max(seen.values())
    if (now - newest).total_seconds() > HOST_SILENT_SEC:
        # Every machine quiet at once is the readings that stopped, not all the machines.
        return _unknown("stale", newest), []
    resting = set()
    if not isinstance(rest_rows, Exception):
        latest: dict[str, tuple[datetime, str]] = {}
        for r in rest_rows:
            t = _transition({**r, "source_kind": "rest_transition"})
            if t is not None and (t.subject not in latest or t.at > latest[t.subject][0]):
                latest[t.subject] = (t.at, t.to_status)
        resting = {h for h, (_, to) in latest.items() if to == "resting"}

    def status(host: str, at: datetime) -> str:
        if (now - at).total_seconds() <= HOST_SILENT_SEC:
            return "up"
        if host in resting:
            return "resting"
        return "silent" if rest_current and not isinstance(rest_rows, Exception) else "quiet"

    return _fresh(newest), [OperationalHostV1(host=h, status=status(h, at), last_seen=at)
                            for h, at in sorted(seen.items())]


def model_name(raw: Any) -> Optional[str]:
    """A model path or file as its plain name: no folder, no ``.gguf``, no shard number."""
    name = str(raw or "").rstrip("/").rsplit("/", 1)[-1]
    return _SHARD.sub("", name) or None


def _models(pool_state: Union[Mapping[str, Any], None, Exception], now: datetime,
            ) -> tuple[OperationalSourceV1, list[OperationalRouteV1]]:
    from orion.gpu_pool.route_view import build_route_view

    if pool_state is None or isinstance(pool_state, Exception):
        return _unknown("read_failed"), []
    try:
        view = build_route_view(pool_state)
    except Exception:  # noqa: BLE001 - a shape this code does not know is not a healthy pool
        logger.warning("operational_self_pool_state_unparseable", exc_info=True)
        return _unknown("unparseable"), []
    routes = [OperationalRouteV1(route=str(r["id"]), status=str(r.get("status") or "unknown"), model=model_name(r.get("model")))
              for r in view["routes"]]
    known = any(r.status != "unknown" for r in routes)
    return (_fresh(now), routes) if known else (_unknown("absent"), [])


def _car_link(rows: Rows) -> tuple[OperationalSourceV1, Optional[OperationalCarLinkV1]]:
    if isinstance(rows, Exception):
        return _unknown("read_failed"), None
    if not rows:
        return _unknown("absent"), None
    row, at = rows[0], _utc(rows[0].get("observed_at"))
    if at is None or row.get("kind") not in CAR_LINK_KINDS or not row.get("event_id"):
        return _unknown("unparseable", at), None
    # The Temporal Self copy's id, so the ref opens in the same place as every transition's.
    return _fresh(at), OperationalCarLinkV1(kind=row["kind"], at=at,
                                            evidence_ref=f"embodied_body_event:{row['event_id']}")


def _change_list(transition_rows: Rows, watermark_rows: Rows, now: datetime) -> OperationalSourceV1:
    """Whether "nothing changed" can be believed. Machine and car rows arrive only while the Temporal Self
    fold runs, so its watermark is the newest moment this list can speak for."""
    if isinstance(transition_rows, Exception) or isinstance(watermark_rows, Exception):
        return _unknown("read_failed")
    read_to = _utc(watermark_rows[0].get("watermark")) if watermark_rows else None
    if read_to is None:
        return _unknown("absent")
    return _fresh(read_to) if (now - read_to).total_seconds() <= LIVE_MAX_AGE_SEC else _unknown("stale", read_to)


def build_state(*, now: datetime, monitor_rows: Rows, transition_rows: Rows, watermark_rows: Rows, host_rows: Rows,
                rest_rows: Rows, car_link_rows: Rows, pool_state: Union[Mapping[str, Any], None, Exception],
                ) -> OperationalSelfStateV1:
    """Rows -> snapshot. An input that is an exception is a source that could not be read."""
    now = _utc(now)
    transitions_source = _change_list(transition_rows, watermark_rows, now)
    changes: list[OperationalTransitionV1] = []
    if not isinstance(transition_rows, Exception):
        changes = sorted((t for t in map(_transition, transition_rows)
                          if t is not None and now - TRANSITION_WINDOW < t.at <= now),
                         key=lambda t: (t.at, t.evidence_ref), reverse=True)
    kept = changes[:MAX_TRANSITIONS]
    flips = Counter(t.subject for t in changes if t.kind == "faculty")
    capabilities, notable = _capabilities(monitor_rows, flips, now)
    hosts_source, hosts = _hosts(host_rows, rest_rows, transitions_source.known, now)
    models_source, routes = _models(pool_state, now)
    car_link_source, car_link = _car_link(car_link_rows)
    return OperationalSelfStateV1(
        computed_at=now, capabilities=capabilities, notable=notable, hosts_source=hosts_source, hosts=hosts,
        models_source=models_source, routes=routes, car_link_source=car_link_source, car_link=car_link,
        transitions_source=transitions_source, recent_transitions=kept,
        transitions_dropped=len(changes) - len(kept), oldest_kept_at=kept[-1].at if len(changes) > len(kept) else None)


def disabled_state(now: datetime) -> OperationalSelfStateV1:
    off = _unknown("absent")
    return OperationalSelfStateV1(computed_at=now, enabled=False, capabilities=off, hosts_source=off,
                                  models_source=off, car_link_source=off, transitions_source=off)


# --- the reader's side ------------------------------------------------------------------------------

_CACHE_SEC = 30.0
_TIMEOUT_SEC = 0.5
_lock = threading.Lock()
_cache: Optional[tuple[float, Optional[dict[str, Any]]]] = None


def _payload(raw: Any) -> Optional[dict[str, Any]]:
    if raw is None:
        return {"state": None, "reason": "absent"}
    try:
        state = OperationalSelfStateV1.model_validate_json(raw)
    except Exception:  # noqa: BLE001 - a snapshot this code cannot read is unknown, never healthy
        logger.warning("operational_self_unparseable", exc_info=True)
        return {"state": None, "reason": "unparseable"}
    return {"state": state.model_dump(mode="json"), "reason": "fresh"} if state.enabled else None


def _fetch_raw() -> Any:
    """Seam for tests. Raises on a read error."""
    import redis

    url = os.getenv("ORION_BUS_URL", "").strip()
    if not url:
        raise RuntimeError("ORION_BUS_URL is not set")
    client = redis.Redis.from_url(url, socket_timeout=_TIMEOUT_SEC, socket_connect_timeout=_TIMEOUT_SEC)
    try:
        return client.get(OPERATIONAL_SELF_REDIS_KEY)
    finally:
        client.close()


def read_operational_payload() -> Optional[dict[str, Any]]:
    """``{"state": <snapshot>|None, "reason": ...}`` for ctx; None when the switch is off, so the turn holds
    no key at all. Never raises. Cached for 30 s; a failed read keeps the last snapshot this process got,
    whose own time still says how old it is. The read blocks like the reader's SQL beside it, but a turn
    reaches this process over the same Redis, so one that is down brings no turn to hold up."""
    global _cache
    with _lock:
        cached = _cache
    if cached is not None and time.monotonic() - cached[0] <= _CACHE_SEC:
        return cached[1]
    try:
        payload = _payload(_fetch_raw())
    except Exception as exc:  # noqa: BLE001 - an unread record is "not known"
        logger.warning("operational_self_read_failed err=%s", type(exc).__name__)
        kept = cached is not None and (cached[1] is None or cached[1]["state"])
        payload = cached[1] if kept else {"state": None, "reason": "read_failed"}
    with _lock:
        _cache = (time.monotonic(), payload)
    return payload


def reset_operational_cache_for_tests() -> None:
    global _cache
    with _lock:
        _cache = None


# --- printing -----------------------------------------------------------------------------------------

_WHY = {"absent": "does not exist", "stale": "is too old", "unparseable": "could not be understood",
        "read_failed": "could not be read"}


def _clock(at: datetime, now: datetime) -> str:
    at = _utc(at)
    return at.strftime("%H:%M UTC" if at.date() == _utc(now).date() else "%Y-%m-%d %H:%M UTC")


def _age(at: datetime, now: datetime) -> str:
    minutes = max(0, round((_utc(now) - _utc(at)).total_seconds() / 60))
    return f"{minutes} min" if minutes < 90 else f"{round(minutes / 60)} h" if minutes < 48 * 60 else f"{round(minutes / 1440)} days"


def _not_known(what: str, reason: str, as_of: Optional[datetime], now: datetime) -> str:
    if reason == "stale" and as_of is not None:
        return f"Not known: {what} is {_age(as_of, now)} old (stale), last written {_clock(as_of, now)}."
    seen = f", last written {_clock(as_of, now)}" if as_of is not None else ""
    return f"Not known: {what} {_WHY.get(reason, 'is missing')} ({reason}){seen}."


def _why_old(source: OperationalSourceV1, limit: float, now: datetime) -> Optional[str]:
    """None while the section may be read as current, else why not: judged now, not when it was built."""
    if not source.known:
        return source.reason
    return "stale" if source.as_of is None or (now - source.as_of).total_seconds() > limit else None


def _join(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _changed(t: OperationalTransitionV1, now: datetime) -> str:
    when = _clock(t.at, now)
    if t.kind == "faculty":
        frm = f"from {t.from_status} to" if t.from_status else "to"
        return f"my {plain_name(t.subject)} went {frm} {t.to_status} ({when})"
    return f"{t.label or f'{t.subject} {t.to_status}'} ({when})"


def _worth_showing(t: OperationalTransitionV1) -> bool:
    """A machine, the car, or a faculty that went bad or came back. Most faculty rows only say that a week
    held too few tries to judge (58 of 84 real changes in 14 days, 2026-12-23); those are counted."""
    return t.kind != "faculty" or t.to_status in NOTABLE or t.from_status in NOTABLE


def operational_lines(payload: Any, *, now: Optional[datetime] = None, track_record: bool = True) -> list[str]:
    """The snapshot as ``[heading, "- ...", ...]``; ``[]`` when there is no payload or the switch is off.

    ``track_record=False``: leave out the failing faculties, for a prompt that already prints them (the
    stance prompt's MY TRACK RECORD). Whether that record is known is still said."""
    if not isinstance(payload, Mapping):
        return []
    now = _utc(now) or datetime.now(timezone.utc)
    record = "my live self-state record"
    try:
        state = OperationalSelfStateV1.model_validate(payload["state"]) if payload.get("state") else None
        reason = str(payload.get("reason") or "absent")
    except Exception:  # noqa: BLE001
        state, reason = None, "unparseable"
    if state is not None and not state.enabled:
        return []
    heading = "HOW I AM RUNNING"
    if state is None:
        return [heading, f"- {_not_known(record, reason, None, now)}"]
    if (now - state.computed_at).total_seconds() > MAX_AGE_SEC:
        return [heading, f"- {_not_known(record, 'stale', state.computed_at, now)}"]

    out, unknown = [], []
    caps = state.capabilities
    if why := _why_old(caps, MAX_AGE_SEC, now):
        unknown.append(_not_known("my self-monitor record", why, caps.as_of, now))
    elif track_record:
        said = [f.sentence for f in state.notable if f.sentence][:SHOWN_FACULTIES]
        n = len(state.notable)
        if said:
            lead = "Failing or off in my track record" + (f" ({n} in all, the clearest first)" if n > len(said) else "")
            out.append(f"{lead}: {' '.join(said)}")
        elif not n:
            out.append(f"Nothing in my track record is marked failing or off (checked {_clock(caps.as_of, now)}).")
        else:
            out.append(f"{n} in my track record still marked failing or off, but this week's numbers no longer show it.")
    if why := _why_old(state.transitions_source, LIVE_MAX_AGE_SEC, now):
        unknown.append(_not_known("my list of recent changes", why, state.transitions_source.as_of, now))
    elif not state.recent_transitions:
        out.append("No changes were recorded in the last 24 hours.")
    if state.recent_transitions:   # stored rows stay true when the list may be missing newer ones
        big = [t for t in state.recent_transitions if _worth_showing(t)]
        shown = [_changed(t, now) for t in big[:SHOWN_TRANSITIONS]]
        rest = len(state.recent_transitions) - len(shown) + state.transitions_dropped
        more = f"{rest} other small status change{'' if rest == 1 else 's'}" if (
            len(big) <= len(shown) and not state.transitions_dropped) else f"{rest} more"
        text = "; ".join(shown + ([more] if rest else []))
        if state.transitions_dropped and state.oldest_kept_at:
            text += f" ({state.transitions_dropped} not kept, from before {_clock(state.oldest_kept_at, now)})"
        out.append(f"Changed in the last 24 hours: {text}.")
    if why := _why_old(state.hosts_source, LIVE_MAX_AGE_SEC, now):
        unknown.append(_not_known("the newest reading I have from my machines", why, state.hosts_source.as_of, now))
    else:
        parts = [f"{_join(names)} {word}" for status, word in (("up", "up"), ("resting", "resting"))
                 if (names := [h.host for h in state.hosts if h.status == status])]
        parts += [f"{h.host} silent since {_clock(h.last_seen, now)}" for h in state.hosts if h.status == "silent"]
        parts += [f"{h.host} not reporting since {_clock(h.last_seen, now)}, and whether it is resting is not known"
                  for h in state.hosts if h.status == "quiet"]
        out.append(f"My machines: {'; '.join(parts)}.")
    if why := _why_old(state.models_source, LIVE_MAX_AGE_SEC, now):
        unknown.append(_not_known("the list of models serving me", why, state.models_source.as_of, now))
    else:
        by_model: dict[str, list[str]] = {}
        for r in state.routes:
            if r.route in SHOWN_ROUTES:
                on = f"on {r.model}" if r.status == "up" and r.model else (
                    "up, model not reported" if r.status == "up" else
                    "not known" if r.status == "unknown" else r.status.replace("_", " "))
                by_model.setdefault(on, []).append(r.route)
        if by_model:
            out.append(f"Models serving me: {'; '.join(f'{_join(v)} {k}' for k, v in by_model.items())}.")
    if state.car_link is not None:
        said = {"link_lost": "lost", "link_restored": "restored", "fault": "faulted"}[state.car_link.kind]
        out.append(f"My car's motor link: {said} {_clock(state.car_link.at, now)}, by its last record.")
    else:
        unknown.append(_not_known("a record of my car's motor link", state.car_link_source.reason,
                                  state.car_link_source.as_of, now))
    head = f"{heading} (measured by code at {_clock(state.computed_at, now)}, not my own words)"
    return [head, *(f"- {line}" for line in out + unknown)]


def operational_provenance(payload: Any) -> dict[str, Any]:
    """Which snapshot a turn was given: its time, or why there was none."""
    if not isinstance(payload, Mapping):
        return {"reason": "not_read"}
    state = payload.get("state")
    return {"reason": payload.get("reason"), **({"computed_at": state.get("computed_at")} if isinstance(state, Mapping) else {})}


__all__ = [
    "CAR_LINK_KINDS", "HOST_WINDOW", "KEY_TTL_SEC", "LIVE_MAX_AGE_SEC", "MAX_AGE_SEC", "MAX_TRANSITIONS", "OPERATIONAL_SELF_CTX_KEY",
    "OPERATIONAL_SELF_REDIS_KEY", "TRANSITION_KINDS", "TRANSITION_WINDOW", "build_state", "disabled_state", "model_name",
    "operational_lines", "operational_provenance", "read_operational_payload", "reset_operational_cache_for_tests",
]
