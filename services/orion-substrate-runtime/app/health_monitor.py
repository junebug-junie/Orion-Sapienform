from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4
from zoneinfo import ZoneInfo

import requests

from orion.core.bus.resilience import subscription_health
from orion.notify.client import NotifyClient
from orion.substrate.biometrics_loop.constants import ACTIVE_NODE_PRESSURE_PROJECTION_ID

from app.grammar_truth import build_substrate_grammar_truth
from app.settings import Settings
from app.store import BiometricsSubstrateStore

logger = logging.getLogger("orion.substrate.runtime.health")

_SOURCE_SERVICE = "orion-substrate-runtime"
Severity = Literal["info", "error", "critical"]

# Juniper's operating timezone. Storage and the /grammar/truth API stay UTC
# (the source of truth); only this human-facing alert message is localized,
# so an operator reading it doesn't have to mentally convert from UTC.
_REPORT_TZ = ZoneInfo("America/Denver")


def _format_local(iso_timestamp: str | None) -> str | None:
    if not iso_timestamp:
        return None
    try:
        dt = datetime.fromisoformat(iso_timestamp)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(_REPORT_TZ).strftime("%Y-%m-%d %H:%M %Z")


def _annotate_reason(reason: str, cursor_by_name: dict[str, dict]) -> str:
    if not reason.startswith("cursor_lag:"):
        return reason
    cursor_name = reason.split(":", 1)[1]
    last_at = cursor_by_name.get(cursor_name, {}).get("last_event_created_at")
    local = _format_local(last_at)
    if not local:
        return reason
    return f"{reason} (last event {local})"


@dataclass(frozen=True)
class HealthCheck:
    key: str
    healthy: bool
    severity: Severity
    message: str = ""
    # Stored with the card, so an outage can be queried afterwards.
    details: dict[str, object] = field(default_factory=dict)


def _check(
    key: str,
    *,
    healthy: bool,
    severity: Severity,
    message_if_unhealthy: str,
    details: dict[str, object] | None = None,
) -> HealthCheck:
    return HealthCheck(
        key=key,
        healthy=healthy,
        severity=severity,
        message=message_if_unhealthy if not healthy else "",
        details=details or {},
    )


GraphLoopStatus = Callable[[], dict[str, dict]]


def _stall_hint(loop: dict) -> str:
    """Where to look. On 2026-12-24 the card told Juniper to look for hung ticks
    while the real cause was a graph load that failed every time (issue #5919)."""
    if loop.get("graph_read_error"):
        last_good = _format_local(loop.get("graph_last_good_read_at")) or "none since this process started"
        hint = (
            f"It cannot load the substrate graph: {loop['graph_read_error']}. Last good load: {last_good}. "
            "Look for falkor_substrate_hydrate_failed in its log."
        )
        return f"{hint} Look for *_tick_timed_out too." if loop["stuck_threads"] else hint
    return "Look for *_tick_timed_out in its log."


def _graph_loop_checks(status: dict[str, dict]) -> list[HealthCheck]:
    """The attention contest and the dynamics tick. Both once stopped for 41 hours
    with nothing but a quiet table to show it (issue #5004)."""
    return [
        _check(
            f"substrate_graph_loop_stalled:{name}",
            healthy=not loop["stalled"],
            severity="critical",
            message_if_unhealthy=(
                f"substrate-runtime loop '{name}' has produced nothing for "
                f"{loop['last_progress_age_sec'] / 60:.0f} min "
                f"({loop['stuck_threads']} hung threads). {_stall_hint(loop)}"
            ),
            details={"loop": name, **loop},
        )
        for name, loop in status.items()
    ]


def run_checks(store: BiometricsSubstrateStore, settings: Settings) -> list[HealthCheck]:
    checks: list[HealthCheck] = []

    truth = build_substrate_grammar_truth(store)
    degraded = bool(truth.get("degraded"))
    reasons = truth.get("degraded_reasons") or []
    message = ""
    if degraded:
        cursor_by_name = {
            row["cursor_name"]: row for row in (truth.get("cursor_positions") or [])
        }
        annotated = [_annotate_reason(reason, cursor_by_name) for reason in reasons]
        message = f"substrate-runtime grammar production degraded: {', '.join(annotated)}"
    checks.append(
        _check(
            "substrate_grammar_degraded",
            healthy=not degraded,
            severity="critical",
            message_if_unhealthy=message,
        )
    )

    listeners = subscription_health()
    checks.append(
        _check(
            "substrate_listeners_down",
            healthy=listeners["ok"],
            severity="critical",
            message_if_unhealthy=(
                "substrate-runtime bus listeners not subscribed (retrying): "
                + ", ".join(listeners["down"])
            ),
        )
    )

    checks.extend(_node_availability_checks(store, settings))

    return checks


def _node_availability_checks(
    store: BiometricsSubstrateStore, settings: Settings
) -> list[HealthCheck]:
    """One check per catalogued node that should be online but has gone silent.

    This is the last hop of the 2026-08-29 circe work. The substrate already
    DETECTS absence (`sweep_absent_nodes` -> `node_availability_concern` +
    `node_capability_absent` -> `capability_impacts`), but that produced a signal
    Orion could read and nothing that reached Juniper: during a ~45 minute outage of
    the entire local GPU fleet, `notify_requests` recorded nothing at all.

    Deliberately reuses `HealthMonitor` rather than adding a second notifier. Every
    property this needs already exists here and is hard to get right: edge-triggered
    (fires on transition, never per tick), a recheck debounce, restart handling via
    `_has_open_alert`, retry-on-failure, and a recovery note when the node comes
    back. A parallel path would have re-derived all of it worse.

    **A state transition, not a threshold.** There is no number to tune: a provider
    is reachable or it is not. That matters because the obvious alternative --
    alerting on transport-error rate -- was measured and rejected: over 315 hours the
    real outage hour scored *below* the p95 of ordinary hours, because the trigger
    rate is cooldown-capped. No cut separates the classes. This has no such problem.
    """
    if not settings.enable_biometrics_pressure_organ:
        return []
    try:
        projection = store.load_active_pressure(ACTIVE_NODE_PRESSURE_PROJECTION_ID)
    except Exception:
        logger.warning("node_availability_checks: could not load pressure", exc_info=True)
        return []
    if projection is None:
        return []

    checks: list[HealthCheck] = []
    for node_id, state in sorted((projection.nodes or {}).items()):
        # `suppressed` is a decommissioned node whose stale state has been cleared
        # (Rule A). It is expected to be silent forever and must never page.
        if state.availability_status == "suppressed":
            continue
        down = "availability" in (state.active_pressures or [])
        lost = [c.removeprefix("capability:") for c in (state.capability_impacts or [])]
        message = ""
        if down:
            detail = f" Capabilities affected: {', '.join(lost)}." if lost else ""
            message = (
                f"Node '{node_id}' has stopped reporting biometrics "
                f"(no sample for over {settings.biometrics_node_stale_after_sec}s)."
                f"{detail}"
            )
        checks.append(
            _check(
                f"node_availability:{node_id}",
                healthy=not down,
                severity="critical",
                message_if_unhealthy=message,
            )
        )
    return checks


class HealthMonitor:
    """Edge-triggered health monitor: fires an orion-notify attention request only
    on healthy->unhealthy transitions (and a lower-severity note on recovery), so a
    condition that persists across many poll ticks does not spam a fresh attention
    item every cycle.

    A transition is only considered "handled" (and the in-memory state updated)
    once orion-notify actually confirms delivery. If orion-notify is unreachable
    at the exact moment of a transition -- plausible, since it may be under the
    same host pressure that triggered the alert -- the transition is retried on
    every subsequent tick until it is actually delivered, instead of being
    silently dropped.

    Before paging on a *fresh* unhealthy transition (one not already backed by
    an existing open orion-notify alert), it waits ``health_recheck_delay_sec``
    and rechecks once. A single degraded reducer-health tick can be a
    self-healing blip (e.g. one cursor commit losing a race with transient DB
    load, corrected on the very next poll); the recheck absorbs that class of
    false alarm without meaningfully delaying a genuinely sustained incident,
    which will still be unhealthy on recheck.
    """

    def __init__(
        self,
        store: BiometricsSubstrateStore,
        settings: Settings,
        *,
        graph_loop_status: GraphLoopStatus | None = None,
    ) -> None:
        self._store = store
        self._settings = settings
        self._graph_loop_status = graph_loop_status
        self._client = NotifyClient(
            base_url=settings.notify_base_url,
            api_token=settings.notify_api_token,
            timeout=10,
        )
        self._last_healthy: dict[str, bool] = {}
        # Keys that have already passed their once-per-streak recheck. Consulted
        # so a transition stuck retrying (e.g. orion-notify unreachable) doesn't
        # pay the recheck delay and a duplicate DB read on every retry tick --
        # cleared as soon as the key is observed healthy again.
        self._recheck_confirmed: set[str] = set()

    def _graph_checks(self) -> list[HealthCheck]:
        return _graph_loop_checks(self._graph_loop_status()) if self._graph_loop_status else []

    def run_tick(self) -> None:
        # First and on their own: they need no database, and the outage that
        # stalls a graph loop can also make the database checks below raise.
        self._handle(self._graph_checks())
        self._handle(run_checks(self._store, self._settings))

    def _handle(self, checks: list[HealthCheck]) -> None:
        for check in checks:
            previous = self._last_healthy.get(check.key)
            if check.healthy:
                self._recheck_confirmed.discard(check.key)

            if previous is None:
                if check.healthy:
                    self._last_healthy[check.key] = True
                    continue
                # First observation since this process started, and already
                # unhealthy: consult orion-notify itself (not just local memory,
                # which a restart would have wiped) for an already-open alert.
                # An existing open alert is already-confirmed real -- no need
                # to re-delay behind a recheck.
                if self._has_open_alert(check.key):
                    self._last_healthy[check.key] = False
                    continue
                self._page_if_confirmed(check)
                continue

            if previous and not check.healthy:
                self._page_if_confirmed(check)
            elif not previous and check.healthy:
                if self._publish(check, recovered=True):
                    self._last_healthy[check.key] = True
                # else: leave `previous=False` so the next tick retries the note.
            else:
                self._last_healthy[check.key] = check.healthy

    def _page_if_confirmed(self, check: HealthCheck) -> None:
        if not self._recheck_confirmed_or_confirm(check):
            # Transient blip (or the recheck delay hasn't elapsed yet on the
            # first attempt) -- leave `_last_healthy` untouched so the next
            # tick re-evaluates rather than wrongly recording healthy.
            return
        if self._publish(check, recovered=False):
            self._last_healthy[check.key] = False
        # else: leave state as-is so the next tick retries the publish (without
        # paying the recheck delay again -- `_recheck_confirmed` already has it).

    def _recheck_confirmed_or_confirm(self, check: HealthCheck) -> bool:
        if check.key in self._recheck_confirmed:
            return True
        if not self._confirm_still_unhealthy(check.key):
            return False
        self._recheck_confirmed.add(check.key)
        return True

    def _confirm_still_unhealthy(self, key: str) -> bool:
        delay = float(self._settings.health_recheck_delay_sec)
        if delay > 0:
            time.sleep(delay)
        try:
            rechecked = {c.key: c for c in self._graph_checks()}
            if key not in rechecked:
                rechecked = {c.key: c for c in run_checks(self._store, self._settings)}
        except Exception:
            logger.exception("substrate_runtime_health_recheck_failed key=%s", key)
            # Fail toward alerting, mirroring `_has_open_alert`'s own fail-open
            # bias: if the same DB pressure that caused the degradation also
            # breaks this recheck query, that is not evidence of recovery --
            # don't let an unconfirmable recheck silently swallow a real,
            # already-observed incident.
            return True
        check = rechecked.get(key)
        return bool(check is not None and not check.healthy)

    def _has_open_alert(self, reason: str) -> bool:
        headers = {}
        if self._settings.notify_api_token:
            headers["X-Orion-Notify-Token"] = self._settings.notify_api_token
        try:
            response = requests.get(
                f"{self._settings.notify_base_url}/attention",
                params={"status": "pending", "limit": 200},
                headers=headers,
                timeout=10,
            )
            response.raise_for_status()
            items = response.json()
        except Exception:
            logger.exception("substrate_runtime_health_pending_lookup_failed reason=%s", reason)
            # Fail open: if we can't confirm an existing alert, prefer attempting
            # to fire a possibly-duplicate one over silently missing a real
            # incident (if orion-notify itself is down, _publish will also fail
            # and this transition retries next tick regardless).
            return False
        if not isinstance(items, list):
            return False
        return any(
            isinstance(item, dict)
            and item.get("source_service") == _SOURCE_SERVICE
            and item.get("reason") == reason
            for item in items
        )

    def _publish(self, check: HealthCheck, *, recovered: bool) -> bool:
        if recovered:
            message = f"[Orion substrate-runtime] recovered: {check.key}"
            severity: Severity = "info"
        else:
            message = f"[Orion substrate-runtime] {check.message}"
            severity = check.severity
        try:
            result = self._client.attention_request(
                message=message,
                severity=severity,
                require_ack=True,
                context={
                    **check.details,
                    "source_service": _SOURCE_SERVICE,
                    "reason": check.key,
                    "event_kind": "orion.substrate_runtime.health.attention.v1",
                    "correlation_id": str(uuid4()),
                },
            )
            return bool(getattr(result, "ok", False))
        except Exception:
            logger.exception("substrate_runtime_health_attention_publish_failed key=%s", check.key)
            return False
