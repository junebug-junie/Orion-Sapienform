"""The GPU pool's one shedding lever: named reasons that stop NEW grants to low priorities.

Plan: docs/superpowers/plans/2026-09-29-urgent-curiosity-plan-4-5-hardware-watch-and-shedding.md
("The shared shedding lever"). Scheduler rule U4 (orion/gpu_pool/scheduler.py) consumes only the
result: ``priority -> reason name``. Everything about who may shed, how strongly, and how the
reasons combine lives here.

- A reason is named, has a precedence (lower number wins) and a fixed set of priorities it blocks.
  Only ``background``, ``system`` and ``starved`` can ever be shed; a reason naming anything else is
  refused at import time. ``starved`` (2026-11-03) is system work lifted above other system work
  because its last try lost its whole wait to the queue: it is still Orion's own work, so every
  reason that sheds ``system`` sheds it too (pinned in orion/gpu_pool/tests/test_scheduler_shed.py).
  ``interactive`` (chat), ``perception`` (Orion's senses) and ``urgent`` are never shed.
- A signal is one producer's claim that a reason holds: ``(reason, source_id, detail, valid_until)``.
  The board keeps one per ``(reason, source_id)``; a signal past ``valid_until`` counts as absent,
  so a producer that dies stops shedding within its own validity window (fail-open).
- The effective shed is the UNION of the active reasons' blocks. Each blocked priority is
  attributed to the highest-precedence active reason that blocks it. A lower-precedence reason can
  add blocks but never lift one: there is no "unshed" signal, only a reason's own clear.
- ``enabled=False`` (GPU_POOL_SHED_ENABLED) turns the whole lever off: nothing is blocked, the
  signals are still shown so an operator can see what would have been shed.

Orion's learned "shed background GPU" action (attend-to-act loop A1, amended 2026-09-29) is the
one lower-precedence reason, ``orion_self_shed``: precedence 1, background only, set and cleared
by ``orion/gpu_pool/orion_shed.py`` through the pool's shed RPC -- never by an incident, and the
RPC can only name ``orion_self_shed``.

Thermal controller v2 (docs/superpowers/specs/2026-10-06-thermal-controller-redesign-design.md, D2):
the reflex reasons are ``cabinet_hot`` (cabinet >= 34 C, or unreadable with the AC low: background
+ system) and ``cabinet_unknown`` (cabinet unreadable past grace: background only), both precedence
0, asserted per tick by hardware-watch on ``orion:hardware:watch:reflex_shed``. ``cooling_incident``
is the v1 reflex: it stays ONLY while ``HARDWARE_WATCH_HEAT_CONTROLLER=v1`` is the one-week rollback
path, then it is deleted (spec "Rollback"); a v2 watcher never asserts it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from orion.gpu_pool.value_order import is_operator_class
from orion.physiology.scale import NEVER_SHED, SHEDDABLE


@dataclass(frozen=True)
class ShedReasonSpec:
    name: str
    precedence: int                 # lower wins; 0 is reserved for physical-safety reflexes
    blocks: tuple[str, ...]         # priorities this reason stops new grants for
    description: str


SHED_REASONS: dict[str, ShedReasonSpec] = {
    "cabinet_hot": ShedReasonSpec(
        "cabinet_hot", 0, SHEDDABLE,
        "orion-hardware-watch reflex (v2): the cabinet is at/above 34 C, or unreadable while the AC reads low"),
    "cabinet_unknown": ShedReasonSpec(
        "cabinet_unknown", 0, ("background",),
        "orion-hardware-watch reflex (v2): no cabinet reading past the grace window (counts as elevated)"),
    # v1 rollback path only (HARDWARE_WATCH_HEAT_CONTROLLER=v1); delete after v2 runs clean a week.
    "cooling_incident": ShedReasonSpec(
        "cooling_incident", 0, SHEDDABLE,
        "orion-hardware-watch (v1 rollback): the cabinet AC incident is open and the cabinet is warming"),
    # Background only, never system: system work is Orion's own cognition/execution; shedding it on a
    # routine warm afternoon is the self-DOS failure mode (design, "Background only, not system").
    "orion_self_shed": ShedReasonSpec(
        "orion_self_shed", 1, ("background",),
        "Orion's learned action: the cabinet is elevated and rising with the AC healthy; no new "
        "background grants for a bounded TTL (caps enforced by the pool)"),
}


# Reasons the hardware-watch reflex asserts (precedence 0). Orion's learned shed is refused while any is active.
REFLEX_REASONS: frozenset[str] = frozenset({"cabinet_hot", "cabinet_unknown", "cooling_incident"})


def _validate(reasons: dict[str, ShedReasonSpec]) -> None:
    overlap = NEVER_SHED.intersection(SHEDDABLE)
    if overlap:
        raise ValueError(f"NEVER_SHED and SHEDDABLE must be disjoint, overlap={sorted(overlap)}")
    for key, spec in reasons.items():
        if key != spec.name:
            raise ValueError(f"shed reason key {key!r} != spec name {spec.name!r}")
        bad = [p for p in spec.blocks if p not in SHEDDABLE]
        if bad or not spec.blocks:
            raise ValueError(f"shed reason {key!r} may only block {SHEDDABLE}, got {spec.blocks}")
        never = [p for p in spec.blocks if p in NEVER_SHED]
        if never:
            raise ValueError(f"shed reason {key!r} must not block NEVER_SHED priorities {never}")


_validate(SHED_REASONS)


@dataclass(frozen=True)
class ShedSignal:
    reason: str
    source_id: str                  # e.g. the hardware-watch incident_id
    set_at: datetime
    valid_until: datetime
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ShedView:
    enabled: bool
    blocked: dict[str, str]         # priority -> reason name (what the scheduler sees)
    active_reason: str | None       # the highest-precedence active reason
    reasons: list[dict[str, Any]]   # every known reason, active or not, for status/health

    def as_dict(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "active_reason": self.active_reason,
                "blocked": dict(self.blocked), "reasons": list(self.reasons)}


class ShedBoard:
    def __init__(self, reasons: dict[str, ShedReasonSpec] | None = None):
        self.reasons = dict(reasons or SHED_REASONS)
        _validate(self.reasons)
        self._signals: dict[tuple[str, str], ShedSignal] = {}

    def set(self, signal: ShedSignal) -> bool:
        """Record (or refresh) a signal. False for an unknown reason (logged by the caller)."""
        if signal.reason not in self.reasons:
            return False
        self._signals[(signal.reason, signal.source_id)] = signal
        return True

    def clear(self, reason: str, source_id: str) -> bool:
        return self._signals.pop((reason, source_id), None) is not None

    def prune(self, now: datetime) -> list[ShedSignal]:
        """Drop expired signals; return them so the caller can log the lapse."""
        gone = [s for s in self._signals.values() if s.valid_until <= now]
        for s in gone:
            self._signals.pop((s.reason, s.source_id), None)
        return gone

    def view(self, now: datetime, enabled: bool) -> ShedView:
        live = [s for s in self._signals.values() if s.valid_until > now]
        by_reason: dict[str, list[ShedSignal]] = {}
        for s in live:
            by_reason.setdefault(s.reason, []).append(s)
        ordered = sorted(self.reasons.values(), key=lambda r: (r.precedence, r.name))
        blocked: dict[str, str] = {}
        active: str | None = None
        rows: list[dict[str, Any]] = []
        for spec in ordered:
            sigs = sorted(by_reason.get(spec.name, []), key=lambda s: s.set_at)
            is_active = bool(sigs)
            if is_active and enabled:
                active = active or spec.name
                for p in spec.blocks:
                    blocked.setdefault(p, spec.name)
            rows.append({
                "name": spec.name, "precedence": spec.precedence, "blocks": list(spec.blocks),
                "active": is_active, "effective": is_active and enabled,
                "sources": [{"source_id": s.source_id, "set_at": s.set_at.isoformat(),
                             "valid_until": s.valid_until.isoformat(), "detail": s.detail} for s in sigs],
            })
        return ShedView(enabled, blocked, active, rows)


HOST_RESTING = "host_resting"


def shed_held_queue(leases: Any, blocked: Any, *, reasons: Any = None,
                    resting_classes: Any = ()) -> tuple[dict[str, int], str | None]:
    """Of a pool snapshot's QUEUED leases, the ones a shed is holding back right now (U4's own
    test in ``scheduler.schedule``: no ``hold_lease_id`` and a priority in ``blocked``).

    ``leases``: ``GpuPoolStateV1.leases`` (models or dicts). ``blocked``: ``GpuPoolStateV1.shed
    ["blocked"]`` (priority -> reason name; empty when nothing is shed or the lever is off).
    Returns ``({work_class: n}, reasons)``: the held count per work class (a subset of the
    snapshot's ``queue_depth``, which counts status ``queued`` only) and the reasons holding them,
    sorted and ``+``-joined (None when nothing is held). Readers use it so a queue a heat shed is
    holding is not read as GPU load (``orion.regulation.arousal``, 2026-10-20).

    ``reasons``: count only leases held by these reasons (None = any). The history row passes
    ``REFLEX_REASONS``: a lease held by Orion's own ``orion_self_shed`` waits on a choice made while
    the cabinet is warm but below the reflex, which arousal's cabinet input does not read as hot.

    ``resting_classes`` (``GpuPoolStateV1.shed["resting_classes"]``): classes only a host powered down on purpose can
    serve. Their queue waits on that decision, so it is always held, reason ``host_resting``."""
    blocked = blocked if isinstance(blocked, dict) else {}
    resting = frozenset(resting_classes or ())
    held: dict[str, int] = {}
    seen: set[str] = set()
    for lease in leases or ():
        row = lease if isinstance(lease, dict) else vars(lease)
        if row.get("status") != "queued" or row.get("hold_lease_id") is not None:
            continue
        reason = HOST_RESTING if row.get("work_class") in resting else blocked.get(row.get("priority"))
        if not reason or (reasons is not None and reason not in reasons and reason != HOST_RESTING):
            continue
        held[row["work_class"]] = held.get(row["work_class"], 0) + 1
        seen.add(str(reason))
    return held, ("+".join(sorted(seen)) or None)


def is_deferrable_self_work(row: Any) -> bool:
    """A queued lease that is Orion's own deferrable work: a durable-run HOLD at ``background``
    priority with no parent hold (``hold_lease_id`` None). Decided by lease fields only, never by
    holder name. Live 2026-10-23: the agent-lane queue was all such holds (curiosity readings,
    compaction), retryable, and kept arousal's S2 strained for days after the heat cleared.

    Waiting deferrable self-work is hunger (an unfunded want), not strain (body-economy design
    2026-10-23, "S2 decision"). Requests at any priority, and background REQUESTS, are not this.
    A durable-run hold that serves Juniper must therefore ask for ``system`` or ``urgent`` priority:
    ``ResourceRequirementV1.priority`` defaults to ``background``, which reads as self-work here.

    Operator work (classes ``operator*``: evals Juniper or an agent started) is not Orion's own and
    is never hunger (leased-evals design 2026-11-12, C3/C4)."""
    row = row if isinstance(row, dict) else vars(row)
    return (row.get("status") == "queued" and row.get("priority") == "background"
            and row.get("kind") == "hold" and row.get("hold_lease_id") is None
            and not is_operator_class(row.get("work_class")))


def deferrable_queued(leases: Any, blocked: Any, *, reasons: Any = None,
                      resting_classes: Any = ()) -> dict[str, int]:
    """Of a pool snapshot's QUEUED leases, the deferrable self-work (``is_deferrable_self_work``)
    that a shed is NOT already holding: ``{work_class: n}``.

    Each lease counts once. A lease ``shed_held_queue(leases, blocked, reasons=reasons)`` counts as
    shed-held is left out here, so a reader subtracting both never subtracts it twice. Pass the
    same ``blocked``/``reasons`` as the shed-held count (the history row passes ``REFLEX_REASONS``).
    Readers: ``orion.regulation.arousal.gpu_queue_evidence`` (S2 stopgap until the holds move onto
    bid(), body-economy Patch D)."""
    blocked = blocked if isinstance(blocked, dict) else {}
    out: dict[str, int] = {}
    for lease in leases or ():
        row = lease if isinstance(lease, dict) else vars(lease)
        if not is_deferrable_self_work(row) or row.get("work_class") in (resting_classes or ()):
            continue
        reason = blocked.get(row.get("priority"))
        if reason and (reasons is None or reason in reasons):
            continue  # already shed-held: shed_held_queue counts it
        out[row["work_class"]] = out.get(row["work_class"], 0) + 1
    return out


# ---------------------------------------------------------------------------------------------
# Reading a shed back out of a refusal. When the pool sheds a request, orion-llm-gateway answers
# ``raw.error="gpu_pool_unavailable"`` with ``raw.details.reason="shed:<name>"``, and cortex-exec's
# ``gateway_error_step_failure`` folds that into the step error ``gpu_pool_unavailable:shed:<name>``
# (optionally followed by ``: <message>``). A shed is the pool doing its job on purpose -- it is
# not a failure of the work that was refused. Other ``gpu_pool_unavailable:*`` reasons (deadline,
# pool_bus_unavailable, no_serviceable_role) are real capacity failures and are NOT sheds.
# ---------------------------------------------------------------------------------------------

GPU_POOL_UNAVAILABLE_PREFIX = "gpu_pool_unavailable"
_SHED_MARKER = f"{GPU_POOL_UNAVAILABLE_PREFIX}:shed:"


def shed_reason_from_error(error: Any) -> str | None:
    """The shed reason name (e.g. ``cabinet_hot``) when ``error`` is a GPU-pool shed, else None.

    Matches only ``gpu_pool_unavailable:shed:<name>`` (anywhere in the text, so a plan-level
    error that wraps the step error still matches). ``<name>`` is the leading ``[A-Za-z0-9_]``
    run; an empty name is not a shed."""
    if not isinstance(error, str):
        return None
    idx = error.find(_SHED_MARKER)
    if idx < 0:
        return None
    rest = error[idx + len(_SHED_MARKER):]
    name = []
    for ch in rest:
        if ch.isascii() and (ch.isalnum() or ch == "_"):
            name.append(ch)
        else:
            break
    return "".join(name)[:64] or None


def is_gpu_pool_refusal(error: Any) -> bool:
    """True when ``error`` names any GPU-pool refusal (``gpu_pool_unavailable`` or ``...:<reason>``),
    shed or not: the LLM was never asked, so the caller's own prompt/work was not judged.

    Prefix match, unlike ``shed_reason_from_error``'s substring match, on purpose: this is
    asked of a plan's own returned error (cortex-exec sets it to the failing step's error
    verbatim), and a wrapped string such as ``metacog_draft_fallback:gpu_pool_unavailable:...``
    names a different outcome (the caller fell back), not a bare refusal."""
    if not isinstance(error, str):
        return False
    text = error.strip()
    return text == GPU_POOL_UNAVAILABLE_PREFIX or text.startswith(f"{GPU_POOL_UNAVAILABLE_PREFIX}:")
