"""Pure timing/retry policy for the topic-foundry scheduler loop.

Lives apart from ``main.py`` so the behaviour can be tested without starting
the app. The loop in ``main.py`` used to sleep a full interval BEFORE its
first tick; at the 86400s production interval that required Hub to stay up 24
unbroken hours to fire even once, and it never had (confirmed live
2026-08-28, zero `_tick` lines ever emitted). Every function here is pure --
no I/O, no clock, no settings access.

See docs/superpowers/specs/2026-08-28-concept-induction-topic-model-rebuild-design.md.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

# Short grace period before the startup tick so it does not race the rest of
# app startup. Not an env knob: nothing an operator would tune, and the
# startup tick itself is already gated.
STARTUP_TICK_DELAY_SEC = 30.0

# How many times to re-arm the startup tick before falling back to the normal
# interval. On a full-stack `docker compose up`, Hub and orion-topic-foundry
# start together -- if topic-foundry is not answering yet, the first tick
# fails and without this the next attempt would be a whole interval away,
# reproducing the exact failure this patch exists to remove.
STARTUP_TICK_MAX_ATTEMPTS = 4

# Trigger outcomes that mean "topic-foundry was not reachable/ready", as
# opposed to "there was legitimately nothing to do". Only the former is worth
# retrying -- see trigger_topic_foundry_training_run()'s return shape.
RETRYABLE_TRIGGER_REASONS = frozenset(
    {
        "dataset_or_model_resolution_failed",
        "topic_foundry_base_url_not_configured",
        "topic_foundry_trigger_failed",
        "train_trigger_failed",
    }
)

# After we skip AI Town train because the shared vector-host is busy (Orion
# just queued a train), do not wait a full 86400s. Catch up once Orion is
# done so AI Town still gets a same-day train without relying on Hub recreates.
AITOWN_CATCHUP_DELAY_SEC = 900.0
# Bound catch-up so a pinned running/missing-stage run cannot force a full
# scheduler tick every 15 minutes forever. After this many deferred catch-ups,
# fall back to the normal interval (AI Town waits for the next daily tick).
# Each deferral increments attempt, then the next wait is short while
# attempt < MAX. Last short wait is therefore at (MAX-1)×900 s. MAX=18 →
# 4.25 h, past the mill holder age bound (4 h) and the observed max full
# train span (~3.65 h), so catch-up outlasts one aged-out mill hold
# (issue #4483; Orion R1 on PR #4527).
AITOWN_CATCHUP_MAX_ATTEMPTS = 18

# Skip reasons that should get the short catch-up wait instead of 86400s.
AITOWN_CATCHUP_REASONS = frozenset(
    {
        "vector_host_busy",
        "orion_train_active",
        "active_runs_census_unavailable",
        "orion_train_retryable_failure",
        "orion_train_status_missing",
        "orion_train_status_unknown",
        "orion_train_summary_missing",
    }
)

# Statuses that mean work is still open on topic-foundry. Enrichment also
# sets status=running, so stage must be checked too (see run_holds_vector_host).
# Match RunListItem.status Literal: queued/running/complete/failed.
ACTIVE_TRAIN_STATUSES = frozenset({"queued", "running"})
TERMINAL_TRAIN_STATUSES = frozenset({"complete", "failed"})

# Stages that mean the run is still in (or about to enter) the embed/UMAP/
# HDBSCAN path. Enrichment writes status=running/stage=enriching with no
# embedding calls -- that must NOT block AI Town.
# mill_hold = ephemeral drift embed hold (topic-foundry drift.py).
VECTOR_HOST_BUSY_STAGES = frozenset({"", "training", "mill_hold"})

# Must stay in lockstep with topic-foundry TOPIC_FOUNDRY_MILL_HOLDER_MAX_AGE_SEC
# (default 14400). Hub census has no age query param; without this, an aged
# mill_hold / training row can starve AI Town forever while foundry already
# ignores it (Orion R3 on PR #4527). Raising the foundry env key requires
# raising this constant (and AITOWN_CATCHUP_MAX_ATTEMPTS) in the same change.
MILL_HOLDER_MAX_AGE_SEC = 14400


def next_wait_seconds(
    *,
    startup_pending: bool,
    interval_sec: float,
    attempt: int = 0,
    startup_delay_sec: float = STARTUP_TICK_DELAY_SEC,
    aitown_catchup_pending: bool = False,
    aitown_catchup_attempt: int = 0,
    aitown_catchup_delay_sec: float = AITOWN_CATCHUP_DELAY_SEC,
    aitown_catchup_max_attempts: int = AITOWN_CATCHUP_MAX_ATTEMPTS,
) -> float:
    """Seconds to wait before the next tick.

    The whole point of the patch: when a startup tick is pending, the wait is
    the short startup delay, NOT ``interval_sec``. Retries back off
    geometrically from the same base so a slow-starting topic-foundry gets a
    few widening chances well inside one interval.

    ``aitown_catchup_pending`` shortens a steady-state wait after we deferred
    AI Town because Orion (or another run) held the vector-host, so AI Town
    can still train the same UTC day without depending on Hub recreates.
    After ``aitown_catchup_max_attempts`` deferred catch-ups, fall back to the
    normal interval so a pinned run cannot force ~96 full ticks/day.
    """
    if startup_pending:
        delay = max(0.0, float(startup_delay_sec)) * (2 ** max(0, int(attempt)))
        # Never let a backed-off startup retry exceed the normal cadence -- at
        # that point the interval tick is the better deal.
        return min(delay, max(0.0, float(interval_sec)))
    interval = max(0.0, float(interval_sec))
    if aitown_catchup_pending and int(aitown_catchup_attempt) < int(aitown_catchup_max_attempts):
        return min(interval, max(0.0, float(aitown_catchup_delay_sec)))
    return interval


def should_retry_startup_tick(summary: Optional[Mapping[str, Any]], attempt: int) -> bool:
    """Whether a failed startup tick should be re-armed rather than waiting a
    full interval.

    ``summary`` is ``trigger_topic_foundry_training_run``'s return dict, or
    ``None`` when the call raised. A tick that actually triggered is done; a
    tick that failed for a reason not in ``RETRYABLE_TRIGGER_REASONS`` (e.g.
    the scheduler is disabled) is not worth retrying either.
    """
    if attempt + 1 >= STARTUP_TICK_MAX_ATTEMPTS:
        return False
    if summary is None:
        return True  # the call raised -- almost always "not up yet"
    if summary.get("triggered"):
        return False
    return str(summary.get("reason") or "") in RETRYABLE_TRIGGER_REASONS


def _run_age_sec(run: Mapping[str, Any]) -> float | None:
    """Seconds since coalesce(started_at, created_at), or None if unparseable."""
    from datetime import datetime, timezone

    raw = run.get("started_at") or run.get("created_at")
    if raw is None:
        return None
    if isinstance(raw, datetime):
        stamp = raw
    else:
        text = str(raw).strip()
        if not text:
            return None
        try:
            stamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - stamp.astimezone(timezone.utc)).total_seconds()


def run_holds_vector_host(
    run: Mapping[str, Any], *, max_age_sec: int = MILL_HOLDER_MAX_AGE_SEC
) -> bool:
    """True when this topic-foundry run is (or will be) embedding/clustering.

    ``queued`` always counts (when young enough). ``running`` counts only when
    stage is missing, ``training``, or ``mill_hold`` -- enrichment sets
    ``running``/``enriching`` with no embeds. Rows older than ``max_age_sec``
    do not hold (match foundry mill age bound). Unknown status fail closed.
    """
    age = _run_age_sec(run)
    if age is not None and age > float(max_age_sec):
        return False
    status = str(run.get("status") or "").strip().lower()
    if not status:
        return True
    if status == "queued":
        return True
    if status == "running":
        stage = str(run.get("stage") or "").strip().lower()
        return stage in VECTOR_HOST_BUSY_STAGES
    if status in ACTIVE_TRAIN_STATUSES:
        return True
    # complete / failed / enriched / unknown non-active: not holding
    if status in TERMINAL_TRAIN_STATUSES:
        return False
    # Future fourth non-terminal status: fail closed.
    return True


def should_trigger_aitown_train(
    *,
    orion_train_summary: Optional[Mapping[str, Any]],
    active_runs: Optional[Sequence[Mapping[str, Any]]],
) -> tuple[bool, str]:
    """Whether this tick should call AI Town's train trigger.

    Returns ``(ok, reason)``. Reasons are log-stable strings, not prose.

    Decision order (Orion review 2026-12-04 on PR #4420):
    1. Live census wins. ``active_runs`` is the topic-foundry queued+running
       list at decision time (after Orion's enrich/ingest steps). If the
       census could not be taken, fail closed.
    2. Any census row that ``run_holds_vector_host`` still owns the mill.
    3. Orion summary retryable failure / missing summary: skip (do not pile a
       second train onto a dead or unknown host). ``triggered=False`` with a
       non-retryable reason is fine -- Orion had nothing to do.
    4. Orion summary with triggered + unknown/missing status: fail closed.
       Known complete/failed statuses: ok.
    """
    if active_runs is None:
        return False, "active_runs_census_unavailable"
    for run in active_runs:
        if run_holds_vector_host(run):
            return False, "vector_host_busy"

    if orion_train_summary is None:
        return False, "orion_train_summary_missing"
    if not orion_train_summary.get("triggered"):
        reason = str(orion_train_summary.get("reason") or "")
        if reason in RETRYABLE_TRIGGER_REASONS:
            return False, "orion_train_retryable_failure"
        return True, "ok"

    status = str(orion_train_summary.get("status") or "").strip().lower()
    if not status:
        return False, "orion_train_status_missing"
    if status in {"queued", "running"}:
        # Census should already have caught these; keep as belt-and-braces when
        # the just-queued Orion run has not yet appeared in list_runs.
        return False, "orion_train_active"
    if status in TERMINAL_TRAIN_STATUSES:
        return True, "ok"
    return False, "orion_train_status_unknown"
