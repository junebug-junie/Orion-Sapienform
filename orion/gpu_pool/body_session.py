"""Whether a live car session should make long GPU jobs step aside.

The pool reads ``orion:physical_body:state`` itself. The attention hold is a
different reader: it may keep a session for 60 seconds after the body goes
quiet. This one must not. A silent Pi stops the yield on the next tick, and
the wait already served is credited onto the lease deadline.

Pure. The flag lives on the pool runtime, not here: callers pass a state only
when they are willing to yield.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.embodiment.physical_body_freshness import classify
from orion.schemas.physical_body import PhysicalBodyStateV1

# Same channel orion.substrate.world_body_hold.PHYSICAL_BODY_STATE_CHANNEL.
# Not imported from there: that module pulls the attention scorer into the pool process.
BODY_STATE_CHANNEL = "orion:physical_body:state"


def _as_utc(value: datetime | str) -> datetime:
    parsed = datetime.fromisoformat(value) if isinstance(value, str) else value
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def body_session_yields(
    state: PhysicalBodyStateV1 | None,
    *,
    now: datetime,
    last_received_at: datetime | None = None,
) -> bool:
    """True only for a fresh state whose session is live and not yet expired.

    Pending, ended, missing, stale, unreachable, or never published: False.
    ``now == expires_at`` is over. The caller decides the flag.
    """
    if state is None:
        return False
    status, _age = classify(state, now=now, last_received_at=last_received_at)
    session = state.orion_session
    if status != "live" or session is None or session.status != "live":
        return False
    return _as_utc(now) < _as_utc(session.expires_at)


def extend_iso_deadline(deadline_at: str, yielded_at: str, now: datetime) -> str:
    """Add the waited seconds onto an admission deadline. A non-positive wait is a no-op.

    Naive timestamps are UTC. The returned string is timezone-aware ISO.
    """
    start = _as_utc(yielded_at)
    end = _as_utc(deadline_at)
    waited = (_as_utc(now) - start).total_seconds()
    if waited <= 0:
        return deadline_at
    return (end + timedelta(seconds=waited)).isoformat()
