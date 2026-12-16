"""Going to rest, and waking, as a chosen act: the logic of the cortex verb skills.mesh.rest.v1.

The Hub button asks cortex, and cortex runs this. It is the only code that writes the rest record because somebody
asked. The other writer is orion-equilibrium-service, which ends a rest when heartbeats come back (automatic, and it
must work while cortex is down). orion/rest_mode/tests/test_rest_mode_act.py pins both.

No model call and no GPU: cortex runs on athena, so waking works while circe is off. It powers nothing on or off.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional

from orion.embodiment.body_traverse import origin_refusal
from orion.rest_mode.state import RESTABLE_HOSTS, request_wake, set_status, status_of
from orion.rest_mode.store import update
from orion.schemas.rest_mode import RestModeStateV1

SKILL = "skills.mesh.rest.v1"
ACTIONS = ("rest", "wake")


def _result(status: str, reason: str, summary: str, **extra: Any) -> dict[str, Any]:
    return {"skill_name": SKILL, "status": status, "reason": reason, "summary": summary, **extra}


async def mark(*, args: Mapping[str, Any], origin: Optional[Mapping[str, Any]],
               redis_of: Optional[Callable[[], Any]], correlation_id: str, now: Optional[datetime] = None) -> dict[str, Any]:
    """status: marked, unchanged (it already was), refused (nothing was written) or failed (the write raised, so it may or may not have landed)."""
    why_not = origin_refusal(origin)
    if why_not:
        return _result("refused", "origin_not_allowed", f"Only Juniper can ask for a rest or a wake ({why_not}).")
    host, action = args.get("host"), args.get("action")
    if set(args) != {"host", "action"} or host not in RESTABLE_HOSTS or action not in ACTIONS:
        return _result("refused", "bad_arguments",
                       f"It takes a host ({', '.join(RESTABLE_HOSTS)}) and an action ({', '.join(ACTIONS)}).")
    if redis_of is None:
        return _result("refused", "bus_unavailable", "The rest record cannot be reached.")
    trace = correlation_id[:64]
    at = now or datetime.now(timezone.utc)
    changed = False

    def change(state: RestModeStateV1) -> RestModeStateV1:
        nonlocal changed
        if action == "rest":
            after = set_status(state, host, "resting", now=at, by="juniper", correlation_id=trace)
        else:
            after = request_wake(state, host, now=at, by="juniper", correlation_id=trace)
        changed = after is not state
        return after

    try:
        state = await update(redis_of(), change)  # redis_of raises while the bus is not connected
    except Exception as exc:  # noqa: BLE001 - a verb answers; it never leaves its caller with a traceback
        return _result("failed", f"write_failed:{type(exc).__name__}", f"Writing the rest record "
                       f"failed ({type(exc).__name__}); {host} may or may not have changed.", host=host, action=action)
    status = status_of(state, host)
    return _result("marked" if changed else "unchanged", "ok", f"{host} is {status}.", host=host, action=action,
                   host_status=status)
