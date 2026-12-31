"""Work done for a hold never outranks the hold (2026-12-02, issue #4217).

A durable run asks the pool for a hold at its admission priority (reading, curiosity, consult,
field notes: `background`). Every model call of its turn then names a route, and a route has its
own priority (`agent` is `system`). Before this rule the pool admitted each call at the ROUTE's
priority, so 7 days to 12-02 showed ~17,000 GPU-minutes of background turns labelled `system`:

1. A child (a call attached to the hold, H2) ran inside the hold's slot, so the label did not move
   it in the queue -- but every reader of `gpu_pool_leases.priority` / `gpu_pool_events.priority`
   (body economy, Hub panels, the shed drain check) counted Orion's background work as system work.
2. A call that LEAVES the hold for the same turn really did queue at system: the finalize 5b judge
   of a turn held on the gpu2 seat goes to route `judge` (system) with no hold ref
   (orion/harness/finalize.py resolve_finalize_judge_placement), ahead of Prime and every other
   system call, for a background turn.

The rule, applied by the pool at admission (services/orion-gpu-pool/app/runtime.py):
- a child runs at the lower of its route's priority and its hold's priority;
- a one-shot `system` call whose `turn_correlation_id` is a turn the pool has seen running under
  a hold that is not finished (one of the hold's children carried it, or it is the hold's own) runs
  at the lower of `system` and that hold's priority. Higher priorities are never touched on this
  path (TURN_CAPPABLE).

It only ever lowers. Juniper's turns, Prime, perception and the senses take no hold and share no
turn id with one, so they are untouched. A system hold (session round-up, Orion's day letter, retro
commentary) keeps system; an urgent hold's calls keep their route's priority (system <= urgent).
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Any, Mapping, Optional, Sequence

from orion.schemas.understanding import UNDERSTANDING_RUN_PREFIX

# The only priority a call that LEAVES its hold can lose (the turn path). Juniper's turn (interactive),
# the senses (perception), urgent work and Prime (starved) are never lowered by a turn-id match, even
# if some caller reused a held run's correlation id for one of them (code review, 2026-12-02). A child
# (attached to the hold) is always capped: it is the run's own work by construction.
TURN_CAPPABLE = frozenset({"system"})

# Classes the turn path never caps. `judge`: the finalize 5b judge of a turn held on the gpu2 seat leaves
# the hold for gpu1 (class judge: agent, then chat only while lent). gpu1's agent role has ONE slot
# (pool /v1/pool, 12-02) and a hold sits on it most of the day, so at background the judge could only use
# a free slot -- never the idle gap of that hold (H3 needs strictly higher priority) -- and would wait out
# its budget behind a 10-60 min run. services/orion-durable-runs/tests/test_durable_acceptance.py's
# gpu2 cases proved it: the judge never ran and the turn finished without its 5b verdict. Kept at its
# route's priority (system) until Juniper picks a placement (issue linked in the #4217 PR).
TURN_CAP_EXEMPT_CLASSES = frozenset({"judge"})

# Turns remembered per pool process. A turn makes tens of calls over minutes; 4096 turns is days of
# held work. Lost on a pool restart: a judge call of a turn that started before the restart and made
# no call since then keeps its route's priority (the old behaviour) -- never a higher one.
TURN_INDEX_MAX = 4096


def not_a_hold_child_sql(events: str = "gpu_pool_events") -> str:
    """SQL: the event's lease is NOT a call made inside a hold (Orion's review of #4265, round 2).

    Since #4217 a hold's calls carry the hold's priority, so a background run's calls now read
    `background` too. Readers that mean "a background run or one-shot is live / waited" (the shed
    drain proof, Orion's gpu_wait signal, the admission cue, the physiology rhythm) must not start
    counting those calls: a call inside a hold only waits for its own run's previous call (H2, one
    slot per hold), and it only runs while its hold is live, which those readers already count.
    Read from the call's own "admitted" event (the pool writes `detail.hold_lease_id` there), not from
    gpu_pool_leases: the pool deletes ended lease rows after 7 days (GPU_POOL_LEASE_RETENTION_HOURS)
    while events keep 30, and Orion's read role can read events only. Events admitted before this
    deploy carry no hold id; their hold calls read `system` then, so they were never counted anyway.
    `events` is the gpu_pool_events alias in the caller's query. No % or : in it, so it is safe in
    both psycopg (%(x)s) and SQLAlchemy text() (:x) queries. Index: idx_gpu_pool_events_lease."""
    return (f"NOT EXISTS (SELECT 1 FROM gpu_pool_events ha WHERE ha.lease_id = {events}.lease_id "
            "AND ha.event = 'admitted' AND ha.detail->>'hold_lease_id' IS NOT NULL)")


def not_a_shadow_run_sql(events: str = "gpu_pool_events") -> str:
    """SQL: the event is not a wait of the ``mind.understanding`` shadow (Understanding Step 1a, issue #5159).

    Until Step 1b nothing of the shadow may reach what Orion reads about themself, so the two readers that tell Orion
    "I was made to wait" (the gpu_wait events, the admission cue) leave it out. The physiology rhythm keeps it on purpose:
    that one measures how long the cards were held, and this run holds one like any other. Same rules as above: no %, and
    no colon that SQLAlchemy text() would read as a parameter."""
    prefix = "durable-runs:" + UNDERSTANDING_RUN_PREFIX
    return f"left({events}.holder, {len(prefix)}) <> '{prefix}'"


def is_hold_child(row) -> bool:
    """A live-lease row (gpu_pool_leases / store.live_leases()) that is a call made inside a hold."""
    return bool(row.get("hold_lease_id"))


def cap_exempt_route(routes: Mapping[str, Any], route: Optional[str], work_class: Optional[str]) -> Optional[str]:
    """The route that earns the turn-cap exemption, or None (Orion's review of #4265, round 3, Q1).

    The exemption is not taken on the caller's word that its class is `judge`. The gateway sends the
    route it resolved, and the pool looks that route up in its own `routes` table (config/gpu_pool.yaml):
    the route must exist, map to an exempt class, and map to the class the call asked for. Any miss
    (no route sent, an unknown route, a route of another class) means no exemption, so the call is
    capped like any other. The route is still named by the caller; what this closes is a caller that
    names `judge` as a class without going through a judge route."""
    name = str(route or "").strip()
    spec = routes.get(name) if name else None
    if spec is None:
        return None
    route_class = getattr(spec, "work_class", None)
    if route_class not in TURN_CAP_EXEMPT_CLASSES or route_class != work_class:
        return None
    return name


def capped_priority(priorities: Sequence[str], requested: str, ceiling: Optional[str]) -> str:
    """`requested`, lowered to `ceiling` when it would outrank it. `priorities` is highest first
    (config/gpu_pool.yaml `priorities`). Unknown names change nothing: never raise, never guess."""
    if not ceiling or ceiling not in priorities or requested not in priorities:
        return requested
    return ceiling if priorities.index(requested) < priorities.index(ceiling) else requested


class TurnHoldIndex:
    """turn_correlation_id -> the hold lease that turn runs under. Bounded, oldest first out.
    The pool checks the hold is still live before using an entry, so a stale entry is harmless."""

    def __init__(self, max_turns: int = TURN_INDEX_MAX) -> None:
        self._max = max(1, int(max_turns))
        self._by_turn: OrderedDict[str, str] = OrderedDict()

    def put(self, turn_correlation_id: Optional[str], hold_lease_id: Optional[str]) -> None:
        turn, hold = str(turn_correlation_id or "").strip(), str(hold_lease_id or "").strip()
        if not turn or not hold:
            return
        self._by_turn[turn] = hold
        self._by_turn.move_to_end(turn)
        while len(self._by_turn) > self._max:
            self._by_turn.popitem(last=False)

    def get(self, turn_correlation_id: Optional[str]) -> Optional[str]:
        turn = str(turn_correlation_id or "").strip()
        return self._by_turn.get(turn) if turn else None

    def __len__(self) -> int:
        return len(self._by_turn)
