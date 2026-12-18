"""A live car session steps sheddable GPU work aside. Chat stays. The deadline waits."""
from __future__ import annotations

from datetime import timedelta

from orion.gpu_pool.body_session import BODY_STATE_CHANNEL, body_session_yields, extend_iso_deadline
from orion.gpu_pool.scheduler import (
    Abort, CardLive, Grant, Recall, SwapLoad, SwapUnload, Unavailable, YieldMark,
)
from orion.gpu_pool.tests.test_scheduler import CFG, T0, cards, lease, live, of, schedule
from orion.schemas.gpu_pool import BODY_SESSION
from orion.schemas.physical_body import PhysicalBodyLeafV1, PhysicalBodyOrionSessionV1, PhysicalBodyStateV1
from orion.substrate.world_body_hold import PHYSICAL_BODY_STATE_CHANNEL


def _body(at, *, status="live", expires=None, session=True):
    obs = lambda: PhysicalBodyLeafV1(availability="observed", observed_at=at, source="t", value={"x": 1})
    nf = lambda: PhysicalBodyLeafV1(availability="not_fitted", source="atlas")
    orion_session = None
    if session:
        orion_session = PhysicalBodyOrionSessionV1(
            lease_id="sess", who="juniper", status=status, armed_at=at,
            live_at=at if status == "live" else None,
            expires_at=expires or (at + timedelta(minutes=15)),
            moves_max=4, ended_reason="stopped" if status == "ended" else None,
        )
    return PhysicalBodyStateV1(
        event_id="e", observed_at=at, control_mode="SAFE_IDLE", command_owner="none",
        pi=obs(), uno=obs(), serial=obs(), motor_driver=obs(), battery=nf(), e_stop=nf(),
        orion_session=orion_session,
    )


def decide(leases, *, crds=None, cfg=CFG, **kw):
    return schedule(cfg, live(), crds or cards(), leases, T0, **kw)


def test_the_pool_channel_is_the_body_channel():
    assert BODY_STATE_CHANNEL == PHYSICAL_BODY_STATE_CHANNEL == "orion:physical_body:state"


def test_only_a_fresh_unexpired_live_session_yields():
    fresh = _body(T0)
    assert body_session_yields(fresh, now=T0, last_received_at=T0)
    assert not body_session_yields(None, now=T0)
    assert not body_session_yields(_body(T0, session=False), now=T0, last_received_at=T0)
    assert not body_session_yields(_body(T0, status="pending_rc_proof"), now=T0, last_received_at=T0)
    assert not body_session_yields(_body(T0, status="ended"), now=T0, last_received_at=T0)
    assert not body_session_yields(_body(T0, expires=T0), now=T0, last_received_at=T0)
    assert not body_session_yields(fresh, now=T0 + timedelta(seconds=13), last_received_at=T0)


def test_extend_iso_deadline_adds_the_wait():
    deadline = (T0 + timedelta(seconds=900)).isoformat()
    assert extend_iso_deadline(deadline, T0.isoformat(), T0 + timedelta(seconds=120)) \
        == (T0 + timedelta(seconds=1020)).isoformat()
    assert extend_iso_deadline(deadline, T0.isoformat(), T0) == deadline
    assert extend_iso_deadline(deadline, "2026-09-24T12:00:00", T0 + timedelta(seconds=10)) \
        == (T0 + timedelta(seconds=910)).isoformat()


def test_a_live_session_recalls_a_background_hold_and_keeps_chat():
    hold = lease("agent", "granted", "agent", priority="background", kind="hold", lease_id="bg")
    chat = lease("chat", priority="interactive", lease_id="chat")
    decisions = decide([hold, chat], body_session=True)
    recalls = of(Recall, decisions)
    assert [(r.lease_id, r.reason) for r in recalls] == [("bg", BODY_SESSION)]
    assert recalls[0].recall_by == T0 + timedelta(seconds=CFG.defaults.urgent_preempt_grace_sec)
    assert {d.lease_id: d.role for d in of(Grant, decisions)} == {"chat": "chat"}


def test_system_and_starved_holds_are_recalled_too():
    for priority in ("system", "starved"):
        hold = lease("agent", "granted", "agent", priority=priority, kind="hold", lease_id=priority)
        recalls = of(Recall, decide([hold], body_session=True))
        assert [r.reason for r in recalls if r.lease_id == priority] == [BODY_SESSION]


def test_interactive_perception_and_operator_holds_stay():
    interactive = lease("chat", "granted", "chat", priority="interactive", kind="hold", lease_id="chat")
    perception = lease("chat", "granted", "chat", priority="perception", kind="hold", lease_id="see")
    operator = lease("agent", "granted", "agent", priority="background", kind="hold", operator=True, lease_id="op")
    for held in (interactive, perception, operator):
        recalls = [r for r in of(Recall, decide([held], body_session=True)) if r.lease_id == held.lease_id]
        assert recalls == []


def test_a_queued_sheddable_lease_is_not_granted_and_is_marked_once():
    waiting = lease("agent", priority="background", kind="hold", lease_id="bg")
    first = decide([waiting], body_session=True)
    assert "bg" not in {d.lease_id: d.role for d in of(Grant, first)}
    assert of(YieldMark, first) == [YieldMark("bg")]
    again = lease("agent", priority="background", kind="hold", lease_id="bg", reason=BODY_SESSION)
    second = decide([again], body_session=True)
    assert of(YieldMark, second) == []
    assert "bg" not in {d.lease_id: d.role for d in of(Grant, second)}
    assert {d.lease_id: d.role for d in of(Grant, decide([waiting], body_session=False))} == {"bg": "agent"}


def test_a_past_deadline_does_not_fail_the_lease_while_the_session_is_live():
    waiting = lease("agent", priority="background", kind="hold", lease_id="bg",
                    deadline_at=T0 - timedelta(seconds=1))
    assert of(Unavailable, decide([waiting], body_session=True)) == []
    missed = of(Unavailable, decide([waiting], body_session=False))
    assert [d.reason for d in missed] == ["deadline"]


def test_a_child_of_a_hold_that_is_still_granted_is_granted():
    hold = lease("agent", "granted", "agent", priority="background", kind="hold", lease_id="h")
    child = lease("agent", priority="background", hold_lease_id="h", lease_id="c")
    decisions = decide([hold, child], body_session=True)
    assert {d.lease_id: d.role for d in of(Grant, decisions)} == {"c": "agent"}
    assert [r.lease_id for r in of(Recall, decisions)] == ["h"]


def test_a_body_session_recall_aborts_with_that_reason():
    recalling = lease("agent", "recalling", "agent", priority="background", kind="hold", lease_id="bg",
                      reason=BODY_SESSION, recall_by=T0)
    assert of(Abort, decide([recalling], body_session=True)) == [Abort("bg", BODY_SESSION)]


def test_a_spared_diffusion_waiter_does_not_drain_the_swap_seat():
    swapped = cards(gpu2=CardLive("gpu2", swapped_in={"agent-gpu2"}))
    urgent = lease("agent", "granted", "agent-gpu2", priority="urgent", kind="hold", lease_id="u")
    operator = lease("agent", "granted", "agent-gpu2", priority="background", kind="hold",
                     operator=True, lease_id="op")
    diffusion = lease("diffusion", priority="background", lease_id="d")
    plain = decide([urgent, operator, diffusion], crds=swapped)
    assert {r.lease_id for r in of(Recall, plain)} == {"u", "op"}
    spared = decide([urgent, operator, diffusion], crds=swapped, body_session=True)
    assert of(Recall, spared) == []
    assert of(SwapUnload, spared) == []
    assert of(YieldMark, spared) == [YieldMark("d")]


def test_a_spared_owner_call_does_not_block_the_runs_next_call():
    lent = cards(gpu0=CardLive("gpu0", lent=True))
    hold = lease("agent", "granted", "chat", priority="system", kind="hold", retryable=True, lease_id="h",
                 granted_at=T0 - timedelta(seconds=60))
    child = lease("agent", priority="system", hold_lease_id="h", lease_id="c2")
    owner = lease("chat", priority="system", lease_id="m")
    assert {d.lease_id: d.role for d in of(Grant, decide([hold, child, owner], crds=lent))} == {"m": "chat"}
    spared = decide([hold, child, owner], crds=lent, body_session=True)
    assert {d.lease_id: d.role for d in of(Grant, spared)} == {"c2": "chat"}
    assert of(YieldMark, spared) == [YieldMark("m")]


def test_urgent_rollback_does_not_make_an_urgent_hold_sheddable():
    cfg = CFG.model_copy(update={"defaults": CFG.defaults.model_copy(update={"urgent_max_concurrent": 0})})
    hold = lease("agent", "granted", "agent", priority="urgent", kind="hold", lease_id="u")
    assert of(Recall, decide([hold], cfg=cfg, body_session=True)) == []


def test_flag_off_matches_the_call_that_omits_the_argument():
    hold = lease("agent", "granted", "agent", priority="background", kind="hold", lease_id="bg")
    late = lease("agent", priority="background", kind="hold", lease_id="late",
                 deadline_at=T0 - timedelta(seconds=1))
    chat = lease("chat", priority="interactive", lease_id="chat")
    omitted = decide([hold, late, chat], resting=["agent-deep"])
    explicit = decide([hold, late, chat], resting=["agent-deep"], body_session=False)
    assert omitted == explicit
    assert [d.lease_id for d in of(Unavailable, omitted)] == ["late"]
    assert {d.lease_id: d.role for d in of(Grant, omitted)} == {"chat": "chat"}


def _urgent_waiting():
    return lease("agent", priority="urgent", kind="hold", retryable=True, lease_id="u", queued_since=T0)


def test_a_car_session_pause_is_the_seat_an_urgent_lease_is_already_owed():
    pausing = lease(
        "agent", "recalling", "agent", priority="background", kind="hold", retryable=True,
        lease_id="v", reason=BODY_SESSION, recall_by=T0 + timedelta(seconds=3),
    )
    decisions = schedule(CFG, live(), cards(), [pausing, _urgent_waiting()], T0,
                         guards={"thermal": None}, body_session=True)
    assert of(SwapLoad, decisions) == []
    assert [r for r in of(Recall, decisions) if r.reason == "urgent_preempt"] == []


def test_a_queued_child_does_not_miss_its_deadline_during_the_session():
    hold = lease("agent", "granted", "agent", priority="background", kind="hold", lease_id="h")
    child = lease("agent", priority="background", hold_lease_id="h", lease_id="c",
                  deadline_at=T0 - timedelta(seconds=1))
    during = decide([hold, child], body_session=True)
    assert [d.lease_id for d in of(Unavailable, during)] == []
    assert {d.lease_id: d.role for d in of(Grant, during)} == {"c": "agent"}
    off = decide([hold, child])
    assert [(d.lease_id, d.reason) for d in of(Unavailable, off)] == [("c", "deadline")]


def test_a_child_of_a_yielded_hold_is_hold_not_granted_not_a_deadline():
    hold = lease("agent", priority="background", kind="hold", lease_id="h", reason=BODY_SESSION)
    child = lease("agent", priority="background", hold_lease_id="h", lease_id="c",
                  deadline_at=T0 - timedelta(seconds=1))
    decisions = decide([hold, child], body_session=True)
    assert [(d.lease_id, d.reason) for d in of(Unavailable, decisions)] == [("c", "hold_not_granted")]
    assert of(YieldMark, decisions) == []


def test_a_waiting_child_keeps_its_deadline_and_is_not_relabeled():
    hold = lease("agent", "granted", "agent", priority="interactive", kind="hold", lease_id="h")
    first = lease("agent", priority="background", hold_lease_id="h", lease_id="a")
    waiting = lease("agent", priority="background", hold_lease_id="h", lease_id="b",
                    deadline_at=T0 - timedelta(seconds=1))
    decisions = decide([hold, first, waiting], body_session=True)
    assert [d.lease_id for d in of(Grant, decisions)] == ["a"]
    assert of(Unavailable, decisions) == []
    assert of(YieldMark, decisions) == []
    assert of(Recall, decisions) == []


def test_a_requeued_car_session_hold_keeps_its_in_flight_call_as_that_pause():
    held = lease("agent", priority="background", kind="hold", retryable=True, lease_id="v",
                 reason=BODY_SESSION)
    child = lease("agent", "granted", "agent", priority="background", hold_lease_id="v", lease_id="c")
    decisions = schedule(CFG, live(), cards(), [held, child, _urgent_waiting()], T0,
                         guards={"thermal": None}, body_session=True)
    assert of(SwapLoad, decisions) == []
    assert [r for r in of(Recall, decisions) if r.reason == "urgent_preempt"] == []
