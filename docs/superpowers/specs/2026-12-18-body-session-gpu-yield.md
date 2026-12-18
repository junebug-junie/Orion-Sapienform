# Car session GPU yield

Date: 2026-12-18. Builds the patch named at the end of
`docs/superpowers/specs/2026-12-11-body-car-phase7-attention-spike.md`.

## Arsonist summary

While Juniper has a live session on the car, long GPU jobs let go of their
slot and pick up when the session ends. Chat keeps its slot, so explore-and-talk
can speak. The car does not gain a motor path, a place, or a new GPU family.

## Current architecture

The pool is the one lease queue. Sheddable work is background, system, and
starved. Urgent preemption already recalls a sheddable hold, waits the short
grace, and re-queues it in place without spending an attempt. Rest mode already
refuses to fail a lease for a deadline while a host is down on purpose, and
credits nothing because the lease simply waits.

A car session is the other shape. The body publishes state about every 5
seconds while idle and every 1 second while driving. Freshness is 12 seconds.
A session lasts up to 15 minutes, the same length as a durable run's usual
deadline. Skipping the deadline only while the session is live is not enough:
the next tick after it ends would fail the run.

The attention hold is a different reader. It may keep a session for 60 seconds
after the body goes quiet. The pool must not. A silent Pi stops the yield.
A gap longer than 12 seconds ends it, and the next fresh live state starts a
new one. A flapping session recalls sheddable holds again. That churn is
accepted. Each flap does not spend an attempt. It does throw away the call
that was in flight.

## Missing questions

None that block this patch. Roaming stays out until something can measure a
place. The live car checks stay Juniper's.

## Proposed schema / API changes

No new reply field. `GpuLeaseReplyV1` is `extra=forbid`. The reason string is
`body_session`.

`orion:physical_body:state` gains the consumer `orion-gpu-pool`. The pool reads
the session. It does not command the car.

`GPU_POOL_BODY_SESSION_YIELD` defaults true. False is the rollback: the listener
may still note state, and `schedule()` is called with the yield off.

Two lease-graph events keep the lease where it is. `mark_yield` sets the reason
on a queued, backlogged, or retrying lease. `extend_deadline` writes a new
`request.deadline_at` and leaves the reason alone.

On the falling edge the pool adds the session length to each live sheddable,
non-operator lease that has a deadline. A credit that does not land is tried
again. A lease already extended is skipped, so the wait is not added twice.
Until that credit lands, the tick still schedules as a live session, so a
deadline that passed during the session does not become unavailable in the gap.
Durable-runs stamps `yielded_at` when it first sees `body_session`, and on the
next grant adds the time since that stamp to `admission.deadline_at`. That can
include queue time after the session, and it is not capped. While that stamp
is open the driver, the node guard, and the turn timer do not fail the run on
the old admission deadline. The stamp closes on that grant. A restart finds
the open stamp by the event names `run.yielded` and `run.yield_resumed`, not
by the newest 40 events of any kind. The two clocks are separate. The pool
adds the session length. The run adds stamp-to-grant. Capping the run credit
at the session length is issue #5398. A pool restart
mid-session starts the credit clock at the next state message.

A recalling or re-queued `body_session` hold counts as the pause a waiting
urgent lease is already owed, including when that hold's call is still on the
slot. The urgent lease does not load a swap seat on top of that pause.

`mark_yield` sets the reason to `body_session` even when the lease already
carried another reason. The session is why it is still waiting, and only that
reason opens the deadline skip. Earlier history keeps the old reason.

A spared lease is not demand. It does not drain a swap seat, and it does not
block the next call of a hold that is borrowing a role.

## Files likely to touch

- `orion/gpu_pool/body_session.py` — the pure yield rule and the deadline credit
- `orion/gpu_pool/scheduler.py` — no new sheddable grant, recall holds, no deadline miss
- `orion/gpu_pool/lease_graph.py` — `mark_yield`, `extend_deadline`
- `orion/schemas/gpu_pool.py` — `BODY_SESSION`
- `services/orion-gpu-pool/app/runtime.py`, `main.py`, `settings.py`
- `services/orion-durable-runs/app/admission_runtime.py`, `admitted_graph.py`
- `orion/bus/channels.yaml`
- `services/orion-gpu-pool/.env_example`, `docker-compose.yml`, `README.md`

## Non-goals

- Motors, the attention contest, the world:body hold, and the explore-talk switch.
- Roaming, APPROACH, or any loop that needs a measured place.
- Recalling chat, interactive, urgent, perception, operator, or a child lease.
- A new physiology family. `embodiment.active` does not take a GPU slot.
- Closing issue #4767, issue #4932, issue #4744, issue #4449, or issue #5067.
- Estimating watt-hours. Unattended drive stays locked. Battery stays not fitted.

## Acceptance checks

1. A fresh state with `orion_session.status == live` and `now < expires_at` yields. Pending, ended, expired, stale, unreachable, or no session does not.
2. A granted background, system, or starved hold is recalled with reason `body_session` and the urgent preempt grace. An interactive hold and an operator hold are not.
3. A queued sheddable lease is not granted, is marked once, and is granted again when the yield is off.
4. A sheddable lease whose deadline is already past does not go `unavailable` while the session is live, and that includes a child. The same leases do when the yield is off. A child whose hold is not granted is `hold_not_granted`, not `deadline`. A waiting child is not marked `body_session`.
5. A child of a hold that is still granted this tick is still granted.
6. `mark_yield` keeps status and sets the reason. `extend_deadline` keeps status and reason and moves `deadline_at`. A later grant clears the reason, so a lease back on a seat is not still marked waiting. An abort for `body_session` re-queues a retryable hold in place.
7. Durable-runs treats `body_session` like an in-place pause: `HoldYielded`, `run.yielded`, no attempt spent. The next grant adds the wait to `admission.deadline_at` and clears the stamp. While the stamp is open, the driver, the node guard, and the turn timer do not fail the run on the old admission deadline.
8. Flag off: `schedule()` matches the old behavior. The default in settings, `.env_example`, and compose is true.
9. A spared diffusion waiter does not drain a loaded swap seat. Urgent and operator holds on that seat stay. A spared owner one-off does not block the borrowing hold's next call.
10. A deadline credit that does not land is tried again. A lease already extended is not extended twice. Until the credit lands, sheddable leases still do not miss the deadline.
11. A recalling or re-queued `body_session` hold is the pause a waiting urgent lease is already owed. That lease does not get `urgent_preempt` as well, and it does not load a swap seat on top of the pause.
12. An open `run.yielded` is found by event name after a restart, including when more than 40 later events of other kinds exist. A later `run.yield_resumed` closes it.

## Recommended next patch

The live car checks that were waiting before this patch: labeled pairs (issue #4744), the physical stop (issue #4449), hearing the speaker (issue #5067), and one attended move (issue #4932). After this merges, one armed session should show the yield rows (issue #5399). That waits on Juniper. The roaming loop still waits until something can measure a place.
