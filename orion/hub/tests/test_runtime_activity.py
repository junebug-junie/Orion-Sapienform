"""RuntimeActivity folds real event shapes into one honest snapshot."""
from __future__ import annotations

import asyncio

import pytest

from orion.cockpit.markers import COCKPIT_WORKING_NOTES_MARKER
from orion.fcc.context_budget import build_context_pressure_step
from orion.harness.fcc_motor import build_step_frame
from orion.hub.runtime_activity import (
    RuntimeActivity,
    get_runtime_activity,
    lane_for_model_label,
    reset_runtime_activity,
    summarize_step,
)


class Clock:
    def __init__(self, t: float = 1_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def _activity(**kw) -> tuple[RuntimeActivity, Clock]:
    clock = Clock()
    return RuntimeActivity(now=clock, **kw), clock


def test_curiosity_run_lifecycle_dispatch_to_completed():
    act, clock = _activity()
    act.run_dispatched(run_id="r1", correlation_id="c1", line="self_inquiry")
    snap = act.snapshot()
    assert snap["busy"] is True
    run = snap["curiosity_runs"][0]
    assert run["status"] == "dispatched" and run["active"] is True and run["line"] == "self_inquiry"

    clock.t += 30
    act.run_state(
        {
            "run_id": "r1",
            "workflow": "curiosity.investigate",
            "node": "harness_turn",
            "next_node": "read_turn_result",
            "status": "running",
            "correlation_id": "c1",
            "generated_at": "2026-09-09T00:00:30Z",
        }
    )
    run = act.snapshot()["curiosity_runs"][0]
    assert run["node"] == "harness_turn" and run["status"] == "running" and run["active"]
    # started_at is the dispatch moment, so duration counts the whole wait.
    assert run["duration_sec"] == 30.0

    clock.t += 600
    act.run_state(
        {
            "run_id": "r1",
            "node": "finish",
            "status": "completed",
            "correlation_id": "c1",
            "detail": {"line": "self_inquiry", "reach_out": False, "finding_text": "x" * 500, "self_definition": "SECRET"},
        }
    )
    snap = act.snapshot()
    run = snap["curiosity_runs"][0]
    assert run["active"] is False and run["status"] == "completed"
    assert run["finish"]["reach_out"] is False
    assert len(run["finish"]["finding_text"]) == 240
    assert "self_definition" not in run["finish"]
    assert snap["busy"] is False
    assert [t["status"] for t in run["transitions"]] == ["running", "completed"]


def test_run_state_alone_creates_a_run_and_failed_keeps_the_error():
    act, _ = _activity()
    act.run_state({"run_id": "r9", "correlation_id": "c9", "node": "harness_turn", "status": "running"})
    act.run_state({"run_id": "r9", "node": "harness_turn", "status": "failed", "detail": {"error": "RuntimeError: boom"}})
    run = act.snapshot()["curiosity_runs"][0]
    assert run["status"] == "failed" and run["error"] == "RuntimeError: boom" and not run["active"]


def test_run_joins_its_harness_turn_by_correlation_id():
    act, clock = _activity()
    act.run_dispatched(run_id="r1", correlation_id="c1", line="investigate")
    act.turn_requested(correlation_id="c1", mode="orion", model_label="MODEL_AGENT", source="curiosity_investigation")
    lane = lane_for_model_label("MODEL_AGENT")
    run = act.snapshot()["curiosity_runs"][0]
    assert run["turn"]["lane"] == lane
    assert run["turn"]["phase"] == "queued"
    clock.t += 12
    act.harness_step({"correlation_id": "c1", "step_index": -1, "step": {"_cockpit": "boot", "prompt": "never shown"}})
    run = act.snapshot()["curiosity_runs"][0]
    assert run["turn"]["phase"] == "running"
    assert run["turn"]["queued_sec"] == 12.0
    assert run["turn"]["recent_steps"] == ["motor boot"]
    assert "never shown" not in str(run)


def test_lane_queue_running_is_evidence_based_not_request_based():
    act, clock = _activity()
    act.turn_requested(correlation_id="a", mode="orion", model_label=None, source="chat")
    act.turn_requested(correlation_id="b", mode="orion", model_label=None, source="chat")
    lanes = act.snapshot()["lanes"]
    assert lanes["chat"]["running"] == []
    assert [t["correlation_id"] for t in lanes["chat"]["queued"]] == ["a", "b"]
    assert lanes["agent"] == {"running": [], "queued": [], "recent": []}

    act.harness_step(
        {
            "correlation_id": "a",
            "step_index": 0,
            "step": {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Read", "input": {}}]}},
        }
    )
    lanes = act.snapshot()["lanes"]
    assert [t["correlation_id"] for t in lanes["chat"]["running"]] == ["a"]
    assert lanes["chat"]["running"][0]["recent_steps"] == ["tool Read"]
    assert lanes["chat"]["running"][0]["step_count"] == 1
    assert [t["correlation_id"] for t in lanes["chat"]["queued"]] == ["b"]

    class Run:
        compliance_verdict = "completed"
        fcc_elapsed_sec = 41.5
        fcc_served_model = "qwen"
        step_count = 7

    clock.t += 50
    act.turn_finished(correlation_id="a", run=Run())
    lanes = act.snapshot()["lanes"]
    assert lanes["chat"]["running"] == []
    recent = lanes["chat"]["recent"][0]
    assert recent["ok"] is True and recent["step_count"] == 7 and recent["served_model"] == "qwen"
    assert recent["elapsed_sec"] == 50.0

    act.turn_finished(correlation_id="b", run=None, error="rpc_timeout")
    recent = {t["correlation_id"]: t for t in act.snapshot()["lanes"]["chat"]["recent"]}
    assert recent["b"]["ok"] is False and recent["b"]["error"] == "rpc_timeout"
    assert act.snapshot()["busy"] is False


def test_step_for_an_unknown_turn_is_kept_on_the_unknown_lane():
    act, _ = _activity()
    act.harness_step({"correlation_id": "ghost", "step_index": 3, "step": {}})
    lanes = act.snapshot()["lanes"]
    assert [t["correlation_id"] for t in lanes["unknown"]["running"]] == ["ghost"]
    assert lanes["unknown"]["running"][0]["step_count"] == 4
    assert lanes["unknown"]["running"][0]["seen_only"] is True


def _result_step(cid, index, **raw):
    return {"correlation_id": cid, "step_index": index, "step": build_step_frame({"type": "result", **raw})}


def test_orphan_turn_is_finished_by_its_result_step():
    # Live 2026-12-15: Hub restarted mid-turn, so only steps were seen and turn_finished never came.
    # Two dead turns then read "unknown lane - unknown running" for 5.7 hours.
    act, clock = _activity()
    act.harness_step({"correlation_id": "ghost", "step_index": 21, "step": {}})
    act.harness_step(_result_step("ghost", 22, is_error=True, result="API Error: 503 GPU pool"))
    snap = act.snapshot()
    assert snap["busy"] is False
    assert snap["lanes"]["unknown"]["running"] == []
    recent = snap["lanes"]["unknown"]["recent"][0]
    assert recent["ok"] is False and recent["error"] == "API Error: 503 GPU pool"
    # A step after the result (turn-end review) means the turn went on.
    clock.t += 1
    act.harness_step({"correlation_id": "ghost", "step_index": 23, "step": build_step_frame({"type": "assistant"})})
    assert act.snapshot()["lanes"]["unknown"]["running"][0]["error"] is None
    act.harness_step(_result_step("ghost", 24, is_error=False, result="done"))
    recent = act.snapshot()["lanes"]["unknown"]["recent"][0]
    assert recent["ok"] is True and recent["error"] is None
    act.harness_step(_result_step("ghost", 25, is_error=True, result=""))
    assert act.snapshot()["lanes"]["unknown"]["recent"][0]["error"] == "no_result"


@pytest.mark.parametrize(
    "index,step",
    [
        (-1, {"_cockpit": COCKPIT_WORKING_NOTES_MARKER}),  # the runner's last frame of every chat turn
        (6, build_context_pressure_step(fill_pct=72)),
        (6, build_step_frame({"type": "system", "subtype": "hook_started"})),
        (6, build_step_frame({"type": "system", "subtype": "task_updated"})),
    ],
)
def test_a_trailing_note_after_the_result_does_not_reopen_an_orphan(index, step):
    act, _ = _activity()
    act.harness_step(_result_step("ghost", 5, is_error=False, result="done"))
    act.harness_step({"correlation_id": "ghost", "step_index": index, "step": step})
    snap = act.snapshot()
    assert snap["busy"] is False and snap["lanes"]["unknown"]["recent"][0]["ok"] is True


@pytest.mark.parametrize("kind", ["assistant", "user", "tool_progress"])
def test_work_after_the_result_reopens_an_orphan(kind):
    act, _ = _activity()
    act.harness_step(_result_step("ghost", 5, is_error=False, result="done"))
    act.harness_step({"correlation_id": "ghost", "step_index": 6, "step": build_step_frame({"type": kind})})
    assert act.snapshot()["busy"] is True


def test_result_step_does_not_finish_a_turn_hub_requested():
    act, _ = _activity()
    act.turn_requested(correlation_id="mine", mode="orion", model_label=None, source="chat")
    act.harness_step(_result_step("mine", 0, is_error=False, result="done"))
    # Hub's own handoff closes it, with the full run outcome.
    assert len(act.snapshot()["lanes"]["chat"]["running"]) == 1


def test_silent_orphan_turn_ages_out_but_a_requested_one_stays(caplog):
    caplog.set_level("INFO", logger="orion-hub.runtime_activity")
    act, clock = _activity(orphan_stale_sec=100)
    act.turn_requested(correlation_id="mine", mode="orion", model_label=None, source="chat")
    act.harness_step({"correlation_id": "mine", "step_index": 0, "step": {}})
    act.harness_step({"correlation_id": "ghost", "step_index": 0, "step": {}})
    clock.t += 90
    act.harness_step({"correlation_id": "ghost", "step_index": 1, "step": {}})
    clock.t += 90
    assert len(act.snapshot()["lanes"]["unknown"]["running"]) == 1  # 90 s since its last step
    clock.t += 11
    lanes = act.snapshot()["lanes"]
    assert "unknown" not in lanes
    assert len(lanes["chat"]["running"]) == 1
    assert lanes["chat"]["running"][0]["seen_only"] is False
    # Both ends leave a log line, so lost turns can be counted later.
    assert "orphan_turn_seen corr=ghost" in caplog.text
    assert "orphan_turn_dropped corr=ghost steps=2 silent_sec=101 seat=None had_result=False" in caplog.text


def test_finished_turns_and_runs_expire():
    act, clock = _activity(finished_ttl_sec=60, max_finished=2)
    for i in range(4):
        act.turn_requested(correlation_id=f"t{i}", mode="orion", model_label=None, source="chat")
        act.turn_finished(correlation_id=f"t{i}", run=None, error="x")
        act.run_state({"run_id": f"r{i}", "correlation_id": f"t{i}", "status": "completed", "node": "finish"})
    snap = act.snapshot()
    assert len(snap["lanes"]["chat"]["recent"]) == 2
    assert len(snap["curiosity_runs"]) == 2
    clock.t += 61
    act.turn_requested(correlation_id="live", mode="orion", model_label=None, source="chat")
    snap = act.snapshot()
    assert snap["lanes"]["chat"]["recent"] == []
    assert snap["curiosity_runs"] == []


def test_dispatched_run_with_no_state_event_ages_out():
    act, clock = _activity(dispatched_stale_sec=100)
    act.run_dispatched(run_id="orphan", correlation_id="c", line="investigate")
    assert act.snapshot()["curiosity_runs"][0]["run_id"] == "orphan"
    clock.t += 50
    # Still within the staleness window -- not evicted just for sitting quietly.
    assert [r["run_id"] for r in act.snapshot()["curiosity_runs"]] == ["orphan"]
    clock.t += 51
    # Never got a first state event (runner never started, or died before
    # its first transition) -- presumed abandoned, dropped outright rather
    # than lingering as a permanent phantom "active" run.
    assert act.snapshot()["curiosity_runs"] == []
    assert act.snapshot()["busy"] is False


def test_a_state_event_resets_the_dispatched_staleness_clock():
    act, clock = _activity(dispatched_stale_sec=100)
    act.run_dispatched(run_id="r1", correlation_id="c", line="investigate")
    clock.t += 90
    act.run_state({"run_id": "r1", "correlation_id": "c", "status": "running", "node": "harness_turn"})
    clock.t += 90
    # 180s since dispatch, but only 90s since the real "running" status --
    # the staleness rule only applies while status is still bare "dispatched".
    assert [r["run_id"] for r in act.snapshot()["curiosity_runs"]] == ["r1"]


def test_backfill_adopts_only_still_active_runs():
    act, _ = _activity()
    adopted = act.backfill_runs(
        [
            {"run_id": "old", "status": "completed", "node": "finish", "correlation_id": "c"},
            {"run_id": "live", "status": "resumed", "node": "harness_turn", "correlation_id": "c2",
             "generated_at": "2026-09-09T01:00:00Z", "first_seen_at": "2026-09-09T00:30:00Z"},
        ]
    )
    assert adopted == 1
    runs = act.snapshot()["curiosity_runs"]
    assert [r["run_id"] for r in runs] == ["live"]
    assert runs[0]["started_at"] == "2026-09-09T00:30:00Z"
    assert runs[0]["transitions"][0]["backfilled"] is True
    # A second backfill never overwrites what live events already said.
    assert act.backfill_runs([{"run_id": "live", "status": "running", "node": "journal"}]) == 0


def test_backfill_recovers_line_from_the_row_detail_column():
    act, _ = _activity()
    # `detail` comes back from psycopg as a dict for JSONB, or a JSON string
    # depending on driver/registration -- both are handled.
    act.backfill_runs(
        [
            {"run_id": "r1", "status": "running", "node": "harness_turn", "correlation_id": "c1",
             "detail": {"line": "self_inquiry"}},
            {"run_id": "r2", "status": "running", "node": "harness_turn", "correlation_id": "c2",
             "detail": "{\"line\": \"investigate\"}"},
            {"run_id": "r3", "status": "running", "node": "harness_turn", "correlation_id": "c3", "detail": None},
        ]
    )
    by_id = {r["run_id"]: r for r in act.snapshot()["curiosity_runs"]}
    assert by_id["r1"]["line"] == "self_inquiry"
    assert by_id["r2"]["line"] == "investigate"
    assert by_id["r3"]["line"] is None


def test_gateway_snapshot_and_error_are_both_reported():
    act, _ = _activity()
    act.gateway_admission({"upstreams": {"http://a": {"inflight": 1, "waiting": 0, "max_inflight": 2}}})
    g = act.snapshot()["gateway"]
    assert g["snapshot"]["upstreams"]["http://a"]["inflight"] == 1 and g["error"] is None
    act.gateway_admission(None, error="connect_failed")
    g = act.snapshot()["gateway"]
    assert g["error"] == "connect_failed"
    # Last good snapshot stays visible next to the error, not blanked.
    assert g["snapshot"]["upstreams"]["http://a"]["inflight"] == 1


@pytest.mark.asyncio
async def test_every_fold_wakes_subscribers_and_a_full_queue_does_not_raise():
    act, _ = _activity()
    q = act.subscribe()
    act.turn_requested(correlation_id="a", mode="orion", model_label=None, source="chat")
    assert await asyncio.wait_for(q.get(), 1) == 1
    for _ in range(20):
        act.gateway_admission({})
    assert act.version == 21
    act.unsubscribe(q)


def test_summarize_step_never_leaks_prompt_text():
    assert summarize_step({"_cockpit": "boot", "prompt": "p" * 1000}, index=-1) == "motor boot"
    assert summarize_step({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {}}]}}, index=0) == "tool Bash"
    assert summarize_step({}, index=0) != ""
    assert summarize_step("not a dict", index=0) == "step"  # type: ignore[arg-type]


def test_singleton_reset_gives_tests_a_clean_instance():
    a = get_runtime_activity()
    a.turn_requested(correlation_id="x", mode="orion", model_label=None, source="chat")
    b = reset_runtime_activity()
    assert b is get_runtime_activity() and b is not a
    assert b.snapshot()["lanes"]["chat"]["queued"] == []


def _lease(cid: str, role: str | None, status: str = "granted", **kw) -> dict:
    return {"turn_correlation_id": cid, "role": role, "status": status, **kw}


def test_a_turn_is_listed_under_the_pool_role_it_was_granted_not_the_lane_it_asked_for():
    """Live 2026-12-08 06:40Z: a round-up asked for agent (llamacpp/agent) and its lease was
    granted the chat seat; the snapshot listed it under agent and chat looked idle."""
    act, _ = _activity()
    act.turn_requested(correlation_id="t1", mode="orion", model_label="llamacpp/agent", source="session_roundup:x")
    act.harness_step({"correlation_id": "t1", "step_index": 0, "step": {}})
    assert act.snapshot()["lanes"]["agent"]["running"][0]["correlation_id"] == "t1"  # no lease seen yet

    # The child request lease carries the turn's correlation_id; the hold lease carries its own.
    changed = act.pool_leases([
        _lease("hold-cid", "chat", kind="hold"),
        _lease("t1", "chat", kind="request", hold_lease_id="h1"),
        _lease("t1", "agent-gpu2", status="dead_letter"),  # not granted: ignored
    ])
    assert changed == 1
    snap = act.snapshot()
    assert snap["lanes"]["agent"]["running"] == []
    turn = snap["lanes"]["chat"]["running"][0]
    assert (turn["lane"], turn["pool_role"], turn["group"]) == ("agent", "chat", "chat")

    # Between model calls the request lease is gone: the role follows the run's hold.
    assert act.pool_leases([_lease("hold-cid", "chat", kind="hold", lease_id="h1")]) == 0
    assert act.snapshot()["lanes"]["chat"]["running"][0]["correlation_id"] == "t1"
    # The pool could not be read: nothing changes.
    assert act.pool_leases(None) == 0
    assert act.snapshot()["lanes"]["chat"]["running"][0]["correlation_id"] == "t1"


def test_a_recalled_or_moved_hold_does_not_leave_a_stale_seat_on_the_turn():
    """Orion, PR #4721 review Q5: holds get recalled, expire and swap; the turn must not keep naming
    a seat it no longer sits on."""
    act, _ = _activity()
    act.turn_requested(correlation_id="t5", mode="orion", model_label="llamacpp/agent", source="session_roundup:x")
    act.harness_step({"correlation_id": "t5", "step_index": 0, "step": {}})
    hold = _lease("run-cid", "chat", kind="hold", lease_id="h5")
    act.pool_leases([hold, _lease("t5", "chat", kind="request", hold_lease_id="h5")])
    assert act.snapshot()["lanes"]["chat"]["running"][0]["pool_role"] == "chat"
    # The hold is recalling: still on chat.
    act.pool_leases([{**hold, "status": "recalling"}])
    assert act.snapshot()["lanes"]["chat"]["running"][0]["pool_role"] == "chat"
    # The hold is gone (recalled/expired) and no call is live: back under the lane it asked for.
    assert act.pool_leases([]) == 1
    turn = act.snapshot()["lanes"]["agent"]["running"][0]
    assert (turn["pool_role"], turn["group"]) == (None, "agent")
    # The pool moves the run to gpu2: the next call's lease names the new seat and hold.
    act.pool_leases([_lease("t5", "agent-gpu2", kind="request", hold_lease_id="h6")])
    act.pool_leases([_lease("run-cid", "agent-gpu2", kind="hold", lease_id="h6")])
    assert act.snapshot()["lanes"]["agent-gpu2"]["running"][0]["pool_role"] == "agent-gpu2"


def test_a_non_governor_pool_role_gets_its_own_lane_only_while_a_turn_is_on_it():
    act, _ = _activity()
    act.turn_requested(correlation_id="t2", mode="orion", model_label="llamacpp/agent", source="curiosity")
    act.harness_step({"correlation_id": "t2", "step_index": 0, "step": {}})
    act.pool_leases([_lease("t2", "agent-gpu2")])
    lanes = act.snapshot()["lanes"]
    assert set(lanes) == {"chat", "agent", "agent-gpu2"}
    assert lanes["agent-gpu2"]["running"][0]["pool_role"] == "agent-gpu2"
    fresh, _ = _activity()
    assert set(fresh.snapshot()["lanes"]) == {"chat", "agent"}


def test_a_finished_turn_keeps_the_seat_it_ran_on_and_leases_do_not_retag_it():
    act, clock = _activity()
    act.turn_requested(correlation_id="t3", mode="orion", model_label="llamacpp/agent", source="x")
    act.harness_step({"correlation_id": "t3", "step_index": 0, "step": {}})
    act.pool_leases([_lease("t3", "chat")])
    clock.t += 5
    act.turn_finished(correlation_id="t3", run=None, error="boom")
    assert act.pool_leases([_lease("t3", "agent")]) == 0
    assert act.snapshot()["lanes"]["chat"]["recent"][0]["pool_role"] == "chat"


def test_two_granted_leases_for_one_turn_the_newest_grant_wins_whatever_the_order():
    act, _ = _activity()
    act.turn_requested(correlation_id="t4", mode="orion", model_label="llamacpp/agent", source="x")
    newer = _lease("t4", "chat", granted_at="2026-12-08T06:40:00Z")
    older = _lease("t4", "agent", granted_at="2026-12-08T06:30:00Z")
    act.pool_leases([newer, older])
    assert act.snapshot()["lanes"]["chat"]["queued"][0]["pool_role"] == "chat"
    act.pool_leases([older, newer])
    assert act.snapshot()["lanes"]["chat"]["queued"][0]["pool_role"] == "chat"


def test_two_grants_with_no_granted_at_pick_the_same_seat_whatever_the_order():
    """Orion, PR #4721 review Q6: granted_at is optional; the pick must not flip between polls."""
    act, _ = _activity()
    act.turn_requested(correlation_id="t6", mode="orion", model_label="llamacpp/agent", source="x")
    a = _lease("t6", "chat", lease_id="aaa")
    b = _lease("t6", "agent-gpu2", lease_id="bbb")
    act.pool_leases([a, b])
    assert act.snapshot()["lanes"]["agent-gpu2"]["queued"][0]["pool_role"] == "agent-gpu2"
    assert act.pool_leases([b, a]) == 0
    assert act.snapshot()["lanes"]["agent-gpu2"]["queued"][0]["pool_role"] == "agent-gpu2"


def test_a_request_beats_a_hold_for_the_same_turn_whatever_the_grant_times():
    """Orion, PR #4721 r2 Q2: when a hold and a request carry the same turn id, the request names
    the seat the call is on now, even when the hold was granted later."""
    act, _ = _activity()
    act.turn_requested(correlation_id="t7", mode="orion", model_label="llamacpp/agent", source="x")
    hold = _lease("t7", "chat", kind="hold", lease_id="h7", granted_at="2026-12-08T06:50:00Z")
    call = _lease("t7", "agent-gpu2", kind="request", lease_id="r7", hold_lease_id="h7",
                  granted_at="2026-12-08T06:40:00Z")
    for order in ([hold, call], [call, hold]):
        act.pool_leases(order)
        assert act.snapshot()["lanes"]["agent-gpu2"]["queued"][0]["pool_role"] == "agent-gpu2"
    # Only the hold is live (between calls): the turn follows the hold it learned.
    act.pool_leases([hold])
    assert act.snapshot()["lanes"]["chat"]["queued"][0]["pool_role"] == "chat"


# Recorded from the live pool feed (GET :8127/v1/pool, 2026-12-08 18:35Z), trimmed to the fields
# Hub reads plus holder. Two round-up/consult runs on agent-gpu2: each hold carries the durable run's
# correlation_id, each call's request carries the Hub turn's id and its hold's lease_id. Plus one
# dead_letter hold and one never-granted request, the kinds that fill most of the feed.
LIVE_LEASES_2026_12_08 = [
    {"lease_id": "cf15d609af2643a5a98bb66faff28e9d", "holder": "durable-runs:consult-38b0abca4203-t1",
     "kind": "hold", "status": "granted", "role": "agent-gpu2", "granted_at": "2026-12-08T18:20:11.000000Z",
     "turn_correlation_id": "0468532f-947a-5027-b381-0ef7ee5e6844", "hold_lease_id": None},
    {"lease_id": "ebae2e2f660945e9af9ab224e9516209", "holder": "http:anthropic",
     "kind": "request", "status": "granted", "role": "agent-gpu2", "granted_at": "2026-12-08T18:35:02.000000Z",
     "turn_correlation_id": "c33653a5-4b37-5372-aeef-bebb39e8a95a",
     "hold_lease_id": "28bb70b085e443f4be3c83be6b5fa35a"},
    {"lease_id": "28bb70b085e443f4be3c83be6b5fa35a", "holder": "durable-runs:session-roundup-20261208T1740",
     "kind": "hold", "status": "granted", "role": "agent-gpu2", "granted_at": "2026-12-08T18:05:40.000000Z",
     "turn_correlation_id": "b94e5e55-b91c-5ab9-a8d4-a95315f7c1d7", "hold_lease_id": None},
    {"lease_id": "841fc14d5b0842c7bba1a03aa56cd7cb", "holder": "http:anthropic",
     "kind": "request", "status": "granted", "role": "agent-gpu2", "granted_at": "2026-12-08T18:35:09.000000Z",
     "turn_correlation_id": "b5ec1b29-2361-5d5d-983d-35a420dc8285",
     "hold_lease_id": "cf15d609af2643a5a98bb66faff28e9d"},
    {"lease_id": "5900c4c490294f7fb684ea7387446282", "holder": "durable-runs:session-roundup-20261202T0800-r2",
     "kind": "hold", "status": "dead_letter", "role": None, "granted_at": "2026-12-02T09:09:09.770801Z",
     "turn_correlation_id": "2c08ce92-31a7-5adf-8eb4-4e41ef191c20", "hold_lease_id": None},
    {"lease_id": "0000aaaa", "holder": "orion-mind", "kind": "request", "status": "unavailable", "role": None,
     "granted_at": None, "turn_correlation_id": "c33653a5-4b37-5372-aeef-bebb39e8a95a", "hold_lease_id": None},
]


def test_recorded_live_pool_feed_seats_both_turns_and_keeps_them_between_calls():
    """Orion, PR #4721 r2 Q1/Q3: the join runs on a recorded live feed, not only hand-made dicts.
    Live, every granted request carried hold_lease_id (2 of 2); the 31 requests without it in the
    feed were never granted (status unavailable), so they never enter the join."""
    act, _ = _activity()
    for cid, src in (("c33653a5-4b37-5372-aeef-bebb39e8a95a", "session_roundup:session-roundup-20261208T1740"),
                     ("b5ec1b29-2361-5d5d-983d-35a420dc8285", "consult_orion_turn:t1")):
        act.turn_requested(correlation_id=cid, mode="orion", model_label="llamacpp/agent", source=src)
        act.harness_step({"correlation_id": cid, "step_index": 0, "step": {}})
    assert act.pool_leases(LIVE_LEASES_2026_12_08) == 2
    lanes = act.snapshot()["lanes"]
    assert lanes["agent"]["running"] == []
    assert sorted(t["source"] for t in lanes["agent-gpu2"]["running"]) == [
        "consult_orion_turn:t1", "session_roundup:session-roundup-20261208T1740"]
    # Between model calls: both requests are gone, both holds still granted. Nothing moves.
    between = [x for x in LIVE_LEASES_2026_12_08 if x["kind"] == "hold"]
    assert act.pool_leases(between) == 0
    assert len(act.snapshot()["lanes"]["agent-gpu2"]["running"]) == 2
    # The round-up's hold ends: only its turn goes back under agent; the consult stays seated.
    assert act.pool_leases([between[0]]) == 1
    lanes = act.snapshot()["lanes"]
    assert [t["source"] for t in lanes["agent"]["running"]] == ["session_roundup:session-roundup-20261208T1740"]
    assert [t["source"] for t in lanes["agent-gpu2"]["running"]] == ["consult_orion_turn:t1"]
    # The hold is forgotten: the same lease_id showing up later on another seat does not re-seat the turn.
    assert act.pool_leases([between[0], {**LIVE_LEASES_2026_12_08[2], "role": "chat"}]) == 0


def test_the_pool_feed_schema_still_has_every_field_the_join_reads():
    """Orion, PR #4721 r2 Q3: a rename in the pool's lease row must fail here, not blank the marquee."""
    from orion.schemas.gpu_pool import GpuLeaseRowV1

    read = {"lease_id", "kind", "status", "role", "granted_at", "turn_correlation_id", "hold_lease_id"}
    assert read <= set(GpuLeaseRowV1.model_fields)
    for row in LIVE_LEASES_2026_12_08:
        assert set(row) - {"holder"} <= set(GpuLeaseRowV1.model_fields)
