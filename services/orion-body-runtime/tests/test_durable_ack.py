"""Phase 4 durable ack on the Pi outbox (spec 2026-12-08 body-car-phase4 §4.2).

Acceptance checks 2 and 4c: a row is done only on a sql-writer ack; no ack -> backoff
republish (60 s, doubling, 1 h cap), never pruned; ack on conflict marks done; a bus
reconnect republishes every unacked row once; the control loop never waits on acks.
"""

from __future__ import annotations

import json
import socket
import sqlite3
import threading
import time
import types

import pytest

import app.store as store_mod
from app.bus import OUTCOME_CHANNEL, STATE_CHANNEL, AckListener, decode_stored_ack
from app.motion_gate import MotionRequest
from app.runtime import Runtime
from app.store import BodyStore, retry_delay_s
from sim import Clock, FakePublisher, SimTransport, build_sim


# ------------------------------------------------------------------ store
def test_retry_delay_doubles_from_60s_and_caps_at_one_hour():
    assert [retry_delay_s(n) for n in range(1, 9)] == [60, 120, 240, 480, 960, 1920, 3600, 3600]
    assert retry_delay_s(500) == 3600


def test_unacked_row_republishes_on_backoff_and_is_never_pruned():
    s = BodyStore(":memory:")
    s.enqueue("pbo-a-completed", OUTCOME_CHANNEL, "b", needs_ack=True, now=0.0)
    row = s.pending()[0]
    s.mark_sent(row.rowid, now=0.0)
    assert s.pending() == []
    assert s.is_acked("pbo-a-completed") is False
    assert s.due_republish(now=59.9) == []
    assert [r.event_id for r in s.due_republish(now=60.0)] == ["pbo-a-completed"]
    s.mark_sent(row.rowid, now=60.0)  # second send: next wait is 120 s
    assert s.due_republish(now=179.9) == []
    assert len(s.due_republish(now=180.0)) == 1
    for _ in range(20):  # many sends later the wait is capped at 1 h
        s.mark_sent(row.rowid, now=1000.0)
    assert s.due_republish(now=1000.0 + 3599) == []
    assert len(s.due_republish(now=1000.0 + 3600)) == 1
    s.prune(now=100 * 24 * 3600.0)  # 100 days, still no ack: kept
    assert s.unacked_count() == 1
    assert s.oldest_unacked_created_at() == 0.0


def test_ack_marks_done_and_prune_runs_by_ack_age():
    s = BodyStore(":memory:")
    s.enqueue("e1", OUTCOME_CHANNEL, "b", needs_ack=True, now=0.0)
    s.mark_sent(s.pending()[0].rowid, now=1.0)
    assert s.mark_acked(["e1"], now=10.0) == 1
    # sql-writer acks again on conflict (a republished row): harmless, still done.
    assert s.mark_acked(["e1", "unknown-id"], now=11.0) == 0
    assert s.is_acked("e1") is True
    assert s.unacked_count() == 0 and s.due_republish(now=1e9) == []
    s.prune(now=10.0 + 23 * 3600)
    assert s.is_acked("e1") is True
    s.prune(now=10.0 + 25 * 3600)
    assert s.is_acked("e1") is None


def test_rows_without_ack_need_are_done_at_publish():
    s = BodyStore(":memory:")
    s.enqueue("hb", STATE_CHANNEL, "b", droppable=True, needs_ack=True, now=0.0)  # droppable never waits
    s.enqueue("st", STATE_CHANNEL, "b", now=0.0)
    for r in s.pending():
        s.mark_sent(r.rowid, now=1.0)
    assert s.is_acked("hb") and s.is_acked("st")
    assert s.unacked_count() == 0


def test_unacked_rows_count_against_the_bound(monkeypatch):
    monkeypatch.setattr(store_mod, "OUTBOX_MAX_UNSENT", 2)
    s = BodyStore(":memory:")
    s.enqueue("o1", OUTCOME_CHANNEL, "o", needs_ack=True)
    s.mark_sent(s.pending()[0].rowid)  # sent, unacked: still counts
    s.enqueue("s1", STATE_CHANNEL, "s1", needs_ack=True)
    s.enqueue("s2", STATE_CHANNEL, "s2", needs_ack=True)  # over by 1 -> oldest state goes, outcome stays
    assert s.is_acked("o1") is False
    assert s.is_acked("s1") is None
    assert [r.event_id for r in s.pending()] == ["s2"]
    assert s.dropped_total() == 1


def test_existing_sqlite_file_is_migrated_in_place(tmp_path):
    p = tmp_path / "body.sqlite"
    db = sqlite3.connect(p)
    db.executescript(
        """
        CREATE TABLE outbox (id INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT NOT NULL UNIQUE,
          channel TEXT NOT NULL, body TEXT NOT NULL, created_at REAL NOT NULL,
          droppable INTEGER NOT NULL DEFAULT 0, sent_at REAL);
        INSERT INTO outbox(event_id, channel, body, created_at, sent_at) VALUES ('old-sent', 'orion:physical_body:state', 'b', 1, 2);
        INSERT INTO outbox(event_id, channel, body, created_at) VALUES ('pbo-x-completed', 'orion:physical_body:outcome', 'b', 3);
        """
    )
    db.commit()
    db.close()
    s = BodyStore(p)
    cols = {r[1] for r in s._db.execute("PRAGMA table_info(outbox)").fetchall()}
    assert {"acked_at", "attempts", "needs_ack"} <= cols
    assert s.is_acked("old-sent") is True  # history is done, never republished
    assert s.is_acked("pbo-x-completed") is False and s.unacked_count() == 1
    s.close()
    BodyStore(p).close()  # second open: idempotent


# ------------------------------------------------------------------ runtime + real firmware sim
@pytest.fixture(scope="session")
def sim_exe(tmp_path_factory):
    return build_sim(tmp_path_factory.mktemp("sim_ack"))


def _rig(sim_exe, **kw):
    clock = Clock()
    tr = SimTransport(sim_exe, clock)
    pub = FakePublisher()
    rt = Runtime(transport=tr, store=BodyStore(":memory:"), publisher=pub, port="/dev/ttyUSB0",
                 wall=clock.wall, mono=clock.mono, node="test-hermes", **kw)
    return clock, tr, pub, rt


@pytest.fixture
def rig(sim_exe):
    clock, tr, pub, rt = _rig(sim_exe)
    yield clock, tr, pub, rt
    tr.kill()


def run(clock, rt, seconds: float, dt: float = 0.05, pump: bool = False) -> None:
    for _ in range(int(round(seconds / dt))):
        clock.advance(dt)
        rt.step(read_timeout=0)
        if pump:
            rt.pump_once()


def req(**kw) -> MotionRequest:
    base = dict(source="attended_operator", action_id="a-1", left=40, right=40, ttl_ms=300,
                correlation_id="c-1", who="tester", i_am_present=True)
    base.update(kw)
    return MotionRequest(**base)


def sends(pub, status: str, action_id: str = "a-1") -> int:
    return sum(1 for ch, b in pub.sent if ch == OUTCOME_CHANNEL
               and json.loads(b)["payload"]["status"] == status
               and json.loads(b)["payload"]["action_id"] == action_id)


def drive(clock, rt, **kw):
    run(clock, rt, 0.3)
    done = []
    assert rt.request_motion(req(**kw), on_done=done.append).ok
    run(clock, rt, 1.0)
    assert done and done[0]["status"] == "completed"


def test_outcome_row_is_durable_only_on_ack(rig):
    clock, tr, pub, rt = rig
    drive(clock, rt)
    rt.pump_once()
    assert sends(pub, "completed") == 1
    assert rt.store.is_acked("pbo-a-1-completed") is False, "PUBLISH is not durability"
    assert rt.store.unacked_count() >= 3
    clock.advance(30)
    assert rt.durable_lag_s() >= 30
    n = rt.on_stored_ack({"event_ids": ["pbo-a-1-accepted", "pbo-a-1-applied", "pbo-a-1-completed"],
                          "rejected": {}})
    assert n == 3
    assert rt.store.is_acked("pbo-a-1-completed") is True
    # A rejected id is acked too (the Pi stops retrying) and counted.
    rows = [r for r in rt.store.unacked_sent()]
    if rows:
        rt.on_stored_ack({"event_ids": [], "rejected": {rows[0].event_id: "invalid_payload: x"}})
        assert rt.store.is_acked(rows[0].event_id) is True and rt.rejects_received == 1


def test_no_ack_republishes_after_60s_and_loop_keeps_running(rig):
    """The ack channel stays silent. The control loop still drives, and the outcome is
    republished after 60 s (then 120 s), never dropped."""
    clock, tr, pub, rt = rig
    drive(clock, rt)
    rt.pump_once()
    assert sends(pub, "completed") == 1
    run(clock, rt, 59.0, dt=0.5, pump=True)
    assert sends(pub, "completed") == 1
    run(clock, rt, 2.0, dt=0.5, pump=True)
    assert sends(pub, "completed") == 2
    # The loop was never blocked: a second drive completes while acks are still missing.
    drive(clock, rt, action_id="a-2")
    rt.pump_once()
    assert sends(pub, "completed", "a-2") == 1
    run(clock, rt, 61.0, dt=0.5, pump=True)
    assert sends(pub, "completed", "a-2") == 2  # 60 s after its first send
    assert sends(pub, "completed") == 2  # a-1 now waits 120 s after its second send
    run(clock, rt, 60.0, dt=0.5, pump=True)
    assert sends(pub, "completed") == 3
    assert sends(pub, "completed", "a-2") == 2
    assert rt.store.is_acked("pbo-a-1-completed") is False
    assert rt.durable_lag_s() > 100


def test_bus_reconnect_republishes_every_unacked_row_once(rig):
    clock, tr, pub, rt = rig
    drive(clock, rt)
    rt.pump_once()
    first = len(pub.sent)
    unacked = rt.store.unacked_count()
    assert unacked > 0
    pub.up = False
    clock.advance(6)
    rt.pump_once()  # ping fails: bus down
    pub.up = True
    clock.advance(6)
    rt.pump_once()  # ping ok: reconnect -> every unacked row once
    resent = pub.sent[first:]
    ids = [json.loads(b)["id"] for _, b in resent]
    assert len(ids) == unacked and len(set(ids)) == unacked
    rt.pump_once()
    assert len(pub.sent) == first + unacked, "reconcile is one pass, not a loop"


def test_require_durable_ack_off_is_publish_only(sim_exe):
    clock, tr, pub, rt = _rig(sim_exe, require_durable_ack=False)
    try:
        drive(clock, rt)
        while rt.pump_once():
            pass
        assert rt.store.unacked_count() == 0
        assert rt.store.is_acked("pbo-a-1-completed") is True
        assert rt.durable_lag_s() is None
    finally:
        tr.kill()


def test_outcome_carries_typed_fields_and_no_witness(rig):
    clock, tr, pub, rt = rig
    drive(clock, rt)
    rt.pump_once()
    outs = {json.loads(b)["payload"]["status"]: json.loads(b)["payload"] for ch, b in pub.sent if ch == OUTCOME_CHANNEL}
    done = outs["completed"]
    assert (done["source"], done["who"]) == ("attended_operator", "tester")
    assert (done["requested_left"], done["requested_right"], done["requested_ttl_ms"]) == (40, 40, 300)
    assert done["uno_session"] and done["seq"] == 1
    assert done["applied_at"] is not None and outs["accepted"]["applied_at"] is None
    assert done["motion_observed"] is None and done["witness_reason"] is None
    assert "who:tester" in done["evidence_refs"] and "source:attended_operator" in done["evidence_refs"]


def test_change_kinds_on_state_rows(rig):
    clock, tr, pub, rt = rig
    run(clock, rt, 0.5)
    drive(clock, rt)
    tr.unplug()
    run(clock, rt, 0.5)
    rt.pump_once()
    states = [json.loads(b)["payload"] for ch, b in pub.sent if ch == STATE_CHANNEL]
    kinds = [s["change_kind"] for s in states if s["change_kind"]]
    assert "session_opened" in kinds
    assert "link_lost" in kinds
    ctl = [s for s in states if s["change_kind"] == "control_changed"]
    assert ("SAFE_IDLE", "HUB_MANUAL") in {(s["change_from"], s["change_to"]) for s in ctl}
    opened = next(s for s in states if s["change_kind"] == "session_opened")
    assert set(opened["change_detail"]) >= {"fw", "session_open_fault", "boot_reset", "fw_expected"}
    # The sim runs the real v2 proto, so the firmware matches the declared Atlas build: no drift named.
    assert opened["change_detail"]["fw"] == opened["change_detail"]["fw_expected"] == "v2.0"
    assert "fw_drift" not in opened["change_detail"]
    # Change rows wait for an ack; heartbeats never carry change_kind and never wait.
    assert rt.store.is_acked(opened["event_id"]) is False
    assert all(not s["change_detail"] for s in states if not s["change_kind"])


def test_firmware_drift_names_itself_on_the_uno_leaf_and_session_opened(rig, monkeypatch):
    """Orion round 3 on PR #4763: an Uno running another build than the declared one says so."""
    from app import body_state
    clock, tr, pub, rt = rig
    monkeypatch.setattr(body_state, "expected_firmware", lambda: "v9.9")
    run(clock, rt, 0.5)
    rt.pump_once()
    states = [json.loads(b)["payload"] for ch, b in pub.sent if ch == STATE_CHANNEL]
    opened = next(s for s in states if s["change_kind"] == "session_opened")
    assert opened["change_detail"]["fw_drift"] == "firmware v2.0 differs from expected v9.9"
    assert "differs from expected v9.9" in (states[-1]["uno"]["reason"] or "")


def test_link_restored_carries_how_long_the_link_was_down():
    from datetime import datetime, timedelta, timezone

    from app.body_state import change_events
    from orion.schemas.physical_body import PhysicalBodyLeafV1, PhysicalBodyStateV1

    now = datetime(2026, 12, 8, tzinfo=timezone.utc)
    nf = PhysicalBodyLeafV1(availability="not_fitted", source="t")

    def state(serial):
        ok = PhysicalBodyLeafV1(availability="observed", observed_at=now, source="t")
        return PhysicalBodyStateV1(event_id="pbs-x", observed_at=now, control_mode="SAFE_IDLE", command_owner="none",
                                   pi=ok, uno=ok, serial=serial, motor_driver=ok, battery=nf, e_stop=nf)

    down = state(PhysicalBodyLeafV1(availability="unreachable", observed_at=now - timedelta(seconds=42.5),
                                    source="t", reason="closed"))
    up = state(PhysicalBodyLeafV1(availability="observed", observed_at=now, source="t"))
    (ev,) = change_events(down, up)
    assert ev["kind"] == "link_restored" and ev["detail"] == {"down_s": 42.5}
    # down_s is from the last moment the link was seen open: an upper bound, and the now's label says so.
    from orion.temporal_self import sources as S
    label = S.embodied_body_event_label({"kind": "link_restored", "detail": ev["detail"]})
    assert "down up to 42.5 s" in label


def test_change_priority_primary_and_also():
    from app.body_state import change_events, with_change
    from orion.schemas.physical_body import PhysicalBodyLeafV1, PhysicalBodyStateV1
    from datetime import datetime, timezone

    now = datetime(2026, 12, 8, tzinfo=timezone.utc)

    def leaf(av="observed", **v):
        return PhysicalBodyLeafV1(availability=av, observed_at=now, source="t", value=v or None)

    def state(mode, owner, fault):
        nf = PhysicalBodyLeafV1(availability="not_fitted", source="t")
        return PhysicalBodyStateV1(event_id="pbs-x", observed_at=now, control_mode=mode, command_owner=owner,
                                   pi=leaf(), uno=leaf(fault=fault, mode="stop"), serial=leaf(session="s1"),
                                   motor_driver=leaf(), battery=nf, e_stop=nf)

    prev = state("HUB_MANUAL", "hub_lease", 0)
    cur = state("SAFE_IDLE", "none", 4)
    ev = change_events(prev, cur)
    snap = with_change(cur, ev)
    assert snap.change_kind == "fault" and (snap.change_from, snap.change_to) == ("0", "4")
    assert [a["kind"] for a in snap.change_detail["also"]] == ["control_changed"]
    assert with_change(cur, []) is cur


def test_status_reports_durable_lag(rig):
    clock, tr, pub, rt = rig
    drive(clock, rt)
    rt.pump_once()
    clock.advance(12)
    a, b = socket.socketpair()
    try:
        rt._handle_request(a, b'{"op": "status"}')
        res = json.loads(b.recv(1 << 20))
    finally:
        b.close()
    assert res["require_durable_ack"] is True
    assert res["outbox_unacked"] >= 3 and res["durable_lag_s"] >= 12
    snap = rt.tracker.snapshot(clock.wall(), clock.mono())
    assert "durable_lag_s" in snap.pi.value


# ------------------------------------------------------------------ ack listener
def test_decode_stored_ack():
    from orion.schemas.physical_body import PhysicalBodyStoredV1

    good = json.dumps({"kind": "physical_body.stored.v1",
                       "payload": PhysicalBodyStoredV1(event_ids=["e1"]).model_dump(mode="json")})
    assert decode_stored_ack(good.encode())["event_ids"] == ["e1"]
    assert decode_stored_ack(b"not json") is None
    assert decode_stored_ack(json.dumps({"kind": "other", "payload": {}})) is None


def test_silent_ack_channel_never_blocks_the_loop(rig, monkeypatch):
    """A listener whose channel never speaks (each read waits its full timeout) runs beside
    run_forever; the control loop keeps stepping and stop still ends both threads."""
    clock, tr, pub, rt = rig

    class _PubSub:
        def subscribe(self, ch):
            pass

        def get_message(self, timeout=1.0):
            time.sleep(timeout)
            return None

        def close(self):
            pass

    class _Redis:
        @classmethod
        def from_url(cls, url, **kw):
            return cls()

        def pubsub(self, **kw):
            return _PubSub()

    monkeypatch.setitem(__import__("sys").modules, "redis", types.SimpleNamespace(Redis=_Redis))
    rt.ack_listener = AckListener("redis://fake:6379/0", rt.on_stored_ack, log=lambda m: None)
    steps = []
    real_step = rt.step

    def counted(read_timeout: float = 0.05):
        steps.append(1)
        clock.advance(0.05)
        real_step(read_timeout=0)

    rt.step = counted
    stop = threading.Event()
    th = threading.Thread(target=rt.run_forever, args=(stop,))
    th.start()
    time.sleep(0.6)
    stop.set()
    th.join(timeout=5)
    assert not th.is_alive()
    assert len(steps) > 20, "the loop must keep stepping while the ack channel is silent"


def test_state_pi_leaf_carries_durability_health(rig):
    """Orion review 3 on PR #4763: durable_lag_s, outbox_unacked, acks_received and rejects_received ride
    on the state channel (pi leaf), the same numbers `cli status` prints."""
    clock, tr, pub, rt = rig
    drive(clock, rt)
    rt.pump_once()
    rt.on_stored_ack({"event_ids": ["pbo-a-1-accepted"], "rejected": {"pbo-a-1-applied": "invalid_payload: x"}})
    rt._last_snap = -1e9
    rt._last_pub = -1e9
    pub.sent.clear()
    rt._publish_cadence()
    rt.pump_once()
    states = [json.loads(b)["payload"] for ch, b in pub.sent if ch == STATE_CHANNEL]
    assert states, "a state heartbeat was published"
    pi = states[-1]["pi"]["value"]
    assert pi["acks_received"] == 1 and pi["rejects_received"] == 1
    assert pi["outbox_unacked"] == rt.store.unacked_count() >= 1
    assert pi["durable_lag_s"] == rt.durable_lag_s()


def test_durability_health_is_none_when_acks_are_off(sim_exe):
    clock, tr, pub, rt = _rig(sim_exe, require_durable_ack=False)
    try:
        run(clock, rt, 0.3, pump=True)
        pi = [json.loads(b)["payload"] for ch, b in pub.sent if ch == STATE_CHANNEL][-1]["pi"]["value"]
        assert pi["outbox_unacked"] is None and pi["acks_received"] is None and pi["rejects_received"] is None
        assert pi["durable_lag_s"] is None
    finally:
        tr.kill()


def test_envelope_trace_names_the_outbox_row(rig):
    clock, tr, pub, rt = rig
    drive(clock, rt)
    rt.pump_once()
    for ch, b in pub.sent:
        env = json.loads(b)
        if ch == OUTCOME_CHANNEL:
            p = env["payload"]
            assert env["trace"]["outbox_event_id"] == f"pbo-{p['action_id']}-{p['status']}"
        else:
            assert env["trace"]["outbox_event_id"] == env["payload"]["event_id"]


def test_ack_over_a_redis_shaped_pubsub_marks_the_row_acked(rig, monkeypatch):
    """Orion review 9 on PR #4763: the ack goes through AckListener.run's own message handling (subscribe,
    get_message, decode, on_ack) into the store, not a direct on_stored_ack call. The fake stands in for
    redis.Redis.pubsub only; the bytes are a real sql-writer PhysicalBodyStoredV1 envelope."""
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
    from orion.schemas.physical_body import PhysicalBodyStoredV1

    clock, tr, pub, rt = rig
    drive(clock, rt)
    rt.pump_once()
    assert rt.store.is_acked("pbo-a-1-completed") is False
    ack = PhysicalBodyStoredV1(event_ids=["pbo-a-1-completed"])
    wire = BaseEnvelope(kind=ack.kind, source=ServiceRef(name="orion-sql-writer"),
                        payload=ack.model_dump(mode="json")).model_dump_json(by_alias=True).encode()
    stop = threading.Event()
    subscribed = []

    class _PubSub:
        def __init__(self):
            self.queue = [{"type": "subscribe", "data": 1},
                          {"type": "message", "data": b"not json"},
                          {"type": "message", "data": wire}]

        def subscribe(self, ch):
            subscribed.append(ch)

        def get_message(self, timeout=1.0):
            if self.queue:
                return self.queue.pop(0)
            stop.set()
            return None

        def close(self):
            pass

    class _Redis:
        @classmethod
        def from_url(cls, url, **kw):
            return cls()

        def pubsub(self, **kw):
            return _PubSub()

    monkeypatch.setitem(__import__("sys").modules, "redis", types.SimpleNamespace(Redis=_Redis))
    listener = AckListener("redis://fake:6379/0", rt.on_stored_ack, log=lambda m: None)
    listener.run(stop)
    assert subscribed == ["orion:physical_body:stored"]
    assert listener.received == 1, "the junk message is skipped, the real ack is handled"
    assert rt.store.is_acked("pbo-a-1-completed") is True and rt.acks_received == 1
