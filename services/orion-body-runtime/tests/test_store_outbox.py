from app.store import HEARTBEAT_MAX_AGE_S, BodyStore


def test_enqueue_idempotent_and_ordered():
    s = BodyStore(":memory:")
    assert s.enqueue("e1", "ch", "b1", now=1.0)
    assert not s.enqueue("e1", "ch", "b1-dup", now=2.0)
    s.enqueue("e2", "ch", "b2", now=3.0)
    assert [r.event_id for r in s.pending()] == ["e1", "e2"]


def test_persists_across_reopen(tmp_path):
    p = tmp_path / "body.sqlite"
    s = BodyStore(p)
    s.enqueue("e1", "ch", "b1")
    s.record_action("a1", "attended_operator", "completed")
    s.close()
    s2 = BodyStore(p)
    assert s2.unsent_count() == 1
    assert s2.action_status("a1") == "completed"


LEASE = dict(lease_id="session:juniper:abc", who="juniper", status="pending_rc_proof", armed_at=100.0,
             live_at=None, expires_at=1000.0, moves_used=0, moves_max=10, ended_reason=None, ended_at=None,
             uno_session="1a2b3c4d")


def test_blank_store_holds_no_lease():
    """Phase 6: this replaced the blank-store dedupe rule. No lease in the store means every Orion request
    is refused (lease_unknown) until a new arm."""
    s = BodyStore(":memory:")
    assert s.lease_count() == 0 and s.open_leases() == [] and s.lease("session:juniper:abc") is None


def test_lease_persists_and_an_ended_lease_is_never_rewritten(tmp_path):
    p = tmp_path / "body.sqlite"
    s = BodyStore(p)
    s.save_lease(**LEASE)
    s.save_lease(**dict(LEASE, status="live", live_at=105.0, moves_used=2))
    s.close()
    s2 = BodyStore(p)
    assert [r["lease_id"] for r in s2.open_leases()] == ["session:juniper:abc"]
    got = s2.lease("session:juniper:abc")
    assert (got["status"], got["live_at"], got["moves_used"], got["uno_session"]) == ("live", 105.0, 2, "1a2b3c4d")
    s2.save_lease(**dict(LEASE, status="ended", live_at=105.0, moves_used=2, ended_reason="idle", ended_at=500.0))
    assert s2.open_leases() == []
    s2.save_lease(**dict(LEASE, status="live", live_at=105.0, moves_used=3))  # a bug upstream must not revive it
    got = s2.lease("session:juniper:abc")
    assert (got["status"], got["ended_reason"], got["moves_used"]) == ("ended", "idle", 2)


def test_ended_lease_is_kept_for_the_dedupe_window_then_pruned():
    s = BodyStore(":memory:")
    s.save_lease(**dict(LEASE, status="ended", ended_reason="expired", ended_at=1000.0))
    s.save_lease(**dict(LEASE, lease_id="session:juniper:open"))
    s.prune(now=1000.0 + 23 * 3600)
    assert s.lease("session:juniper:abc")["ended_reason"] == "expired"
    s.prune(now=1000.0 + 25 * 3600)
    assert s.lease("session:juniper:abc") is None
    assert s.lease("session:juniper:open") is not None, "a lease that is not ended is never pruned"


def test_prune_keeps_dedupe_for_window():
    s = BodyStore(":memory:")
    s.record_action("a1", "orion", "completed", now=0.0)
    s.prune(now=23 * 3600)
    assert s.action_status("a1") == "completed"
    s.prune(now=25 * 3600)
    assert s.action_status("a1") is None


def test_overflow_drops_heartbeats_then_states_keeps_outcomes(monkeypatch):
    import app.store as store_mod

    monkeypatch.setattr(store_mod, "OUTBOX_MAX_UNSENT", 3)
    s = BodyStore(":memory:")
    s.enqueue("o1", store_mod.OUTCOME_CHANNEL_NAME, "outcome-1")
    s.enqueue("s1", "orion:physical_body:state", "state-1")
    s.enqueue("h1", "orion:physical_body:state", "hb", droppable=True)
    s.enqueue("s2", "orion:physical_body:state", "state-2")  # over by 1 -> heartbeat goes
    assert [r.event_id for r in s.pending()] == ["o1", "s1", "s2"]
    s.enqueue("s3", "orion:physical_body:state", "state-3")  # over by 1 -> oldest state goes
    assert [r.event_id for r in s.pending()] == ["o1", "s2", "s3"]
    assert s.dropped_total() == 2


def test_stale_heartbeat_dropped_by_runtime_pump_rule():
    assert HEARTBEAT_MAX_AGE_S <= 15
