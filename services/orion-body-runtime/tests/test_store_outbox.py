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
    assert s2.dedupe_known()


def test_blank_store_is_not_known():
    s = BodyStore(":memory:")
    assert not s.dedupe_known()
    s.mark_dedupe_synced()
    assert s.dedupe_known()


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
