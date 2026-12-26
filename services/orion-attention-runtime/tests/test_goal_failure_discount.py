"""Act consequence bets Patch 2 (#3953): the goal producer stamps a failure discount, never touches priority, reads
the now once per new goal episode; goal_context applies the discount while the shadow constant is off."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from app.goal_now import NOW_ORGAN, evidence_cites, has_now_evidence, read_goal_now
from app.worker import AttentionRuntimeWorker
from orion.attention.field_attention.goal_provenance import DominanceStreak
from orion.attention.field_attention.goal_verdict import ActTarget
from orion.schemas.field_attention_frame import FieldAttentionFrameV1, FieldAttentionTargetV1
from orion.schemas.field_goal import FieldGoalProvenanceV1

PROBE = "node:substrate.probe_event"
NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def _probe_native(monkeypatch):
    from orion.attention.field_attention.selectors import PREDICTION_ERROR_NATIVE_TARGETS

    monkeypatch.setitem(PREDICTION_ERROR_NATIVE_TARGETS, PROBE, "probe_event")


def _frame(salience: float = 0.77) -> FieldAttentionFrameV1:
    t = FieldAttentionTargetV1(target_id=PROBE, target_kind="node", salience_score=salience, pressure_score=salience,
                               novelty_score=salience, urgency_score=salience, confidence_score=1.0)
    return FieldAttentionFrameV1(frame_id="frame-1", generated_at="2026-07-30T00:00:00Z", source_field_tick_id="tick-1",
                                 source_field_generated_at="2026-07-30T00:00:00Z", overall_salience=salience,
                                 dominant_targets=[t], node_targets=[t])


def _build(w: AttentionRuntimeWorker, salience: float = 0.77) -> FieldGoalProvenanceV1:
    """A new target never emits on its first tick (goal_provenance.update_dominance_streak): two ticks, min streak 1."""
    w._maybe_build_goal(_frame(salience))
    return w._maybe_build_goal(_frame(salience))


def _worker(monkeypatch, discounts=None) -> AttentionRuntimeWorker:
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/unused")
    monkeypatch.setenv("ORION_GOAL_PROVENANCE_MIN_STREAK", "1")
    import app.settings as settings_mod

    settings_mod._settings = None
    w = AttentionRuntimeWorker.__new__(AttentionRuntimeWorker)
    w._settings = settings_mod.get_settings()
    w._store = MagicMock()
    w._store.load_goal_failure_discounts.return_value = discounts if discounts is not None else {}
    w._store.load_goal_rule_reset_targets.return_value = []
    w._node_streak = DominanceStreak()
    w._bus = MagicMock()
    return w


def _goal(target: str = "world:chat", ts: datetime = NOW, **kw) -> FieldGoalProvenanceV1:
    return FieldGoalProvenanceV1(subject="attention", model_layer="field_attention", entity_id=target,
                                 kind="memory.field_goals.proposed.v1", field_target_id=target, target_kind="system",
                                 salience_score=0.9, source_field_tick_id="t", source_attention_frame_id="f",
                                 priority=0.9, ts=ts, provenance={"intake_channel": "internal.attention_runtime"}, **kw)


# --------------------------------------------------------------------------- the producer


def test_a_failed_target_carries_its_decayed_discount_and_its_priority_is_unchanged(monkeypatch):
    w = _worker(monkeypatch, {PROBE: (0.8, datetime.now(timezone.utc) - timedelta(hours=73))})
    goal = _build(w, 0.77)
    assert goal.failure_discount == pytest.approx(0.4)  # one 72 h halving
    assert goal.priority == pytest.approx(0.77) and goal.salience_score == pytest.approx(0.77)


def test_no_verdict_row_means_no_discount(monkeypatch):
    goal = _build(_worker(monkeypatch))
    assert goal.failure_discount is None


def test_a_store_that_is_not_ready_reads_as_no_discount(monkeypatch):
    w = _worker(monkeypatch)
    w._store.load_goal_failure_discounts.return_value = MagicMock()  # not a dict
    assert _build(w).failure_discount is None


def test_a_failed_read_holds_the_last_values_and_logs_stale_not_no_failures(monkeypatch, caplog):
    # Orion's review of #4106, Q8: "could not read" must not look like "no failures yet".
    w = _worker(monkeypatch, {"world:chat": (0.8, NOW)})
    assert w._goal_failure_discount("world:chat", NOW) == 0.8
    w._store.load_goal_failure_discounts.return_value = None  # the store's answer to a DB error
    with caplog.at_level("WARNING", logger="orion.attention.runtime"):
        held = w._goal_failure_discount("world:chat", NOW + timedelta(hours=71))
    assert held == 0.8  # held FROZEN at the last good read: a held value never decays into fake recovery (r3 Q2)
    assert w._goal_discount_held_s == 71 * 3600.0  # and stamped as held, visible on the stored goal (r4 Q2)
    w._store.load_goal_failure_discounts.return_value = {"world:chat": (0.8, NOW)}
    assert w._goal_failure_discount("world:chat", NOW + timedelta(hours=74)) == 0.4  # a good read: the clock runs again
    assert w._goal_discount_held_s is None
    assert any("goal_failure_discounts_stale" in r.getMessage() for r in caplog.records)


def test_a_hold_lasts_at_most_one_half_life_then_nothing_is_applied(monkeypatch, caplog):
    # Orion r4 on #4106, Q2: decay is the only escape for a target nothing measures; a dead store must not pin it.
    w = _worker(monkeypatch, {"world:chat": (0.8, NOW)})
    assert w._goal_failure_discount("world:chat", NOW) == 0.8
    w._store.load_goal_failure_discounts.return_value = None
    assert w._goal_failure_discount("world:chat", NOW + timedelta(hours=72)) == 0.8  # at the cap: still held
    with caplog.at_level("WARNING", logger="orion.attention.runtime"):
        assert w._goal_failure_discount("world:chat", NOW + timedelta(hours=72, minutes=2)) is None
    assert w._goal_discount_held_s is None
    assert any("goal_failure_discounts_stale_expired" in r.getMessage() for r in caplog.records)


def test_a_rule_bump_releases_a_discount_in_force_and_says_so(monkeypatch, caplog):
    # Orion r4 on #4106, Q1: a GOAL_VERDICT_RULE bump ships with a rebuild, so the first read of the new process finds
    # no current-rule row for the target. Its discount goes to 0 on purpose (evidence graded under the old rule), and
    # that first good read logs the release; later reads do not repeat it.
    w = _worker(monkeypatch, {})
    w._store.load_goal_rule_reset_targets.return_value = [("world:chat", "v0", 0.8, NOW - timedelta(hours=1)),
                                                         ("world:play", "v0", 0.0, NOW - timedelta(hours=1))]
    with caplog.at_level("WARNING", logger="orion.attention.runtime"):
        assert w._goal_failure_discount("world:chat", NOW) is None
        assert w._goal_failure_discount("world:chat", NOW + timedelta(minutes=2)) is None
    resets = [r.getMessage() for r in caplog.records if "goal_failure_discount_rule_reset" in r.getMessage()]
    assert len(resets) == 1 and "target=world:chat old_rule=v0" in resets[0]  # world:play's last verdict had cleared it
    assert w._store.load_goal_rule_reset_targets.call_count == 1


def test_a_target_with_a_current_rule_row_is_not_reported_as_reset(monkeypatch, caplog):
    w = _worker(monkeypatch, {"world:chat": (0.8, NOW)})
    w._store.load_goal_rule_reset_targets.return_value = [("world:chat", "v0", 0.8, NOW)]
    with caplog.at_level("WARNING", logger="orion.attention.runtime"):
        assert w._goal_failure_discount("world:chat", NOW) == 0.8
    assert not any("rule_reset" in r.getMessage() for r in caplog.records)


def test_a_read_that_never_succeeded_logs_unread_and_stamps_nothing(monkeypatch, caplog):
    w = _worker(monkeypatch)
    w._store.load_goal_failure_discounts.return_value = None
    with caplog.at_level("WARNING", logger="orion.attention.runtime"):
        assert w._goal_failure_discount("world:chat", NOW) is None
    assert any("goal_failure_discounts_unread" in r.getMessage() for r in caplog.records)


def test_the_store_answers_none_on_a_db_error_and_a_dict_when_it_reads():
    from app.store import AttentionRuntimeStore

    s = AttentionRuntimeStore.__new__(AttentionRuntimeStore)
    s._engine = MagicMock()
    s._engine.connect.side_effect = RuntimeError("column verdict does not exist")
    assert s.load_goal_failure_discounts() is None

    rows = [{"field_target_id": "world:chat", "failure_discount_after": 0.8, "last_ts": NOW},
            {"field_target_id": "world:play", "failure_discount_after": None, "last_ts": NOW},
            {"field_target_id": "world:gone", "failure_discount_after": 0.5, "last_ts": None}]
    s._engine = MagicMock()
    conn = s._engine.connect.return_value.__enter__.return_value
    conn.execute.return_value.mappings.return_value.all.return_value = rows
    assert s.load_goal_failure_discounts() == {"world:chat": (0.8, NOW), "world:play": (0.0, NOW)}


def test_the_discount_table_is_read_at_most_once_a_minute(monkeypatch):
    w = _worker(monkeypatch, {"world:chat": (0.5, NOW)})
    for s in (0, 10, 59):
        assert w._goal_failure_discount("world:chat", NOW + timedelta(seconds=s)) == 0.5
    assert w._store.load_goal_failure_discounts.call_count == 1
    w._goal_failure_discount("world:chat", NOW + timedelta(seconds=60))
    assert w._store.load_goal_failure_discounts.call_count == 2


def test_publish_omits_the_key_when_there_is_no_discount_and_sends_it_when_there_is(monkeypatch):
    w = _worker(monkeypatch)
    sent = []

    async def fake_publish(**kw):
        sent.append(kw["payload"])
        return True

    w._publish_envelope = fake_publish
    w._node_streak = DominanceStreak(target_id="world:chat", count=3)
    w._settings.attention_durable_runs_url = ""
    asyncio.run(w._publish_goal(_goal()))
    asyncio.run(w._publish_goal(_goal(failure_discount=0.4)))
    asyncio.run(w._publish_goal(_goal(failure_discount=0.4, failure_discount_held_s=3600.0)))
    assert "failure_discount" not in sent[0] and "failure_discount_held_s" not in sent[0]
    assert sent[1]["failure_discount"] == 0.4 and sent[1]["priority"] == 0.9 and "failure_discount_held_s" not in sent[1]
    assert sent[2]["failure_discount_held_s"] == 3600.0
    # Byte-identical to a pre-Patch-2 goal: an old (extra=forbid) reader validates it.
    FieldGoalProvenanceV1.model_validate(sent[0])


def test_a_new_episode_starts_on_a_new_target_or_after_the_gap(monkeypatch):
    w = _worker(monkeypatch)
    assert w._goal_episode_started(_goal("world:chat", NOW))  # first goal after a restart
    assert not w._goal_episode_started(_goal("world:chat", NOW + timedelta(seconds=2)))
    assert not w._goal_episode_started(_goal("world:chat", NOW + timedelta(minutes=10, seconds=2)))
    assert w._goal_episode_started(_goal("world:play", NOW + timedelta(minutes=11)))
    assert w._goal_episode_started(_goal("world:play", NOW + timedelta(minutes=22)))


def test_the_now_is_read_once_per_new_episode(monkeypatch):
    w = _worker(monkeypatch)
    calls = []
    monkeypatch.setattr("app.goal_now.read_goal_now", lambda url, **kw: calls.append((url, kw)))
    w._publish_envelope = AsyncMock(return_value=True)
    w._node_streak = DominanceStreak(target_id="world:chat", count=3)

    async def run():
        for s in (0, 2, 4):
            await w._publish_goal(_goal("world:chat", NOW + timedelta(seconds=s)))
        await asyncio.gather(*list(getattr(w, "_goal_now_tasks", set())))

    asyncio.run(run())
    assert len(calls) == 1
    assert calls[0][0] == "http://orion-athena-durable-runs:8121"
    assert calls[0][1]["target_id"] == "world:chat"


# --------------------------------------------------------------------------- the now read


class FakeHttp:
    def __init__(self, items, status=200):
        self.items, self.status, self.posts = items, status, []

    def get(self, url, params=None, timeout=None):
        self.got = (url, params)
        return MagicMock(status_code=self.status, json=lambda: {"shown_id": "s1", "items": self.items})

    def post(self, url, json=None, timeout=None):
        self.posts.append((url, json))
        return MagicMock(status_code=200)


ITEMS = [
    {"event_id": "chat_turn:1", "source_kind": "chat_turn"},
    {"event_id": "reverie_question:2", "source_kind": "reverie_question"},
    {"event_id": "chat_turn:3", "source_kind": "chat_turn"},
]
TARGETS = {"world:chat": ActTarget("world:chat", "say", frozenset({"hub.chat_reply"}), ("chat_turn",))}


def test_the_read_cites_only_the_targets_evidence_kinds_and_closes_the_read():
    http = FakeHttp(ITEMS)
    out = read_goal_now("http://dr:8121/", artifact_id="artifact-9", target_id="world:chat", targets=TARGETS,
                        http=http)
    assert http.got == ("http://dr:8121/temporal-self/now", {"organ": NOW_ORGAN, "run_ref": "field_goal:artifact-9"})
    assert http.posts == [("http://dr:8121/temporal-self/now/use",
                           {"shown_id": "s1", "citing_ref": "field_goal:artifact-9",
                            "cites": ["chat_turn:1", "chat_turn:3"]})]
    assert out["cites"] == ["chat_turn:1", "chat_turn:3"] and out["items"] == 3


def test_a_target_with_no_evidence_kinds_closes_the_read_with_no_cites():
    http = FakeHttp(ITEMS)
    read_goal_now("http://dr:8121", artifact_id="a", target_id="node:prediction.room_joint", targets=TARGETS,
                  http=http)
    assert http.posts[0][1]["cites"] == []


def test_an_unreadable_now_posts_nothing():
    http = FakeHttp(ITEMS, status=503)
    assert read_goal_now("http://dr:8121", artifact_id="a", target_id="world:chat", targets=TARGETS, http=http) is None
    assert http.posts == []
    assert read_goal_now("", artifact_id="a", target_id="world:chat", targets=TARGETS, http=http) is None


def test_only_targets_with_evidence_kinds_are_read_for():
    assert has_now_evidence("world:chat", TARGETS)
    assert not has_now_evidence("node:prediction.room_joint", TARGETS)
    assert has_now_evidence("world:chat")  # the shipped map
    assert not has_now_evidence("world:play")


def test_no_now_read_for_a_target_nothing_in_the_now_is_about(monkeypatch):
    w = _worker(monkeypatch)
    calls = []
    monkeypatch.setattr("app.goal_now.read_goal_now", lambda url, **kw: calls.append(kw))
    w._publish_envelope = AsyncMock(return_value=True)
    w._node_streak = DominanceStreak(target_id="node:prediction.room_joint", count=3)
    asyncio.run(w._publish_goal(_goal("node:prediction.room_joint")))
    assert calls == []


def test_evidence_cites_skips_malformed_items():
    assert evidence_cites([{"source_kind": "chat_turn"}, "x", {"event_id": "e", "source_kind": "chat_turn"}],
                          ["chat_turn"]) == ["e"]


# --------------------------------------------------------------------------- the contract and the consumer


def test_failure_discount_is_optional_and_capped_at_0_8():
    assert _goal().failure_discount is None
    assert _goal(failure_discount=0.8).failure_discount == 0.8
    with pytest.raises(ValidationError):
        _goal(failure_discount=0.81)
    with pytest.raises(ValidationError):
        _goal(failure_discount=-0.1)


def test_both_schema_registries_resolve_the_goal_with_the_new_field():
    from orion.schemas.registry import resolve

    model = resolve("FieldGoalProvenanceV1")
    assert model is FieldGoalProvenanceV1 and "failure_discount" in model.model_fields


def test_goal_context_applies_the_discount_live_and_can_still_ignore_it_in_shadow(monkeypatch):
    import orion.substrate.attention.goal_context as gc

    from orion.attention.field_attention import goal_verdict as gv

    assert gc.GOAL_FAILURE_DISCOUNT_SHADOW is False  # flip approved; issue #4107 stays open until a live discount fires
    assert gv.GOAL_FAILURE_DISCOUNT_SHADOW is False  # one definition; the grader records it on each verdict
    store = gc.GoalContextStore()
    store.update_from_goal(_goal(failure_discount=0.5))
    assert store.current().priority == pytest.approx(0.45)
    store.update_from_goal(_goal(failure_discount=0.8))  # the cap: 20% of the announcement priority remains
    assert store.current().priority == pytest.approx(0.18)
    store.update_from_goal(_goal())
    assert store.current().priority == pytest.approx(0.9)

    monkeypatch.setattr(gc, "GOAL_FAILURE_DISCOUNT_SHADOW", True)
    store.update_from_goal(_goal(failure_discount=0.5))
    assert store.current().priority == pytest.approx(0.9)
    store.update_from_goal(_goal(failure_discount=0.8))
    assert store.current().priority == pytest.approx(0.9)
