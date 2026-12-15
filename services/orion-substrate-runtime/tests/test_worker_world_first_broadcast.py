"""World-first wiring in the substrate broadcast tick (spec 2026-10-07 A)."""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[3]
SUBSTRATE_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, SUBSTRATE_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from app.worker import BiometricsSubstrateWorker  # noqa: E402


def _worker(monkeypatch, *, world_first: bool, play: bool = False, hub: bool = False) -> BiometricsSubstrateWorker:
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/unused")
    # world:play (game company patch 4) has its own tests below; the older tests here are about chat and reading.
    monkeypatch.setenv("ATTENTION_WORLD_PLAY_ENABLED", "true" if play else "false")
    # world:hub (PR #4627) is opt-in here the same way — keep older chat/reading/play lists stable.
    monkeypatch.setenv("SUBSTRATE_ATTENTION_WORLD_HUB_ENABLED", "true" if hub else "false")
    monkeypatch.setenv("ORION_ATTENTION_BROADCAST_ENABLED", "true")
    monkeypatch.setenv("SUBSTRATE_PE_HISTORY_ENABLED", "false")
    monkeypatch.setenv("ATTENTION_WORLD_FIRST_ENABLED", "true" if world_first else "false")
    monkeypatch.setenv("ORION_ATTENTION_TOPDOWN_ENABLED", "false")
    import app.settings as settings_mod

    settings_mod._settings = None
    w = BiometricsSubstrateWorker.__new__(BiometricsSubstrateWorker)
    w._settings = settings_mod.get_settings()
    w._substrate_graph_store = None
    w._store = MagicMock()
    return w


def _snapshot():
    node = SimpleNamespace(
        node_id="node:concept.hot", label="unresolved contradiction",
        metadata={"dynamic_pressure": 0.9}, signals=SimpleNamespace(confidence=0.8),
    )
    return SimpleNamespace(nodes={"node:concept.hot": node}, scan_receipt=SimpleNamespace(complete=True))


def _tick(worker):
    store = MagicMock()
    store.snapshot.return_value = _snapshot()
    with patch("orion.substrate.graphdb_store.build_substrate_store_from_env", return_value=store), patch(
        "orion.substrate.attention_broadcast.load_terminal_verdict_loop_ids", return_value=set()
    ):
        worker._attention_broadcast_tick()
    return worker._store.save_attention_broadcast.call_args.args[0]


def test_world_body_is_not_a_contest_candidate(monkeypatch) -> None:
    w = _worker(monkeypatch, world_first=True)
    w._store.fetch_chat_turn_times.return_value = []
    ids = [c.source_id for c in w._world_first_external_candidates(datetime.now(timezone.utc))]
    assert "world:chat" in ids
    assert "world:body" not in ids


def test_world_body_hold_ships_on(monkeypatch) -> None:
    monkeypatch.delenv("ATTENTION_WORLD_BODY_ENABLED", raising=False)
    w = _worker(monkeypatch, world_first=True)
    assert w._settings.attention_world_body_enabled is True


def test_hold_flag_off_omits_the_keys_from_the_written_row(monkeypatch) -> None:
    monkeypatch.setenv("ATTENTION_WORLD_BODY_ENABLED", "false")
    w = _worker(monkeypatch, world_first=True)
    w._store.fetch_chat_turn_times.return_value = []
    proj = _tick(w)
    assert w._store.save_attention_broadcast.call_args.kwargs["include_world_body_hold"] is False
    assert proj.held_open_loop_id is None
    history = w._store.save_attention_broadcast_history.call_args.kwargs
    assert history["include_world_body_hold"] is False


def test_live_session_hold_does_not_take_the_chat_slot(monkeypatch) -> None:
    import threading

    from orion.schemas.physical_body import (
        PhysicalBodyLeafV1,
        PhysicalBodyOrionSessionV1,
        PhysicalBodyStateV1,
    )
    from orion.substrate.attention.scoring import open_loop_id
    from orion.substrate.world_body_hold import WorldBodyHold

    monkeypatch.setenv("ATTENTION_WORLD_BODY_ENABLED", "true")
    w = _worker(monkeypatch, world_first=True)
    now = datetime.now(timezone.utc)
    leaf = PhysicalBodyLeafV1(availability="not_fitted", source="test", reason="not_fitted")
    observed = PhysicalBodyLeafV1(availability="observed", observed_at=now, source="test")
    w._world_body_lock = threading.Lock()
    w._world_body_hold = WorldBodyHold()
    w._world_body_received_at = now
    w._world_body_state = PhysicalBodyStateV1(
        event_id="evt-live",
        observed_at=now,
        control_mode="SAFE_IDLE",
        command_owner="none",
        pi=observed,
        uno=observed,
        serial=observed,
        motor_driver=observed,
        battery=leaf,
        e_stop=leaf,
        orion_session=PhysicalBodyOrionSessionV1(
            lease_id="lease-arm-1",
            who="juniper",
            status="live",
            armed_at=now,
            live_at=now,
            expires_at=now + timedelta(minutes=30),
            moves_max=3,
        ),
    )
    w._store.fetch_chat_turn_times.return_value = [
        now - timedelta(days=d, minutes=40) for d in range(1, 7)
    ] + [now - timedelta(minutes=1)]
    before = list(w._world_body_state.model_dump())
    proj = _tick(w)
    assert proj.attended_node_ids == ["world:chat"]
    assert proj.held_open_loop_id == open_loop_id("world:body lease-arm-1")
    assert proj.held_node_ids == ["world:body", "lease-arm-1"]
    assert proj.held_open_loop_id not in [loop.id for loop in proj.frame.open_loops]
    assert w._store.save_attention_broadcast.call_args.kwargs["include_world_body_hold"] is True
    assert list(w._world_body_state.model_dump()) == before


def test_flag_on_reads_chat_and_attends_the_busy_world(monkeypatch) -> None:
    w = _worker(monkeypatch, world_first=True)
    now = datetime.now(timezone.utc)
    w._store.fetch_chat_turn_times.return_value = [
        now - timedelta(days=d, minutes=40) for d in range(1, 7)
    ] + [now - timedelta(minutes=1)]
    proj = _tick(w)
    w._store.fetch_chat_turn_times.assert_called_once()
    assert proj.attended_node_ids == ["world:chat"]
    # The uncalibrated concept node lost to the world instead of winning on pressure.
    assert proj.frame.debug["world_first"]["uncalibrated"] == ["node:concept.hot"]


def test_flag_on_chat_read_failure_is_absent_and_no_winner(monkeypatch) -> None:
    w = _worker(monkeypatch, world_first=True)
    w._store.fetch_chat_turn_times.side_effect = RuntimeError("db down")
    proj = _tick(w)
    assert proj.attended_node_ids == []
    chat = next(c for c in proj.frame.debug["world_first"]["candidates"] if c["source_id"] == "world:chat")
    assert chat["absent"] is True


def test_reading_is_cached_and_can_win_when_chat_is_calm(monkeypatch) -> None:
    w = _worker(monkeypatch, world_first=True)
    w._store.fetch_chat_turn_times.return_value = []
    now = datetime.now(timezone.utc)
    w._store.fetch_accepted_reading_link_events.return_value = [
        (now - timedelta(days=d), f"sub-concept-old-{d}", f"sub-concept-old-{d}-obj")
        for d in range(1, 7)
    ] + [
        (now - timedelta(minutes=i), f"sub-concept-wp-read-{i}", f"sub-concept-wp-read-{i}-obj")
        for i in range(6)
    ]
    first = w._world_first_external_candidates(now)
    second = w._world_first_external_candidates(now + timedelta(seconds=30))
    assert [candidate.source_id for candidate in first] == ["world:chat", "world:reading"]
    assert second[1].evidence_refs == first[1].evidence_refs
    w._store.fetch_accepted_reading_link_events.assert_called_once()
    proj = _tick(w)
    assert proj.attended_node_ids[0] == "world:reading"
    assert any(ref.startswith("sub-concept-wp-read-") for ref in proj.attended_node_ids)


def test_flag_off_never_reads_chat_and_keeps_the_pressure_winner(monkeypatch) -> None:
    w = _worker(monkeypatch, world_first=False)
    proj = _tick(w)
    w._store.fetch_chat_turn_times.assert_not_called()
    assert proj.attended_node_ids == ["node:concept.hot"]
    assert "world_first" not in proj.frame.debug


def test_event_decay_setting_reaches_the_broadcast(monkeypatch) -> None:
    """ATTENTION_EVENT_DECAY_ENABLED is passed into the competition (default on)."""
    import orion.substrate.attention_broadcast as ab

    seen: list[bool] = []
    real = ab.build_substrate_attention_frame

    def spy(*a, **kw):
        seen.append(kw.get("event_decay"))
        return real(*a, **kw)

    for env, expected in ((None, True), ("false", False), ("true", True)):
        if env is None:
            monkeypatch.delenv("ATTENTION_EVENT_DECAY_ENABLED", raising=False)
        else:
            monkeypatch.setenv("ATTENTION_EVENT_DECAY_ENABLED", env)
        w = _worker(monkeypatch, world_first=True)
        w._world_first_external_candidates = lambda now: []
        fake_store = MagicMock()
        fake_store.snapshot.return_value = _snapshot()
        with patch("orion.substrate.graphdb_store.build_substrate_store_from_env", return_value=fake_store), \
                patch.object(ab, "build_substrate_attention_frame", spy):
            w._attention_broadcast_tick()
        assert seen[-1] is expected, env


def _busy_turns(now):
    return [now - timedelta(days=d, minutes=40) for d in range(1, 7)] + [now - timedelta(minutes=1)]


def test_chat_winner_carries_juniper_latest_message(monkeypatch) -> None:
    w = _worker(monkeypatch, world_first=True)
    now = datetime.now(timezone.utc)
    w._store.fetch_chat_turn_times.return_value = _busy_turns(now)
    w._store.fetch_latest_chat_turn.return_value = ("turn-9", now - timedelta(minutes=1), "what did you see today?")
    proj = _tick(w)
    assert proj.attended_node_ids == ["world:chat"]
    loop = next(l for l in proj.frame.open_loops if l.id == proj.selected_open_loop_id)
    assert loop.description == "Juniper is talking"
    assert loop.provenance["world_evidence"]["message_excerpt"] == "what did you see today?"
    assert loop.provenance["world_evidence"]["chat_turn_id"] == "turn-9"


def test_latest_message_read_failure_keeps_the_winner_without_evidence(monkeypatch) -> None:
    w = _worker(monkeypatch, world_first=True)
    now = datetime.now(timezone.utc)
    w._store.fetch_chat_turn_times.return_value = _busy_turns(now)
    w._store.fetch_latest_chat_turn.side_effect = RuntimeError("db down")
    proj = _tick(w)
    assert proj.attended_node_ids == ["world:chat"]
    loop = next(l for l in proj.frame.open_loops if l.id == proj.selected_open_loop_id)
    assert "world_evidence" not in loop.provenance


def test_latest_message_not_read_when_no_turn_in_the_window(monkeypatch) -> None:
    w = _worker(monkeypatch, world_first=True)
    now = datetime.now(timezone.utc)
    w._store.fetch_chat_turn_times.return_value = [now - timedelta(days=d, minutes=40) for d in range(1, 7)]
    _tick(w)
    w._store.fetch_latest_chat_turn.assert_not_called()


# --- world:play (game company patch 4) -------------------------------------------------------------------------


def _play_inputs(now):
    from orion.attention.world_first import PlaySitting, PlayWatch

    week = [PlaySitting(f"b{d}", now - timedelta(days=d, hours=3), now - timedelta(days=d, hours=2), backfilled=True,
                        ended_at=now - timedelta(days=d, hours=2)) for d in range(1, 7)]
    live = PlaySitting("S1", now - timedelta(minutes=25), now - timedelta(seconds=20), game_title="Crystalis")
    watch = PlayWatch(mode="on", newest_note_at=now - timedelta(seconds=30), newest_note="A hero walks east.")
    return week + [live], watch, None


def test_play_is_read_cached_and_wins_a_calm_broadcast_while_orion_watches(monkeypatch) -> None:
    w = _worker(monkeypatch, world_first=True, play=True)
    now = datetime.now(timezone.utc)
    w._store.fetch_chat_turn_times.return_value = []
    w._store.fetch_accepted_reading_link_events.return_value = []
    w._store.fetch_play_inputs.side_effect = lambda now: _play_inputs(now)
    first = w._world_first_external_candidates(now)
    w._world_first_external_candidates(now + timedelta(seconds=10))
    assert [c.source_id for c in first] == ["world:chat", "world:play", "world:reading"]
    assert w._store.fetch_play_inputs.call_count == 1
    proj = _tick(w)
    assert proj.attended_node_ids[:2] == ["world:play", "retro_sitting:S1"]


def test_a_play_read_failure_is_absent_never_calm(monkeypatch) -> None:
    w = _worker(monkeypatch, world_first=True, play=True)
    w._store.fetch_chat_turn_times.return_value = []
    w._store.fetch_accepted_reading_link_events.return_value = []
    w._store.fetch_play_inputs.side_effect = RuntimeError("db down")
    [play] = [c for c in w._world_first_external_candidates(datetime.now(timezone.utc)) if c.source_id == "world:play"]
    assert play.absent and play.absent_reason == "retro_sitting unreadable (RuntimeError)"


def test_play_off_never_reads_the_sitting_table(monkeypatch) -> None:
    w = _worker(monkeypatch, world_first=True, play=False)
    w._store.fetch_chat_turn_times.return_value = []
    w._store.fetch_accepted_reading_link_events.return_value = []
    ids = [c.source_id for c in w._world_first_external_candidates(datetime.now(timezone.utc))]
    assert "world:play" not in ids and not w._store.fetch_play_inputs.called


def test_the_play_flag_ships_on(monkeypatch) -> None:
    monkeypatch.delenv("ATTENTION_WORLD_PLAY_ENABLED", raising=False)
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/unused")
    import app.settings as settings_mod

    settings_mod._settings = None
    assert settings_mod.get_settings().attention_world_play_enabled is True
    settings_mod._settings = None


def test_a_broadcast_play_win_resets_its_hunger_for_the_next_tick(monkeypatch) -> None:
    """Hunger (2026-11-25): the broadcast records its own play win, so the next tick's pull starts from 0."""
    w = _worker(monkeypatch, world_first=True, play=True)
    w._store.fetch_chat_turn_times.return_value = []
    w._store.fetch_accepted_reading_link_events.return_value = []
    w._store.fetch_play_inputs.side_effect = lambda now: _play_inputs(now)
    proj = _tick(w)
    assert proj.attended_node_ids[:2] == ["world:play", "retro_sitting:S1"]
    won_at = w._world_play_hunger_clock().last_won_at("S1")
    assert won_at is not None
    [play] = [c for c in w._world_first_external_candidates(won_at) if c.source_id == "world:play"]
    assert play.hunger == 0.0 and play.hunger_unfed_sec == 0.0


def test_the_play_hunger_flag_ships_on_and_off_restores_the_band_rule(monkeypatch) -> None:
    monkeypatch.delenv("ATTENTION_WORLD_PLAY_HUNGER_ENABLED", raising=False)
    w = _worker(monkeypatch, world_first=True, play=True)
    assert w._settings.attention_world_play_hunger_enabled is True
    monkeypatch.setenv("ATTENTION_WORLD_PLAY_HUNGER_ENABLED", "false")
    w = _worker(monkeypatch, world_first=True, play=True)
    assert w._settings.attention_world_play_hunger_enabled is False
    w._store.fetch_chat_turn_times.return_value = []
    w._store.fetch_accepted_reading_link_events.return_value = []
    w._store.fetch_play_inputs.side_effect = lambda now: _play_inputs(now)
    [play] = [c for c in w._world_first_external_candidates(datetime.now(timezone.utc)) if c.source_id == "world:play"]
    assert play.hunger is None
    import app.settings as settings_mod

    settings_mod._settings = None


def test_play_hunger_does_not_reset_when_the_selected_loop_is_not_play(monkeypatch) -> None:
    """The ranking's top can still lose the broadcast's selection (a goal loop, a terminal verdict, "none"):
    hunger resets only on what attention actually selected (``attended_node_ids``)."""
    import orion.substrate.attention_broadcast as ab

    real = ab.broadcast_projection_from_frame

    def not_play(frame):
        proj = real(frame)
        return proj.model_copy(update={"attended_node_ids": ["node:concept.hot"]})

    monkeypatch.setattr(ab, "broadcast_projection_from_frame", not_play)
    w = _worker(monkeypatch, world_first=True, play=True)
    w._store.fetch_chat_turn_times.return_value = []
    w._store.fetch_accepted_reading_link_events.return_value = []
    w._store.fetch_play_inputs.side_effect = lambda now: _play_inputs(now)
    _tick(w)
    assert w._world_play_hunger_clock().last_won_at("S1") is None
