"""A feeling that wins attention: its id is in the contest row, and Redis hands it on once (design 2026-12-30-noticing-a-feeling)."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from test_worker_world_first_broadcast import _tick, _worker  # first: it puts the repo root on the path

import orion.substrate.attention_broadcast as broadcast
from orion.feeling.attention import FEELING_NEWS_REDIS_KEY, FEELING_NODE_ID, FEELING_WON_REDIS_KEY, WON_ID_KEY


class _Redis:
    def __init__(self, news=None, won=None, broken=False):
        self.data = {FEELING_NEWS_REDIS_KEY: news and json.dumps(news), FEELING_WON_REDIS_KEY: won and json.dumps(won)}
        self.broken, self.sets = broken, []

    def get(self, key):
        return self.data[key]

    def set(self, key, value, ex=None):
        if self.broken:
            raise ConnectionError("down")
        self.data[key] = value
        self.sets.append((key, json.loads(value), ex))


def _news(tid="feeling_tx:onset:1", age=60):
    at = datetime.now(timezone.utc) - timedelta(seconds=age)
    return {"transition_id": tid, "kind": "onset", "at": at.isoformat(), "valence": -0.5, "activation": 0.2, "size": 0.6,
            "direction": "down", "causes": ["need_rising:horizon"]}


def _contest(w, *, selected):
    """One real contest tick, with ``selected`` as what the final choice attended."""
    real = broadcast.broadcast_projection_from_frame

    def choose(frame):
        got = real(frame)
        got.attended_node_ids = selected
        return got

    w._store.fetch_chat_turn_times.return_value = []
    with patch.object(broadcast, "broadcast_projection_from_frame", choose):
        projection = _tick(w)
    # The very object that becomes the stored row.
    assert w._store.save_attention_broadcast_history.call_args.args[0] is projection
    return projection.frame.debug["world_first"]


def _pulsing(monkeypatch, redis, *, fired=None):
    monkeypatch.setenv("SUBSTRATE_WRITE_PREDICTION_ERROR_NODES", "true")
    w = _worker(monkeypatch, world_first=True)
    w._feeling_redis = redis
    w._store.fetch_alarm_event_times.return_value = [fired] if fired else []
    w._store.count_alarm_signal_history.return_value = 500
    w._write_signal_node = lambda **kw: True
    w._write_signal_history = lambda rows: True
    w._feeling_attention_tick()
    return w


def test_a_win_names_its_feeling_in_the_row_and_hands_on_facts_only(monkeypatch):
    news, redis = _news(), None
    redis = _Redis(news)
    w = _pulsing(monkeypatch, redis)
    assert _contest(w, selected=[FEELING_NODE_ID])[WON_ID_KEY] == news["transition_id"]
    [(key, won, ttl)] = redis.sets
    assert key == FEELING_WON_REDIS_KEY and ttl == 2400
    assert set(won) == {"transition_id", "kind", "at", "won_at", "direction", "causes"}
    assert won["at"] == news["at"] and won["causes"] == news["causes"] and won["direction"] == "down"
    # A second contest won by the same feeling names it in its row, and hands nothing on.
    assert _contest(w, selected=[FEELING_NODE_ID])[WON_ID_KEY] == news["transition_id"]
    assert len(redis.sets) == 1


@pytest.mark.parametrize("selected", [["world:chat"], []])
def test_ranking_first_is_not_a_win(monkeypatch, selected):
    redis = _Redis(_news())
    assert WON_ID_KEY not in _contest(_pulsing(monkeypatch, redis), selected=selected)
    assert redis.sets == []


def test_switched_off_the_row_and_redis_are_as_before(monkeypatch):
    monkeypatch.setenv("FEELING_NOTICED_ENABLED", "false")
    redis = _Redis(_news())
    assert WON_ID_KEY not in _contest(_pulsing(monkeypatch, redis), selected=[FEELING_NODE_ID])
    assert redis.sets == []


def test_after_a_restart_the_pulse_still_has_its_name_and_is_not_handed_on_twice(monkeypatch):
    news = _news(age=100)
    fired = datetime.now(timezone.utc) - timedelta(seconds=80)
    redis = _Redis(news)
    assert _contest(_pulsing(monkeypatch, redis, fired=fired), selected=[FEELING_NODE_ID])[WON_ID_KEY] == news["transition_id"]
    assert len(redis.sets) == 1
    again = _pulsing(monkeypatch, redis, fired=fired)
    _contest(again, selected=[FEELING_NODE_ID])
    assert len(redis.sets) == 1


def test_newer_news_that_made_no_pulse_never_names_the_win(monkeypatch):
    redis = _Redis(_news("feeling_tx:onset:old"))
    w = _pulsing(monkeypatch, redis)
    redis.data[FEELING_NEWS_REDIS_KEY] = json.dumps(_news("feeling_tx:onset:new"))  # read by no tick yet
    assert _contest(w, selected=[FEELING_NODE_ID])[WON_ID_KEY] == "feeling_tx:onset:old"


def test_a_pulse_that_is_over_or_unknown_is_never_guessed(monkeypatch, caplog):
    redis = _Redis(_news())
    w = _pulsing(monkeypatch, redis)
    w._feeling_pulse = (w._feeling_pulse[0], datetime.now(timezone.utc) - timedelta(minutes=10))
    assert WON_ID_KEY not in _contest(w, selected=[FEELING_NODE_ID])
    w._feeling_pulse = None
    assert WON_ID_KEY not in _contest(w, selected=[FEELING_NODE_ID])
    assert redis.sets == [] and "substrate_feeling_won_unnamed" in caplog.text


def test_a_failed_redis_write_is_logged_and_the_contest_goes_on(monkeypatch, caplog):
    w = _pulsing(monkeypatch, _Redis(_news(), broken=True))
    with caplog.at_level("INFO"):
        _contest(w, selected=[FEELING_NODE_ID])
    assert "substrate_feeling_won_write_failed" in caplog.text
    assert "substrate_attention_broadcast_completed" in caplog.text


def test_a_contest_that_left_no_row_hands_nothing_on(monkeypatch):
    redis = _Redis(_news())
    w = _pulsing(monkeypatch, redis)
    w._store.save_attention_broadcast_history.side_effect = RuntimeError("no row")
    _contest(w, selected=[FEELING_NODE_ID])
    assert redis.sets == []
