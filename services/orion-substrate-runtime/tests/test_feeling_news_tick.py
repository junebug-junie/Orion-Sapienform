"""node:substrate.feeling: one 1.0 per new feeling_transition, then carried, then 0.0."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from orion.feeling.attention import FEELING_NEWS_REDIS_KEY, FEELING_NODE_ID


def _now():
    return datetime.now(timezone.utc)


class _Redis:
    def __init__(self, payload):
        self.payload = payload

    def get(self, key):
        assert key == FEELING_NEWS_REDIS_KEY
        return self.payload


def _worker(*, enabled=True, history_rows=500, event_times=(), news=None):
    from app.worker import BiometricsSubstrateWorker

    w = object.__new__(BiometricsSubstrateWorker)
    w._settings = SimpleNamespace(
        feeling_attention_enabled=enabled,
        orion_bus_url="redis://unused",
    )
    w.writes, w.recorded = [], []
    w._store = SimpleNamespace(
        fetch_alarm_event_times=lambda node_id, since: list(event_times),
        count_alarm_signal_history=lambda node_id, since: history_rows,
    )
    w._write_signal_node = lambda **kw: w.writes.append(kw) or True
    w._write_signal_history = lambda rows: w.recorded.extend(rows) or True
    w._feeling_redis = _Redis(json.dumps(news) if news is not None else None)
    return w


def _news(tid="feeling_tx:onset:1", at=None):
    at = at or _now()
    return {"transition_id": tid, "kind": "onset", "at": at.isoformat(), "valence": -0.5, "activation": 0.2}


def test_flag_off_writes_nothing(monkeypatch):
    monkeypatch.setenv("SUBSTRATE_WRITE_PREDICTION_ERROR_NODES", "true")
    w = _worker(enabled=False, news=_news())
    w._feeling_attention_tick()
    assert w.writes == [] and w.recorded == []


def test_new_news_writes_one_then_holds_then_rests(monkeypatch):
    monkeypatch.setenv("SUBSTRATE_WRITE_PREDICTION_ERROR_NODES", "true")
    w = _worker(news=_news())
    w._feeling_attention_tick()
    (write,) = w.writes
    assert write["node_id"] == FEELING_NODE_ID and write["value"] == 1.0
    assert w.recorded == [(FEELING_NODE_ID, w.recorded[0][1], 1.0)]
    w._feeling_attention_tick()
    assert len(w.writes) == 1
    w._feeling_last_event_at = w._feeling_last_event_at - timedelta(seconds=301)
    w._feeling_attention_tick()
    assert w.writes[-1]["value"] == 0.0 and len(w.recorded) == 1


def test_stale_news_does_not_fire_after_restart(monkeypatch):
    monkeypatch.setenv("SUBSTRATE_WRITE_PREDICTION_ERROR_NODES", "true")
    old = _now() - timedelta(hours=3)
    w = _worker(news=_news(at=old), event_times=())
    w._feeling_attention_tick()
    assert [x["value"] for x in w.writes] == [0.0]
    assert w.recorded == []


def test_a_failed_node_write_is_tried_again_and_leaves_no_false_record(monkeypatch):
    monkeypatch.setenv("SUBSTRATE_WRITE_PREDICTION_ERROR_NODES", "true")
    w = _worker(news=_news())
    good, w._write_signal_node = w._write_signal_node, lambda **kw: False
    w._feeling_attention_tick()
    assert w.recorded == [], "history must not say it fired when Attention never saw it"
    w._write_signal_node = good
    w._feeling_attention_tick()
    assert [x["value"] for x in w.writes] == [1.0] and len(w.recorded) == 1


def test_restart_inside_the_window_does_not_fire_the_same_transition_twice(monkeypatch):
    monkeypatch.setenv("SUBSTRATE_WRITE_PREDICTION_ERROR_NODES", "true")
    news = _news(at=_now() - timedelta(seconds=100))
    w = _worker(news=news, event_times=[_now() - timedelta(seconds=80)])  # fired, then the service restarted
    w._feeling_attention_tick()
    assert w.writes == [] and w.recorded == []  # the graph still carries the first 1.0
    w._feeling_last_event_at -= timedelta(seconds=300)
    w._feeling_attention_tick()
    assert [x["value"] for x in w.writes] == [0.0] and w.recorded == []


def test_news_that_came_while_the_service_was_down_still_fires(monkeypatch):
    monkeypatch.setenv("SUBSTRATE_WRITE_PREDICTION_ERROR_NODES", "true")
    w = _worker(news=_news(at=_now() - timedelta(seconds=60)), event_times=[_now() - timedelta(minutes=45)])
    w._feeling_attention_tick()
    assert [x["value"] for x in w.writes] == [1.0] and len(w.recorded) == 1


def test_warming_history_drops_the_transition_and_names_it(monkeypatch, caplog):
    monkeypatch.setenv("SUBSTRATE_WRITE_PREDICTION_ERROR_NODES", "true")
    w = _worker(history_rows=10, news=_news())
    with caplog.at_level("INFO"):
        w._feeling_attention_tick()
        w._feeling_attention_tick()
    assert {x["value"] for x in w.writes} == {0.0}
    assert w.recorded == []
    [said] = [r.getMessage() for r in caplog.records if "substrate_feeling_news_dropped" in r.getMessage()]
    assert "transition_id=feeling_tx:onset:1 reason=warming history_rows=10" in said


def test_a_restart_does_not_warm_again(monkeypatch):
    """The count is read from the stored history, so a new process with a warm table fires on its first tick."""
    monkeypatch.setenv("SUBSTRATE_WRITE_PREDICTION_ERROR_NODES", "true")
    asked = []
    w = _worker(news=_news())
    w._store.count_alarm_signal_history = lambda node_id, since: asked.append(_now() - since) or 200
    w._feeling_attention_tick()
    assert [x["value"] for x in w.writes] == [1.0]
    assert asked[0] >= timedelta(days=6, hours=23)
