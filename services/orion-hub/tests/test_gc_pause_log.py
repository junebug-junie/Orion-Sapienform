"""A long garbage-collection pause is named in Hub's log; a short one is not."""
import gc
import logging
import weakref

from scripts import gc_pause_log


def test_only_a_long_pause_is_logged(caplog):
    ticks = iter([10.0, 10.1, 20.0, 32.2])
    on_gc = gc_pause_log.make_callback(clock=lambda: next(ticks), set_aside=lambda: None)
    with caplog.at_level(logging.WARNING, logger="orion-hub.gc_pause"):
        for _ in range(2):
            on_gc("start", {"generation": 2})
            on_gc("stop", {"generation": 2, "collected": 7})
    assert [r.getMessage() for r in caplog.records] == ["hub_gc_pause sec=12.2 generation=2 collected=7"]


def test_a_stop_without_a_start_is_not_a_pause(caplog):
    """A collection already running at install() sends only its stop. The clock counts from boot, so
    measuring from zero would log a pause of days."""
    ticks = iter([900_000.0, 900_000.1, 900_050.0])
    on_gc = gc_pause_log.make_callback(clock=lambda: next(ticks), set_aside=lambda: None)
    stop = {"generation": 2, "collected": 7}
    with caplog.at_level(logging.WARNING, logger="orion-hub.gc_pause"):
        on_gc("stop", stop)
        on_gc("start", {"generation": 2})
        on_gc("stop", stop)
        on_gc("stop", stop)  # an old start is never measured twice
    assert caplog.records == []


def test_install_is_called_by_a_real_collection(monkeypatch, caplog):
    monkeypatch.setattr(gc_pause_log, "LONG_PAUSE_SEC", 0.0)
    before = list(gc.callbacks)
    try:
        gc_pause_log.install()
        with caplog.at_level(logging.WARNING, logger="orion-hub.gc_pause"):
            gc.collect()
    finally:
        gc.callbacks[:] = before
    assert any("generation=2" in r.getMessage() for r in caplog.records)


def test_only_a_slow_full_collection_sets_its_survivors_aside():
    ticks = iter([0.0, 0.1, 1.0, 1.3, 2.0, 2.3])
    asides = []
    on_gc = gc_pause_log.make_callback(clock=lambda: next(ticks), set_aside=lambda: asides.append(1))
    for generation, expected in ((2, 0), (1, 0), (2, 1)):  # fast full, slow young, slow full
        on_gc("start", {"generation": generation})
        on_gc("stop", {"generation": generation, "collected": 0})
        assert len(asides) == expected


def test_what_was_set_aside_is_not_walked_again_and_is_still_freed(monkeypatch):
    """The point of it: a big graph costs one collection, and a replaced one still leaves memory."""
    class Node:
        pass

    monkeypatch.setattr(gc_pause_log, "SET_ASIDE_SEC", 0.0)
    before = list(gc.callbacks)
    graph = [Node() for _ in range(1000)]
    ref = weakref.ref(graph[0])
    try:
        gc_pause_log.install()
        gc.collect()
        assert gc.get_freeze_count() >= 1000
        assert not any(o is graph for o in gc.get_objects())  # a collection walks only these
        del graph
        assert ref() is None
    finally:
        gc.callbacks[:] = before
        gc.unfreeze()
