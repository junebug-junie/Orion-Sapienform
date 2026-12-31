"""A long garbage-collection pause is named in Hub's log; a short one is not."""
import gc
import logging

from scripts import gc_pause_log


def test_only_a_long_pause_is_logged(caplog):
    ticks = iter([10.0, 10.1, 20.0, 32.2])
    on_gc = gc_pause_log.make_callback(clock=lambda: next(ticks))
    with caplog.at_level(logging.WARNING, logger="orion-hub.gc_pause"):
        for _ in range(2):
            on_gc("start", {"generation": 2})
            on_gc("stop", {"generation": 2, "collected": 7})
    assert [r.getMessage() for r in caplog.records] == ["hub_gc_pause sec=12.2 generation=2 collected=7"]


def test_a_stop_without_a_start_is_not_a_pause(caplog):
    """A collection already running at install() sends only its stop. The clock counts from boot, so
    measuring from zero would log a pause of days."""
    ticks = iter([900_000.0, 900_000.1, 900_050.0])
    on_gc = gc_pause_log.make_callback(clock=lambda: next(ticks))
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
