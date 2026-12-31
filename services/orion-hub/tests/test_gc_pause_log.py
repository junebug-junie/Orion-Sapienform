"""Hub's garbage collections stay short, each long one is named, and nothing is stranded for more than a day."""
import gc
import importlib.util
import logging
import pathlib
import time
import weakref
from datetime import datetime, timedelta, timezone

import pytest

from scripts import gc_pause_log


@pytest.fixture(autouse=True)
def _gc_as_it_was():
    before = list(gc.callbacks)
    yield
    gc.callbacks[:] = before
    gc.unfreeze()


@pytest.fixture
def log(caplog):
    caplog.set_level(logging.INFO, logger="orion-hub.gc_pause")
    return lambda: [r.getMessage() for r in caplog.records]


def _watch(ticks, set_aside=lambda: None, **kw):
    ticks = iter(ticks)
    return gc_pause_log.GcWatch(clock=lambda: next(ticks), set_aside=set_aside, **kw)


def _collect(watch, generation, collected=0):
    watch.on_gc("start", {"generation": generation})
    watch.on_gc("stop", {"generation": generation, "collected": collected})


def test_only_a_long_pause_is_named(log):
    watch = _watch([10.0, 10.1, 20.0, 21.2])
    _collect(watch, 1)
    _collect(watch, 1, collected=7)
    watch.tick()
    assert log() == ["hub_gc_pause sec=1.2 generation=1 collected=7"]


def test_a_stop_without_a_start_is_not_a_pause(log):
    """A collection already running at install() sends only its stop. The clock counts from boot, so
    measuring from zero would log a pause of days."""
    watch = _watch([900_000.0, 900_000.1, 900_050.0])
    stop = {"generation": 2, "collected": 7}
    watch.on_gc("stop", stop)
    watch.on_gc("start", {"generation": 2})
    watch.on_gc("stop", stop)
    watch.on_gc("stop", stop)  # an old start is never measured twice
    watch.tick()
    assert log() == []


def test_only_a_slow_full_collection_sets_its_survivors_aside(log):
    asides = []
    watch = _watch([0.0, 0.1, 1.0, 1.3, 2.0, 2.3, 2.3, 2.31], set_aside=lambda: asides.append(1))
    for generation, expected in ((2, 0), (1, 0), (2, 1)):  # fast full, slow young, slow full
        _collect(watch, generation)
        assert len(asides) == expected
    watch.tick()
    # Each time is named, so silence never means "fixed" when it means "not running".
    assert len(log()) == 1
    assert log()[0].startswith("hub_gc_set_aside pause_sec=0.30 set_aside_sec=0.010 times=1 rss_mb=")
    assert " let_go_or_start=20" in log()[0]  # any later line proves when the last let-go ran


def test_nothing_is_logged_inside_a_collection(log):
    """A collection can start inside a log write; a log lock taken there can hang Hub."""
    watch = _watch([0.0, 12.0, 12.0, 12.0])
    _collect(watch, 2)
    assert log() == []
    watch.tick()
    assert len(log()) == 2


@pytest.mark.parametrize("started_hour", [9, 11, 16])
def test_everything_is_let_go_every_night_with_no_slow_collection(monkeypatch, started_hour):
    nights = []
    monkeypatch.setattr(gc_pause_log.gc, "unfreeze", lambda: nights.append(t[0]))
    monkeypatch.setattr(gc_pause_log.gc, "collect", lambda: 0)
    start = datetime(2026, 12, 31, started_hour, 30, tzinfo=timezone.utc)
    t = [start]
    watch = gc_pause_log.GcWatch(now=lambda: t[0])
    for _ in range(72 * 6):
        t[0] += timedelta(minutes=10)
        watch.tick()
    assert [(n.hour, n.minute) for n in nights] == [(11, 30)] * 3
    assert nights[0] - start <= timedelta(hours=24)


def test_memory_that_rises_three_nights_running_is_a_warning(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="orion-hub.gc_pause")
    monkeypatch.setattr(gc_pause_log.gc, "collect", lambda: 5)
    t = [datetime(2026, 12, 31, 12, 0, tzinfo=timezone.utc)]
    watch = gc_pause_log.GcWatch(now=lambda: t[0])
    after = [13_000, 13_100, 13_250, 13_400, 13_410]  # the last night grew too little to count
    for mb in after:
        monkeypatch.setattr(gc_pause_log, "_rss_mb", lambda mb=mb: mb)
        t[0] += timedelta(days=1)
        watch.tick()
    lines = [r for r in caplog.records if "hub_gc_let_go" in r.getMessage()]
    assert [r.getMessage().rsplit("rising_nights=")[1] for r in lines] == ["0", "1", "2", "3", "0"]
    assert [r.levelno == logging.WARNING for r in lines] == [False, False, False, True, False]


def test_the_let_go_line_is_the_one_the_live_check_reads(monkeypatch, log):
    path = pathlib.Path(__file__).resolve().parents[3] / "scripts" / "check_hub_freezes.py"
    spec = importlib.util.spec_from_file_location("check_hub_freezes", path)
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    t = [datetime(2026, 12, 31, 9, 0, tzinfo=timezone.utc)]
    watch = gc_pause_log.GcWatch(now=lambda: t[0])
    gc.freeze()
    monkeypatch.setattr(gc_pause_log.gc, "collect", lambda: 123)
    t[0] += timedelta(hours=3)
    watch.tick()
    found = check.LET_GO.search(log()[-1])
    assert int(found[2]) > 0 and found[3] == "123"


def test_ordinary_garbage_is_not_counted_as_stranded(log):
    class Node:
        pass

    def cycles(n):
        for _ in range(n):
            node = Node()
            node.me = node

    t = [datetime(2026, 12, 31, 9, 0, tzinfo=timezone.utc)]
    watch = gc_pause_log.GcWatch(now=lambda: t[0])
    gc.callbacks.clear()  # another test may have started Hub, whose watch sets things aside too
    gc.disable()
    try:
        gc.unfreeze()
        while gc.collect():  # one collection can leave garbage that its finalizers made
            pass
        cycles(1000)
        gc.freeze()  # these 1,000 are stranded
        cycles(50_000)  # these are ordinary
        t[0] += timedelta(hours=3)
        watch.tick()
    finally:
        gc.enable()
    freed, ordinary = (int(log()[-1].split(f" {k}=")[1].split()[0]) for k in ("freed", "ordinary"))
    # Wide on purpose: in a full test run a few thousand objects of other tests die in between.
    assert 1000 <= freed < 25_000 and ordinary >= 50_000


def test_a_stranded_cycle_is_freed_by_the_nightly_let_go():
    class Node:
        pass

    t = [datetime(2026, 12, 31, 9, 0, tzinfo=timezone.utc)]
    watch = gc_pause_log.GcWatch(now=lambda: t[0])
    node = Node()
    node.me = node
    ref = weakref.ref(node)
    gc.freeze()
    del node
    gc.collect()
    assert ref() is not None  # this is the leak
    t[0] += timedelta(hours=3)
    watch.tick()
    assert ref() is None


def test_after_a_set_aside_a_full_collection_is_much_shorter(monkeypatch):
    class Node:
        pass

    def timed():
        t = time.perf_counter()
        gc.collect()
        return time.perf_counter() - t

    monkeypatch.setattr(gc_pause_log, "SET_ASIDE_SEC", 0.0)
    graph = [[Node()] for _ in range(300_000)]
    ref = weakref.ref(graph[0][0])
    walked = min(timed() for _ in range(3))
    watch = gc_pause_log.install()
    after = min(timed() for _ in range(3))
    watch.stop()
    assert after < walked / 3
    del graph
    assert ref() is None  # a replaced graph still leaves memory


def test_a_stopped_watch_leaves_nothing_behind(monkeypatch):
    """Its thread reads the real clock: left behind, it would do the nightly let-go inside another test."""
    monkeypatch.setattr(gc_pause_log, "WATCH_SEC", 0.01)
    watch = gc_pause_log.install()
    assert watch.thread.is_alive() and watch.on_gc in gc.callbacks
    watch.stop()
    watch.thread.join(5)
    assert not watch.thread.is_alive() and watch.on_gc not in gc.callbacks
    watch.stop()  # twice is fine


def test_what_loaded_before_the_start_is_set_aside_before_it_is_walked(monkeypatch):
    """Hub's graphs load on import. The other order would walk them all, for 8 s."""
    order = []
    monkeypatch.setattr(gc_pause_log.gc, "freeze", lambda: order.append("freeze"))
    monkeypatch.setattr(gc_pause_log.gc, "collect", lambda: order.append("collect") or 0)
    gc_pause_log.install().stop()
    assert order == ["freeze", "collect"]


def test_hubs_shutdown_stops_the_watch():
    source = (pathlib.Path(gc_pause_log.__file__).parent / "main.py").read_text()
    shutdown = source.split("async def shutdown_event()")[1]
    assert "app.state.gc_watch = gc_pause_log.install()" in source and "gc_watch.stop()" in shutdown


def test_a_full_walk_does_not_make_the_next_collection_long():
    """Python waits for a quarter of the last walk before the next one. After a walk of the whole heap
    that quarter is a pause by itself, so the watch follows each set-aside with a short collection."""
    watch = gc_pause_log.GcWatch()
    heap = [[i] for i in range(2_000_000)]

    def grow():
        """Objects waiting for a full collection when the next one starts."""
        seen, more = [], []
        hook = lambda phase, info: seen.append(len(more)) if phase == "start" and info["generation"] == 2 else None
        gc.callbacks.append(hook)
        while not seen and len(more) < 1_000_000:
            more.append([1])
        gc.callbacks.remove(hook)
        return len(more)

    gc.callbacks.clear()  # another test may have started Hub
    gc.collect()
    gc.freeze()
    without = grow()
    gc.unfreeze()
    gc.collect()
    gc.freeze()
    watch._notes.append((8.0, 2, 0, 0.0))  # what on_gc notes after such a walk
    watch.tick()
    assert grow() < without / 2 and len(heap) == 2_000_000
