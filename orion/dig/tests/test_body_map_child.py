"""The live atlas is rebuilt in a child process, one rebuild at a time (issue #5219).

The builders below are module-level: ``spawn`` sends them to the child by name.
"""
from __future__ import annotations

import gc
import logging
import multiprocessing
import os
import threading
import time

import pytest

import orion.dig.body_map as bm


def _who_built():
    return {"pid": os.getpid(), "gc": gc.isenabled(), "uri": os.environ.get("FALKORDB_URI")}


def _raises():
    raise RuntimeError("graph down")


def _dies():
    os._exit(7)


def _hangs():
    time.sleep(120)


def _real_builder_on_a_small_body():
    """The builder the live path uses (``_try_atlas``), with only the graph and code scan replaced."""
    import orion.dig.__main__ as dig
    from orion.body_atlas.tests.test_portrait import portrait_body

    dig._live_atlas = lambda: portrait_body()
    return bm._try_atlas()


def _real_ledger_path():
    """``_try_atlas`` with the real id ledger, under the caller's ORION_FCC home."""
    import orion.dig.__main__ as dig
    from orion.body_atlas.tests.test_organ_ids import _atlas

    dig._build_live_atlas = _atlas
    return bm._try_atlas()


def _no_child_left() -> bool:
    return not [p for p in multiprocessing.active_children() if p.name == "body-map-rebuild"]


@pytest.fixture(autouse=True)
def _cold(monkeypatch):
    monkeypatch.setattr(bm, "_atlas_cache", None)
    monkeypatch.setattr(bm, "_rebuild", None)
    monkeypatch.setattr(bm, "_no_rebuild_before", 0.0)


def test_the_rebuild_runs_in_another_process_with_the_callers_environment(monkeypatch):
    # The service sets FALKORDB_URI just before the call (publish_atlas_env).
    monkeypatch.setenv("FALKORDB_URI", "redis://set-late:6379")
    built = bm._atlas_in_child(_who_built)
    assert built["pid"] != os.getpid()
    assert built["gc"] is False and gc.isenabled()
    assert built["uri"] == "redis://set-late:6379"
    assert _no_child_left()


def test_a_cache_miss_uses_the_child(monkeypatch):
    """The live path, not only the helper: an unreachable graph is refused in the child, never here."""
    monkeypatch.delenv("FALKORDB_URI", raising=False)

    def here():
        raise AssertionError("the atlas was built in the calling process")

    monkeypatch.setattr("orion.dig.__main__._live_atlas", here)
    seen = []
    real = bm._atlas_in_child
    monkeypatch.setattr(bm, "_atlas_in_child", lambda: seen.append(1) or real(_who_built))
    assert bm._cached_live_atlas()["pid"] != os.getpid()
    assert seen == [1]


def test_a_real_atlas_comes_back_whole():
    from orion.body_atlas.model import BodyAtlasV1

    atlas = bm._atlas_in_child(_real_builder_on_a_small_body)
    assert isinstance(atlas, BodyAtlasV1)
    assert atlas.parts and atlas.organs


def test_the_child_writes_the_organ_id_ledger(monkeypatch, tmp_path):
    import orion.dig.__main__ as dig
    from orion.body_atlas import organ_ids

    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    ledger = dig.organ_ids_path()
    assert tmp_path in ledger.parents and not ledger.exists()
    atlas = bm._atlas_in_child(_real_ledger_path)
    records, skipped = organ_ids.load(ledger)
    assert skipped == 0
    assert {r.organ_id for r in records} == {o.organ_id for o in atlas.organs if len(o.members) > 1} != set()


def test_a_slow_rebuild_keeps_its_whole_time_in_the_cache(monkeypatch):
    """Counted from when the map is ready, not from when the rebuild began."""
    monkeypatch.setattr(bm, "_atlas_in_child", lambda: time.sleep(0.4) or object())
    bm._cached_live_atlas()
    assert time.monotonic() - bm._atlas_cache[0] < 0.3


def test_callers_that_waited_together_share_one_importer_scan(monkeypatch, tmp_path):
    calls = []

    def scan(_root, _shared):
        calls.append(1)
        time.sleep(0.3)
        return {}

    monkeypatch.setattr(bm, "_importer_cache", {})
    monkeypatch.setattr("orion.body_atlas.field_notes.orion_importers", scan)
    threads = [threading.Thread(target=bm._cached_importers, args=(tmp_path, {"dig"})) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert len(calls) == 1


@pytest.mark.parametrize("build, said", [(_raises, "graph down"), (_dies, "exit_code=7")])
def test_a_failed_child_reads_as_unavailable_and_says_why(build, said, caplog):
    with caplog.at_level(logging.WARNING, logger="orion.dig.body_map"):
        assert bm._atlas_in_child(build) is None
    assert said in caplog.text
    assert _no_child_left()


def test_a_child_past_the_limit_is_killed(caplog):
    started = time.monotonic()
    with caplog.at_level(logging.WARNING, logger="orion.dig.body_map"):
        assert bm._atlas_in_child(_hangs, limit_sec=0.5) is None
    assert time.monotonic() - started < 30
    assert "body_map_rebuild_killed" in caplog.text
    assert _no_child_left()


def test_after_a_kill_no_new_rebuild_starts_for_a_while(monkeypatch, caplog):
    """A host too slow for the limit must not spend every round on a rebuild that will be killed."""
    calls = []
    real = bm._atlas_in_child

    def killed():
        calls.append(1)
        return real(_hangs, limit_sec=0.5)

    monkeypatch.setattr(bm, "_atlas_in_child", killed)
    with caplog.at_level(logging.WARNING, logger="orion.dig.body_map"):
        assert bm._cached_live_atlas() is None
        assert bm._cached_live_atlas() is None
    assert len(calls) == 1 and "body_map_rebuild_refused" in caplog.text
    good = object()
    monkeypatch.setattr(bm, "_atlas_in_child", lambda: good)
    monkeypatch.setattr(bm, "_no_rebuild_before", time.monotonic() - 1)
    assert bm._cached_live_atlas() is good


def _together(n: int) -> list:
    out: list = []
    threads = [threading.Thread(target=lambda: out.append(bm._cached_live_atlas())) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert len(out) == n
    return out


@pytest.mark.parametrize("answer", [object(), None])
def test_callers_at_the_same_time_share_one_rebuild(monkeypatch, answer):
    calls = []

    def slow():
        calls.append(1)
        time.sleep(0.5)
        return answer

    monkeypatch.setattr(bm, "_atlas_in_child", slow)
    assert _together(4) == [answer] * 4
    assert len(calls) == 1
    assert bm._cached_live_atlas() is answer
    assert len(calls) == 1   # a map is kept; a failure is answered at once for a short while
    monkeypatch.setattr(bm, "_no_rebuild_before", 0.0)
    bm._cached_live_atlas()
    assert len(calls) == (2 if answer is None else 1)   # and then tried again


def test_a_rebuild_that_raises_does_not_leave_the_next_caller_waiting(monkeypatch):
    def broken():
        raise RuntimeError("no more processes")

    monkeypatch.setattr(bm, "_atlas_in_child", broken)
    with pytest.raises(RuntimeError):
        bm._cached_live_atlas()
    good = object()
    monkeypatch.setattr(bm, "_atlas_in_child", lambda: good)
    monkeypatch.setattr(bm, "_no_rebuild_before", 0.0)
    assert _together(1) == [good]
