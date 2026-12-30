"""Governor side of a noticed feeling: a win in Redis becomes one offer, and only the named kinds of turn may get one."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from orion.fcc import feeling_hook

AT = datetime(2026, 1, 1, 18, 0, tzinfo=timezone.utc)
WON = {"transition_id": "feeling_tx:onset:x", "kind": "onset", "at": AT.isoformat(), "won_at": AT.isoformat(), "direction": "up",
       "causes": ["lanes_binding"]}


class Redis(dict):
    async def get(self, key):
        return self.get_raw(key)

    def get_raw(self, key):
        return dict.get(self, key)


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(feeling_hook, "DEFAULT_ROOT", tmp_path)
    return tmp_path


def _frame(minutes, valence, activation, status="known", mixed=False):
    return SimpleNamespace(observed_at=AT + timedelta(minutes=minutes), readout=SimpleNamespace(
        status=status, valence=valence, activation=activation, mixed=mixed))


@pytest.mark.asyncio
async def test_a_win_is_offered_once_and_ends_with_a_later_change(root):
    from app.feeling_offers import NEWS_KEY, WON_KEY, poll_once

    redis = Redis({WON_KEY: json.dumps(WON).encode(), NEWS_KEY: json.dumps(WON).encode()})
    await poll_once(redis), await poll_once(redis)
    (folder,) = (root / "offers").iterdir()
    assert sorted(p.name for p in folder.iterdir()) == ["offer.json", "open_chat", "open_run"]
    redis[NEWS_KEY] = json.dumps({**WON, "transition_id": "later", "at": (AT + timedelta(minutes=30)).isoformat()})
    await poll_once(redis)
    assert (folder / "ended").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", [None, b"", b"not json", b"[]", b"{}",
                                 json.dumps({**WON, "direction": None, "causes": []}).encode()])    # the switch is off in durable-runs
async def test_nothing_readable_writes_nothing(root, raw):
    from app.feeling_offers import WON_KEY, poll_once

    await poll_once(Redis({WON_KEY: raw}))
    assert not (root / "offers").exists()


@pytest.mark.parametrize("frame, over", [
    (None, False), (_frame(2, 0.0, 0.1), True), (_frame(-2, 0.0, 0.1), False), (_frame(2, -0.4, 0.1), False), (_frame(2, 0.0, 0.5), False),
    (_frame(2, 0.0, 0.1, mixed=True), False), (_frame(2, None, None, status="unknown"), False)])
def test_calm_since_then_means_over_and_unknown_does_not(frame, over):
    from app.feeling_offers import is_over

    assert is_over(WON, news=WON, frame=frame) is over


@pytest.mark.parametrize("frame, over", [
    (None, False), (_frame(2, 0.0, 0.1), False), (_frame(-2, -0.4, 0.1), False), (_frame(2, -0.4, 0.1), True), (_frame(2, 0.0, 0.5), True),
    (_frame(2, 0.0, 0.1, mixed=True), True), (_frame(2, None, None, status="unknown"), False)])
def test_calm_is_what_recovered_feels_like_so_calm_does_not_end_it(frame, over):
    from app.feeling_offers import is_over

    won = {**WON, "kind": "recovered"}
    assert is_over(won, news=won, frame=frame) is over
    assert is_over(won, news={"transition_id": "later", "at": (AT + timedelta(minutes=1)).isoformat()}, frame=frame) is True


@pytest.mark.asyncio
async def test_a_redis_that_is_not_up_yet_is_tried_again(monkeypatch):
    import asyncio

    from app import feeling_offers

    stop, tries, closed = asyncio.Event(), [], []

    class Bus:
        redis = "redis"

        def __init__(self, **_):
            pass

        async def connect(self):
            tries.append(1)
            if len(tries) < 3:
                raise ConnectionError("starting")

        async def close(self):
            closed.append(1)

    async def poll(redis):
        assert redis == "redis"
        stop.set()

    monkeypatch.setattr(feeling_offers, "OrionBusAsync", Bus)
    monkeypatch.setattr(feeling_offers, "poll_once", poll)
    monkeypatch.setattr(feeling_offers, "POLL_SEC", 0.01)
    for name in ("feeling_noticed_enabled", "orion_bus_enabled", "orion_harness_governor_enabled"):
        monkeypatch.setattr(feeling_offers.settings, name, True)
    await asyncio.wait_for(feeling_offers.run_feeling_offers(stop), timeout=5)
    assert len(tries) == 3 and len(closed) == 3    # two that failed, and the one that was used


def test_calm_reads_a_real_frame():
    """The loop reads what orion-durable-runs stores: the field names must be the schema's."""
    from orion.schemas.feeling import FeelingFrameV1

    readout = FeelingFrameV1.model_fields["readout"].annotation
    assert "observed_at" in FeelingFrameV1.model_fields and {"status", "valence", "activation", "mixed"} <= set(readout.model_fields)


def _request(workflow, **more):
    return SimpleNamespace(**{**dict(correlation_id="t1", workflow=workflow, wonder_binding=None, reading_only=False,
                                     thought_event=SimpleNamespace(session_id="s1")), **more})


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow, more, may", [
    ("chat", {}, True), ("session_roundup:a", {}, True), ("intention_carry:a", {}, True), ("pursuit-marked:a", {}, True),
    ("endogenous_outreach", {}, True), ("consult_orion_turn:t1", {}, True),
    ("chat", {"no_write": False}, True), ("chat", {"no_write": True}, False), (" chat ", {"no_write": True}, False),
    ("endogenous_outreach", {"no_write": True}, True), ("session_roundup:a", {"no_write": True}, True),
    ("chat", {"wonder_binding": {}}, False), ("chat", {"reading_only": True}, False), ("curiosity_self_inquiry", {}, False),
    ("curiosity_self_sense_eval", {}, False), ("world_pulse_read", {}, False), (None, {}, False)])
async def test_which_turns_are_registered(root, workflow, more, may):
    from app import feeling_offers

    request = _request(workflow, **more)
    await feeling_offers.register(request)
    path = root / "turns/t1.json"
    assert path.exists() is may
    if may:
        turn = json.loads(path.read_text())
        assert {"kind", "chat", "session_id", "started_at", "may_show"} <= set(turn) and turn["session_id"] == "s1"
    await feeling_offers.unregister(request)
    assert not path.exists()


@pytest.mark.asyncio
async def test_switch_off_registers_and_offers_nothing(root, monkeypatch):
    import asyncio

    from app import feeling_offers

    monkeypatch.setattr(feeling_offers.settings, "feeling_noticed_enabled", False)
    monkeypatch.setattr(feeling_offers, "OrionBusAsync", None)    # connecting would fail
    await feeling_offers.register(_request("chat"))
    await feeling_offers.run_feeling_offers(asyncio.Event())
    assert list(root.iterdir()) == []


@pytest.mark.asyncio
async def test_a_governor_turn_is_registered_while_its_motor_runs(root):
    from test_interject import _request as real_request, _turn

    seen = []
    await _turn(real_request(), lambda: seen.extend(p.name for p in (root / "turns").glob("*.json")))
    assert len(seen) == 1 and not list((root / "turns").iterdir())


@pytest.mark.parametrize("hook, ok", [(None, True), ("import sys; sys.exit(2)", False), ("print('a line')", False)])
def test_the_log_says_if_the_hook_starts_and_which_folder_it_has(root, monkeypatch, caplog, tmp_path, hook, ok):
    """Orion can read this log and can not go into the container (their third review of PR #6084, question 5)."""
    from app.feeling_offers import log_the_install

    if hook is not None:
        (tmp_path / "hook.py").write_text(hook)
        monkeypatch.setattr(feeling_hook, "__file__", str(tmp_path / "hook.py"))
    with caplog.at_level("INFO"):
        log_the_install()
    at = root.parent.stat()
    said, = [r.getMessage() for r in caplog.records if "feeling_hook_check" in r.getMessage()]
    assert f"ok={ok} folder={at.st_dev}:{at.st_ino} " in said
