from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from orion.rest_mode import state as R
from orion.schemas.registry import resolve
from orion.schemas.rest_mode import RestModeStateV1

T = datetime(2026, 12, 15, 4, 0, tzinfo=timezone.utc)
MIN = timedelta(minutes=1)


def rest(host="circe", at=T):
    return R.set_status(RestModeStateV1(), host, "resting", now=at, by="juniper")


def quiet(state=None, at=T + 3 * MIN):
    return R.observe_heartbeats(state or rest(), {"circe": T + timedelta(seconds=20)}, now=at)


def test_unknown_is_awake():
    assert R.resting_hosts(None, T) == frozenset()
    assert R.resting_hosts(RestModeStateV1(), T) == frozenset()
    assert not R.rested_during(None, "circe", T, T)


def test_only_the_marked_host_rests_and_athena_never():
    assert R.resting_hosts(rest(), T) == {"circe"}
    with pytest.raises(ValueError):
        R.set_status(RestModeStateV1(), "athena", "resting", now=T, by="juniper")


def test_the_same_status_twice_is_one_transition():
    s = rest()
    assert R.set_status(s, "circe", "resting", now=T + MIN, by="juniper") is s


def test_heartbeats_while_shutting_down_do_not_wake_it():
    s = R.observe_heartbeats(rest(), {"circe": T + MIN}, now=T + MIN)
    assert R.status_of(s, "circe") == "resting" and s.hosts["circe"].quiet_at is None


def test_heartbeats_back_after_silence_wake_it_and_its_services_get_time_to_start():
    s = quiet()
    assert s.hosts["circe"].quiet_at is not None
    back = T + 60 * MIN
    s = R.observe_heartbeats(s, {"circe": back}, now=back)
    assert R.status_of(s, "circe") == "awake" and s.transitions[-1].by == "heartbeat"
    assert R.resting_hosts(s, back + 9 * MIN) == {"circe"}
    assert R.resting_hosts(s, back + 11 * MIN) == frozenset()


def test_a_host_nobody_shut_down_stops_being_excused():
    now = T + 31 * MIN
    s = R.observe_heartbeats(rest(), {"circe": now}, now=now)
    assert R.status_of(s, "circe") == "awake"
    assert R.resting_hosts(s, now) == frozenset(), "it was up all along: no start-up time is owed"


def test_a_failed_wake_brings_the_alarms_back():
    s = R.request_wake(quiet(), "circe", now=T + 10 * MIN, by="juniper")
    assert R.resting_hosts(s, T + 29 * MIN) == {"circe"}
    assert R.resting_hosts(s, T + 31 * MIN) == frozenset(), "even if nobody folds heartbeats"
    s = R.observe_heartbeats(s, {"circe": T}, now=T + 31 * MIN)
    assert (R.status_of(s, "circe"), s.transitions[-1].by) == ("awake", "timeout")


def test_only_a_resting_host_can_start_waking():
    s = RestModeStateV1()
    assert R.request_wake(s, "circe", now=T, by="juniper") is s


def test_rested_during_reads_the_windows():
    s = R.set_status(rest(), "circe", "awake", now=T + 60 * MIN, by="heartbeat")
    assert R.rested_during(s, "circe", T - 5 * MIN, T + MIN)
    assert R.rested_during(s, "circe", T + 50 * MIN, T + 90 * MIN)
    assert not R.rested_during(s, "circe", T - 9 * MIN, T - MIN)
    assert not R.rested_during(s, "circe", T + 61 * MIN, T + 90 * MIN)
    assert not R.rested_during(s, "hecate", T, T + MIN)
    assert R.rested_during(rest(), "circe", T + 5 * MIN, T + 6 * MIN), "a rest still going"


def test_host_names():
    assert R.host_of("circe.tail348bbe.ts.net") == R.host_of("llamacpp-node") == R.host_of("Circe") == "circe"
    for other in ("athena", None, "", "unknown", "pan-1"):
        assert R.host_of(other) is None
    beats = R.newest_heartbeats([("circe", T), ("llamacpp-node", T + MIN), ("athena", T + 9 * MIN), ("hecate", None)])
    assert beats == {"circe": T + MIN}


def test_llm_host_is_where_the_pool_serves_chat_fast_and_metacog():
    """If a chat, fast or metacog lane gets a role on another host, circe resting no longer means "no model"."""
    cfg = yaml.safe_load((Path(__file__).resolve().parents[3] / "config" / "gpu_pool.yaml").read_text())
    first = {cfg["classes"][c]["roles"][0] for c in ("chat", "fast", "metacog", "judge", "memory_distill")}
    hosts = {cfg["cards"][card].get("host", cfg["host"]["name"]) for r in first for card in cfg["roles"][r]["cards"]}
    assert hosts == {R.LLM_HOST}


def test_llm_hops():
    assert R.needs_llm_host("orion:exec:request:LLMGatewayService")
    assert R.needs_llm_host("orion:cortex:exec:request:background")
    for other in ("orion:state:request", "orion:exec:request:RecallService", "orion:gpu_pool:state:request", None):
        assert not R.needs_llm_host(other)


def test_registered():
    assert resolve("RestModeStateV1") is RestModeStateV1


def test_a_rest_whose_start_was_dropped_excuses_nothing():
    s = R.set_status(rest(), "circe", "awake", now=T + 60 * MIN, by="heartbeat")
    cut = s.model_copy(update={"transitions": s.transitions[1:]})
    assert R.rest_share(s, "circe", T, T + 60 * MIN) == 1.0 and R.rest_share(cut, "circe", T, T + 60 * MIN) == 0.0


def test_rest_share_and_change():
    s = R.set_status(rest(), "circe", "awake", now=T + 60 * MIN, by="heartbeat")
    assert R.rest_share(s, "circe", T - 60 * MIN, T + 60 * MIN) == 0.5
    assert R.rest_share(s, "circe", T - 60 * MIN, T + 1380 * MIN) < 0.05, "an hour inside a day"
    assert (R.rest_share(s, "circe", T + MIN, T + MIN), R.rest_share(s, "circe", T - MIN, T - MIN)) == (1.0, 0.0)
    assert R.rest_share(rest(), "circe", T, T + MIN) == 1.0 and R.rest_share(None, "circe", T, T + MIN) == 0.0
    long = rest()
    assert R.changed_during(long, T - MIN, T + MIN) and R.changed_during(long, T + 20 * MIN, T + 50 * MIN)
    assert not R.changed_during(long, T + 600 * MIN, T + 660 * MIN), "a settled rest is the new usual"
    assert not R.changed_during(None, T, T)
