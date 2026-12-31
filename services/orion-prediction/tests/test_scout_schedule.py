"""Which region, when, and what a reader may see (issue #5157, task C5). Design: docs/superpowers/specs/2026-12-15-mesh-sentinels-design.md."""

from __future__ import annotations

import asyncio
import re
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from app.scouts import schedule as sc
from app.scouts.sentinel import OrganSentinel
from orion.schemas.presence import PrimePresenceV1
from orion.schemas.scout import ScoutLookV1

from tests.test_scout_forecast import KIND, WHO, Chronicle, Ledger, lively

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
H = timedelta(hours=1)


class Store(Ledger):
    def __init__(self):
        super().__init__()
        self.accepted = {}

    def region_looks(self, since):
        return [x | {"seconds": x["opened_json"].get("seconds"), "acts_checked": (x["grading_json"] or {}).get("acts_checked")} for x in self.history() if x["forecast_at"] >= since]

    def baselines(self):
        return self.accepted

    def accept(self, b):
        self.accepted[b.region_id] = b


class StubSentinel:
    """Looks that cost nothing: every region is always stable."""

    who = WHO

    def __init__(self, store, clock):
        self.store, self.clock, self.calls = store, clock, []

    def look(self, kind, history, baseline, **kw):
        at = self.clock()
        self.calls.append((kind, at, kw))
        look = ScoutLookV1(look_id=f"{len(self.calls)}", scout="organ", region_id=f"chronicle:{kind}", upstream="t", status="stable",
                           forecast_json={}, forecast_at=at, read_at=at, window_start=at - 6 * H, surprise_nats=0.0, raw_nats=0.0,
                           reach=kw["reach"], picked_by=kw["picked_by"], opened_json={"seconds": 0.1 + 0.01 * len(kind), "rows": 1})
        self.store.rows[look.look_id] = look
        return look


class Kinds:
    def __init__(self, *kinds):
        self.k = set(kinds)

    def kinds(self):
        return self.k, NOW - timedelta(days=31)


def scouts(kinds, seed=4):
    clock = {"now": NOW}
    store = Store()
    stub = StubSentinel(store, lambda: clock["now"])
    return sc.Scouts(store, Kinds(*kinds), stub, now=lambda: clock["now"], rng=np.random.default_rng(seed)), stub, clock


def run(s, clock, hours, present=lambda t: True):
    end = clock["now"] + hours * H
    while clock["now"] < end:
        s.step(present(clock["now"]))
        clock["now"] += timedelta(seconds=63)


def test_every_region_is_looked_at_within_24_hours_and_never_more_than_60_looks_a_day():
    kinds = [f"kind_{i:02d}" + "x" * i for i in range(24)]
    s, stub, clock = scouts(kinds)
    run(s, clock, 6 * 24)
    times = [at for _, at, _ in stub.calls]
    for k in kinds:
        own = [at for kind, at, _ in stub.calls if kind == k] + [clock["now"]]
        assert own[0] - NOW < 24 * H and max(b - a for a, b in zip(own, own[1:])) <= 24 * H
    for i, at in enumerate(times):
        assert sum(at - 24 * H < t <= at for t in times[:i + 1]) <= 60
    assert len(times) > 6 * 50 and any(not kw["coverage"] for _, _, kw in stub.calls)
    assert {kw["looks_a_day"] for _, _, kw in stub.calls} == {60}                # the first look after a pause pays the whole charge


def test_a_chronicle_that_cannot_be_read_is_looked_at_and_never_goes_quiet():
    s, stub, clock = scouts(["a", "b"])
    run(s, clock, 2)
    n = len(stub.calls)

    def gone():
        raise PermissionError("permission denied for view temporal_self_event")
    s.reader.kinds = gone
    run(s, clock, 30)
    assert {k for k, _, _ in stub.calls[n:]} == {"a", "b"} and "PermissionError" in s.kinds_error
    assert s.census(24)["regions_unread"] == s.kinds_error and s.census(24)["organ"]["regions"] == 2
    # The same after a restart, from the ledger alone. With no ledger either, the routes still answer and say why.
    again = sc.Scouts(s.store, s.reader, stub, now=lambda: clock["now"], rng=np.random.default_rng(1))
    clock["now"] += H
    assert again.step(True) is not None
    s.store.rows.clear()
    empty = sc.Scouts(s.store, s.reader, stub, now=lambda: clock["now"])
    assert empty.step(True) is None and empty.census(6)["regions_unread"] and empty.regions()["regions"] == []


def test_an_ended_region_is_left_alone_until_someone_accepts_it_again():
    s, stub, clock = scouts(["a", "b"])
    run(s, clock, 3)
    s.accept("chronicle:a", "juniper", ended=True)
    n = len(stub.calls)
    run(s, clock, 30)
    assert {k for k, _, _ in stub.calls[n:]} == {"b"}
    assert s.accept("chronicle:a", "juniper", ended=False).history_from == clock["now"]
    run(s, clock, 25)
    assert "a" in {k for k, _, _ in stub.calls[n:]}


def test_one_scored_pick_in_five_explores_and_ignores_reach():
    near = sc.Region("near", 5.0, reach=50.0)
    far = sc.Region("far", 6.0)
    rng = np.random.default_rng(8)
    picks = [sc.pick([near, far], rng) for _ in range(1000)]
    explore = [p for p in picks if p.picked_by == "explore"]
    assert 150 <= len(explore) <= 250 and not any(p.coverage for p in picks)
    assert {p.kind for p in explore} == {"far"} and {p.kind for p in picks if p.picked_by == "reach"} == {"near"}


def test_expected_surprise_is_near_zero_after_a_look_and_climbs_with_time():
    grows = [sc.expected_surprise(sc.Region("k", h)) for h in (0.01, 1, 6, 23)]
    assert grows == sorted(grows) and grows[0] < 0.01 and grows[-1] > 0.4
    assert sc.expected_surprise(sc.Region("k", None)) >= grows[-1]
    quick = replace(sc.Region("k", 3.0), leave=0.5)
    assert sc.expected_surprise(quick) > sc.expected_surprise(sc.Region("k", 3.0))
    cheap, dear = sc.Region("cheap", 3.0, seconds=0.1), sc.Region("dear", 3.0, seconds=2.0)
    assert sc.pick([dear, cheap], np.random.default_rng(0)).kind == "cheap"


def test_a_region_that_failed_its_check_gets_only_its_daily_look():
    bad = sc.Region("bad", 20.0, not_calibrated=True, seconds=0.01)
    rng = np.random.default_rng(1)
    assert {sc.pick([bad, sc.Region("ok", 2.0)], rng).kind for _ in range(50)} == {"ok"}
    assert sc.pick([bad], rng) is None
    due = sc.pick([replace(bad, age_h=23.9), sc.Region("ok", 2.0)], rng)
    assert due.kind == "bad" and due.coverage


def test_the_rates_come_from_the_regions_own_looks():
    looks = [dict(status=s, changed_since=NOW + t * H if s == "changed" else None, window_start=NOW + t * H, forecast_at=NOW + t * H,
                  independent=None, calibration=None, seconds=0.2, reason=None) for t, s in ((0, "stable"), (10, "changed"), (20, "stable"))]
    r = sc.region_of("k", looks, None, NOW + 100 * H)
    assert r.leave == pytest.approx(2 / (100 - 10 + 48)) and r.back == pytest.approx(2 / (10 + 48)) and not r.changed
    assert r.age_h == 80 and r.seconds == 0.2


def test_presence_off_starts_no_look():
    s, stub, clock = scouts(["a", "b"])
    run(s, clock, 5, present=lambda t: False)
    assert stub.calls == [] and s.step(True) is not None


def test_the_loop_reads_stored_presence_and_takes_stale_or_missing_for_off(monkeypatch):
    import app.main as main

    state = PrimePresenceV1(epoch="e", seq=1, presence="present", activation="low_activity", reason="first_start", since=NOW,
                            as_of=datetime.now(timezone.utc), tick_sec=20)
    stale = state.model_copy(update={"as_of": datetime.now(timezone.utc) - timedelta(seconds=90)})
    off = state.model_copy(update={"presence": "off", "reason": "switched_off"})
    for raw, want in ((state.model_dump_json(), True), (stale.model_dump_json(), False), (off.model_dump_json(), False), (None, False)):
        seen = []

        class Redis:
            async def get(self, key):
                return raw

        class Stub:
            def step(self, present):
                seen.append(present)
                main._stop.set()
                main._presence_moved.set()

        async def once():
            monkeypatch.setattr(main, "_stop", asyncio.Event())
            monkeypatch.setattr(main, "_presence_moved", asyncio.Event())
            monkeypatch.setattr(main, "_bus", type("Bus", (), {"redis": Redis()})())
            monkeypatch.setattr(main, "scouts", Stub())
            # The stub runs in a thread, so wake the loop from here.
            task = asyncio.create_task(main._scouts_forever())
            while not main._stop.is_set():
                await asyncio.sleep(0.01)
            main._presence_moved.set()
            await asyncio.wait_for(task, 3)

        asyncio.run(once())
        assert seen[0] is want, raw


# --- routes -------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def client(monkeypatch):
    from fastapi.testclient import TestClient

    import app.main as main

    store, clock = Store(), {"now": NOW}
    died = NOW
    reader = Chronicle(lively(died, days=50, seed=3))
    reader.kinds = lambda: ({KIND}, NOW - timedelta(days=50))
    sentinel = OrganSentinel(store, reader, WHO, now=lambda: clock["now"], rng=np.random.default_rng(2))
    s = sc.Scouts(store, reader, sentinel, now=lambda: clock["now"], rng=np.random.default_rng(2))
    monkeypatch.setattr(main, "scouts", s)
    return TestClient(main.app), s, clock


def test_the_census_and_the_regions_tell_what_was_found_and_never_how_it_was_picked(client):
    http, s, clock = client
    clock["now"] += H / 2
    assert s.step(True).status == "stable"
    got = http.get("/scouts/census?hours=6").json()
    assert got["organ"]["counts"] == {"steady": 1} and got["organ"]["looked_at"] == 1
    clock["now"] += 7 * H
    while (look := s.step(True)) is None:
        clock["now"] += H / 4
    assert look.status == "changed"
    got = http.get("/scouts/census").json()
    assert got["organ"]["counts"] == {"changed": 1} and got["organ"]["changed"][0]["region_id"] == f"chronicle:{KIND}"
    body = http.get("/scouts/regions")
    region = body.json()["regions"][0]
    assert region["organ"] == "reading" and region["last_look"]["status"] == "changed"
    assert region["graded"] == {"independent": 2, "not_independent": 0, "unknown": 0, "with_an_act_to_check": 0, "of_those_traced": 0,
                                "no_act_to_check": 2, "acts_not_read": 0} and region["cannot_be_judged"] is False
    assert not re.search(r'"(reach|picked_by|score|coverage|explore)"', body.text + http.get("/scouts/census").text)


def test_accepting_a_change_makes_it_the_new_normal_and_accepting_an_end_takes_the_region_off_the_list(client):
    http, s, clock = client
    clock["now"] += 8 * H
    s.store.rows.clear()
    s.store.insert_forecast(ScoutLookV1(look_id="first", scout="organ", region_id=f"chronicle:{KIND}", upstream="t", status="unavailable",
                                        reason="not_read_yet", reach=1.0, picked_by="reach", forecast_at=NOW - 2 * H,
                                        forecast_json={"calibration": {"at": NOW.isoformat(), "passed": True, "why": [], "take_back": False}}))
    changed = s.step(True)
    assert changed.status == "changed"
    url = f"/scouts/regions/chronicle:{KIND}/accept"
    assert http.post(url, json={}).status_code == 422 and http.post("/scouts/regions/nope/accept", json={"accepted_by": "j"}).status_code == 404
    got = http.post(url, json={"accepted_by": "juniper"}).json()
    assert got["history_from"] == changed.changed_since.isoformat() and got["ended_at"] is None
    clock["now"] += H
    after = s.step(True)
    assert after.status == "inconclusive" and after.reason == "too_little_history"
    assert http.get("/scouts/census").json()["organ"]["counts"] == {"inconclusive": 1}
    assert http.post(url, json={"accepted_by": "juniper", "ended": True}).json()["ended_at"]
    assert http.get("/scouts/regions").json()["regions"] == []


def test_off_means_503_and_the_forecasts_go_on(monkeypatch):
    from fastapi.testclient import TestClient

    import app.main as main

    monkeypatch.setattr(main, "scouts", None)
    assert TestClient(main.app).get("/scouts/census").status_code == 503


@pytest.mark.parametrize("ledger_ready", [True, False])
def test_the_service_starts_with_the_sentinels_and_without_their_tables(monkeypatch, ledger_ready):
    """The real startup: no other test runs it. A name assigned inside it once stopped every start of the service (2026-12-16)."""
    from unittest.mock import AsyncMock, MagicMock

    import app.main as main
    import app.scouts.reads as reads

    store = MagicMock()

    def check_schema(tables=None):
        if tables is not None and not ledger_ready:
            raise PermissionError("permission denied for table scout_look")

    store.check_schema = check_schema
    for name, fake in {"PostgresStore": lambda *a, **k: store, "OrionBusAsync": lambda *a, **k: AsyncMock(),
                       "HeartbeatOnly": lambda *a, **k: AsyncMock(), "RestReader": MagicMock()}.items():
        monkeypatch.setattr(main, name, fake)
    monkeypatch.setattr(reads, "ChronicleReader", MagicMock())
    off = {f: False for f in type(main._settings).model_fields if f.endswith("_enabled")}
    monkeypatch.setattr(main, "_settings", main._settings.model_copy(
        update={**off, "scouts_enabled": True, "postgres_uri": "postgresql://orion_prediction:unused@unused/x",
                "series_path": str(Path(__file__).resolve().parents[3] / "config/prediction/series.v1.yaml")}))
    # startup sets these module names; put them back afterwards
    for name in ("engine", "effects", "action_bets", "turn_self_bets", "finding_bets", "reachable", "act_chain", "scouts",
                 "_store", "_bus", "_rest"):
        monkeypatch.setattr(main, name, None)
    monkeypatch.setattr(main, "_tasks", [])
    monkeypatch.setattr(main, "_chassis", [])
    monkeypatch.setattr(main, "_last_scout", dict(main._last_scout))
    started = []

    async def loop(name):
        started.append(name)

    monkeypatch.setattr(main, "_scouts_forever", lambda: loop("looks"))
    monkeypatch.setattr(main, "_presence_listen_forever", lambda: loop("presence"))

    async def start():
        async with main.lifespan(main.app):
            await asyncio.sleep(0)
            assert (main.scouts is not None) is ledger_ready

    asyncio.run(start())
    assert started == (["looks", "presence"] if ledger_ready else [])
    if not ledger_ready:
        assert "permission denied" in main._last_scout["error"]


def test_a_look_never_leaves_the_ledger():
    """No finding and no episode is made here, whatever a look found. No bus, no model, two tables."""
    text = "\n".join(p.read_text() for p in (Path(sc.__file__).parent).glob("*.py"))
    assert set(re.findall(r"(?:INSERT INTO|UPDATE|DELETE FROM) (\w+)", text)) == {"scout_look", "scout_region_baseline"}
    assert not re.search(r"publish\(|httpx|requests|llm", text, re.I)


def test_a_retired_kind_is_never_looked_at_and_the_list_is_the_clock_registrys():
    s, stub, clock = scouts(["reading_turn", "reverie_chain", "expectation_verdict"])
    for _ in range(6):
        s.step(True)
        clock["now"] += timedelta(hours=1)
    assert {kind for kind, _, _ in stub.calls} == {"reading_turn"}
    got = s.regions()
    assert [r["region_id"] for r in got["regions"]] == ["chronicle:reading_turn"] and got["retired"] == ["expectation_verdict", "reverie_chain"]
    text = (Path(__file__).resolve().parents[3] / "config/rhythm/clocks.yaml").read_text()
    assert set(re.findall(r'temporal_kind:(\w+): "retired', text)) == set(WHO.retired)


def test_a_look_with_no_act_to_check_is_counted_apart_from_a_traced_one():
    """Orion's third review of PR #5254: "independent" over nothing checked must not fill the share that opens the hunger road."""
    s, stub, clock = scouts(["a"])
    run(s, clock, 100)
    marks = [(True, 0), (True, 2), (False, 1), (None, 3), (None, None)]               # the last: its acts could not be read
    for look_id, (independent, n) in zip(list(s.store.rows), marks):
        s.store.rows[look_id] = s.store.rows[look_id].model_copy(update={"independent": independent, "grading_json": {"acts_checked": n}})
    for look_id in list(s.store.rows)[len(marks):]:
        del s.store.rows[look_id]
    got = s.regions()
    want = {"with_an_act_to_check": 3, "of_those_traced": 2, "no_act_to_check": 1, "acts_not_read": 1}
    assert got["traced"] == want and want.items() <= got["regions"][0]["graded"].items()


def test_a_region_that_keeps_failing_its_check_says_how_often_and_since_when():
    def look(at, passed):
        return {"calibration": {"at": at, "passed": passed}}
    assert sc.failed_checks([look("w1", False), look("w1", False), look("w2", False), {"calibration": None}]) == {"in_a_row": 2, "since": "w1"}
    assert sc.failed_checks([look("w1", False), look("w2", True), look("w3", False)]) == {"in_a_row": 1, "since": "w3"}
    assert sc.failed_checks([look("w1", False), look("w2", True)]) == sc.failed_checks([]) == {"in_a_row": 0, "since": None}
