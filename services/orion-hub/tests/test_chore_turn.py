"""The chore turn: one offer a day, a rank on the yes, a pull request or one email."""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

HUB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = HUB_ROOT.parents[1]
for p in (str(REPO_ROOT), str(HUB_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from orion.chores import turn  # noqa: E402
from orion.chores.board import ORION_KEY, PROGRESS_KEY, assemble, parse_issues  # noqa: E402
from orion.schemas.intention import INTENTION_CARRY_STEP_KEY, IntentionDeliverV1, IntentionOrderV1  # noqa: E402
from orion.temporal_self import sources as temporal_sources  # noqa: E402
from scripts import chore_events, chore_routes  # noqa: E402
from scripts.intention_order import IntentionDesk  # noqa: E402

NOW = datetime(2026, 12, 18, 18, 0, tzinfo=timezone.utc)
TODAY = "2026-12-18"
CID = "d8db9d7b1bba4cf7"
JS = HUB_ROOT / "static" / "js" / "chores.js"


class FakeRedis:
    def __init__(self, values=None):
        self.values = dict(values or {})

    async def get(self, key):
        return self.values.get(key)

    async def set(self, key, value):
        self.values[key] = value
        return True


def _issues():
    return ([
        {"number": 10, "title": "Newer", "url": "https://github.com/a/b/issues/10",
         "labels": [], "updatedAt": "2026-12-18T00:00:00Z"},
        {"number": 4, "title": "Older", "url": "https://github.com/a/b/issues/4",
         "labels": [], "updatedAt": "2026-12-01T00:00:00Z"},
    ], None)


def _client(redis, *, writer=None, pull_reader=None, issue_reader=None, lister=None,
            budget=None, repo=None):
    app = FastAPI()
    app.state.chore_redis = redis
    app.state.chore_lister = lister or _issues
    app.state.chore_clock = lambda: NOW
    if writer is not None:
        app.state.chore_event_writer = writer
    if pull_reader is not None:
        app.state.chore_pull_reader = pull_reader
    if issue_reader is not None:
        app.state.chore_issue_reader = issue_reader
    if budget is not None:
        app.state.chore_settle_budget_sec = budget
    if repo is not None:
        app.state.chore_repo = repo
    app.include_router(chore_routes.router)
    return TestClient(app), redis


def _board(**extra):
    issues = parse_issues([
        {"number": 10, "title": "Newer", "url": "https://github.com/a/b/issues/10", "updatedAt": "2026-12-18T00:00:00Z"},
        {"number": 4, "title": "Older", "url": "https://github.com/a/b/issues/4", "updatedAt": "2026-12-01T00:00:00Z"},
    ])
    body = assemble(issues, juniper_order=[4, 10], orion_order=[])
    body.update(extra)
    return body


def test_one_offer_a_day_and_the_concern_id_is_stable():
    board = _board()
    # Juniper ranked both, and Orion has not, so her order is the order Prime sees.
    assert board["prime_order"] == [4, 10]
    assert turn.decide(board, today=TODAY, chore_open=False) == 4
    assert turn.decide(board, today=TODAY, chore_open=True) is None
    assert turn.decide({**board, "offered_day": TODAY}, today=TODAY, chore_open=False) is None
    assert turn.decide({**board, "refused_day": TODAY}, today=TODAY, chore_open=False) is None
    assert turn.decide({**board, "taken_day": TODAY}, today=TODAY, chore_open=False) is None
    assert turn.decide({**board, "order_error": "down"}, today=TODAY, chore_open=False) is None
    assert turn.decide({"cards": []}, today=TODAY, chore_open=False) is None
    working = _board()
    working["cards"] = [dict(card) for card in working["cards"]]
    for card in working["cards"]:
        if card["number"] == 4:
            card["column"] = "working"
    assert turn.decide(working, today=TODAY, chore_open=False) == 10
    first = turn.concern_id_for(4991, TODAY, set())
    assert turn.concern_id_for(4991, TODAY, set()) == first
    assert turn.concern_id_for(4991, "2026-12-19", set()) != first
    assert turn.concern_id_for(4991, TODAY, {first}) != first
    concern = turn.concern_for(4991, "Fix the gate", TODAY, set(), NOW)
    assert concern.event_ref == "chore:4991"
    assert concern.concern_id == first
    assert "not required" in concern.text
    assert len(concern.text) <= 300


def test_taking_the_same_concern_on_is_not_a_refusal():
    concern = turn.concern_for(4991, "Fix the gate", TODAY, set(), NOW)
    state = SimpleNamespace(concerns=[concern])
    intentions = SimpleNamespace(open=[])
    drop = SimpleNamespace(concerns=SimpleNamespace(drop=[SimpleNamespace(concern_id=concern.concern_id)]))
    assert turn.refusal_from_answer(state, intentions, drop) == 4991
    taking = SimpleNamespace(
        concerns=SimpleNamespace(drop=[SimpleNamespace(concern_id=concern.concern_id)]),
        move=SimpleNamespace(kind="take_on", concern_id=concern.concern_id))
    assert turn.refusal_from_answer(state, intentions, taking) is None


def test_a_refusal_does_not_drop_an_unstored_offer():
    pending = turn.queue_lived([], "offered", 4991, TODAY, stored=False)
    pending = turn.queue_lived(pending, "refused", 4991, TODAY, stored=True)
    assert pending == [("offered", 4991, TODAY)]
    both = turn.queue_lived(pending, "refused", 4991, TODAY, stored=False)
    assert both == [("offered", 4991, TODAY), ("refused", 4991, TODAY)]
    assert turn.lived_still_due(both, "2026-12-19") == []
    assert turn.lived_still_due(both, TODAY) == both


def test_a_refusal_records_the_day_and_does_not_write_a_rank():
    progress = turn.note_lived(turn.empty_progress(), "refused", 4991, TODAY)
    assert progress["refused_issue"] == 4991
    assert progress["refused_day"] == TODAY
    assert progress["taken_issue"] is None
    assert progress["cards"] == {}
    assert turn.decide(_board(refused_day=TODAY, refused_issue=4991), today=TODAY, chore_open=False) is None


def test_a_pull_request_wins_and_an_unclear_reply_sends_no_email():
    both = "BLOCKED: the build is red\nhttps://github.com/junebug-junie/Orion-Sapienform/pull/5400\n"
    assert turn.read_carry_reply(both)["kind"] == "pr"
    quoted = (
        "See https://github.com/junebug-junie/Orion-Sapienform/pull/5400 in passing.\n"
        "I read the issue."
    )
    assert turn.read_carry_reply(quoted)["kind"] == "unclear"
    ended_blocked = (
        "https://github.com/junebug-junie/Orion-Sapienform/pull/5400\n"
        "BLOCKED: needs a decision from Juniper"
    )
    assert turn.read_carry_reply(ended_blocked)["kind"] == "blocked"
    same_line = (
        "BLOCKED: needs Juniper's call, see "
        "https://github.com/junebug-junie/Orion-Sapienform/pull/5375"
    )
    same = turn.read_carry_reply(same_line)
    assert same["kind"] == "blocked"
    assert same["reason"].endswith("pull/5375")
    blocked = turn.read_carry_reply("BLOCKED: needs a decision from Juniper")
    assert blocked == {"kind": "blocked", "reason": "needs a decision from Juniper"}
    assert turn.read_carry_reply("I looked around.")["kind"] == "unclear"
    progress, event = turn.apply_reply(turn.empty_progress(), 4991, turn.read_carry_reply(both))
    assert progress["cards"]["4991"]["column"] == "review"
    assert event["verdict"] == "review"
    again, quiet = turn.apply_reply(progress, 4991, turn.read_carry_reply(both))
    assert quiet is None
    assert again["cards"]["4991"]["column"] == "review"
    unclear, no_event = turn.apply_reply(
        turn.empty_progress(), 4991, {"kind": "unclear"})
    assert no_event is None
    assert unclear["cards"]["4991"]["column"] == "working"
    still_open = turn.empty_progress()
    still_open["cards"] = {"4991": {"column": "open", "emailed": False}}
    moved, _quiet = turn.apply_reply(still_open, 4991, {"kind": "unclear"})
    assert moved["cards"]["4991"]["column"] == "working"
    assert turn.close_from_detail("pull request https://github.com/a/b/pull/1")["produced"] is True
    assert turn.close_from_detail("blocked: emailed Juniper")["pinged"] is True
    assert turn.close_from_detail("the turn ended without a pull request or a block") == {
        "outcome": "carried", "produced": False, "pinged": False}


def test_paint_puts_a_working_card_in_working_and_the_page_filters_by_column():
    progress = turn.note_lived(turn.empty_progress(), "offered", 4, TODAY)
    progress, _order, _event = turn.rank_update(progress, [], issue=10, act_id="act-1", day=TODAY)
    painted = turn.paint(_board(), progress, today=TODAY)
    columns = {card["number"]: card["column"] for card in painted["cards"]}
    assert columns == {10: "working", 4: "open"}
    assert painted["taken_today"] is True
    assert painted["prime_chose"] == 10
    assert painted["offered_issue"] == 4
    js = JS.read_text()
    assert '(card.column || "open") === col.id' in js
    assert 'col.id === "open" && drag' in js
    assert "issueHref(card.pr)" in js
    assert "/api/chores/lived" not in js
    assert 'actor: "orion"' not in js


def test_get_paints_progress_and_lived_writes_the_event_before_the_day():
    redis = FakeRedis()
    seen = []

    def writer(body):
        seen.append(body)
        return True

    client, redis = _client(redis, writer=writer)
    res = client.post("/api/chores/lived", json={"verb": "offered", "issue": 4, "day": TODAY})
    assert res.status_code == 200
    assert res.json()["stored"] is True
    assert seen[0]["event_id"] == "chore:2026-12-18:4:offered"
    assert json.loads(redis.values[PROGRESS_KEY])["offered_issue"] == 4
    again = client.post("/api/chores/lived", json={"verb": "offered", "issue": 4, "day": TODAY})
    assert again.json()["idempotent"] is True
    assert len(seen) == 1
    stale = client.post("/api/chores/lived", json={"verb": "offered", "issue": 4, "day": "2026-12-17"})
    assert stale.status_code == 422
    refused = client.post("/api/chores/lived", json={"verb": "taken", "issue": 4, "day": TODAY})
    assert refused.status_code == 422

    assert "concern_id" not in seen[0]["payload"] and "seated" not in seen[0]["payload"]

    def fail(_body):
        return False

    failing, failing_redis = _client(FakeRedis(), writer=fail)
    missed = failing.post("/api/chores/lived", json={"verb": "refused", "issue": 10, "day": TODAY})
    assert missed.json() == {"stored": False}
    assert PROGRESS_KEY not in failing_redis.values

    board = client.get("/api/chores").json()
    assert board["offered_issue"] == 4
    assert "one open issue a day" in board["not_running"]


def test_an_offered_row_names_primes_concern_and_whether_it_held_a_slot():
    """Orion's review of PR #5603, round 3 Q2: the row alone must join to grammar_acts."""
    seen = []
    client, _redis = _client(FakeRedis(), writer=lambda body: seen.append(body) or True)
    res = client.post("/api/chores/lived", json={
        "verb": "offered", "issue": 4, "day": TODAY, "concern_id": CID, "seated": False})
    assert res.json() == {"stored": True}
    assert seen[0]["payload"]["concern_id"] == CID
    assert seen[0]["payload"]["seated"] is False
    event = temporal_sources.chore({"event_id": seen[0]["event_id"], "occurred_at": NOW,
                                    "payload_json": seen[0]["payload"]})
    assert event.payload["concern_id"] == CID
    assert event.payload["seated"] is False
    # Refusals do not store offer-only fields even if a caller passes them.
    ref_res = client.post("/api/chores/lived", json={
        "verb": "refused", "issue": 4, "day": TODAY, "concern_id": CID, "seated": True})
    assert ref_res.json() == {"stored": True}
    assert "concern_id" not in seen[1]["payload"] and "seated" not in seen[1]["payload"]


def test_hub_keeps_the_offers_concern_id_so_prime_does_not_repeat_it_the_next_day():
    """Issue #5624, through Hub's real routes: the stored id is what Prime compares."""
    client, _redis = _client(FakeRedis(), writer=lambda body: True)
    held = turn.concern_for(4, "Older", TODAY, set(), NOW)
    state = SimpleNamespace(concerns=[held], waiting=[])
    assert turn.lived_retry_issue(client.get("/api/chores").json(), state, TODAY) == 4  # not stored yet
    client.post("/api/chores/lived", json={
        "verb": "offered", "issue": 4, "day": TODAY, "concern_id": held.concern_id, "seated": True})
    board = client.get("/api/chores").json()
    assert board["offered_concern_id"] == held.concern_id
    assert turn.lived_retry_issue(board, state, "2026-12-19") is None
    # The same issue offered again is a new concern, so an offer Hub missed is still sent.
    again = SimpleNamespace(concerns=[turn.concern_for(4, "Older", "2026-12-19", set(), NOW)], waiting=[])
    assert turn.lived_retry_issue(board, again, "2026-12-19") == 4
    # A no does not erase which offer was stored.
    client.post("/api/chores/lived", json={"verb": "refused", "issue": 4, "day": TODAY})
    assert client.get("/api/chores").json()["offered_concern_id"] == held.concern_id


def test_with_two_chores_in_state_the_stored_one_is_found_in_either_place():
    """Orion's review of PR #5775. Prime never makes two, but if a state ever holds two, the stored id may be the second's."""
    first = turn.concern_for(4, "Older", TODAY, set(), NOW)
    second = turn.concern_for(10, "Newer", TODAY, set(), NOW)
    both = SimpleNamespace(concerns=[first], waiting=[second])
    only = {4: SimpleNamespace(concerns=[first], waiting=[]), 10: SimpleNamespace(concerns=[second], waiting=[])}
    for stored in (first, second):
        board = {"offered_day": TODAY, "offered_concern_id": stored.concern_id}
        assert turn.lived_retry_issue(board, both, "2026-12-19") is None
    # The first one leaves: the second's own offer is stored, so nothing is sent.
    board = {"offered_day": TODAY, "offered_concern_id": second.concern_id}
    assert turn.lived_retry_issue(board, only[10], "2026-12-19") is None
    # The stored one leaves: the other was never seen stored, so it is sent.
    assert turn.lived_retry_issue(board, only[4], "2026-12-19") == 4


def test_a_late_retry_for_a_chore_that_left_keeps_the_newer_offers_id():
    """Second review of PR #5775: the retry carries no id, and used to wipe the id of the chore Prime holds."""
    seen = []
    client, _redis = _client(FakeRedis(), writer=lambda body: seen.append(body) or True)
    client.post("/api/chores/lived", json={
        "verb": "offered", "issue": 10, "day": TODAY, "concern_id": CID, "seated": True})
    assert client.post("/api/chores/lived", json={"verb": "offered", "issue": 4, "day": TODAY}).json() == {"stored": True}
    board = client.get("/api/chores").json()
    assert (board["offered_issue"], board["offered_concern_id"]) == (10, CID)
    assert [body["event_id"] for body in seen] == ["chore:2026-12-18:10:offered", "chore:2026-12-18:4:offered"]


def test_an_offer_whose_day_did_not_save_leaves_one_row_that_day():
    """Orion's review of PR #5775, Q6: the row lands before the day, and the retry reuses its event id."""
    class DownOnce(FakeRedis):
        down = True

        async def set(self, key, value):
            if self.down:
                self.down = False
                raise ConnectionError("down")
            return await super().set(key, value)

    rows = {}
    client, _redis = _client(DownOnce(), writer=lambda body: rows.setdefault(body["event_id"], body) is not None)
    post = {"verb": "offered", "issue": 4, "day": TODAY, "concern_id": CID, "seated": True}
    assert client.post("/api/chores/lived", json=post).json() == {"stored": False}
    assert client.post("/api/chores/lived", json=post).json() == {"stored": True}
    assert list(rows) == ["chore:2026-12-18:4:offered"]


def test_reading_the_board_writes_a_taken_row_the_order_lost():
    progress, _order, event = turn.rank_update(turn.empty_progress(), [], issue=4991, act_id="act-1", day=TODAY)
    assert event is not None
    assert turn.unwritten_taken(progress)["act_id"] == "act-1"
    redis = FakeRedis({PROGRESS_KEY: turn.dump_progress(progress)})
    seen = []

    def writer(body):
        seen.append(body)
        return True

    client, redis = _client(redis, writer=writer)
    client.get("/api/chores")
    assert seen[0]["verdict"] == "taken"
    assert seen[0]["payload"]["verdict"] == "taken"
    assert ":verdict" in chore_events.INSERT_SQL
    stored = turn.progress_from_raw(redis.values[PROGRESS_KEY])
    assert stored["cards"]["4991"]["taken_event"] is True
    client.get("/api/chores")
    assert len(seen) == 1

    def fail(_body):
        return False

    again = FakeRedis({PROGRESS_KEY: turn.dump_progress(progress)})
    quiet, quiet_store = _client(again, writer=fail)
    assert quiet.get("/api/chores").status_code == 200
    missed = turn.progress_from_raw(quiet_store.values[PROGRESS_KEY])
    assert missed["cards"]["4991"].get("taken_event") is not True


def test_the_reader_rebuilds_the_chore_event_and_ignores_a_browse_row():
    row = {"event_id": "chore:2026-12-18:7:offered", "occurred_at": NOW,
           "payload_json": {"verdict": "offered", "issue": 7, "day": TODAY}}
    event = temporal_sources.chore(row)
    assert event is not None
    assert event.event_id == "chore:2026-12-18:7:offered"
    assert event.source_kind == "chore"
    assert event.source_table == "hub"
    assert event.verdict == "offered"
    assert event.label == "offered issue #7"
    assert temporal_sources.chore({"event_id": "hub_browse:20261218T0100:/", "occurred_at": NOW}) is None
    assert temporal_sources.ADAPTERS["chore"] is temporal_sources.chore


class _Durable:
    def __init__(self, text):
        self.text = text

    async def get_run(self, _run_id):
        return {"status": "completed", "harness_steps": {INTENTION_CARRY_STEP_KEY: {"text": self.text}}}


class _Notify:
    def __init__(self, *, ok=True, email_status="sent"):
        self.calls = []
        self.ok = ok
        self.email_status = email_status

    def send(self, request):
        self.calls.append(request)
        return SimpleNamespace(ok=self.ok, email_status=self.email_status)


def _desk(text, *, notify=None, writer=None, redis=None, gate=None):
    store = redis or FakeRedis()
    events = []

    def remember(body):
        events.append(body)
        return True if writer is None else writer(body)

    desk = IntentionDesk(
        pool_provider=lambda: None,
        durable=_Durable(text),
        outreach_provider=lambda: None,
        clock=lambda: NOW,
        chore_redis_provider=lambda: store,
        notify_provider=(lambda: notify) if notify is not None else None,
        chore_event_writer=remember,
        **({"gate_provider": lambda: gate} if gate is not None else {}),
    )
    return desk, store, events


def _deliver(route_target="4991"):
    return IntentionDeliverV1(
        concern_id=CID, run_id=f"intention-{CID}", correlation_id="corr-1",
        route="chore_pr", route_target=route_target)


def _order():
    return IntentionOrderV1(
        concern_id=CID, event_ref="chore:4991", run_id=f"intention-{CID}",
        correlation_id="corr-1", prime_act_id="act-1", why="the first open card")


def test_a_submitted_chore_writes_the_rank_and_a_lost_event_is_tried_again():
    desk, store, events = _desk("")
    asyncio.run(desk._record_chore_rank(_order()))
    assert json.loads(store.values[ORION_KEY]) == [4991]
    progress = turn.progress_from_raw(store.values[PROGRESS_KEY])
    assert progress["cards"]["4991"]["column"] == "working"
    assert progress["cards"]["4991"]["act_id"] == "act-1"
    assert events[0]["payload"]["verdict"] == "taken"

    def fail(_body):
        return False

    desk2, store2, events2 = _desk("", writer=fail)
    asyncio.run(desk2._record_chore_rank(_order()))
    assert json.loads(store2.values[ORION_KEY]) == [4991]
    naked = turn.progress_from_raw(store2.values[PROGRESS_KEY])
    assert naked["cards"]["4991"]["act_id"] == "act-1"
    assert naked["cards"]["4991"].get("taken_event") is not True
    assert events2 and events2[0]["payload"]["verdict"] == "taken"


def test_delivery_emails_a_block_once_and_an_unclear_reply_does_not():
    pr = "Draft is up: https://github.com/junebug-junie/Orion-Sapienform/pull/5401"
    desk, store, events = _desk(pr)
    result = asyncio.run(desk._deliver_chore(_deliver()))
    assert result.status == "already_delivered" and result.stored is True and result.pinged is False
    assert result.detail.startswith("pull request ")
    assert turn.progress_from_raw(store.values[PROGRESS_KEY])["cards"]["4991"]["column"] == "review"
    assert events[0]["payload"]["verdict"] == "review"

    notify = _Notify()
    blocked, blocked_store, blocked_events = _desk("BLOCKED: the suite will not start", notify=notify)
    first = asyncio.run(blocked._deliver_chore(_deliver()))
    assert first.status == "already_delivered" and first.pinged is True
    assert first.detail == "blocked: emailed Juniper"
    assert len(notify.calls) == 1
    assert notify.calls[0].dedupe_key == f"chore-blocked:4991:{TODAY}"
    assert notify.calls[0].channels_requested == ["email"]
    assert turn.progress_from_raw(blocked_store.values[PROGRESS_KEY])["cards"]["4991"]["column"] == "blocked"
    assert blocked_events[0]["payload"]["verdict"] == "blocked"
    second = asyncio.run(blocked._deliver_chore(_deliver()))
    assert second.status == "already_delivered"
    assert len(notify.calls) == 1
    assert len(blocked_events) == 1

    down = _Notify(ok=False, email_status="failed")
    failing, failing_store, failing_events = _desk("BLOCKED: still stuck", notify=down)
    missed = asyncio.run(failing._deliver_chore(_deliver()))
    assert missed.status == "unavailable"
    assert "email" in (missed.detail or "")
    assert PROGRESS_KEY not in failing_store.values
    assert failing_events == []

    skipped = _Notify(ok=True, email_status="skipped")
    quiet_mail, quiet_mail_store, quiet_mail_events = _desk("BLOCKED: smtp is down", notify=skipped)
    unsent = asyncio.run(quiet_mail._deliver_chore(_deliver()))
    assert unsent.status == "unavailable"
    assert "email" in (unsent.detail or "")
    assert PROGRESS_KEY not in quiet_mail_store.values
    assert quiet_mail_events == []
    assert len(skipped.calls) == 1

    quiet, quiet_store, quiet_events = _desk("I read the issue.")
    done = asyncio.run(quiet._deliver_chore(_deliver()))
    assert done.pinged is False
    assert done.detail.startswith("the turn ended without")
    assert turn.progress_from_raw(quiet_store.values[PROGRESS_KEY])["cards"]["4991"]["column"] == "working"
    assert quiet_events == []


def test_a_lost_block_event_does_not_send_a_second_email():
    notify = _Notify()
    store = FakeRedis()

    def fail(_body):
        return False

    lost, _, lost_events = _desk(
        "BLOCKED: the suite will not start", notify=notify, writer=fail, redis=store)
    first = asyncio.run(lost._deliver_chore(_deliver()))
    assert first.status == "unavailable"
    assert first.detail == "the chore event was not stored"
    assert len(notify.calls) == 1
    card = turn.progress_from_raw(store.values[PROGRESS_KEY])["cards"]["4991"]
    assert card["emailed"] is True
    assert card["column"] != "blocked"
    assert lost_events and lost_events[0]["payload"]["verdict"] == "blocked"

    recovered, _, recovered_events = _desk(
        "BLOCKED: the suite will not start", notify=notify, redis=store)
    second = asyncio.run(recovered._deliver_chore(_deliver()))
    assert second.status == "already_delivered" and second.pinged is True
    assert len(notify.calls) == 1
    assert turn.progress_from_raw(store.values[PROGRESS_KEY])["cards"]["4991"]["column"] == "blocked"
    assert recovered_events[0]["payload"]["verdict"] == "blocked"


class _Gate:
    def __init__(self):
        self.told = []

    async def block_told(self, run_id):
        self.told.append(run_id)


class _NoWrites(FakeRedis):
    async def set(self, *a, **kw):
        raise OSError("redis is away")


@pytest.mark.parametrize("broken", ["event", "redis"])
def test_the_gate_hears_of_the_chores_email_before_the_rest_can_fail(broken):
    """One block, one email. The event store or Redis can stay broken until the gate's own deadline for this run."""
    gate, store = _Gate(), _NoWrites() if broken == "redis" else FakeRedis()
    desk, _, _ = _desk("BLOCKED: the suite will not start", notify=_Notify(), writer=lambda _b: False, redis=store, gate=gate)
    assert asyncio.run(desk._deliver_chore(_deliver())).status == "unavailable"
    assert gate.told == [_deliver().run_id]


def test_the_gate_hears_of_an_earlier_block_email_on_the_next_try():
    """Hub can stop between the email and the word to the gate."""
    gate, store, notify = _Gate(), FakeRedis(), _Notify()
    asyncio.run(_desk("BLOCKED: x", notify=notify, writer=lambda _b: False, redis=store)[0]._deliver_chore(_deliver()))
    asyncio.run(_desk("BLOCKED: x", notify=notify, writer=lambda _b: False, redis=store, gate=gate)[0]._deliver_chore(_deliver()))
    assert len(notify.calls) == 1 and gate.told == [_deliver().run_id]


def test_the_gate_is_told_nothing_when_the_chores_email_did_not_go_or_there_is_no_block():
    gate = _Gate()
    for text, notify in (("BLOCKED: x", _Notify(ok=False, email_status="failed")), ("https://github.com/junebug-junie/Orion-Sapienform/pull/9", _Notify())):
        asyncio.run(_desk(text, notify=notify, gate=gate)[0]._deliver_chore(_deliver()))
    assert gate.told == []


class _Pool:
    def acquire(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return False


class _Runs:
    def __init__(self):
        self.submitted = []

    async def get_run(self, _run_id):
        return None

    async def submit(self, body):
        self.submitted.append(body)
        return 200, "{}"


def _ordering_desk(runs):
    return IntentionDesk(
        pool_provider=lambda: _Pool(),
        durable=runs,
        outreach_provider=lambda: None,
        clock=lambda: NOW,
        chore_redis_provider=lambda: FakeRedis(),
        chore_event_writer=lambda _body: True,
    )


def test_a_chore_brief_keeps_a_day_long_horizon_and_a_two_hour_timeout():
    runs = _Runs()
    order = IntentionOrderV1(
        concern_id=CID, event_ref="chore:4991", run_id=f"intention-{CID}",
        correlation_id="corr-1", prime_act_id="act-1", why="the first open card",
        timeout_sec=7200)
    result = asyncio.run(_ordering_desk(runs).order(order))
    assert result.status == "submitted"
    body = runs.submitted[0]
    brief = body["brief"]
    assert brief["timeout_sec"] == 7200.0
    horizon = datetime.fromisoformat(brief["horizon_at"])
    assert horizon - NOW == timedelta(hours=24)
    assert body["admission"]["deadline_at"] == brief["horizon_at"]
    assert body["admission"]["priority"] == "system"

    from orion.prime.intention_sources import chore as chore_adapter

    real = chore_adapter.adapt

    def short(event_ref, row, *, why, now=None):
        src = real(event_ref, row, why=why, now=now)
        return src.model_copy(update={"horizon_at": NOW + timedelta(minutes=30)})

    tight = _Runs()
    chore_adapter.adapt = short
    try:
        refused = asyncio.run(_ordering_desk(tight).order(order))
    finally:
        chore_adapter.adapt = real
    assert refused.status == "refused"
    assert "no room" in (refused.detail or "")
    assert tight.submitted == []


def test_a_lost_review_event_does_not_save_the_column():
    def fail(_body):
        return False

    desk, store, _events = _desk(
        "https://github.com/junebug-junie/Orion-Sapienform/pull/9", writer=fail)
    result = asyncio.run(desk._deliver_chore(_deliver()))
    assert result.status == "unavailable"
    assert PROGRESS_KEY not in store.values
    assert result.detail == "the chore event was not stored"


PR = "https://github.com/junebug-junie/Orion-Sapienform/pull/5425"
MERGED_AT = "2026-12-18T16:36:24Z"


def _review_progress(*, title="Let Prime take a chore"):
    progress = turn.empty_progress()
    card = {
        "column": "review",
        "emailed": False,
        "pr": PR,
        "act_id": "act-1",
        "url": "https://github.com/junebug-junie/Orion-Sapienform/issues/4991",
    }
    if title:
        card["title"] = title
    progress["cards"] = {"4991": card}
    return progress


def test_a_merged_pull_request_moves_the_card_to_done_once():
    progress = _review_progress()
    assert turn.reviews_to_check(progress) == [{"issue": 4991, "url": PR}]
    assert turn.pull_coords(PR) == ("junebug-junie", "Orion-Sapienform", 5425)
    assert turn.pull_coords("https://github.com/junebug-junie/Orion-Sapienform/issues/4991") is None
    assert turn.merged_at_of({"merged_at": MERGED_AT, "state": "closed", "merged": True}) == MERGED_AT
    assert turn.merged_at_of({"merged_at": None, "state": "closed", "merged": False}) is None
    assert turn.merged_at_of({"state": "open", "merged": False}) is None
    assert turn.merged_at_of({"merged": True}) is None
    assert turn.denver_day_of_merge("2026-12-19T08:00:00Z", fallback=TODAY) == "2026-12-19"
    assert turn.denver_day_of_merge("not a time", fallback=TODAY) == TODAY
    moved = turn.note_merged(progress, 4991, day=TODAY, pr_url=PR, merged_at=MERGED_AT)
    card = moved["cards"]["4991"]
    assert card["column"] == "done"
    assert card["done_day"] == TODAY
    assert card.get("done_event") is not True
    assert turn.unwritten_done(moved)[0]["day"] == TODAY
    later = turn.note_merged(moved, 4991, day="2026-12-19", pr_url=PR, merged_at=MERGED_AT)
    assert later["cards"]["4991"]["done_day"] == TODAY
    marked = turn.mark_done_event(moved, 4991)
    assert turn.unwritten_done(marked) == []
    assert turn.reviews_to_check(marked) == []
    stored = turn.progress_from_raw(turn.dump_progress(marked))
    assert stored["cards"]["4991"]["done_event"] is True
    assert stored["cards"]["4991"]["title"] == "Let Prime take a chore"
    stayed, quiet = turn.apply_reply(marked, 4991, {"kind": "pr", "url": PR})
    assert quiet is None and stayed["cards"]["4991"]["column"] == "done"
    blocked, _quiet = turn.apply_reply(marked, 4991, {"kind": "blocked"}, emailed=True)
    assert blocked["cards"]["4991"]["column"] == "done"
    held = turn.empty_progress()
    held["cards"] = {"4991": {"column": "working", "emailed": False, "pr": PR}}
    assert turn.note_merged(
        held, 4991, day=TODAY, pr_url=PR, merged_at=MERGED_AT)["cards"]["4991"]["column"] == "working"
    assert turn.reviews_to_check(held) == []
    outside = turn.done_cards_outside([], marked, repo="junebug-junie/Orion-Sapienform")
    assert outside[0]["column"] == "done"
    assert outside[0]["title"] == "Let Prime take a chore"
    assert outside[0]["number"] == 4991
    assert turn.done_cards_outside([{"number": 4991}], marked, repo="") == []
    row = {"event_id": "chore:2026-12-18:4991:done", "occurred_at": NOW,
           "payload_json": {"verdict": "done", "issue": 4991, "day": TODAY, "pr_url": PR,
                            "merged_at": MERGED_AT, "noticed_at": "2026-12-19T09:00:00Z"},
           "label": "done issue #4991"}
    event = temporal_sources.chore(row)
    assert event is not None and event.verdict == "done"
    assert event.payload["merged_at"] == MERGED_AT
    assert event.payload["noticed_at"] == "2026-12-19T09:00:00Z"
    assert event.event_id == "chore:2026-12-18:4991:done"


def test_reading_the_board_marks_a_merged_pull_request_done_once():
    redis = FakeRedis({PROGRESS_KEY: turn.dump_progress(_review_progress())})
    seen = []
    calls = []

    def writer(body):
        seen.append(body)
        return True

    def pulls(url):
        calls.append(url)
        return MERGED_AT

    client, redis = _client(redis, writer=writer, pull_reader=pulls)
    board = client.get("/api/chores").json()
    done = [card for card in board["cards"] if card["number"] == 4991]
    assert len(done) == 1
    assert done[0]["column"] == "done"
    assert done[0]["title"] == "Let Prime take a chore"
    assert done[0]["pr"] == PR
    assert 4991 not in board["prime_order"]
    assert turn.decide(board, today=TODAY, chore_open=False) != 4991
    assert seen[0]["verdict"] == "done"
    assert seen[0]["event_id"] == "chore:2026-12-18:4991:done"
    assert seen[0]["payload"]["pr_url"] == PR
    assert seen[0]["payload"]["act_id"] == "act-1"
    assert seen[0]["payload"]["merged_at"] == MERGED_AT
    assert seen[0]["payload"]["noticed_at"].endswith("Z")
    detail = next(col["detail"] for col in board["columns"] if col["id"] == "done")
    assert "not marked done" not in detail
    client.get("/api/chores")
    assert len(seen) == 1
    assert calls == [PR]


def test_a_closed_pull_request_that_did_not_merge_stays_in_review():
    redis = FakeRedis({PROGRESS_KEY: turn.dump_progress(_review_progress())})
    seen = []

    def writer(body):
        seen.append(body)
        return True

    client, redis = _client(redis, writer=writer, pull_reader=lambda _url: "")
    board = client.get("/api/chores").json()
    assert [card for card in board["cards"] if card["number"] == 4991] == []
    stored = turn.progress_from_raw(redis.values[PROGRESS_KEY])
    assert stored["cards"]["4991"]["column"] == "review"
    assert seen == []


def test_a_github_miss_leaves_the_review_card_where_it_is():
    redis = FakeRedis({PROGRESS_KEY: turn.dump_progress(_review_progress())})
    seen = []
    client, redis = _client(
        redis, writer=lambda body: seen.append(body) or True, pull_reader=lambda _url: None)
    assert client.get("/api/chores").status_code == 200
    stored = turn.progress_from_raw(redis.values[PROGRESS_KEY])
    assert stored["cards"]["4991"]["column"] == "review"
    assert seen == []

    def boom(_url):
        raise RuntimeError("github down")

    down, down_store = _client(
        FakeRedis({PROGRESS_KEY: turn.dump_progress(_review_progress())}),
        writer=lambda body: seen.append(body) or True, pull_reader=boom)
    assert down.get("/api/chores").status_code == 200
    assert turn.progress_from_raw(down_store.values[PROGRESS_KEY])["cards"]["4991"]["column"] == "review"


def test_a_merged_issue_that_left_the_list_keeps_the_title_github_still_has():
    bare = _review_progress(title="")
    redis = FakeRedis({PROGRESS_KEY: turn.dump_progress(bare)})
    seen = []
    faces = []

    def writer(body):
        seen.append(body)
        return True

    def issue_face(number):
        faces.append(number)
        return {"title": "Closed chore", "url": "https://github.com/junebug-junie/Orion-Sapienform/issues/4991"}

    client, redis = _client(
        redis, writer=writer, pull_reader=lambda _url: MERGED_AT, issue_reader=issue_face)
    board = client.get("/api/chores").json()
    done = [card for card in board["cards"] if card["number"] == 4991]
    assert done[0]["column"] == "done"
    assert done[0]["title"] == "Closed chore"
    assert faces == [4991]
    assert seen[0]["event_id"] == "chore:2026-12-18:4991:done"
    client.get("/api/chores")
    assert faces == [4991]
    assert len(seen) == 1


def test_an_open_issue_whose_pull_request_merged_leaves_the_open_column():
    def lister():
        issues, err = _issues()
        return issues + [{
            "number": 4991, "title": "From the list",
            "url": "https://github.com/junebug-junie/Orion-Sapienform/issues/4991",
            "labels": [], "updatedAt": "2026-12-18T12:00:00Z",
        }], err

    redis = FakeRedis({PROGRESS_KEY: turn.dump_progress(_review_progress(title=""))})
    seen = []

    def issue_face(_number):
        raise AssertionError("the open list already has the title")

    client, _redis = _client(
        redis, writer=lambda body: seen.append(body) or True, pull_reader=lambda _url: MERGED_AT,
        issue_reader=issue_face, lister=lister)
    board = client.get("/api/chores").json()
    done = [card for card in board["cards"] if card["number"] == 4991]
    assert done[0]["column"] == "done"
    assert done[0]["title"] == "From the list"
    assert 4991 in board["prime_order"]
    assert turn.decide(board, today=TODAY, chore_open=False) != 4991
    assert len(seen) == 1


def test_a_merge_check_does_not_drop_a_card_written_while_github_was_reading():
    redis = FakeRedis({PROGRESS_KEY: turn.dump_progress(_review_progress())})

    def pulls(_url):
        current = turn.progress_from_raw(redis.values[PROGRESS_KEY])
        current["cards"]["10"] = {"column": "working", "emailed": False, "act_id": "act-10"}
        redis.values[PROGRESS_KEY] = turn.dump_progress(current)
        return MERGED_AT

    client, redis = _client(redis, writer=lambda body: True, pull_reader=pulls)
    client.get("/api/chores")
    stored = turn.progress_from_raw(redis.values[PROGRESS_KEY])
    assert stored["cards"]["4991"]["column"] == "done"
    assert stored["cards"]["4991"]["done_event"] is True
    assert stored["cards"]["10"]["column"] == "working"
    assert stored["cards"]["10"]["act_id"] == "act-10"


def test_a_lost_done_event_is_tried_again_without_asking_github():
    calls = []

    def pulls(url):
        calls.append(url)
        return MERGED_AT

    redis = FakeRedis({PROGRESS_KEY: turn.dump_progress(_review_progress())})
    missed, store = _client(redis, writer=lambda _body: False, pull_reader=pulls)
    first = missed.get("/api/chores").json()
    assert [card["column"] for card in first["cards"] if card["number"] == 4991] == ["done"]
    naked = turn.progress_from_raw(store.values[PROGRESS_KEY])
    assert naked["cards"]["4991"]["column"] == "done"
    assert naked["cards"]["4991"].get("done_event") is not True
    assert calls == [PR]
    seen = []
    recovered, store = _client(store, writer=lambda body: seen.append(body) or True, pull_reader=pulls)
    recovered.get("/api/chores")
    assert len(seen) == 1
    assert seen[0]["verdict"] == "done"
    assert calls == [PR]
    assert turn.progress_from_raw(store.values[PROGRESS_KEY])["cards"]["4991"]["done_event"] is True


OTHER_PR = "https://github.com/junebug-junie/Orion-Sapienform/pull/5375"


def _two_reviews():
    progress = _review_progress()
    progress["cards"]["4992"] = {
        "column": "review",
        "emailed": False,
        "pr": OTHER_PR,
        "title": "Second",
    }
    return progress


def test_a_slow_merge_check_stops_and_the_next_card_waits():
    redis = FakeRedis({PROGRESS_KEY: turn.dump_progress(_two_reviews())})
    asked = []

    async def pulls(url):
        asked.append(url)
        await asyncio.sleep(1)
        return MERGED_AT

    client, redis = _client(
        redis, writer=lambda body: True, pull_reader=pulls, budget=0.05)
    client.get("/api/chores")
    stored = turn.progress_from_raw(redis.values[PROGRESS_KEY])
    assert stored["cards"]["4991"]["column"] == "review"
    assert stored["cards"]["4992"]["column"] == "review"
    assert asked == [PR]


def test_a_fast_unmerged_card_does_not_block_the_next_merge():
    redis = FakeRedis({PROGRESS_KEY: turn.dump_progress(_two_reviews())})
    asked = []

    def pulls(url):
        asked.append(url)
        return MERGED_AT if url == OTHER_PR else ""

    client, redis = _client(redis, writer=lambda body: True, pull_reader=pulls)
    client.get("/api/chores")
    stored = turn.progress_from_raw(redis.values[PROGRESS_KEY])
    assert stored["cards"]["4991"]["column"] == "review"
    assert stored["cards"]["4992"]["column"] == "done"
    assert asked == [PR, OTHER_PR]


def test_a_merged_pull_request_in_another_repo_stays_in_review():
    redis = FakeRedis({PROGRESS_KEY: turn.dump_progress(_review_progress())})
    asked = []
    seen = []

    def pulls(url):
        asked.append(url)
        return MERGED_AT

    client, redis = _client(
        redis, writer=lambda body: seen.append(body) or True, pull_reader=pulls, repo="other/repo")
    client.get("/api/chores")
    stored = turn.progress_from_raw(redis.values[PROGRESS_KEY])
    assert stored["cards"]["4991"]["column"] == "review"
    assert asked == []
    assert seen == []
    assert turn.pull_in_repo(PR, "junebug-junie/Orion-Sapienform") is True
    assert turn.pull_in_repo(PR, "other/repo") is False


class _RaceRedis:
    """WATCH/MULTI that loses the first write to a delivery, then keeps both."""

    def __init__(self, raw, raced):
        self.raw = raw
        self.raced = raced

    async def get(self, key):
        return self.raw if key == PROGRESS_KEY else None

    def pipeline(self, transaction=True):
        return _RacePipe(self)


class _RacePipe:
    def __init__(self, redis):
        self.r = redis
        self.seen = None
        self.queued = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def watch(self, key):
        self.seen = self.r.raw

    async def get(self, key):
        return self.r.raw

    def multi(self):
        return None

    def set(self, key, value):
        self.queued = value

    async def execute(self):
        from redis.exceptions import WatchError

        if self.r.raced is not None:
            self.r.raw = self.r.raced
            self.r.raced = None
            raise WatchError()
        if self.r.raw != self.seen:
            raise WatchError()
        self.r.raw = self.queued


def test_a_write_that_lands_after_the_re_read_is_kept():
    raced = _review_progress()
    raced["cards"]["10"] = {
        "column": "review", "emailed": False, "pr": OTHER_PR, "title": "Arrived late",
    }
    redis = _RaceRedis(turn.dump_progress(_review_progress()), turn.dump_progress(raced))
    client, _redis = _client(redis, writer=lambda body: True, pull_reader=lambda _url: MERGED_AT)
    client.get("/api/chores")
    stored = turn.progress_from_raw(redis.raw)
    assert stored["cards"]["4991"]["column"] == "done"
    assert stored["cards"]["10"]["column"] == "review"
    assert stored["cards"]["10"]["pr"] == OTHER_PR


def test_an_unknown_chore_verdict_is_dropped_and_named(caplog):
    row = {"event_id": "chore:2026-12-18:1:later", "occurred_at": NOW,
           "payload_json": {"verdict": "later", "issue": 1}, "label": "later issue #1"}
    with caplog.at_level("WARNING", logger="orion.temporal_self.sources"):
        assert temporal_sources.chore(row) is None
    assert "chore_verdict_unlisted" in caplog.text
    assert "later" in caplog.text
