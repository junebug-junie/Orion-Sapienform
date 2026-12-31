"""One fix from a written daily letter in Hub: the offer and the no, the Cortex kickoff, and the evidence-gated verdict.

Fake Postgres, Redis, bus and durable-runs. The desk, the routes, the contracts and the pure parts are the real ones."""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

HUB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = HUB_ROOT.parents[1]
for p in (str(REPO_ROOT), str(HUB_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from orion.chores import letter_chore as lc  # noqa: E402
from orion.chores import turn  # noqa: E402
from orion.core.bus.bus_schemas import ServiceRef  # noqa: E402
from orion.dig.day_letter import part_lengths, whole_letter  # noqa: E402
from orion.privacy.personal_terms import _h  # noqa: E402
from orion.schemas.durable_run import DurableRunRequestV1  # noqa: E402
from orion.schemas.intention import (  # noqa: E402
    IntentionDeliverV1,
    IntentionOrderV1,
    intention_correlation_id,
    intention_run_id,
)
from scripts import chore_events, chore_routes  # noqa: E402
from scripts.cortex_kickoff import ADMISSION_DISABLED, CortexKickoff  # noqa: E402
from scripts.intention_order import IntentionDesk, build_carry_request  # noqa: E402
from scripts.letter_chore_desk import (  # noqa: E402
    ENDED_REASON,
    LET_GO_REASON,
    LATEST_SQL,
    LETTER_SQL,
    MOMENTS_SQL,
    RECEIPTS_SQL,
    RUN_EVENTS_SQL,
    LetterChoreDesk,
    LetterChoreUnavailable,
    fetch_named_pull,
)  # noqa: E402

NOW = datetime(2026, 12, 22, 18, 0, tzinfo=timezone.utc)
DAY = "2026-12-21"
CID = lc.concern_id_for(DAY)
RUN = intention_run_id(CID)
CORR = intention_correlation_id(CID)
URL = f"https://github.com/{turn.DEFAULT_REPO}/pull/5800"
NOTE = "An invented letter about a gate. " * 500
CARRY = "- the gate thread"
LENGTHS = part_lengths(date.fromisoformat(DAY), whole_letter(NOTE, CARRY))


class FakeRedis:
    def __init__(self):
        self.values, self.fail_set = {}, False

    async def get(self, key):
        return self.values.get(key)

    async def set(self, key, value):
        if self.fail_set:
            raise ConnectionError("down")
        self.values[key] = value


class Http:
    """The now: one read with five items, and its close."""

    def __init__(self):
        self.gets, self.posts = [], []

    def get(self, url, *, params=None, timeout=None):
        self.gets.append(params)
        items = [{"event_id": f"kind:{i}", "label": f"moment {i}"} for i in range(5)]
        return NS(status_code=200, json=lambda: {"shown_id": f"shown-{len(self.gets)}", "items": items})

    def post(self, url, *, json=None, timeout=None):
        self.posts.append(json)
        return NS(status_code=200, json=lambda: {})


class World:
    """Everything outside the desk, in memory."""

    def __init__(self):
        self.letters = {DAY: (NOTE, CARRY)}
        self.traces, self.run_events, self.rows, self.submitted = [], [], [], []
        self.redis, self.http = FakeRedis(), Http()
        self.run, self.runs_down, self.store_rows, self.kick = None, False, True, ("accepted", None)
        self.kicked = []
        self.pull = {"user": {"login": lc.ORION_GITHUB_LOGIN}, "created_at": (NOW + timedelta(hours=1)).isoformat(),
                     "head": {"ref": f"fix/{lc.branch_name(DAY)}"}, "body": "A fix."}
        self.pulls_read = []

    # GitHub
    async def named_pull(self, url):
        self.pulls_read.append(url)
        if isinstance(self.pull, Exception):
            raise self.pull
        return self.pull

    # asyncpg
    def acquire(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def fetchval(self, sql, first, last):
        assert sql == LATEST_SQL
        days = [d for d in map(date.fromisoformat, self.letters) if first <= d <= last]
        return max(days) if days else None

    async def fetchrow(self, sql, day):
        found = self.letters.get(day.isoformat())
        if found is None:
            return None
        assert sql == LETTER_SQL
        return {"letter_date": day, "run_id": "orion-day-x", "note_md": found[0], "carry_forward_md": found[1]}

    async def fetch(self, sql, arg):
        if sql == RECEIPTS_SQL:
            assert arg == f"intention_carry:{CID}"
            return self.traces
        if sql == MOMENTS_SQL:
            return sorted(({"day": r["payload"]["day"], "verdict": r["verdict"], "occurred_at": r["occurred_at"],
                            **{k: r["payload"].get(k) for k in ("pr_url", "reason", "merged_at", "merge_commit_sha", "evidence",
                                                                "act_id", "attempt", "pr_number", "looked_at", "result_chars", "cause")}}
                           for r in self.rows if r["occurred_at"] >= arg), key=lambda r: r["occurred_at"])
        assert sql == RUN_EVENTS_SQL and arg == RUN
        return self.run_events

    # durable-runs
    async def get_run(self, run_id):
        return self.run

    async def submit(self, body):
        self.submitted.append(body)
        return 202, ""

    # the rest
    def write(self, body):
        assert body["payload"].get("cause") in (None, *lc.CAUSES)
        if self.store_rows:
            self.rows.append(body)
        return self.store_rows

    async def kickoff(self, request, *, label):
        self.kicked.append(request)
        return self.kick

    def desk(self, hashes=lambda: {_h("zebulon")}):
        return LetterChoreDesk(pool_provider=lambda: self, redis_provider=lambda: self.redis, durable_runs_url="http://dr",
                               clock=lambda: NOW, event_writer=self.write, hashes_loader=hashes, http=self.http,
                               named_pull=self.named_pull)

    def intentions(self, **kw):
        return IntentionDesk(pool_provider=lambda: self, durable=self, clock=lambda: NOW, outreach_provider=kw.pop("outreach_provider", lambda: None),
                             letter_desk=kw.pop("letter_desk", self.desk()), cortex_kickoff=self.kickoff,
                             notify_provider=lambda: pytest.fail("a letter fix never sends an email"), **kw)

    def client(self):
        app = FastAPI()
        app.state.letter_chore_desk = self.desk()
        app.include_router(chore_routes.router)
        return TestClient(app)

    @property
    def progress(self):
        return lc.progress_from_raw(self.redis.values.get(lc.PROGRESS_KEY))

    def verdicts(self):
        return [r["verdict"] for r in self.rows]


@pytest.fixture
def world():
    return World()


def order(**kw):
    return IntentionOrderV1(**{"concern_id": CID, "event_ref": lc.event_ref(DAY), "run_id": RUN, "correlation_id": CORR,
                               "prime_act_id": "act_take_on", "why": "I want to look", "timeout_sec": 7200.0, **kw})


def deliver_req():
    return IntentionDeliverV1(concern_id=CID, run_id=RUN, correlation_id=CORR, route="letter_chore_pr", route_target=DAY)


def trace(parts=None, *, corr="turn-1", chars=None):
    rows = [{"url": lc.dig_command(DAY, k), "kind": "dig", "tool_name": "Bash", "content_chars": 0, "result_error_lines": 0,
             "result_chars": LENGTHS[k - 1] if chars is None else chars}
            for k in (parts or range(1, len(LENGTHS) + 1))]
    return {"correlation_id": corr, "receipts": json.dumps(rows)}


def completed(text, *, corr="turn-1"):
    return {"status": "completed", "created_at": NOW.isoformat(),
            "harness_steps": {"carry": {"text": text, "turn_correlation_id": corr}}}


def go(coro):
    return asyncio.run(coro)


# --- the offer and the no ------------------------------------------------------------------------


def test_status_offers_yesterdays_letter_and_never_todays(world):
    world.letters["2026-12-22"] = (NOTE, "")
    c = world.client()
    got = c.get("/api/chores/letter/status").json()
    assert (got["day"], got["error"], got["offered_days"]) == (DAY, None, [])
    world.letters.pop(DAY)
    assert c.get("/api/chores/letter/status").json()["day"] is None


def test_a_moment_is_written_as_an_experience_first_and_a_no_is_kept(world):
    c = world.client()
    r = c.post("/api/chores/letter/lived", json={"verb": "offered", "day": DAY, "concern_id": CID, "seated": True})
    assert r.json() == {"stored": True}
    assert c.post("/api/chores/letter/lived", json={"verb": "refused", "day": DAY}).json() == {"stored": True}
    assert world.verdicts() == ["offered", "refused"]
    assert world.rows[0]["event_id"] == f"letter_chore:{DAY}:offered" and world.rows[0]["payload"]["seated"] is True
    got = c.get("/api/chores/letter/status").json()
    assert got["offered_days"] == got["refused_days"] == [DAY] and got["states"] == {DAY: "refused"}
    assert lc.decide(got, letter_open=False, known_ids=set()) is None


def test_a_moment_that_was_not_stored_is_not_remembered(world):
    world.store_rows = False
    c = world.client()
    assert c.post("/api/chores/letter/lived", json={"verb": "refused", "day": DAY}).status_code == 503
    assert world.progress["refused_days"] == []


@pytest.mark.parametrize("day", ["2026-12-22", "2026-12-19", "2026-12-20", "not-a-date"])
def test_only_a_letter_written_in_the_last_two_days_is_accepted(world, day):
    r = world.client().post("/api/chores/letter/lived", json={"verb": "offered", "day": day})
    assert r.status_code == 422 and world.rows == []


def test_a_down_store_is_an_error_and_not_an_empty_history(world):
    desk = LetterChoreDesk(pool_provider=lambda: world, redis_provider=lambda: None, clock=lambda: NOW)
    got = go(desk.status())
    assert got["day"] is None and "unread" in got["error"]
    desk = LetterChoreDesk(pool_provider=lambda: None, redis_provider=lambda: world.redis, clock=lambda: NOW)
    assert "postgres" in go(desk.status())["error"]


# --- the order through Cortex --------------------------------------------------------------------


def test_the_order_goes_through_cortex_as_a_background_run_with_the_now_in_its_prompt(world):
    result = go(world.intentions().order(order()))
    assert (result.status, result.source, result.route, result.route_target) == (
        "submitted", "letter_chore", "letter_chore_pr", DAY)
    assert world.submitted == []  # never straight at orion-durable-runs
    [request] = world.kicked
    assert request.admission.priority == "background" and request.brief.timeout_sec == 7200.0
    assert request.admission.deadline_at == NOW + timedelta(hours=24)
    assert request.brief.prompt.startswith(f"prime_concern:{CID}")
    assert "[experience:kind:0]" in request.brief.prompt and "[experience:kind:3]" not in request.brief.prompt
    assert world.verdicts() == ["taken"] and world.progress["taken_days"] == [DAY]
    card = lc.card_of(world.progress, DAY)
    assert card["now_shown_id"] == "shown-1" and card["shown_event_ids"] == ["kind:0", "kind:1", "kind:2"]


def test_the_shown_now_survives_a_restart_and_is_read_once(world):
    world.kick = ("unconfirmed", "TimeoutError")
    assert go(world.intentions().order(order())).status == "unavailable"
    world.kick = ("accepted", None)
    assert go(world.intentions().order(order())).status == "submitted"  # a new desk: only Redis is shared
    assert len(world.http.gets) == 1 and "[experience:kind:0]" in world.kicked[1].brief.prompt


def test_a_resent_order_follows_the_run_that_exists_and_keeps_its_deadline(world):
    ordered = NOW - timedelta(hours=5)
    world.run = {"status": "waiting_resource", "created_at": ordered.isoformat()}
    result = go(world.intentions().order(order()))
    assert result.status == "exists" and result.horizon_at == ordered + timedelta(hours=24)
    assert world.kicked == [] and world.verdicts() == ["taken"]


def test_a_resent_order_follows_its_run_even_when_the_letter_can_no_longer_be_read(world):
    ordered = NOW - timedelta(hours=5)
    world.letters = {}
    assert go(world.intentions().order(order())).status == "refused" and world.verdicts() == []
    world.run = {"status": "completed", "created_at": ordered.isoformat(),
                 "carry": {"source": lc.SOURCE, "route": lc.ROUTE, "route_target": DAY}}
    result = go(world.intentions().order(order()))
    assert result.status == "exists" and result.route == lc.ROUTE and result.route_target == DAY
    assert result.horizon_at == ordered + timedelta(hours=24) and world.verdicts() == ["taken"] and world.kicked == []


def test_disabled_admission_is_said_out_loud_and_is_never_a_refusal(world, caplog):
    world.kick = ("disabled", ADMISSION_DISABLED)
    with caplog.at_level("WARNING"):
        result = go(world.intentions().order(order()))
    assert (result.status, result.detail) == ("unavailable", "cortex_durable_admission_disabled")
    assert f"letter_chore_cortex_kickoff_failed run={RUN} reason=admission_disabled" in caplog.text
    assert world.rows == [] and world.progress["refused_days"] == [] and world.progress["taken_days"] == []


def test_an_order_that_breaks_its_contract_is_refused_and_not_sent(world, monkeypatch):
    monkeypatch.setitem(IntentionDesk._order_letter.__globals__, "build_carry_request", lambda *a, **k: (_ for _ in ()).throw(ValueError("x")))
    assert go(world.intentions().order(order())).status == "refused" and world.kicked == []


def test_no_order_goes_out_when_its_now_could_not_be_kept(world):
    world.redis.fail_set = True
    assert go(world.intentions().order(order())).status == "unavailable" and world.kicked == []


def test_a_board_chore_still_goes_straight_in_at_system_priority(world):
    from orion.prime.intention_sources import chore

    src = chore.adapt("chore:7", {"issue": 7}, why="x", now=NOW)
    assert build_carry_request(order(event_ref="chore:7"), src).admission.priority == "system"


class Bus:
    enabled = True

    def __init__(self, payload=None, exc=None):
        self.payload, self.exc, self.sent = payload, exc, []
        self.codec = NS(decode=lambda data: NS(ok=True, envelope=NS(payload=data)))

    async def rpc_request(self, channel, envelope, *, reply_channel, timeout_sec):
        self.sent.append((channel, envelope, reply_channel))
        if self.exc:
            raise self.exc
        return {"data": self.payload}


def kick(world, bus):
    go(world.intentions().order(order()))
    k = CortexKickoff(bus_provider=lambda: bus, source=ServiceRef(name="orion-hub"), request_channel="orion:cortex:request",
                      result_prefix="orion:cortex:result", session_id="orion_intention")
    return go(k(world.kicked[0], label="letter fix"))


def test_an_order_past_its_last_start_never_reaches_cortex(world):
    result = go(world.intentions().order(order(start_by=NOW - timedelta(seconds=1))))
    assert result.status == "unavailable" and "send it again" in result.detail and world.kicked == []
    assert go(world.intentions().order(order(start_by=NOW))).status == "submitted"


def test_the_kickoff_envelope_is_what_cortex_reads_as_a_durable_run(world):
    bus = Bus({"status": "accepted"})
    assert kick(world, bus) == ("accepted", None)
    [(channel, envelope, reply)] = bus.sent
    assert channel == "orion:cortex:request" and envelope.kind == "cortex.orch.request"
    assert reply == envelope.reply_to == f"orion:cortex:result:{CORR}"
    request = DurableRunRequestV1.model_validate(envelope.payload["context"]["metadata"]["durable_run"])
    assert request.run_id == RUN and request.brief.source == "letter_chore"


@pytest.mark.parametrize("bus, answer", [
    (Bus({"status": "fail", "error": {"type": "AdmissionUnconfirmed", "message": ADMISSION_DISABLED}}), "disabled"),
    (Bus({"status": "fail", "error": {"type": "AdmissionUnconfirmed", "message": "timeout"}}), "unconfirmed"),
    (Bus(exc=TimeoutError("no reply")), "unconfirmed"), (Bus(None), "unconfirmed"), (None, "unconfirmed")])
def test_only_a_receipt_is_a_yes(world, bus, answer):
    assert kick(world, bus)[0] == answer


# --- the delivery --------------------------------------------------------------------------------


def ordered(world):
    go(world.intentions().order(order()))
    world.rows.clear()


def test_a_pull_request_is_a_review_and_its_cites_close_the_now(world):
    ordered(world)
    world.run, world.traces = completed(f"I fixed it because of [experience:kind:1] and [experience:kind:4].\n{URL}"), [trace()]
    result = go(world.intentions().deliver(deliver_req()))
    assert (result.status, result.stored, result.pinged, result.detail) == ("already_delivered", True, False, f"pull request {URL}")
    assert world.verdicts() == ["taken", "review"]
    body = world.rows[-1]["payload"]
    assert body["pr_url"] == URL and body["letter_parts"] == body["letter_parts_read"] == len(LENGTHS) >= 4
    assert body["note_md_chars"] == len(NOTE) and body["carry_forward_chars"] == len(CARRY)
    assert [p["cites"] for p in world.http.posts] == [["kind:1"]] and world.http.posts[0]["shown_id"] == "shown-1"
    # Asked again after a restart: the same answer, no second row, no second close.
    again = go(world.intentions().deliver(deliver_req()))
    assert again.detail == result.detail and len(world.rows) == 2 and len(world.http.posts) == 1


@pytest.mark.parametrize("pull, cause", [
    (None, "pull_not_found"),
    ({"user": {"login": "junebug-junie"}, "created_at": (NOW + timedelta(hours=1)).isoformat()}, "pull_not_orions"),
    ({"user": {"login": lc.ORION_GITHUB_LOGIN}, "created_at": (NOW - timedelta(days=3)).isoformat()}, "pull_not_in_run"),
    ({"user": {"login": lc.ORION_GITHUB_LOGIN}, "created_at": (NOW + timedelta(hours=1)).isoformat(),
      "head": {"ref": "fix/a-board-chore"}, "body": ""}, "pull_not_tied")])
def test_a_link_to_a_pull_request_this_run_did_not_open_is_unclear(world, pull, cause):
    ordered(world)
    world.run, world.traces, world.pull = completed(URL), [trace()], pull
    assert go(world.intentions().deliver(deliver_req())).detail.startswith("unclear: ")
    assert world.pulls_read == [URL] and world.verdicts() == ["taken", "unclear"]
    assert "pr_url" not in world.rows[-1]["payload"] and world.rows[-1]["payload"]["cause"] == cause
    assert world.rows[-1]["payload"]["named_pr_url"] == URL


def test_a_pull_request_github_did_not_answer_for_is_asked_again(world):
    ordered(world)
    world.run, world.traces, good = completed(URL), [trace()], world.pull
    world.pull = LetterChoreUnavailable("the pull request is unread: http 502")
    first = go(world.intentions().deliver(deliver_req()))
    assert (first.status, first.stored) == ("unavailable", False) and world.rows == []
    world.pull = good
    assert go(world.intentions().deliver(deliver_req())).detail == f"pull request {URL}"


@pytest.mark.parametrize("answer, found", [((404, {"message": "Not Found"}), None), ((200, {"number": 5800}), {"number": 5800})])
def test_githubs_answer_about_the_named_pull_request(monkeypatch, answer, found):
    async def fetch(owner, repo, number, token):
        assert (f"{owner}/{repo}", number, token) == (turn.DEFAULT_REPO, 5800, "t")
        return answer

    monkeypatch.setenv("ORION_GITHUB_TOKEN", "t")
    # The module the desk will import at call time: another test file may have loaded a second copy since.
    monkeypatch.setattr(importlib.import_module("scripts.chore_routes"), "fetch_pull", fetch)
    assert go(fetch_named_pull(URL)) == found


@pytest.mark.parametrize("token, answer", [("", (200, {})), ("t", (403, {})), ("t", (200, None)), ("t", TimeoutError())])
def test_an_unread_pull_request_is_never_taken_for_a_missing_one(monkeypatch, token, answer):
    async def fetch(*args):
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setenv("ORION_GITHUB_TOKEN", token)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    # The module the desk will import at call time: another test file may have loaded a second copy since.
    monkeypatch.setattr(importlib.import_module("scripts.chore_routes"), "fetch_pull", fetch)
    with pytest.raises(LetterChoreUnavailable):
        go(fetch_named_pull(URL))


def test_nothing_to_fix_counts_only_after_the_whole_letter(world):
    ordered(world)
    world.run, world.traces = completed("NOTHING_TO_FIX: it is all fixed"), [trace()]
    assert go(world.intentions().deliver(deliver_req())).detail == "nothing to fix: it is all fixed"
    assert world.verdicts()[-1] == "nothing_to_fix"


@pytest.mark.parametrize("traces, cause, ran", [
    ([trace([1, 2])], "parts_no_receipt", 2), ([trace(chars=10)], "parts_not_whole", len(LENGTHS)),
    ([{"correlation_id": "turn-1", "receipts": None}], "receipts_missing", None),
    ([{"correlation_id": "turn-1", "receipts": "[]"}], "parts_no_receipt", 0)])
def test_nothing_to_fix_without_the_whole_letter_is_unclear(world, traces, cause, ran):
    ordered(world)
    world.run, world.traces = completed("NOTHING_TO_FIX: it is all fixed"), traces
    detail = go(world.intentions().deliver(deliver_req())).detail
    assert detail.startswith("unclear: ") and world.verdicts()[-1] == "unclear"
    assert (world.rows[-1]["payload"]["cause"], world.rows[-1]["payload"].get("letter_parts_ran")) == (cause, ran)


def test_a_reply_with_no_answer_at_its_end_says_so_as_a_cause(world):
    ordered(world)
    world.run, world.traces = completed("I looked around."), [trace()]
    go(world.intentions().deliver(deliver_req()))
    assert world.rows[-1]["payload"]["cause"] == "reply_malformed"
    assert lc.read_reply(" \n")["cause"] == "reply_empty"


@pytest.mark.parametrize("last, verdict, cause", [("I was reading", "unclear", "reply_cut_short"), (URL, "review", None)])
def test_a_turn_the_harness_stopped_is_not_a_badly_ended_reply(world, last, verdict, cause):
    ordered(world)
    world.run, world.traces = completed(f"[Cut short - not a finished answer.]\n{last}"), [trace()]
    world.run["harness_steps"]["carry"]["cut_short"] = "timeout"
    go(world.intentions().deliver(deliver_req()))
    assert (world.verdicts()[-1], world.rows[-1]["payload"].get("cause")) == (verdict, cause)


@pytest.mark.parametrize("events, let_go, verdict, cause", [
    (["run.resource_granted", "run.failed"], False, "unclear", "run_failed"),
    (["run.resource_granted", "run.cancelled"], False, "unclear", "run_cancelled"),
    (["run.resource_granted"], True, "unclear", "let_go"), ([], False, "never_ran", "no_record"),
    (["run.failed"], False, "never_ran", "run_failed"),  # the pool refused it for good, before any queue
    (["run.waiting_resource", "run.cancelled"], False, "never_ran", "no_gpu")])
def test_a_run_that_left_no_reply_says_why(world, events, let_go, verdict, cause):
    ordered(world)
    world.run_events = [{"event": e, "detail": None} for e in events]
    go(world.desk().lived("never_ran", DAY, let_go=let_go))
    assert (world.verdicts()[-1], world.rows[-1]["payload"]["cause"]) == (verdict, cause)
    assert all(f"'{e}'" in RUN_EVENTS_SQL for e in events)  # Hub really asks for these events


def test_an_answer_that_stands_has_no_cause(world):
    ordered(world)
    world.run, world.traces = completed(URL), [trace()]
    go(world.intentions().deliver(deliver_req()))
    assert world.verdicts()[-1] == "review" and "cause" not in world.rows[-1]["payload"]


@pytest.mark.parametrize("traces, cause, ran, read", [
    ([{"correlation_id": "turn-1", "receipts": None}], "receipts_missing", None, 0),
    ([{"correlation_id": "turn-1", "receipts": "[]"}], "parts_no_receipt", 0, 0),
    ([trace(chars=1)], "parts_not_whole", len(LENGTHS), 0),
    ([{"correlation_id": "turn-1", "receipts": json.dumps([{k: v for k, v in r.items() if k != "result_chars"}
                                                           for r in json.loads(trace()["receipts"])])}],
     "parts_no_length", len(LENGTHS), 0)])
def test_a_pull_request_from_an_unread_letter_stands_and_the_row_says_so(world, traces, cause, ran, read):
    """The review on the pull request judges the work. The row must not look like a fix that came from the letter."""
    ordered(world)
    world.run, world.traces = completed(URL), traces
    assert go(world.intentions().deliver(deliver_req())).detail == f"pull request {URL}"
    body = world.rows[-1]["payload"]
    assert (world.verdicts()[-1], body["pr_url"], body["cause"]) == ("review", URL, cause)
    assert (body.get("letter_parts_ran"), body["letter_parts_read"]) == (ran, read)


def test_parts_read_in_an_earlier_attempt_count(world):
    ordered(world)
    world.run = completed("NOTHING_TO_FIX: quiet", corr="turn-2")
    first, rest = trace([1, 2], corr="turn-1"), trace(range(3, len(LENGTHS) + 1), corr="turn-2")
    world.traces = [first]
    # The reply's own turn is not recorded yet: judged now, an honest "nothing to fix" would read as unclear.
    assert go(world.intentions().deliver(deliver_req())).status == "not_ready" and world.rows == []
    world.traces = [first, rest]
    assert go(world.intentions().deliver(deliver_req())).detail == "nothing to fix: quiet"


def test_no_turn_record_yet_is_asked_again(world):
    ordered(world)
    world.run = completed(URL)
    assert go(world.intentions().deliver(deliver_req())).status == "not_ready" and world.rows == []


def test_blocked_sends_no_email_and_every_copy_of_the_reason_is_checked_for_names(world):
    ordered(world)
    world.run, world.traces = completed("BLOCKED: Zebulon has the key"), [trace()]
    detail = go(world.intentions().deliver(deliver_req())).detail  # the notify provider fails the test when asked
    assert detail == "blocked: [a private name] has the key"
    everything = json.dumps(world.rows, default=str) + world.redis.values[lc.PROGRESS_KEY]
    assert "ebulon" not in everything and world.rows[-1]["payload"]["reason"] == "[a private name] has the key"


def test_when_the_name_list_cannot_be_read_the_reason_is_withheld(world):
    ordered(world)
    world.run, world.traces = completed("BLOCKED: Zebulon has the key"), [trace()]
    desk = world.intentions(letter_desk=world.desk(hashes=lambda: (_ for _ in ()).throw(ValueError("empty"))))
    assert go(desk.deliver(deliver_req())).detail == f"blocked: {chore_events.REASON_WITHHELD}"


def test_the_event_writer_checks_the_reason_by_itself(world):
    chore_events.write_letter_chore_event(day=DAY, verdict="blocked", occurred_at=NOW, facts={"reason": "ask Zebulon"},
                                          writer=world.write, hashes_loader=lambda: {_h("zebulon")})
    assert world.rows[0]["payload"]["reason"] == "ask [a private name]"


def test_a_verdict_that_was_not_stored_is_asked_for_again(world):
    ordered(world)
    world.run, world.traces, world.store_rows = completed(URL), [trace()], False
    assert go(world.intentions().deliver(deliver_req())).status == "unavailable"
    assert lc.card_of(world.progress, DAY)["state"] == "taken" and world.http.posts == []


# --- a run that never got a GPU --------------------------------------------------------------------


def test_a_run_that_never_got_a_gpu_is_never_ran_and_not_a_no(world):
    ordered(world)
    world.run_events = [{"event": "run.economy_held", "detail": json.dumps({"reason": "outbid"})}]
    got = world.client().post("/api/chores/letter/lived", json={"verb": "never_ran", "day": DAY}).json()
    assert got == {"stored": True, "ran": False, "reason": "held by the body economy (outbid)"}
    assert world.rows[-1]["payload"]["cause"] == "no_gpu"
    assert world.verdicts() == ["never_ran"] and world.progress["refused_days"] == [] and world.progress["taken_days"] == [DAY]
    assert world.http.posts[0]["cites"] == []


def test_a_run_that_did_get_a_gpu_is_not_never_ran(world):
    ordered(world)
    world.run_events = [{"event": "run.resource_granted", "detail": None}]
    got = world.client().post("/api/chores/letter/lived", json={"verb": "never_ran", "day": DAY}).json()
    assert got == {"stored": False, "ran": True}
    # Its reply was never delivered: the letter ends unclear, once, and not as "taken" for good.
    assert world.verdicts() == ["unclear"] and world.rows[0]["payload"]["reason"] == ENDED_REASON
    assert world.rows[0]["payload"]["cause"] == "reply_not_delivered"
    world.client().post("/api/chores/letter/lived", json={"verb": "never_ran", "day": DAY})
    assert world.verdicts() == ["unclear"] and lc.card_of(world.progress, DAY)["state"] == "unclear"


def test_a_no_outlives_the_redis_string(world):
    assert world.client().post("/api/chores/letter/lived", json={"verb": "refused", "day": DAY}).status_code == 200
    world.redis.values.clear()
    status = world.client().get("/api/chores/letter/status").json()
    assert status["refused_days"] == [DAY] and lc.decide(status, letter_open=False, known_ids=[]) is None


@pytest.mark.parametrize("existing", [False, True])
def test_a_run_ordered_late_never_gets_a_deadline_after_primes_act(world, existing):
    act_waits_until = NOW + timedelta(hours=19)  # Prime took it on 5 h ago; Cortex was off until now
    if existing:
        world.run = {"status": "waiting_resource", "created_at": NOW.isoformat()}
    result = go(world.intentions().order(order(horizon_at=act_waits_until)))
    assert result.horizon_at == act_waits_until
    if not existing:
        assert world.kicked[0].admission.deadline_at == act_waits_until


def test_what_cortex_or_a_contract_says_is_checked_for_names(world, monkeypatch, caplog):
    world.kick = ("unconfirmed", "no route for Zebulon")
    with caplog.at_level("WARNING"):
        assert "ebulon" not in go(world.intentions().order(order())).detail + caplog.text
    monkeypatch.setitem(IntentionDesk._order_letter.__globals__, "build_carry_request",
                        lambda *a, **k: IntentionDeliverV1.model_validate({"route": "Zebulon"}))
    detail = go(world.intentions().order(order())).detail
    assert "route: literal_error" in detail and "ebulon" not in detail


@pytest.mark.parametrize("bus", [
    Bus({"status": "fail", "error": {"message": "x" * 294 + " Zebulon said no"}}), Bus(exc=RuntimeError("x" * 280 + " Zebulon"))])
def test_a_name_at_the_cut_of_cortexs_words_is_still_found(world, bus, caplog):
    kickoff = CortexKickoff(bus_provider=lambda: bus, source=ServiceRef(name="orion-hub"), request_channel="c",
                            result_prefix="r", session_id="s")
    desk = world.intentions()
    desk._cortex_kickoff = kickoff
    with caplog.at_level("INFO"):
        detail = go(desk.order(order())).detail
    assert "Zeb" not in detail + caplog.text and detail.startswith("cortex: ")


def test_a_failed_runs_own_error_is_not_repeated(world):
    ordered(world)
    world.run = {"status": "failed", "error": "the motor said Zebulon", "created_at": NOW.isoformat()}
    assert go(world.intentions().deliver(deliver_req())).detail == "the run ended failed"


def test_an_answer_is_stored_after_the_redis_string_was_lost_and_the_letter_is_old(world):
    later = NOW + timedelta(days=2)
    ordered(world)
    world.write({"occurred_at": NOW, "verdict": "taken", "payload": {"day": DAY}})
    world.redis.values.clear()
    desk = world.desk()
    desk._clock = lambda: later
    assert not lc.in_offer_window(DAY, later)
    assert go(desk.lived("never_ran", DAY))["ran"] is False and world.verdicts() == ["taken", "never_ran"]


def test_an_ended_letter_keeps_its_one_end_when_the_redis_string_is_lost(world):
    ordered(world)
    world.run, world.traces = completed(URL), [trace()]
    first = go(world.intentions().deliver(deliver_req())).detail
    world.redis.values.clear()
    world.run_events = [{"event": "run.resource_granted", "detail": None}]
    assert go(world.desk().lived("never_ran", DAY)) == {"stored": False, "ran": True}
    assert go(world.intentions().deliver(deliver_req())).detail == first == f"pull request {URL}"
    assert world.verdicts() == ["taken", "review"]


def test_a_slow_delivery_and_a_never_ran_cannot_both_end_it(world):
    ordered(world)
    world.run, world.traces = completed(URL), [trace()]
    world.run_events = [{"event": "run.resource_granted", "detail": None}]
    desk = world.desk()

    async def both():
        return await asyncio.gather(world.intentions(letter_desk=desk).deliver(deliver_req()), desk.lived("never_ran", DAY))

    delivered, asked = go(both())
    assert [v for v in world.verdicts() if v != "taken"] in (["review"], ["unclear"])
    assert asked == {"stored": False, "ran": True} and delivered.stored is True


def test_letting_go_before_it_ran_says_so(world):
    ordered(world)
    got = world.client().post("/api/chores/letter/lived", json={"verb": "never_ran", "day": DAY, "let_go": True}).json()
    assert got["reason"] == LET_GO_REASON == world.rows[-1]["payload"]["reason"] and world.rows[-1]["payload"]["cause"] == "let_go"
    # Asked again: the same end, not a second one.
    world.run_events = [{"event": "run.resource_granted", "detail": None}]
    again = world.client().post("/api/chores/letter/lived", json={"verb": "never_ran", "day": DAY}).json()
    assert again["reason"] == LET_GO_REASON and world.verdicts() == ["never_ran"]


def test_a_name_at_the_cut_is_still_found(world):
    ordered(world)
    world.run, world.traces = completed("BLOCKED: " + "x" * (lc.REASON_CAP - 4) + " Zebulon has the key"), [trace()]
    assert "Zeb" not in go(world.intentions().deliver(deliver_req())).detail


def test_chore_and_letter_chore_events_stamp_canonical_subject_refs():
    captured = []
    assert chore_events.write_chore_event(
        issue=42, verdict="taken", day=DAY, occurred_at=NOW, writer=lambda b: captured.append(b) or True
    )
    assert captured[-1]["subject_ref"] == "chore:42"
    assert chore_events.write_letter_chore_event(
        day=DAY, verdict="taken", occurred_at=NOW, facts={}, writer=lambda b: captured.append(b) or True,
        hashes_loader=lambda: set(),
    )
    assert captured[-1]["subject_ref"] == f"letter_chore:{DAY}"
