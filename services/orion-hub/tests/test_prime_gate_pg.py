"""The gate's record and its emails, against a REAL Postgres (scripts/prime_gate.py;
docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md). Runs the real migration, grant file and SQL.

``ORION_TEST_PG_URI`` must be a throwaway database: these tests DROP the gate's tables, notify_requests, orion_docker_call,
prime_thought_attention and endogenous_outreach_decisions.

    docker run -d --rm --name pg -e POSTGRES_PASSWORD=t -p 127.0.0.1:55511:5432 postgres:16-alpine
    ORION_TEST_PG_URI=postgresql://postgres:t@127.0.0.1:55511/postgres pytest tests/test_prime_gate_pg.py
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio
import requests
from urllib3.exceptions import NewConnectionError

from orion.notify.client import NotifyClient
from orion.prime import gate as rules
from orion.schemas.intention import INTENTION_CARRY_STEP_KEY, IntentionDeliverResultV1, IntentionDeliverV1, IntentionOrderResultV1, IntentionOrderV1
from orion.schemas.notify import NotificationAccepted
from orion.schemas.prime_gate import PrimeGateNoticeV1, PrimeGateRequestV1, PrimeGateWordsV1
from scripts.orion_day_order import DurableUnavailable
from orion.physiology.attention_pacing import CAP_EXEMPT_DOOR_POLICIES, CAP_EXEMPT_SOURCES
from scripts.prime_gate import CHAT_TODAY_SQL, EMAIL_SQL, NEED_LOCK_SQL, PrimeGate

PG = os.getenv("ORION_TEST_PG_URI", "")
pytestmark = [pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)"), pytest.mark.asyncio]
REPO = Path(__file__).resolve().parents[3]
SQL = REPO / "services/orion-sql-db"
T0 = datetime(2026, 12, 24, 5, 30, tzinfo=timezone.utc)   # 22:30 the evening before, in Denver
BASE = "http://hub.test:8080"
OFFLINE = requests.exceptions.ConnectionError(SimpleNamespace(reason=NewConnectionError(None, "refused")))


class Notify:
    """orion-notify. ``say``: an answer, an exception, or a list of them, one a call."""

    never_reached = staticmethod(NotifyClient.never_reached)

    def __init__(self):
        self.say, self.got = "sent", []

    def post(self, request):
        self.got.append(request)
        say = self.say.pop(0) if isinstance(self.say, list) else self.say
        if isinstance(say, BaseException):
            raise say
        status, _, detail = say.partition("|")
        return NotificationAccepted(ok=status == "sent", email_status=status, detail=detail or None)


class Durable:
    def __init__(self):
        self.runs, self.away, self.cancelled = {}, False, []

    async def get_run(self, run_id):
        if self.away:
            raise DurableUnavailable("ConnectError")
        return self.runs.get(run_id)

    async def cancel(self, run_id):
        if self.away:
            raise DurableUnavailable("ConnectError")
        self.cancelled.append(run_id)
        run = self.runs.get(run_id)
        if run is None:
            return False
        if run["status"] not in rules.TERMINAL:
            run["status"] = "cancelled"
        return True


class Outreach:
    def __init__(self):
        self.rows = []

    def record_gate_email(self, **kw):
        self.rows.append(kw)


class World:
    def __init__(self, pool):
        self.pool, self.now, self.notify, self.durable, self.outreach = pool, T0, Notify(), Durable(), Outreach()
        self.gate = self.new()

    def new(self, **kw):
        """A Hub that has just started."""
        self.gate = PrimeGate(**{**dict(enabled=True, email_enabled=True, pool_provider=lambda: self.pool, durable=self.durable, notify=self.notify,
                                        outreach_provider=lambda: self.outreach, public_base=BASE + "/", clock=lambda: self.now), **kw})
        return self.gate

    def later(self, **kw):
        self.now += timedelta(**kw)

    async def row(self, gate_id):
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow("SELECT * FROM prime_gate_event WHERE gate_id = $1", gate_id)
            return dict(row) if row else None

    async def emails(self, gate_id=None):
        async with self.pool.acquire() as conn:
            rows = await conn.fetch("SELECT * FROM prime_gate_email WHERE $1::text IS NULL OR gate_id = $1 ORDER BY created_at, gate_id, step", gate_id)
            return [dict(r) for r in rows]

    async def states(self, gate_id=None):
        return {e["step"]: e["status"] for e in await self.emails(gate_id)}

    async def said(self, n, status, why=None):
        """What notify_requests holds about the nth email."""
        async with self.pool.acquire() as conn:
            await conn.execute("INSERT INTO notify_requests VALUES ($1, $2, $3) ON CONFLICT (notification_id) DO UPDATE SET status = $2, drop_reason = $3",
                               str(self.notify.got[n].notification_id), status, why)

    async def take_on(self, n=1, *, status="submitted", words=None, waiting=None, gate=None, **kw):
        res = await (gate or self.gate).record_take_on(order(n, words=words, **kw), result(n, status), waiting=waiting)
        await self.gate.settle()
        return res

    async def ends(self, n=1, **run):
        self.durable.runs[f"intention-{n:016x}"] = {"status": "completed", **run}
        await self.gate.on_run_state(SimpleNamespace(workflow="intention.carry", status=run.get("status", "completed"), run_id=f"intention-{n:016x}"))
        await self.gate.settle()

    async def delivers(self, n=1, status="already_delivered"):
        await self.gate.delivered(IntentionDeliverV1(concern_id=f"{n:016x}", run_id=f"intention-{n:016x}", correlation_id="c", route="next_letter"),
                                  IntentionDeliverResultV1(concern_id=f"{n:016x}", status=status, stored=True))
        await self.gate.settle()

    async def ask(self, **kw):
        base = dict(gate_id="tell_000001", what="start", kind="tell_juniper", thought_id="thought_1", at=self.now)
        res = await self.gate.ask(PrimeGateRequestV1(**{**base, **kw}))
        await self.gate.settle()
        return res


def order(n=1, *, words=None, notice=True, event_ref="dream_day:2026-12-23#new0", why="it still matters"):
    note = PrimeGateNoticeV1(thought_id="thought_1", concern_name="the closet fan", to_juniper=PrimeGateWordsV1(**words) if words else None)
    return IntentionOrderV1(concern_id=f"{n:016x}", event_ref=event_ref, run_id=f"intention-{n:016x}", correlation_id=f"c{n}", prime_act_id=f"act_{n:06d}",
                            why=why, gate=note if notice else None)


def result(n=1, status="submitted", detail=None):
    return IntentionOrderResultV1(concern_id=f"{n:016x}", run_id=f"intention-{n:016x}", status=status, detail=detail or ("no route" if status == "refused" else None),
                                  horizon_at=T0 + timedelta(hours=24) if status in ("submitted", "exists") else None)


def reply(text):
    return {"harness_steps": {INTENTION_CARRY_STEP_KEY: {"text": text, "turn_correlation_id": "turn-1"}}}


def plain(request):
    """The email's text without what stands in a quoted block."""
    return "\n".join(line for line in request.body_text.splitlines() if not line.startswith(">"))


@pytest_asyncio.fixture
async def w():
    asyncpg = pytest.importorskip("asyncpg")
    pool = await asyncpg.create_pool(PG, min_size=1, max_size=8)
    async with pool.acquire() as conn:
        await conn.execute("DROP VIEW IF EXISTS prime_gate_daily; DROP TABLE IF EXISTS prime_gate_email, prime_gate_event, notify_requests, orion_docker_call, "
                           "prime_thought_attention, endogenous_outreach_decisions CASCADE")
        for _ in range(2):   # applied twice: the deploy may run it again
            await conn.execute((SQL / "manual_migration_prime_gate_v1.sql").read_text())
            await conn.execute((SQL / "manual_migration_prime_gate_v2_run_now.sql").read_text())
            await conn.execute((SQL / "manual_migration_prime_gate_v3_found_and_gpu.sql").read_text())
        await conn.execute((SQL / "manual_migration_endogenous_outreach_decisions_v1.sql").read_text())
        await conn.execute("CREATE TABLE notify_requests (notification_id varchar primary key, status text, drop_reason text)")
        await conn.execute("CREATE TABLE orion_docker_call (call_id text, method text, path text, decision text, reason text, claimed_turn text)")
        await conn.execute("CREATE TABLE prime_thought_attention (thought_id text primary key, thought_at timestamptz)")
    yield World(pool)
    await pool.close()


# --- a take-on ------------------------------------------------------------------------------------------------------------

async def test_a_started_take_on_is_one_row_and_one_email_in_orions_words(w):
    text = "The fan is louder.\nI <b>want</b> to know why & when."
    got = await w.take_on(words={"subject": "the fan", "text": text})
    assert got.stored and got.state == "starting" and got.to_juniper_chars == len(text)
    row = await w.row("act_000001")
    assert (row["state"], row["run_id"], row["to_juniper"], row["thought_id"], row["source"]) == ("starting", "intention-0000000000000001", text, "thought_1", "own_choice")
    assert row["started_at"] == T0 and row["ended_at"] is None and row["deadline_at"] == T0 + timedelta(hours=24)
    [mail] = w.notify.got
    assert mail.title == "Orion (queued): the fan" and mail.channels_requested == ["email"] and mail.severity == "info" and mail.recipient_group == "juniper_primary"
    assert "> The fan is louder.\n> I <b>want</b> to know why & when." in mail.body_text and "Orion wrote:" in mail.body_text
    assert "I &lt;b&gt;want&lt;/b&gt; to know why &amp; when." in mail.body_html and "<b>want" not in mail.body_html
    assert f"{BASE}/prime/gate/act_000001" in mail.body_text and "waits for the GPU" in mail.body_text
    [sent] = await w.emails()
    assert (sent["status"], sent["tries"], sent["sent_at"], sent["title"]) == ("sent", 1, T0, mail.title)
    assert [str(x) for x in sent["notification_ids"]] == [str(mail.notification_id)]
    assert w.outreach.rows == [{"notification_id": str(mail.notification_id), "gate_ids": ["act_000001:starting"]}]


async def test_with_no_words_the_why_stands_and_with_nothing_the_email_says_so(w):
    await w.take_on(1)
    assert "Orion wrote, as the reason:\n> it still matters" in w.notify.got[0].body_text
    async with w.pool.acquire() as conn:
        await conn.execute("UPDATE prime_gate_event SET why = NULL")
        await conn.execute("UPDATE prime_gate_email SET status = 'pending'")
    await w.gate.send_due()
    assert "Orion gave no reason." in w.notify.got[1].body_text and "Orion wrote" not in w.notify.got[1].body_text


async def test_the_same_order_twice_and_at_once_is_one_row_and_one_email(w):
    await asyncio.gather(*(w.gate.record_take_on(order(), result(status=s)) for s in ("submitted", "exists", "exists")))
    await w.gate.settle()
    w.new()   # and after a restart
    await w.take_on(status="exists")
    assert len(w.notify.got) == 1 and len(await w.emails()) == 1


async def test_an_older_prime_sends_no_notice_and_the_take_on_is_still_told(w):
    await w.gate.record_take_on(order(notice=False), result())
    await w.gate.settle()
    assert (await w.states()) == {"starting": "sent"} and "it still matters" in w.notify.got[0].body_text


async def test_a_refused_take_on_is_a_row_with_its_reason_and_no_email(w):
    got = await w.take_on(status="refused")
    row = await w.row("act_000001")
    assert got.state == "refused" and row["reason"] == "no route" and row["ended_at"] == T0 and row["started_at"] is None
    assert await w.emails() == [] and w.notify.got == []


async def test_an_order_with_no_answer_yet_says_trying_and_is_told_once(w):
    await w.take_on(status="unavailable")
    assert "trying to start this" in w.notify.got[0].body_text and "accepted 1" not in w.notify.got[0].body_text
    assert (await w.row("act_000001"))["started_at"] is None
    w.later(minutes=5)
    await w.take_on()
    row = await w.row("act_000001")
    assert row["started_at"] == T0 + timedelta(minutes=5) and row["decided_at"] == T0 and len(w.notify.got) == 1


async def test_a_take_on_she_was_told_of_and_that_is_then_refused_is_told_as_not_working(w):
    await w.take_on(status="unavailable")
    await w.take_on(status="refused")
    assert (await w.row("act_000001"))["state"] == "did_not_work"
    assert [m.title for m in w.notify.got] == ["Orion (queued): the closet fan", "Orion (did not work): the closet fan"]
    assert "no route" in w.notify.got[1].body_text


async def test_a_waiting_take_on_says_what_it_waits_for_and_its_start_is_told_too(w):
    await w.take_on(status="unavailable", waiting="something else Orion took on may still be running")
    row = await w.row("act_000001")
    assert row["state"] == "waiting" and row["started_at"] is None
    assert w.notify.got[0].title.startswith("Orion (waiting)") and "may still be running" in w.notify.got[0].body_text
    w.later(hours=2)
    await w.take_on(status="unavailable", waiting="another reason")
    assert len(w.notify.got) == 1 and (await w.row("act_000001"))["reason"] == "another reason"
    await w.take_on()
    row = await w.row("act_000001")
    assert row["state"] == "starting" and row["started_at"] == w.now and await w.states() == {"waiting": "sent", "starting": "sent"}


async def test_a_late_answer_never_puts_a_started_act_back(w):
    await w.take_on()
    await w.take_on(status="unavailable", waiting="x")
    assert (await w.row("act_000001"))["state"] == "starting" and await w.states() == {"starting": "sent"}


async def test_half_an_emoji_does_not_lose_the_words_or_the_email(w):
    half, mark = chr(0xD83D), chr(0xFFFD)
    got = await w.take_on(words={"text": f"hello {half}"})
    assert got.stored and (await w.row("act_000001"))["to_juniper"] == f"hello {mark}" and f"> hello {mark}" in w.notify.got[0].body_text
    assert (await w.ask(to_juniper={"text": f"again {half}"})).status == "stored"
    await w.ends(**reply(f"NEEDS_JUNIPER: a key {half}"))
    assert (await w.row("act_000001"))["ask"] == f"a key {mark}"


async def test_words_are_stored_whole_and_a_nul_does_not_lose_them(w):
    text = "x\n" * 20000 + "end\x00"
    got = await w.take_on(words={"text": text})
    assert got.to_juniper_chars == len(rules.clean(text)) == 40003 and len(re.findall("^> x$", w.notify.got[0].body_text, re.M)) == 20000


# --- the act goes on without the gate ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("broken", ["no table", "no pool", "pool raises", "off"])
async def test_nothing_the_gate_lacks_raises_or_holds_an_act(w, broken):
    if broken == "no table":
        async with w.pool.acquire() as conn:
            await conn.execute("DROP TABLE prime_gate_email, prime_gate_event")
    kw = {"no table": {}, "no pool": {"pool_provider": lambda: None}, "pool raises": {"pool_provider": lambda: 1 / 0}, "off": {"enabled": False}}[broken]
    g = w.new(**kw)
    assert await g.stopped(order()) is False
    got = await w.take_on()
    assert got.stored is False and got.detail
    res = await w.ask(to_juniper={"text": "x"})
    assert res.status == "unavailable" and res.gate_id == "tell_000001"      # Prime keeps it and asks again
    await g.on_run_state(SimpleNamespace(workflow="intention.carry", status="failed", run_id="r"))
    await g.delivered(IntentionDeliverV1(concern_id="1" * 16, run_id="intention-1", correlation_id="c", route="next_letter"),
                      IntentionDeliverResultV1(concern_id="1" * 16, status="already_delivered"))
    await g.settle()
    await g._quietly("sweep", g.sweep())
    assert w.notify.got == []


async def test_a_database_that_hangs_costs_the_act_at_most_the_wait(w, monkeypatch):
    monkeypatch.setattr("scripts.prime_gate.DB_WAIT_SEC", 0.05)
    async with w.pool.acquire() as conn:
        tx = conn.transaction()
        await tx.start()
        await conn.execute("LOCK TABLE prime_gate_event")
        assert await w.gate.stopped(order()) is False
        assert (await w.gate.record_take_on(order(), result())).stored is False
        await tx.rollback()


class Hung:
    """A connection that stopped answering: the query hangs, and so does its cleanup when it is cancelled."""

    def acquire(self):
        return self

    async def __aenter__(self):
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            await asyncio.sleep(3600)

    async def __aexit__(self, *a):
        return False


async def test_a_connection_that_hangs_even_when_cancelled_costs_the_wait_and_no_more(w, monkeypatch):
    monkeypatch.setattr("scripts.prime_gate.DB_WAIT_SEC", 0.05)
    g = w.new(pool_provider=Hung)

    async def everything():
        assert await g.stopped(order()) is False and (await g.record_take_on(order(), result())).stored is False
        assert (await g.ask(PrimeGateRequestV1(gate_id="tell_000001", what="start", kind="tell_juniper", thought_id="t", at=w.now))).status == "unavailable"
    await asyncio.wait_for(everything(), 2)


async def test_with_notify_down_the_act_starts_and_the_email_goes_when_it_is_back(w):
    w.notify.say = OFFLINE
    assert (await w.take_on()).stored
    [mail] = await w.emails()
    assert mail["status"] == "pending" and mail["next_try_at"] == T0 + timedelta(minutes=1)
    await w.gate.send_due()
    assert len(w.notify.got) == 1             # not before its time
    w.later(minutes=30)
    w.notify.say = "sent"
    await w.gate.send_due()
    assert await w.states() == {"starting": "sent"} and len(w.notify.got) == 2
    assert "accepted Wed Dec 23, 10:30 PM Denver time" in w.notify.got[1].body_text     # when it began, not when it was sent
    assert w.notify.got[0].notification_id != w.notify.got[1].notification_id


async def test_emails_switched_off_leaves_the_record_and_a_row_that_says_so(w):
    w.new(email_enabled=False)
    await w.take_on()
    [mail] = await w.emails()
    assert (await w.gate.today()).emails_unclear == 0      # no fault: somebody turned it off
    assert mail["status"] == "switched_off" and "switched off" in mail["detail"] and w.notify.got == [] and (await w.row("act_000001"))["state"] == "starting"


# --- one email, whatever happens -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("say,status", [("failed|SMTPServerDisconnected: closed", "unknown"), (requests.exceptions.ReadTimeout("slow"), "unknown"),
                                        (requests.exceptions.ConnectionError(ConnectionResetError(104, "reset")), "unknown"), ("skipped|policy", "skipped"),
                                        (requests.exceptions.HTTPError("500"), "unknown"), ("deferred", "skipped")])
async def test_an_email_that_may_have_gone_is_never_sent_again(w, say, status):
    w.notify.say = say
    await w.take_on()
    assert await w.states() == {"starting": status}
    w.notify.say = "sent"
    for _ in range(23):
        w.later(hours=1)
        await w.gate.sweep()
    assert len(w.notify.got) == 1


async def test_a_plain_no_is_tried_after_1_5_and_30_minutes_and_given_up_after_a_day(w):
    w.notify.say = "failed|OSError: [Errno 101] Network is unreachable"
    await w.take_on()
    at = []
    for minute in range(1, 25 * 60):
        w.later(minutes=1)
        n = len(w.notify.got)
        await w.gate.send_due()
        if len(w.notify.got) > n:
            at.append(minute)
    assert at[:4] == [1, 6, 36, 66] and at[-1] < 24 * 60
    [mail] = await w.emails()
    assert mail["status"] == "expired" and "Network is unreachable" in mail["detail"] and mail["tries"] == len(at) + 1 == len(set(mail["notification_ids"]))


class Killed(BaseException):
    """Hub died here."""


@pytest.mark.parametrize("where,record,after,emails", [
    ("before the claim", None, "sent", 1), ("before the send", None, "unknown", 0), ("after the send", ("sent", None), "sent", 1),
    ("after the send", ("failed", "gaierror: x"), "sent", 2), ("after the send", ("failed", "TimeoutError: x"), "unknown", 1),
    ("after the send", ("no_email", "policy"), "skipped", 1), ("after the send", ("pending", None), "unknown", 1), ("after the send", None, "unknown", 1)])
async def test_hub_killed_at_any_point_sends_no_second_email_and_leaves_nothing_stuck(w, monkeypatch, where, record, after, emails):
    real = w.notify.post
    g = w.gate

    async def dies(*a, **k):
        raise Killed

    if where == "before the claim":
        monkeypatch.setattr(g, "_send", dies)
    elif where == "before the send":
        monkeypatch.setattr("scripts.prime_gate.mail.build", lambda *a, **k: (_ for _ in ()).throw(Killed()))
    else:
        monkeypatch.setattr(g, "_stamp", dies)
    async with w.pool.acquire() as conn:   # the row, without the background send
        pass
    monkeypatch.setattr(g, "_later", lambda what, work: work.close())
    await g.record_take_on(order(), result())
    with pytest.raises(Killed):
        await g.send_due()
    monkeypatch.undo()
    if record:
        await w.said(0, *record)
    w.notify.post = real
    w.new()
    for minutes in (0, 5, 6, 30, 60):
        w.later(minutes=minutes)
        await w.gate.sweep()
        await w.gate.settle()
    assert await w.states() == {"starting": after} and len(w.notify.got) == emails


async def test_a_record_that_comes_late_settles_an_unclear_email(w):
    w.notify.say = requests.exceptions.ReadTimeout("slow")
    await w.take_on()
    w.later(hours=5)
    await w.gate.sweep()
    assert await w.states() == {"starting": "unknown"}
    today = await w.gate.today()
    assert (today.emails_unclear, today.emails_unclear_recent) == (1, 1)    # past midnight in Denver, and still counted
    before = w.now
    w.later(hours=24 * 4)
    today = await w.gate.today()
    assert (today.emails_unclear, today.emails_unclear_recent) == (1, 0)    # as long as it is on her page
    w.later(hours=24 * 11)
    assert (await w.gate.today()).emails_unclear == 0
    w.now = before
    await w.said(0, "sent")
    await w.gate.sweep()
    assert (await w.gate.today()).emails_unclear == 0
    [mail] = await w.emails()
    assert mail["status"] == "sent" and len(w.outreach.rows) == 1 and len(w.notify.got) == 1


async def test_a_first_try_that_was_sent_ends_the_matter_when_hub_died_in_a_later_one(w):
    w.notify.say = "failed|gaierror: x"
    await w.take_on()
    await w.said(0, "sent")
    async with w.pool.acquire() as conn:
        await conn.execute("UPDATE prime_gate_email SET status = 'sending', tries = 2, claimed_at = $1, notification_ids = notification_ids || gen_random_uuid()", T0)
    w.later(minutes=11)
    await w.gate.sweep()
    assert await w.states() == {"starting": "sent"} and len(w.notify.got) == 1


async def test_a_slow_answer_does_not_overwrite_a_newer_try(w):
    w.notify.say = "failed|gaierror: x"
    await w.take_on()
    first = str(w.notify.got[0].notification_id)
    w.later(minutes=2)
    w.notify.say = "sent"
    await w.gate.send_due()
    rows = await w.emails()
    assert await w.gate._stamp(rows, "unknown", "late", first, w.now, tries=1, was=["sent", "sending"]) == 0
    assert await w.states() == {"starting": "sent"}


async def test_the_next_email_says_once_that_an_earlier_one_was_not_confirmed(w):
    w.notify.say = requests.exceptions.ReadTimeout("slow")
    await w.take_on(1)
    w.notify.say = "sent"
    line = "Hub could not confirm that this earlier notice reached you: Orion (queued): the closet fan."
    w.later(minutes=30)
    await w.take_on(2)
    w.later(minutes=31)
    await w.take_on(3)
    w.later(minutes=1)
    await w.take_on(4)
    assert [line in m.body_text for m in w.notify.got] == [False, False, True, False] and line in w.notify.got[2].body_html
    [first, *_] = await w.emails("act_000001")
    assert first["status"] == "unknown" and first["doubt_told_at"] is not None


async def test_a_flood_becomes_an_hours_worth_and_one_with_nothing_lost(w):
    most = rules.EMAILS_PER_HOUR
    for n in range(1, most + 4):
        await w.take_on(n, words={"text": f"message number {n}."})
    assert len(w.notify.got) == rules.EMAILS_PER_HOUR
    w.later(minutes=59)
    await w.gate.send_due()
    assert len(w.notify.got) == most
    w.later(minutes=1)
    await w.gate.send_due()
    assert len(w.notify.got) == most + 1
    last = w.notify.got[-1]
    assert last.title == "Orion: 3 notices in one email" and all(f"> message number {n}." in last.body_text for n in range(most + 1, most + 4))
    assert {e["status"] for e in await w.emails()} == {"sent"} and len(w.outreach.rows) == most + 1
    assert (await w.gate.today()).emails_sent == most + 1      # emails, not rows


# --- a message ------------------------------------------------------------------------------------------------------------------------

async def test_in_a_steady_trickle_what_was_held_still_goes_out(w):
    """More an hour than may go out, all day. New emails must not take each freed place until the held ones are too old to send."""
    n = 0
    for minute in range(26 * 60):
        w.later(minutes=1)
        if minute % 2 == 0:
            for _ in range(2):
                n += 1
                await w.ask(gate_id=f"tell_{n:06d}", to_juniper={"text": f"note number {n}."})
        else:
            await w.gate.sweep()
    rows = await w.emails()
    assert len(rows) == n and "expired" not in {r["status"] for r in rows}
    assert any("notices in one email" in m.title for m in w.notify.got)
    said = "\n".join(m.body_text for m in w.notify.got)
    assert all(said.count(f"> note number {k}.") == 1 for k in range(1, n - 90))          # each once, and the last ones still wait
    assert max(r["sent_at"] - r["created_at"] for r in rows if r["sent_at"]) < timedelta(hours=2)


async def test_an_end_takes_the_unsent_start_with_it_and_keeps_orions_words(w):
    w.notify.say = OFFLINE
    await w.take_on(words={"text": "I want to look."})
    w.later(minutes=1)
    await w.gate.send_due()
    w.later(minutes=2)
    w.notify.say = "sent"
    w.notify.got.clear()
    await w.ends(status="failed", error="boom")
    for _ in range(3):
        w.later(minutes=31)
        await w.gate.sweep()
    [mail] = w.notify.got
    assert mail.title == "Orion (did not work): the closet fan" and "What Orion wrote when it began:\n> I want to look." in mail.body_text
    assert "accepted Wed Dec 23, 10:30 PM" in mail.body_text and "boom" in mail.body_text
    assert await w.states() == {"starting": "already_told", "did_not_work": "sent"}


async def test_an_unsent_start_still_goes_when_no_email_of_the_gates_follows_it(w):
    """The chore's own email told the block, and it does not carry what Orion wrote."""
    w.notify.say = OFFLINE
    await w.take_on(event_ref="chore:5", words={"text": "I want to look."})
    w.notify.say = "sent"
    w.notify.got.clear()
    await w.ends(**reply("BLOCKED: need a key"))
    await w.gate.block_told("intention-0000000000000001")
    await w.gate.settle()
    w.later(minutes=31)
    await w.gate.sweep()
    assert ["> I want to look." in m.body_text for m in w.notify.got] == [True]
    assert await w.states() == {"starting": "sent", "did_not_work": "already_told"}


async def test_a_start_takes_the_unsent_wait_with_it(w):
    w.notify.say = OFFLINE
    await w.take_on(status="unavailable", waiting="something else runs", words={"text": "I want to look."})
    w.notify.say = "sent"
    w.notify.got.clear()
    await w.take_on()
    w.later(minutes=31)
    await w.gate.sweep()
    [mail] = w.notify.got
    assert mail.title.startswith("Orion (queued)") and "> I want to look." in mail.body_text
    assert await w.states() == {"waiting": "already_told", "starting": "sent"}


async def test_a_message_alone_is_emailed_and_an_empty_one_sends_nothing(w):
    got = await w.ask(to_juniper={"subject": "hello", "text": "Look at the sky tonight."}, act_id="act_t")
    assert got.status == "stored" and got.to_juniper_chars == 24 and w.notify.got[0].title == "Orion: hello"
    row = await w.row("tell_000001")
    assert row["state"] == "done" and row["ended_at"] is not None and row["beside_move"] is False and row["act_id"] == "act_t"
    assert "Stop this" not in w.notify.got[0].body_text
    assert (await w.ask(to_juniper={"subject": "hello", "text": "Look at the sky tonight."})).to_juniper_chars == 24    # sent again: one email
    await w.ask(gate_id="tell_000002", to_juniper={"subject": "x", "text": "  "})
    assert await w.states("tell_000002") == {"message": "empty"} and len(w.notify.got) == 1


async def test_a_refused_move_and_an_act_hub_does_not_know_are_rows_and_nothing_runs(w):
    await w.ask(gate_id="refused_01", what="refused", kind="curiosity_focus", reason="a question is \x00still open", why="I wonder")
    await w.ask(gate_id="act_unknown", kind="fly_to_the_moon")
    await w.ask(gate_id="act_curious", kind="curiosity_now")
    for gate_id, words in (("refused_01", "still open"), ("act_unknown", "does not know the act 'fly_to_the_moon'"), ("act_curious", "does not start curiosity_now")):
        row = await w.row(gate_id)
        assert row["state"] == "refused" and words in row["reason"] and row["ended_at"] is not None
    assert await w.emails() == [] and w.durable.runs == {} and w.durable.cancelled == []


def _left(**kw):
    return dict(gate_id="promise_000001", what="promise_left", kind="promise", concern_id="p1", concern_name='a promise I made in chat: "I will look at the fan"',
                why="It is not mine to do.", reason="Orion let it go.", **kw)


async def test_a_promise_that_left_is_one_email_with_orions_why_however_often_it_is_sent(w):
    for _ in range(2):   # sent twice at once, and again by a Prime that did not hear the answer
        got = await asyncio.gather(*(w.gate.ask(PrimeGateRequestV1(thought_id="t", at=w.now, **_left())) for _ in range(3)))
        assert {g.status for g in got} == {"stored"}
        await w.gate.settle()
        w.new()
        w.later(hours=1)
    [mail] = w.notify.got
    assert mail.title.startswith("Orion (a promise): ") and "did not work" not in mail.body_text
    assert "Orion's reason for letting it go:\n> It is not mine to do." in mail.body_text and "> Orion let it go." in mail.body_text
    assert '> a promise I made in chat: "I will look at the fan"' in mail.body_text and "no record says it was kept" in mail.body_text
    assert "Orion gave no reason" not in mail.body_text and not re.search(r"\bI\b", plain(mail))
    row = await w.row("promise_000001")
    assert (row["state"], row["kind"], row["ended_at"], row["deadline_at"]) == ("promise_left", "promise", T0, None) and len(await w.emails()) == 1


async def test_one_query_says_what_happened_to_a_promise_whose_run_failed_and_that_then_left(w):
    await w.take_on(1, words={"subject": "the fan", "text": "off I go"})
    await w.ends(1, status="failed", error="harness_step_failed")
    await w.ask(**{**_left(), "concern_id": f"{1:016x}"})
    async with w.pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT e.gate_id, e.kind, e.state, e.reason, e.why, m.step, m.status AS email FROM prime_gate_event e "
            "LEFT JOIN prime_gate_email m USING (gate_id) WHERE e.concern_id = $1 ORDER BY e.decided_at, e.kind DESC, m.created_at, m.step DESC", f"{1:016x}")
    assert [(r["gate_id"], r["state"], r["step"], r["email"]) for r in rows] == [
        ("act_000001", "did_not_work", "starting", "sent"), ("act_000001", "did_not_work", "did_not_work", "sent"),
        ("promise_000001", "promise_left", "did_not_work", "sent")]


async def test_a_promise_that_left_undecided_says_so_and_an_unsent_one_is_tried_again(w):
    w.notify.say = OFFLINE
    await w.ask(**{**_left(), "why": None, "reason": "Orion was asked to decide on it, and did not."})
    assert await w.states() == {"did_not_work": "pending"}
    w.notify.say = "sent"
    w.later(minutes=2)
    await w.gate.send_due()
    assert await w.states() == {"did_not_work": "sent"} and "letting it go" not in w.notify.got[-1].body_text and "> Orion was asked to decide on it, and did not." in w.notify.got[-1].body_text


async def test_a_concern_left_undecided_is_a_row_and_no_email(w):
    await w.ask(gate_id="undecided_1", what="refused", kind="undecided", reason="That is not a no.")
    assert (await w.row("undecided_1"))["state"] == "undecided" and await w.emails() == [] and w.notify.got == []


async def test_a_start_orion_put_off_is_told_as_waiting_and_then_as_starting(w):
    req = dict(gate_id="act_000001", what="waiting", kind="take_on", act_id="act_000001", concern_id=f"{1:016x}", source="own_choice",
               reason="Orion chose not to start before Thu Dec 24, 7:00 AM Denver time", to_juniper={"text": "tomorrow"}, deadline_at=T0 + timedelta(hours=33))
    await w.ask(**req)
    await w.ask(**req)
    w.later(hours=9)
    await w.take_on(words={"text": "tomorrow"})
    assert [m.title.split(":")[0] for m in w.notify.got] == ["Orion (waiting)", "Orion (queued)"] and "7:00 AM" in w.notify.got[0].body_text
    assert (await w.row("act_000001"))["to_juniper"] == "tomorrow"


async def test_a_start_hub_could_not_write_down_is_told_when_it_can(w):
    req = dict(gate_id="act_000001", what="started", kind="take_on", act_id="act_000001", source="own_choice", run_id="intention-0000000000000001",
               deadline_at=T0 + timedelta(hours=24), to_juniper={"text": "x"})
    w.durable.runs["intention-0000000000000001"] = {"status": "failed", "error": "boom"}
    w.now, at = T0 + timedelta(hours=2), T0
    await w.ask(**req, at=at)
    row = await w.row("act_000001")
    assert row["started_at"] == T0 and row["state"] == "did_not_work"
    assert await w.states() == {"starting": "already_told", "did_not_work": "sent"}      # it had ended by then: one email says both
    [mail] = w.notify.got
    assert "accepted Wed Dec 23, 10:30 PM" in mail.body_text and "What Orion wrote when it began:\n> x" in mail.body_text


@pytest.mark.parametrize("door", ["told_later", "order_again"])
async def test_a_start_that_had_already_ended_is_one_email_also_when_the_run_is_read_slowly(w, door):
    w.durable.runs["intention-0000000000000001"] = {"status": "failed", "error": "boom"}
    read = w.durable.get_run

    async def slow(run_id):
        await asyncio.sleep(0.3)
        return await read(run_id)

    w.durable.get_run = slow
    if door == "told_later":
        await w.ask(gate_id="act_000001", what="started", kind="take_on", act_id="act_000001", source="own_choice", run_id="intention-0000000000000001",
                    deadline_at=T0 + timedelta(hours=24), to_juniper={"text": "x"})
    else:
        await w.take_on(status="exists")
    assert await w.states() == {"starting": "already_told", "did_not_work": "sent"} and len(w.notify.got) == 1


async def test_a_start_is_told_also_when_its_run_cannot_be_read(w):
    w.durable.away = True
    await w.take_on(status="exists")
    assert await w.states() == {"starting": "sent"}


# --- the end -----------------------------------------------------------------------------------------------------------------------------

async def test_work_that_ends_well_is_told_once_with_what_orion_found(w):
    await w.take_on()
    await w.ends(**reply("I looked at the fan for an hour.\n\n**FOUND:** The noise was the bearing, not the dust.\n"))
    assert (await w.row("act_000001"))["state"] == "starting"       # finished, and its reply is not in place yet
    await w.delivers()
    row = await w.row("act_000001")
    assert row["state"] == "done" and row["ended_at"] is not None and row["found"] == "The noise was the bearing, not the dust."
    for _ in range(2):
        await w.gate.sweep()
        await w.gate.settle()
    [_, mail] = w.notify.got
    assert mail.title == "Orion (done): the closet fan" and "What Orion found, in their words:\n> The noise was the bearing" in mail.body_text
    assert "Stop this" not in mail.body_text and await w.states() == {"starting": "sent", "done": "sent"}


async def test_a_reply_with_no_found_line_is_not_passed_off_as_a_finding(w):
    await w.take_on()
    await w.ends(**reply("I looked. It was the bearing."))
    await w.delivers()
    assert "Orion wrote no one-line finding. The reply begins:\n> I looked. It was the bearing." in w.notify.got[1].body_text
    assert "What Orion found" not in w.notify.got[1].body_text


VIEW_COLUMNS = ["day", "thoughts", "acts_started", "moves_refused", "messages_alone", "messages_beside_a_move", "emails_sent", "emails_by_status",
                "chat_sends_on_the_cap", "left_undecided", "left_choice_refused"]
GRANTED = [{"event": "run.accepted", "generated_at": T0.isoformat()}, {"event": rules.GRANT_EVENT, "generated_at": (T0 + timedelta(minutes=7)).isoformat()}]


async def test_a_queued_run_is_told_as_starting_once_it_has_the_gpu(w):
    await w.take_on()
    run = w.durable.runs["intention-0000000000000001"] = {"status": "waiting_resource", "history": GRANTED[:1]}
    w.later(minutes=1)
    await w.gate.look()
    await w.gate.settle()
    assert [m.title for m in w.notify.got] == ["Orion (queued): the closet fan"] and (await w.row("act_000001"))["gpu_at"] is None
    run.update(status="running", history=GRANTED)
    w.later(minutes=7)
    for _ in range(3):
        await w.gate.look()
        await w.gate.settle()
    assert [m.title for m in w.notify.got][1:] == ["Orion (starting): the closet fan"] and "It got the GPU" in w.notify.got[1].body_text
    assert (await w.row("act_000001"))["gpu_at"] == T0 + timedelta(minutes=7) and "Stop this" in w.notify.got[1].body_text


async def test_an_unsent_step_of_a_run_that_is_done_is_not_sent_after_it(w):
    w.notify.say = OFFLINE
    await w.take_on()
    run = w.durable.runs["intention-0000000000000001"] = {"status": "running", "history": GRANTED}
    await w.gate.look()
    await w.gate.settle()
    assert await w.states() == {"starting": "already_told", "working": "pending"}
    w.notify.say = "sent"
    before = len(w.notify.got)
    run.update(reply("FOUND: a loose screw."), status="completed")
    await w.delivers()
    w.later(minutes=5)
    await w.gate.send_due()
    assert [m.title for m in w.notify.got[before:]] == ["Orion (done): the closet fan"]
    assert await w.states() == {"starting": "already_told", "working": "already_told", "done": "sent"}


async def test_a_stopped_run_is_not_told_as_starting_afterwards(w):
    w.notify.say = OFFLINE
    await w.take_on()
    w.durable.runs["intention-0000000000000001"] = {"status": "running", "history": GRANTED}
    await w.gate.look()
    await w.gate.settle()
    await w.gate.stop("act_000001")
    w.notify.say, before = "sent", len(w.notify.got)
    w.later(minutes=40)
    await w.gate.sweep()
    await w.gate.settle()
    assert not [m for m in w.notify.got[before:] if "(starting)" in m.title] and (await w.states())["working"] == "already_told"


async def test_a_look_that_can_not_read_the_run_still_names_what_runs(w):
    from orion.hub.runtime_activity import get_runtime_activity

    await w.take_on()
    w.durable.away = True
    with pytest.raises(DurableUnavailable):
        await w.gate.look()
    tag = "intention_carry:0000000000000001"
    assert get_runtime_activity()._source_labels[tag] == ("Following up something Orion chose: the closet fan", "/prime/gate/act_000001")
    assert await w.gate.names() == {"intention-0000000000000001": {"name": "Following up something Orion chose: the closet fan", "url": "/prime/gate/act_000001"}}


@pytest.mark.parametrize("lost", ["the check", "the row too"])
async def test_a_delivery_hub_forgot_is_never_told_as_a_failure(w, lost):
    """Hub dies, or orion-durable-runs is away, right after the reply was put in its place. Prime never asks again."""
    await w.take_on()
    await w.ends(**reply("I looked."))
    w.durable.away = True
    await w.delivers()
    assert (await w.row("act_000001"))["state"] == "starting" and (await w.row("act_000001"))["delivery"] == "already_delivered"
    if lost == "the row too":
        async with w.pool.acquire() as conn:
            await conn.execute("UPDATE prime_gate_event SET delivery = NULL")
    w.durable.away = False
    w.new()
    w.later(hours=30)
    await w.gate.sweep()
    await w.gate.settle()
    assert (await w.row("act_000001"))["state"] == "done" and [m.title.split(":")[0] for m in w.notify.got] == ["Orion (queued)", "Orion (done)"]


async def test_a_reply_only_sent_to_the_chat_is_open_until_it_is_there_or_too_late(w):
    for n in (1, 2, 3):
        await w.take_on(n)
        await w.ends(n, **reply("I looked."))
        await w.delivers(n, "published")
        assert (await w.row(f"act_{n:06d}"))["state"] == "starting"
    await w.delivers(1)
    await w.delivers(2, "failed")
    assert [(await w.row(f"act_{n:06d}"))["state"] for n in (1, 2)] == ["done", "did_not_work"]
    w.later(hours=26)
    await w.gate.sweep()
    row = await w.row("act_000003")
    assert row["state"] == "not_confirmed" and w.notify.got[-1].title.startswith("Orion (not confirmed)")
    assert "may have worked" in w.notify.got[-1].body_text and "did not work" not in w.notify.got[-1].body_text
    from scripts.prime_gate_routes import STATE_WORDS

    assert "may have worked" in STATE_WORDS[row["state"]]
    async with w.pool.acquire() as conn:      # a row from before the words were changed
        await conn.execute("UPDATE prime_gate_event SET reason = 'older words' WHERE gate_id = 'act_000003'")
    from scripts.prime_gate_email import title

    assert title(await w.row("act_000003"), "did_not_work").startswith("Orion (not confirmed)")


async def test_a_failure_is_told_once_whoever_sees_it_first(w):
    await w.take_on(words={"subject": "the fan", "text": "off I go"})
    await asyncio.gather(*(w.ends(status="failed", error="harness_step_failed") for _ in range(3)), w.gate.sweep())
    await w.gate.settle()
    assert [m.title for m in w.notify.got] == ["Orion (queued): the fan", "Orion (did not work): the fan"]
    assert "> the run ended failed: harness_step_failed" in w.notify.got[1].body_text


async def test_a_run_that_ended_while_hub_was_down_is_found_by_the_sweep(w):
    await w.take_on()
    w.durable.runs["intention-0000000000000001"] = {"status": "abandoned", "error": "gone"}
    w.later(hours=3)
    w.new()
    await w.gate.sweep()
    await w.gate.settle()
    assert (await w.row("act_000001"))["state"] == "did_not_work" and len(w.notify.got) == 2


async def test_a_run_with_no_recorded_end_is_lost_after_its_deadline_and_not_before(w):
    await w.take_on()
    w.durable.away = True
    w.later(hours=30)
    await w.gate.sweep()
    assert (await w.row("act_000001"))["state"] == "starting"      # not known is not lost
    w.durable.away = False
    await w.gate.sweep()
    await w.gate.settle()
    assert (await w.row("act_000001"))["state"] == "lost" and "This is lost" in w.notify.got[-1].body_text and w.notify.got[-1].title.startswith("Orion (lost track)")


async def test_an_act_that_never_started_is_not_called_lost(w):
    await w.take_on(status="unavailable")
    w.later(hours=81)
    await w.gate.sweep()
    row = await w.row("act_000001")
    assert row["state"] == "did_not_work" and row["reason"].startswith("it never started")


async def test_a_run_whose_starting_answer_was_lost_is_known_to_run(w):
    await w.take_on(status="unavailable")
    w.durable.runs["intention-0000000000000001"] = {"status": "running"}
    w.later(minutes=5)
    await w.gate.sweep()
    assert (await w.row("act_000001"))["started_at"] == w.now


async def test_a_need_is_told_with_the_door_fact_and_once_a_day_for_the_same_thing(w):
    async with w.pool.acquire() as conn:
        await conn.execute("INSERT INTO orion_docker_call VALUES ('1','POST','/containers/x/restart','refuse','restart is not allowed','turn-1'), "
                           "('2','GET','/info','allow',NULL,'turn-1'), ('3','POST','/other','refuse','no','turn-2')")
    ask = "a restart of orion-hub, so the fix runs"
    for n in (1, 2, 3):
        await w.take_on(n, event_ref="dream_day:2026-12-23#new0" if n < 3 else "dream_day:2026-12-23#other")
    await asyncio.gather(*(w.ends(n, **reply(f"Done as far as I can.\nNEEDS_JUNIPER: {ask}")) for n in (1, 2, 3)))
    needs = [m for m in w.notify.got if m.title.startswith("Orion (needs you)")]
    assert len(needs) == 2 and f"> {ask}" in needs[0].body_text
    assert "The Docker door's record shows 1 refused call(s) in that run: POST /containers/x/restart (restart is not allowed)" in plain(needs[0])
    assert "they may have nothing to do with what is needed" in plain(needs[0])
    states = sorted([(await w.states(f"act_{n:06d}"))["needs_juniper"] for n in (1, 2, 3)])
    assert states == ["already_told", "sent", "sent"]
    [row] = [e for e in await w.emails() if e["status"] == "already_told"]
    assert "the same need was told 2026-12-24 05:30 UTC" in row["detail"] and (await w.row(row["gate_id"]))["state"] == "needs_juniper"
    w.later(hours=25)
    await w.take_on(4)
    await w.ends(4, **reply(f"NEEDS_JUNIPER: {ask}"))
    assert (await w.states("act_000004"))["needs_juniper"] == "sent"


async def test_two_runs_that_need_the_same_thing_at_once_ask_her_once(w):
    """The second waits for the first one's email row, also while that row is not committed yet."""
    for n in (1, 2):
        await w.take_on(n)
    async with w.pool.acquire() as conn:
        first = conn.transaction()
        await first.start()
        await conn.execute(NEED_LOCK_SQL, "dream_day:2026-12-23#new0")
        await conn.execute(EMAIL_SQL, "act_000001", "needs_juniper", "sent", w.now, None)
        second = asyncio.create_task(w.ends(2, **reply("NEEDS_JUNIPER: a merge")))
        await asyncio.sleep(0.3)
        await first.commit()
        await second
    assert (await w.states("act_000002"))["needs_juniper"] == "already_told"


async def test_a_door_record_that_can_not_be_read_costs_nothing(w):
    async with w.pool.acquire() as conn:
        await conn.execute("DROP TABLE orion_docker_call")
    await w.take_on()
    await w.ends(**reply("NEEDS_JUNIPER: a merge"))
    assert (await w.states())["needs_juniper"] == "sent"


async def test_a_blocked_chore_sends_no_second_email(w):
    await w.take_on(event_ref="chore:4991")
    assert "GitHub issue #4991" in w.notify.got[0].body_text
    await w.ends(**reply("BLOCKED: a secret is missing"))
    assert (await w.row("act_000001"))["state"] == "starting"        # the chore's email goes out with its delivery
    await w.delivers()
    assert (await w.row("act_000001"))["state"] == "did_not_work" and len(w.notify.got) == 1
    assert (await w.states())["did_not_work"] == "already_told"


async def test_a_chore_whose_own_email_went_is_never_told_again_when_the_rest_fails(w):
    await w.take_on(event_ref="chore:5")
    await w.ends(**reply("BLOCKED: need a key"))
    await w.gate.block_told("intention-0000000000000001")
    await w.gate.settle()
    for status in ("unavailable", "failed"):
        await w.delivers(status=status)
    w.later(hours=26)
    await w.gate.sweep()
    assert await w.states() == {"starting": "sent", "did_not_work": "already_told"} and len(w.notify.got) == 1


@pytest.mark.parametrize("back_before_the_last_answer", [False, True])
async def test_the_chores_email_is_remembered_when_the_run_could_not_be_read_then(w, back_before_the_last_answer):
    await w.take_on(event_ref="chore:5")
    w.durable.runs["intention-0000000000000001"] = {"status": "completed", **reply("BLOCKED: need a key")}
    w.durable.away = True
    await w.gate.block_told("intention-0000000000000001")
    await w.gate.settle()
    w.durable.away = not back_before_the_last_answer
    await w.delivers(status="failed")
    w.durable.away = False
    await w.gate.sweep()
    assert await w.states() == {"starting": "sent", "did_not_work": "already_told"} and len(w.notify.got) == 1


async def test_a_blocked_chore_nobody_delivered_is_told_by_the_gate(w):
    await w.take_on(event_ref="chore:4991")
    await w.ends(**reply("BLOCKED: a secret is missing"))
    w.later(hours=26)
    await w.gate.sweep()
    await w.gate.settle()
    assert (await w.states())["did_not_work"] == "sent" and "a secret is missing" in w.notify.got[-1].body_text


async def test_a_let_go_sends_nothing_and_one_that_ran_out_of_time_does(w):
    for n, let_go in ((1, True), (2, False)):
        await w.take_on(n, status="unavailable")
        await w.ask(gate_id=f"act_{n:06d}", what="ended", kind="take_on", let_go=let_go, reason="not now" if let_go else "never ordered before the horizon")
    first, second = await w.row("act_000001"), await w.row("act_000002")
    assert first["state"] == "stopped" and "Orion let it go: not now" in first["reason"] and second["state"] == "did_not_work"
    assert len(w.notify.got) == 3 and "never ordered before the horizon" in w.notify.got[-1].body_text
    assert (await w.ask(gate_id="act_nobody", what="ended", kind="take_on")).status == "stored" and await w.row("act_nobody") is None


# --- "stop this" ---------------------------------------------------------------------------------------------------------------------------

async def test_the_stop_cancels_the_run_and_nothing_starts_after_it(w):
    await w.take_on()
    w.durable.runs["intention-0000000000000001"] = {"status": "running"}
    assert await w.gate.stop("act_000001") == ("stopped", "Stopped.")
    row = await w.row("act_000001")
    assert w.durable.cancelled == ["intention-0000000000000001"] and row["state"] == "stopped" and row["reason"] == "Juniper stopped it"
    await w.ends(status="cancelled")
    assert len(w.notify.got) == 1 and await w.gate.stopped(order()) is True and await w.gate.stopped(order(2)) is False
    assert (await w.gate.stop("act_000001"))[1] == "It had already ended: stopped."
    with pytest.raises(KeyError):
        await w.gate.stop("act_nobody")


async def test_a_stop_pressed_while_the_order_was_on_its_way_reaches_the_run(w):
    await w.take_on(status="unavailable")
    assert (await w.gate.stop("act_000001"))[0] == "stopped"          # no run known yet
    w.durable.runs["intention-0000000000000001"] = {"status": "queued"}
    await w.take_on()
    assert w.durable.runs["intention-0000000000000001"]["status"] == "cancelled" and (await w.row("act_000001"))["state"] == "stopped"


async def test_a_run_that_appears_after_the_stop_with_no_answer_is_cancelled_by_the_sweep(w):
    await w.take_on(status="unavailable")
    await w.gate.stop("act_000001")
    w.durable.runs["intention-0000000000000001"] = {"status": "queued"}
    await w.gate.sweep()
    assert w.durable.runs["intention-0000000000000001"]["status"] == "cancelled"


async def test_a_stop_that_can_not_reach_the_run_is_kept_and_asked_again(w):
    await w.take_on()
    w.durable.runs["intention-0000000000000001"] = {"status": "running"}
    w.durable.away = True
    assert "could not be reached yet" in (await w.gate.stop("act_000001"))[1]
    assert (await w.row("act_000001"))["state"] == "starting" and await w.gate.stopped(order())
    w.durable.away = False
    await w.gate.sweep()
    assert (await w.row("act_000001"))["reason"] == "Juniper stopped it" and w.durable.runs["intention-0000000000000001"]["status"] == "cancelled"


async def test_a_stop_reaches_the_run_after_hours_when_the_act_was_closed_meanwhile(w):
    await w.take_on(status="unavailable")
    w.durable.runs["intention-0000000000000001"] = {"status": "running"}
    w.durable.away = True
    await w.gate.stop("act_000001")
    await w.take_on(status="refused")       # Prime sent the order again and was told that Juniper stopped it
    assert (await w.row("act_000001"))["state"] == "stopped"
    w.later(hours=5)
    w.durable.away = False
    await w.gate.sweep()
    assert w.durable.runs["intention-0000000000000001"]["status"] == "cancelled"


async def test_a_run_that_had_finished_is_not_called_stopped(w):
    await w.take_on()
    w.durable.runs["intention-0000000000000001"] = {"status": "failed", "error": "boom"}
    assert "already finished" in (await w.gate.stop("act_000001"))[1]
    await w.gate.settle()
    assert (await w.row("act_000001"))["state"] == "did_not_work"


async def test_a_stop_that_came_after_the_run_finished_does_not_throw_its_reply_away(w):
    await w.take_on()
    w.durable.runs["intention-0000000000000001"] = {"status": "completed", **reply("I looked.")}
    await w.gate.stop("act_000001")
    await w.gate.settle()
    assert await w.gate.stopped(order()) is False         # Prime's order may come again, and gets its run
    await w.delivers()
    assert (await w.row("act_000001"))["state"] == "done"


# --- the words, the counts, the grant ---------------------------------------------------------------------------------------------------------

async def test_no_line_outside_a_quoted_block_says_i(w):
    text = "I did it. I am glad."
    await w.take_on(1, words={"text": text})
    await w.take_on(2, status="unavailable", words={"text": text})
    await w.take_on(3, status="unavailable", waiting="something", words={"text": text})
    await w.take_on(4, words={"text": text})
    await w.ends(4, **reply("NEEDS_JUNIPER: I need a merge"))
    await w.ends(1, status="failed", error="I broke")
    await w.ask(to_juniper={"text": text})
    w.durable.runs.clear()
    w.later(hours=100)
    await w.gate.sweep()
    await w.gate.settle()
    assert len(w.notify.got) >= 9
    for mail in w.notify.got:
        assert not re.search(r"\b(I|I'm|my|me)\b", plain(mail)), plain(mail)
        outside = re.sub(r"<blockquote.*?</blockquote>", "", mail.body_html, flags=re.S)
        assert not re.search(r"\b(I|my|me)\b", re.sub(r"<[^>]+>", " ", outside))


async def test_no_public_address_means_no_links_and_a_word_about_it(w):
    w.new(public_base="")
    await w.take_on()
    assert "http" not in w.notify.got[0].body_text and "no links" in w.notify.got[0].body_text


async def _outreach_row(conn, at, source, **extra):
    await conn.execute("INSERT INTO endogenous_outreach_decisions (decision_id, decided_at, reason, outreach, forced, result_json) "
                       "VALUES (gen_random_uuid()::text, $1, 'sent', true, false, $2::jsonb)",
                       at, json.dumps({"source": source, **extra}))


async def test_the_days_two_counts_and_the_view_agree_and_the_day_is_denvers(w):
    async with w.pool.acquire() as conn:
        for source, extra in (("curiosity_outreach", {}), ("prime_gate", {}), ("strain_report", {}), ("x", {"door_policy": "asked_by_juniper"})):
            await _outreach_row(conn, T0, source, **extra)
        await _outreach_row(conn, T0 - timedelta(hours=23), "curiosity_outreach")       # the Denver day before
        await conn.execute("INSERT INTO prime_thought_attention VALUES ('t1', $1), ('t2', $1)", T0)
        for role in ("orion_readonly",):
            await conn.execute(f"DO $$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{role}') THEN CREATE ROLE {role}; END IF; END $$")
        for _ in range(2):
            for made in (sorted((REPO / "services/orion-sql-db").glob("manual_migration_prime_gate_v*.sql"))
                         + sorted((REPO / "scripts/sql").glob("*_grant_orion_readonly_prime_gate*.sql"))):
                await conn.execute(made.read_text())
        # A column a later migration adds and no grant file names would be missing from Orion's reads without a word.
        assert [f"{r['relname']}.{r['attname']}" for r in await conn.fetch(
            "SELECT c.relname, a.attname FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid WHERE c.relname IN ('prime_gate_event', "
            "'prime_gate_email') AND a.attnum > 0 AND NOT a.attisdropped AND NOT has_column_privilege('orion_readonly', c.oid, a.attnum, 'SELECT')")] == []
    await w.take_on(words={"text": "x"})
    await w.ask(to_juniper={"text": "alone"})
    await w.ask(gate_id="tell_000002", beside_move=True, to_juniper={"text": "beside"})
    await w.ask(gate_id="refused_01", what="refused", kind="regulate", reason="no")
    await w.ask(gate_id="undecided_1", what="refused", kind="undecided", reason="no decision")   # no move, so not counted as one
    await w.ask(gate_id="undecided_2", what="refused", kind="choice_refused", reason="what Orion chose was refused")
    today = await w.gate.today()
    assert (today.day, today.emails_sent, today.emails_unclear, today.chat_sends_on_the_cap) == ("2026-12-23", 3, 0, 1)
    async with w.pool.acquire() as conn, conn.transaction():
        await conn.execute("SET LOCAL ROLE orion_readonly")
        assert await conn.fetchval("SELECT count(*) FROM prime_gate_event") == 6 and await conn.fetchval("SELECT count(*) FROM prime_gate_email") == 3
        [row] = await conn.fetch("SELECT * FROM prime_gate_daily")   # fails when the view runs as its reader (security_invoker)
    # The view reads tables that Orion cannot open, so what it shows is a list to choose from on purpose: counts and the day, no content.
    assert list(row.keys()) == VIEW_COLUMNS
    assert (row["thoughts"], row["acts_started"], row["moves_refused"], row["messages_alone"], row["messages_beside_a_move"]) == (2, 1, 1, 1, 2)
    assert (row["left_undecided"], row["left_choice_refused"]) == (1, 1) and (await w.row("undecided_2"))["state"] == "refused"
    assert row["emails_sent"] == 3 and json.loads(row["emails_by_status"]) == {"sent": 3} and row["chat_sends_on_the_cap"] == 1


async def test_the_shared_history_gets_a_row_that_the_cap_leaves_out(w, monkeypatch):
    from scripts import endogenous_outreach_decisions as decisions
    from scripts.endogenous_outreach import EndogenousOutreach

    rows = []
    monkeypatch.setattr(decisions, "record_decision", lambda res, **kw: rows.append((res, kw)))
    real = EndogenousOutreach.__new__(EndogenousOutreach)
    real._last_result = {"reason": "the loop's own"}
    w.outreach = real
    await w.take_on()
    [(row, kw)] = rows
    assert (row["reason"], row["source"], row["outreach"], kw["forced"]) == ("sent", "prime_gate", True, False) and "door_policy" not in row
    assert real._last_result == {"reason": "the loop's own"}


async def test_the_real_rows_move_neither_the_cap_nor_the_missing_message_alarm(w):
    """Counted by the code that counts them, on rows the real writer made."""
    import datetime as dt

    from sqlalchemy import create_engine, text

    from scripts import outreach_mark_alarm as alarm

    async with w.pool.acquire() as conn:
        await conn.execute("DROP TABLE IF EXISTS chat_history_log; CREATE TABLE chat_history_log (id varchar, correlation_id varchar, client_meta jsonb, response text)")
        await _outreach_row(conn, T0, "prime_gate", correlation_id="m1", gate_ids=["act_000001:starting"])
        counted = await conn.fetchval(CHAT_TODAY_SQL, T0 - timedelta(hours=1), list(CAP_EXEMPT_SOURCES), list(CAP_EXEMPT_DOOR_POLICIES))
        await _outreach_row(conn, T0, "curiosity_outreach", correlation_id="m2")
    window = {"since": T0 - dt.timedelta(days=1), "until": T0 + dt.timedelta(days=1)}
    engine = create_engine(PG)
    with engine.connect() as conn:
        missing = conn.execute(text(alarm.UNMARKED_SENDS_SQL), window).mappings().all()
        assert conn.execute(text(alarm.SENDS_SQL), window).scalar_one() == 1
    engine.dispose()
    assert counted == 0 and [m["correlation_id"] for m in missing] == ["m2"]


async def test_the_record_and_the_list(w):
    w.notify.say = "skipped|policy"
    await w.take_on()
    rec = await w.gate.record("act_000001")
    assert rec["emails"][0]["status"] == "skipped" and await w.gate.record("nobody") is None
    acts, bad = await w.gate.recent()
    assert [a["gate_id"] for a in acts] == ["act_000001"] and [b["status"] for b in bad] == ["skipped"]
