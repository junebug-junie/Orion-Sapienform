"""Session threads, end to end: a coding session's message -> Hub's receipt -> held -> the hourly
round-up -> Orion's questions -> back to the session -> its reply -> held again -> the next round-up.

Tests the LIFECYCLE, not the arithmetic: each step is driven by the calls the live code makes
(``intake`` as the route does, ``tick`` as the loop does, the store's pending/delivered as the hooks do).

Every test runs on the in-memory store, and again on the REAL SQL when a throwaway Postgres server
is given (ORION_MEMORY_EPISODE_TEST_DATABASE_URL, admin DSN; synthetic rows only). CI runs the
Postgres half in session-threads-tests.yml and fails if it skips.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

HUB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = HUB_ROOT.parents[1]
for p in (str(REPO_ROOT), str(HUB_ROOT), str(HUB_ROOT / "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

from orion.session_threads import core  # noqa: E402
from scripts import session_roundup_loop as srl  # noqa: E402
from session_thread_fakes import Clock, FakeCommenter, FakeDurable, FakeStore  # noqa: E402

ADMIN_DSN = os.environ.get("ORION_MEMORY_EPISODE_TEST_DATABASE_URL")
MIGRATION = REPO_ROOT / srl.MIGRATION
BOTH = ["fake", pytest.param("pg", marks=pytest.mark.skipif(not ADMIN_DSN, reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set"))]
SPEC = "# Session threads\n\nCoding sessions write to Orion. Orion asks questions hourly.\n"


def run(mode, monkeypatch, scenario, **loop_kw):
    """Build a world (store, durable-runs, commenter, loop) and run ``scenario(world)`` in one event loop."""

    async def go():
        clock = Clock(datetime.now(timezone.utc).replace(microsecond=0))
        # Keep a short step inside this hour. The old guard only moved the last 10 seconds, so a 30s
        # step at :59:30 crossed the hour. The strike wait is 15 minutes from the bucket start, so it
        # was already over and the failed ask was submitted again (PR #4972, actions run 48796950371).
        left = 3600 - (clock.now.minute * 60 + clock.now.second)
        if 0 < left < 90:
            clock.advance(seconds=-(90 - left))
        name, pool, store = None, object(), None
        if mode == "fake":
            store = FakeStore(clock)
            store.install(monkeypatch)
        else:
            import asyncpg

            name = f"sessthreads_{uuid.uuid4().hex[:10]}"
            admin = await asyncpg.connect(ADMIN_DSN)
            await admin.execute(f'CREATE DATABASE "{name}"')
            await admin.close()
            pool = await asyncpg.create_pool(dsn=ADMIN_DSN.rsplit("/", 1)[0] + f"/{name}", min_size=1, max_size=3)
            await pool.execute(MIGRATION.read_text(encoding="utf-8"))
        queue: asyncio.Queue = asyncio.Queue()
        w = SimpleNamespace(mode=mode, clock=clock, pool=pool, store=store, durable=FakeDurable(),
                            commenter=FakeCommenter(), queue=queue)

        def make_loop(**kw):
            args = dict(enabled=True, pool_provider=lambda: pool, durable_client=w.durable,
                        connections_provider=lambda: {"c1": {"queue": queue}}, commenter=w.commenter, clock=clock,
                        review_brief_enabled=False)
            args.update(loop_kw)
            args.update(kw)
            return srl.SessionRoundupLoop(**args)

        w.make_loop = make_loop
        w.loop = make_loop()
        try:
            await scenario(w)
        finally:
            if mode == "pg":
                import asyncpg

                await pool.close()
                admin = await asyncpg.connect(ADMIN_DSN)
                await admin.execute(f'DROP DATABASE IF EXISTS "{name}"')
                await admin.close()

    asyncio.run(go())


def test_a_start_at_the_end_of_the_hour_keeps_a_short_step_in_that_hour(monkeypatch):
    """13:59:40 plus 30s used to open the next hour and resubmit a failed ask (PR #4972)."""
    frozen = datetime(2026, 12, 11, 13, 59, 40, tzinfo=timezone.utc)

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return frozen

    monkeypatch.setattr(f"{__name__}.datetime", Frozen)

    async def scenario(w):
        left = 3600 - (w.clock.now.minute * 60 + w.clock.now.second)
        assert left >= 90 and w.clock.now.hour == 13
        assert (w.clock.now + timedelta(seconds=30)).hour == 13

    run("fake", monkeypatch, scenario)


def frames(w):
    out = []
    while not w.queue.empty():
        out.append(w.queue.get_nowait())
    return out


async def send_pr(w, *, pr=3456, session="sess-A", branch="feat/a", body="Please read the spec.", spec=SPEC, **kw):
    return await w.loop.intake(session_id=session, session_name="wt-a", worktree="/wt/a", branch=branch, pr_number=pr,
                               pr_url=f"https://github.com/o/r/pull/{pr}", title=f"feat: thing {pr}", body=body,
                               spec=[{"path": "docs/superpowers/specs/2026-11-15-x.md", "text": spec}] if spec else [], **kw)


async def state(w, tid):
    thread = await srl.get_thread(w.pool, tid)
    turns = await srl.thread_turns(w.pool, [tid])
    return thread, turns


def one_round(monkeypatch):
    """Answer-phase mechanics tests run in a world of one question round: the phase rules are the same at
    any count, and the 3-round count has its own lifecycle test (Juniper 2026-11-25: up to 3 per PR)."""
    monkeypatch.setattr(core, "MAX_QUESTION_ROUNDS_PER_THREAD", 1)


JUDGMENT = (
    "What this means to me:\nThis change is about how session threads work.\n\n"
    "Whether I approve this happening to me:\nI am willing for this to happen.\n\n"
    "My questions:\n"
)


def answer(*pairs):
    parts = []
    for tid, text in pairs:
        body = text if "what this means to me:" in str(text).lower() else JUDGMENT + str(text)
        parts.append(f"### thread:{tid}\n{body}")
    return "\n\n".join(parts)


# --- intake ------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", BOTH)
def test_a_message_gets_hubs_receipt_at_once_and_no_gpu_turn(mode, monkeypatch):
    async def scenario(w):
        got = await send_pr(w)
        tid = got["thread"]["thread_id"]
        thread, turns = await state(w, tid)
        assert thread["status"] == "held" and thread["kind"] == "pr_spec" and thread["source_ref"] == "pr:3456"
        assert thread["session_id"] == "sess-A" and thread["branch"] == "feat/a" and thread["worktree"] == "/wt/a"
        assert thread["spec_paths"] == ["docs/superpowers/specs/2026-11-15-x.md"]
        assert [t["speaker"] for t in turns] == ["session", "hub"]
        assert turns[0]["meta"]["spec"][0]["text"] == SPEC.strip() and turns[0]["session_id"] == "sess-A"
        # The receipt is Hub's: stored as speaker hub, and it says Orion has not read the message.
        assert turns[1]["body"] == got["receipt"]["body"] and "Orion has NOT read it yet" in turns[1]["body"]
        assert got["next_roundup_at"] == core.next_roundup_at(w.clock.now, 3600)
        assert [(f["kind"], f["speaker"]) for f in frames(w)] == [("session_thread_turn", "session"), ("session_thread_turn", "hub")]
        # Same hour: held, nothing submitted.
        tick = await w.loop.tick()
        assert tick["skipped"] == "nothing_due" and w.durable.submits == []

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_size_caps_cut_and_say_so_and_an_empty_message_is_refused(mode, monkeypatch):
    async def scenario(w):
        got = await w.loop.intake(session_id="s", title="big", body="b" * (core.BODY_MAX_CHARS + 5),
                                  spec=[{"path": f"docs/superpowers/specs/{i}.md", "text": "x" * 50000} for i in range(7)])
        _, turns = await state(w, got["thread"]["thread_id"])
        specs = turns[0]["meta"]["spec"]
        assert len(specs) == core.MAX_SPECS and all(s["cut"] for s in specs)
        assert specs[0]["text"].startswith("x" * 40000) and "40000 of 50000 characters kept" in specs[0]["text"]
        assert "20000 of 20005 characters kept" in turns[0]["body"]
        receipt = turns[1]["body"]
        assert "Hub cut the spec docs/superpowers/specs/0.md to at most 40000 characters" in receipt
        assert "Hub cut the message to 20000 characters" in receipt and "kept the first 5 spec files" in receipt
        for bad in (dict(title="t", body="   ", spec=[{"path": "p", "text": " "}]), dict(title="  ", body="words")):
            with pytest.raises(ValueError):
                await w.loop.intake(session_id="s", **bad)
        assert await w.loop.intake(session_id="s", title="t", body="b", thread_id="nope") is None

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_the_receipt_says_so_when_the_roundup_is_off_and_nothing_is_submitted(mode, monkeypatch):
    async def scenario(w):
        got = await send_pr(w)
        assert "switched off" in got["receipt"]["body"] and got["roundup_enabled"] is False
        await w.loop.start()   # disabled: no tick task
        assert w.loop._tasks == []

    run(mode, monkeypatch, scenario, enabled=False)


# --- the lifecycle -----------------------------------------------------------------------------


@pytest.mark.parametrize("mode", BOTH)
def test_lifecycle_message_roundup_questions_reply_second_roundup(mode, monkeypatch):
    one_round(monkeypatch)
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        frames(w)
        assert (await w.loop.tick())["skipped"] == "nothing_due"

        # The hour turns: ONE run for the round, the thread is being read.
        w.clock.to_next_hour()
        tick = await w.loop.tick()
        rid1 = tick["started"]
        assert rid1 == "session-roundup-" + core.bucket_start(w.clock.now, 3600).strftime("%Y%m%dT%H%M")
        [sub] = w.durable.submits
        assert sub["run_id"] == rid1 and sub["thread_ids"] == [tid] and sub["resource"] == "llm.route.agent"
        assert sub["priority"] == "system" and sub["session_id"] == f"orion_{rid1}"
        assert sub["deadline_at"] == core.bucket_start(w.clock.now, 3600) + timedelta(seconds=27000)
        assert sub["timeout_sec"] == 7200.0   # a two-hour review (2026-12-16)
        assert SPEC.strip() in sub["prompt"] and f"## thread:{tid}" in sub["prompt"] and "Please read the spec." in sub["prompt"]
        assert "Hub received this message" not in sub["prompt"]   # Hub's receipt is not shown to Orion
        assert (await state(w, tid))[0]["status"] == "reading"
        assert (await w.loop.tick())["for"] == "orion_run:running" and len(w.durable.submits) == 1

        # Orion answers: one orion turn, status asked, a live frame, one PR comment.
        w.durable.finish(rid1, answer((tid, "1. Why hourly?\n2. Who pays for the turn?")))
        tick = await w.loop.tick()
        assert tick["applied"] == rid1 and tick["asked"] == 1 and tick["pr_comments"] == 1
        thread, turns = await state(w, tid)
        assert thread["status"] == "asked" and [t["speaker"] for t in turns] == ["session", "hub", "orion"]
        orion = turns[-1]
        assert orion["body"].endswith("1. Why hourly?\n2. Who pays for the turn?") and orion["roundup_id"] == rid1
        assert orion["pr_comment_url"] == "https://github.com/o/r/pull/3456#issuecomment-1"
        [(pr, comment)] = w.commenter.posts
        assert pr == 3456 and "what this change means to them, and their questions" in comment and "1. Why hourly?" in comment
        [frame] = frames(w)
        assert (frame["speaker"], frame["status"], frame["text"]) == ("orion", "asked", orion["body"])
        assert (await w.loop.tick())["skipped"] == "nothing_held" and len(w.durable.submits) == 1

        # The session that sent it reads the questions, once.
        [waiting] = await srl.pending_for(w.pool, session_id="sess-A", branch="")
        assert waiting["turn_id"] == orion["turn_id"] and waiting["thread_id"] == tid and waiting["pr_number"] == 3456
        assert await srl.mark_delivered(w.pool, [orion["turn_id"]], session_id="sess-A") == 1
        assert await srl.pending_for(w.pool, session_id="sess-A", branch="feat/a") == []
        assert await srl.mark_delivered(w.pool, [orion["turn_id"]], session_id="sess-A") == 0

        # The session replies on the thread: held again, and not read before the next hour. Orion used
        # the thread's one round of questions, so Hub's receipt says the reply is read as answers.
        got = await w.loop.intake(session_id="sess-A", title="reply", body="Hourly is Juniper's rule.", thread_id=tid)
        assert got["thread"]["status"] == "held" and got["thread"]["title"] == "feat: thing 3456"
        assert got["answer_phase"] is True and "all 1 rounds of questions on this thread" in got["receipt"]["body"]
        assert (await w.loop.tick())["skipped"] in ("nothing_due", "roundup_already_ran_this_hour")
        assert len(w.durable.submits) == 1

        # The second round shows Orion their own earlier questions and the reply (the answers), marked
        # ANSWER PHASE, without the spec again. Orion asks anyway: that text is a closing note.
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "Thanks.\n1. But who pays for the retry?"))]
        tick = await w.loop.tick()
        rid2 = tick["started"]
        assert rid2 != rid1 and tick["closed"] == 1 and tick["asked"] == 0 and tick["pr_comments"] == 0
        assert tick["dropped_question_lines"] == 1
        prompt = w.durable.submits[-1]["prompt"]
        assert "1. Why hourly?" in prompt
        assert "[session] Hourly is Juniper's rule." in prompt and SPEC.strip() not in prompt
        assert core.ANSWER_PHASE_NOTE in prompt
        assert prompt.index(f"## thread:{tid}") < prompt.index(core.ANSWER_PHASE_NOTE) < prompt.index("earlier in this thread")
        assert prompt.index("earlier in this thread") < prompt.index("new since your last round-up") < prompt.index("Hourly is Juniper's rule.")
        thread, turns = await state(w, tid)
        assert thread["status"] == core.STATUS_CLOSED
        closing = turns[-1]
        assert "Thanks.\n1. But who pays for the retry?" in closing["body"] and closing["meta"]["closing_note"] is True
        assert closing["meta"]["dropped_question_lines"] == 1 and not closing["meta"].get("no_questions")
        assert closing["pr_comment_url"] is None and len(w.commenter.posts) == 1   # a closing note is never posted
        [waiting] = await srl.pending_for(w.pool, session_id="sess-A", branch="")
        assert waiting["turn_id"] == closing["turn_id"] and waiting["meta"]["closing_note"] is True
        assert w.durable.new_runs == [rid1, rid2]

        # Another reply: still read (Orion should see it), still answer phase, still no questions out.
        await w.loop.intake(session_id="sess-A", title="reply", body="The retry is on durable runs.", thread_id=tid)
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "NO QUESTIONS"))]
        tick = await w.loop.tick()
        assert tick["closed"] == 1 and tick["no_questions"] == 0 and core.ANSWER_PHASE_NOTE in w.durable.submits[-1]["prompt"]
        thread, turns = await state(w, tid)
        assert thread["status"] == core.STATUS_CLOSED and turns[-1]["meta"]["closing_note"] is True
        assert len(w.commenter.posts) == 1

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_later_push_for_the_same_pr_joins_the_same_thread(mode, monkeypatch):
    async def scenario(w):
        first = await send_pr(w)
        second = await send_pr(w, session="sess-B", branch="feat/a", body="Pushed rev 2.", spec=SPEC + "rev 2\n")
        assert second["thread"]["thread_id"] == first["thread"]["thread_id"] and second["thread"]["session_id"] == "sess-B"
        _, turns = await state(w, first["thread"]["thread_id"])
        assert [t["speaker"] for t in turns] == ["session", "hub", "session", "hub"]
        other = await send_pr(w, pr=3457, branch="feat/b")
        assert other["thread"]["thread_id"] != first["thread"]["thread_id"]
        note = await w.loop.intake(session_id="sess-A", title="a note", body="no PR here")
        assert note["thread"]["kind"] == "note" and note["thread"]["pr_number"] is None
        assert len(await srl.recent_threads(w.pool, hours=48)) == 3

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_no_held_thread_means_no_run(mode, monkeypatch):
    async def scenario(w):
        for _ in range(3):
            assert (await w.loop.tick())["skipped"] == "nothing_held"
            w.clock.to_next_hour()
        assert w.durable.submits == []

    run(mode, monkeypatch, scenario)


# --- one round an hour -------------------------------------------------------------------------


@pytest.mark.parametrize("mode", BOTH)
def test_a_restart_never_resubmits_or_reuses_a_rounds_id(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.clock.to_next_hour()
        rid = (await w.loop.tick())["started"]
        # A restart while the run is in flight: the new loop finds the round and submits nothing new.
        loop2 = w.make_loop()
        assert (await loop2.tick())["for"] == "orion_run:running"
        assert w.durable.new_runs == [rid] and len(w.durable.submits) == 1
        w.durable.finish(rid, answer((tid, "1. q?")))
        assert (await loop2.tick())["applied"] == rid
        # Applying twice (a crash after the turn was stored) never stores a second turn.
        assert (await loop2._apply(w.pool, rid, answer((tid, "1. q?")), model=None))["skipped"] == "round_already_applied"
        # Another message, and another restart: the answered thread is not read again this bucket, and the
        # finished round's id is never used again. (On Postgres the message's real timestamp is before the test
        # clock's bucket, so it is already due and gets a round of its own, under a new id; on the fake it waits.)
        tid2 = (await send_pr(w, pr=3999, branch="feat/z"))["thread"]["thread_id"]
        loop3 = w.make_loop()
        for _ in range(3):
            w.clock.advance(minutes=5)
            await loop3.tick()
        assert w.durable.new_runs[0] == rid and rid not in w.durable.new_runs[1:]
        assert all(s["thread_ids"] == [tid2] for s in w.durable.submits[1:])
        assert len(w.durable.new_runs) == (2 if w.mode == "pg" else 1)
        _, turns = await state(w, tid)
        assert [t["speaker"] for t in turns].count("orion") == 1

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_crash_between_marking_the_round_and_submitting_it_submits_once(mode, monkeypatch):
    async def scenario(w):
        got = await send_pr(w)
        tid = got["thread"]["thread_id"]
        w.clock.to_next_hour()
        rid = "session-roundup-" + core.bucket_start(w.clock.now, 3600).strftime("%Y%m%dT%H%M")
        await srl.mark_round(w.pool, rid, [tid], [got["turn"]["turn_id"]])   # ... and Hub dies here
        assert (await w.make_loop().tick())["for"] == "orion_run:running"
        assert [s["run_id"] for s in w.durable.submits] == [rid] and SPEC.strip() in w.durable.submits[0]["prompt"]
        # A second submit of the same round (a restart after the submit) is the same request (but for
        # its own timestamp): same run id, same prompt, same deadline. durable-runs keeps the first.
        await w.loop._submit(w.pool, rid)
        first, second = ({k: v for k, v in s["json"].items() if k != "requested_at"} for s in w.durable.submits)
        assert first == second and w.durable.new_runs == [rid]
        # durable-runs refusing the second copy (409) adopts the run it already has; the round is not failed.
        w.durable.refuse_with = 409
        assert (await w.loop._submit(w.pool, rid))["for"] == "orion_run:running"
        assert (await state(w, tid))[0]["status"] == "reading"

    run(mode, monkeypatch, scenario)


def test_the_clock_is_taken_after_the_read(monkeypatch):
    """A slow read that crosses the hour: the message (stored at 10:59:58) is due in the 11:00 round.
    With the clock taken before the read the tick would still think it is 10:59 and hold it."""

    async def scenario(w):
        w.clock.now = w.clock.now.replace(minute=59, second=58)
        tid = (await send_pr(w))["thread"]["thread_id"]
        order = []
        w.store.on_read = lambda: (order.append("read"), w.clock.advance(seconds=5))
        w.clock.calls = 0
        real_bucket = core.bucket_start

        def spy(now, interval):
            order.append("bucket")
            return real_bucket(now, interval)

        monkeypatch.setattr(core, "bucket_start", spy)
        tick = await w.loop.tick()
        assert order[:2] == ["read", "bucket"]
        assert tick["started"] == "session-roundup-" + real_bucket(w.clock.now, 3600).strftime("%Y%m%dT%H%M")
        assert w.durable.submits[0]["thread_ids"] == [tid]

    run("fake", monkeypatch, scenario)


# --- failure -----------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", BOTH)
def test_three_failed_rounds_in_a_row_leave_the_thread_failed_and_a_new_message_revives_it(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        frames(w)
        # (A cut-short round is no longer a strike: its work is carried, see test_a_cut_short_round_*.)
        w.durable.replies = [RuntimeError("timeout"), "", RuntimeError("boom")]
        reasons = []
        for n in (1, 2, 3):
            w.clock.to_next_hour()
            tick = await w.loop.tick()
            reasons.append(tick["why"])
            thread, turns = await state(w, tid)
            assert thread["roundup_failures"] == n and thread["status"] == ("failed" if n == 3 else "held")
            assert turns[-1]["speaker"] == "hub" and "Orion did NOT read this thread" in turns[-1]["body"]
            assert turns[0]["roundup_id"] is None   # the message is unread again
            # Same hour after the failure: no second try.
            assert (await w.loop.tick())["skipped"] in ("roundup_already_ran_this_hour", "nothing_held")
        assert reasons == ["orion_run_failed:timeout", "orion_run_completed_empty", "orion_run_failed:boom"]
        thread, turns = await state(w, tid)
        assert "Hub stopped trying" in turns[-1]["body"] and thread["status_reason"] == "orion_run_failed:boom"
        assert not any(t["speaker"] == "orion" for t in turns)   # a failed round never stores Orion's turn
        assert [f["speaker"] for f in frames(w)] == ["hub", "hub", "hub"]
        # It stays failed: later hours submit nothing.
        w.clock.to_next_hour()
        assert (await w.loop.tick())["skipped"] == "nothing_held" and len(w.durable.new_runs) == 3
        # A new message puts it back in the queue with a clean count; a good round clears it.
        got = await w.loop.intake(session_id="sess-A", title="reply", body="try again please", thread_id=tid)
        assert got["thread"]["status"] == "held" and got["thread"]["roundup_failures"] == 0
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "1. finally, a question?"))]
        assert (await w.loop.tick())["asked"] == 1
        thread, _ = await state(w, tid)
        assert thread["status"] == "asked" and thread["roundup_failures"] == 0 and thread["status_reason"] is None

    run(mode, monkeypatch, scenario)


def test_a_struck_thread_waits_out_the_retry_spacing_before_its_next_round(monkeypatch):
    """Orion, PR #4721 r2 Q6: at 5-minute round-ups, three strikes must not end a thread in 15
    minutes. A struck thread's next round starts core.STRUCK_THREAD_RETRY_SEC after the struck
    round's bucket at the earliest; a clean thread does not wait."""
    async def scenario(w):
        w.loop = w.make_loop(interval_sec=300)
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.durable.replies = [RuntimeError("timeout"), answer((tid, "1. a question?"))]
        w.clock.advance(seconds=301)
        tick = await w.loop.tick()
        assert tick["strike"] is True
        thread, _ = await state(w, tid)
        assert thread["roundup_failures"] == 1 and thread["status"] == "held"
        # The next two 5-minute buckets: still inside the spacing, nothing starts.
        for _ in range(2):
            w.clock.advance(seconds=300)
            assert (await w.loop.tick())["skipped"] == "struck_thread_waits"
        assert len(w.durable.new_runs) == 1
        # 15 minutes after the strike: the thread is read again.
        w.clock.advance(seconds=301)
        assert (await w.loop.tick())["asked"] == 1

    run("fake", monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_durable_runs_down_waits_and_a_refused_run_counts_as_a_failure(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.durable.down = True
        # Down before a round starts: no id can be proven unused, so nothing is marked.
        assert (await w.loop.tick())["for"] == "durable_runs:id_check"
        thread, _ = await state(w, tid)
        assert thread["status"] == "held" and thread["roundup_failures"] == 0
        # Down between the mark and the submit: the round waits, and is submitted again next tick.
        w.durable.down = False
        real_submit = w.durable.submit

        async def submit_down(request_json):
            raise RuntimeError("durable runs unreachable")

        w.durable.submit = submit_down
        assert (await w.loop.tick())["for"].startswith("durable_runs")
        assert (await w.loop.tick())["for"].startswith("durable_runs")
        thread, _ = await state(w, tid)
        assert thread["status"] == "reading" and thread["roundup_failures"] == 0
        w.durable.submit, w.durable.refuse_with = real_submit, 422   # e.g. durable-runs older than this workflow
        tick = await w.loop.tick()
        assert tick["why"] == "orion_run_refused:http_422"
        thread, _ = await state(w, tid)
        assert thread["status"] == "held" and thread["roundup_failures"] == 1

    run(mode, monkeypatch, scenario)


# --- Orion's reply -----------------------------------------------------------------------------


@pytest.mark.parametrize("mode", BOTH)
def test_an_unparseable_reply_is_kept_sent_nowhere_and_read_again_without_using_the_round(mode, monkeypatch):
    one_round(monkeypatch)
    # Session thread b3053f6df376 (Orion, 2026-11-18): a parse accident is not Orion's silence. The reply
    # is posted nowhere, handed to no session, and the threads are read again next hour as a FIRST
    # question round. It is a failure toward the cap: 3 in a row end the thread. Thread 455a41af5b44 Q4:
    # in a round of two threads the whole reply is NOT stored on either (it holds both threads' text).
    async def scenario(w):
        a = (await send_pr(w, pr=1))["thread"]["thread_id"]
        b = (await send_pr(w, pr=2, branch="feat/b", session="sess-B"))["thread"]["thread_id"]
        frames(w)
        w.clock.to_next_hour()
        whole = "I read both specs. My worry is the GitHub token."
        w.durable.replies = [whole]
        tick = await w.loop.tick()
        tick_id = tick["applied"]
        assert tick["unparsed"] == 2 and tick["asked"] == 0 and tick["pr_comments"] == 0 and w.commenter.posts == []
        for tid in (a, b):
            thread, turns = await state(w, tid)
            assert thread["status"] == "held" and thread["roundup_failures"] == 1
            assert thread["status_reason"] == srl.UNPARSED_REASON
            assert not [t for t in turns if t["speaker"] == "orion"] and whole not in str(turns)
            assert turns[-1]["speaker"] == "hub" and turns[-1]["meta"]["reply_unparsed"] is True
            assert turns[-1]["meta"]["reply_not_stored"] is True
            assert "does not use one of this thread's rounds of questions" in turns[-1]["body"]
            assert "did not store it on this thread" in turns[-1]["body"] and tick_id in turns[-1]["body"]
            assert "Failure 1 of 3" in turns[-1]["body"]
            assert turns[0]["roundup_id"] is None            # the message is unread again
            assert core.in_answer_phase(turns) is False
        assert [f["speaker"] for f in frames(w)] == ["hub", "hub"]
        # Handed to no session, by session or by branch.
        assert await srl.pending_for(w.pool, session_id="sess-A", branch="feat/a") == []
        assert await srl.pending_for(w.pool, session_id="sess-B", branch="feat/b") == []
        # A reply sent now is NOT read as answers: the round is unused.
        got = await w.loop.intake(session_id="sess-A", title="more", body="One more detail.", thread_id=a)
        assert got["answer_phase"] is False and "Orion's questions will appear" in got["receipt"]["body"]
        # Next hour: both threads read again as a first round, the spec shown again; a good reply asks.
        w.clock.to_next_hour()
        w.durable.replies = [answer((a, "1. Which token?"), (b, "1. Why hourly?"))]
        tick = await w.loop.tick()
        prompt = w.durable.submits[-1]["prompt"]
        assert core.ANSWER_PHASE_NOTE not in prompt and SPEC.strip() in prompt
        assert "Please read the spec." in prompt and whole not in prompt   # the re-queued reply is not shown again
        assert tick["asked"] == 2 and tick["unparsed"] == 0 and tick["pr_comments"] == 2
        for tid in (a, b):
            thread, turns = await state(w, tid)
            assert thread["status"] == "asked" and thread["roundup_failures"] == 0 and thread["status_reason"] is None
        [for_a] = await srl.pending_for(w.pool, session_id="sess-A", branch="")
        assert for_a["body"].endswith("1. Which token?")   # the parsed review reaches the session
        # Answer phase, a later round: the uncut reply (other threads' sections) is never shown again.
        await w.loop.intake(session_id="sess-A", title="answers", body="It is the Hub token.", thread_id=a)
        w.clock.to_next_hour()
        w.durable.replies = [answer((a, "NO QUESTIONS"))]
        await w.loop.tick()
        prompt = w.durable.submits[-1]["prompt"]
        assert core.ANSWER_PHASE_NOTE in prompt and "1. Which token?" in prompt and whole not in prompt

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_requeue_is_once_per_round_and_a_message_sent_while_reading_is_read_next_round(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.clock.to_next_hour()
        rid = (await w.loop.tick())["started"]
        # A reply arrives while Orion reads: intake keeps `reading` and zeroes the count.
        await w.loop.intake(session_id="sess-A", title="more", body="Also see the cap.", thread_id=tid)
        w.durable.finish(rid, "no headings at all")
        assert (await w.loop.tick())["unparsed"] == 1
        thread, turns = await state(w, tid)
        assert thread["status"] == "held" and thread["roundup_failures"] == 1
        assert all(t["roundup_id"] is None for t in turns if t["speaker"] == "session")
        # A second apply of the same round (a crash midway) stores nothing new and counts nothing.
        again = await srl.requeue_unparsed(w.pool, thread_id=tid, roundup_id=rid, body="x", meta={},
                                           reason=srl.UNPARSED_REASON, text_for=lambda n: "line")
        assert again[3] is False and again[2] is None and again[0]["roundup_failures"] == 1
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "1. ok?"))]
        assert (await w.loop.tick())["asked"] == 1
        prompt = w.durable.submits[-1]["prompt"]
        assert "Please read the spec." in prompt and "Also see the cap." in prompt

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_thread_unparsed_three_times_in_a_row_ends_failed_and_a_new_message_revives_it(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.durable.replies = ["no headings 1", RuntimeError("timeout"), "no headings 3"]
        for n in (1, 2, 3):
            w.clock.to_next_hour()
            await w.loop.tick()
            thread, turns = await state(w, tid)
            assert thread["roundup_failures"] == n and thread["status"] == ("failed" if n == 3 else "held")
        assert "Hub stopped trying" in turns[-1]["body"] and turns[-1]["meta"]["reply_unparsed"] is True
        assert thread["status_reason"] == srl.UNPARSED_REASON and core.in_answer_phase(turns) is False
        w.clock.to_next_hour()
        assert (await w.loop.tick())["skipped"] == "nothing_held" and len(w.durable.new_runs) == 3
        got = await w.loop.intake(session_id="sess-A", title="reply", body="try again", thread_id=tid)
        assert got["thread"]["status"] == "held" and got["thread"]["roundup_failures"] == 0
        assert got["answer_phase"] is False
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "1. now?"))]
        assert (await w.loop.tick())["asked"] == 1

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_each_thread_gets_its_own_section_and_its_own_pr_comment(mode, monkeypatch):
    async def scenario(w):
        a = (await send_pr(w, pr=11, session="sess-A", branch="feat/a"))["thread"]["thread_id"]
        b = (await send_pr(w, pr=12, session="sess-B", branch="feat/b"))["thread"]["thread_id"]
        n = (await w.loop.intake(session_id="sess-C", title="note", body="a note with no PR"))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.durable.replies = [answer((a, "1. for A?"), (b, "NO QUESTIONS"), (n, "1. for the note?"))]
        tick = await w.loop.tick()
        assert (tick["asked"], tick["no_questions"], tick["pr_comments"]) == (2, 1, 2)
        assert [p[0] for p in w.commenter.posts] == [11, 12]   # questions, then no questions; never a thread without a PR
        assert "NO QUESTIONS" in w.commenter.posts[1][1]
        assert "Orion has no new questions" in w.commenter.posts[1][1]
        # Each session gets only its own thread back; a branch match works without a session id.
        [for_a] = await srl.pending_for(w.pool, session_id="sess-A", branch="")
        assert for_a["thread_id"] == a and for_a["body"].endswith("1. for A?")
        [for_b] = await srl.pending_for(w.pool, session_id="", branch="feat/b")
        assert for_b["thread_id"] == b and for_b["meta"]["no_questions"] is True
        assert await srl.pending_for(w.pool, session_id="sess-Z", branch="feat/zzz") == []
        assert await srl.pending_for(w.pool, session_id="", branch="") == []
        assert await srl.mark_delivered(w.pool, [for_a["turn_id"], for_b["turn_id"]], session_id="sess-A") == 2
        assert await srl.pending_for(w.pool, session_id="sess-A", branch="feat/a") == []
        [for_c] = await srl.pending_for(w.pool, session_id="sess-C", branch="")
        assert for_c["thread_id"] == n

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_second_no_questions_answer_does_not_post_again_and_a_note_posts_nothing(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w, pr=31))["thread"]["thread_id"]
        note = (await w.loop.intake(session_id="sess-N", title="note", body="a note with no PR"))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "NO QUESTIONS"), (note, "NO QUESTIONS"))]
        tick = await w.loop.tick()
        assert tick["no_questions"] == 2 and tick["pr_comments"] == 1
        assert [p[0] for p in w.commenter.posts] == [31]
        assert "on this read" in w.commenter.posts[0][1]
        await w.loop.intake(session_id="sess-A", title="more", body="I pushed again.", thread_id=tid)
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "NO QUESTIONS"))]
        again = await w.loop.tick()
        # A later NO QUESTIONS with a judgment is posted even after an earlier no-questions comment.
        assert again["no_questions"] == 1 and again["pr_comments"] == 1
        assert len(w.commenter.posts) == 2

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_pr_comments_can_be_switched_off_and_a_failed_comment_keeps_the_turn(mode, monkeypatch):
    async def scenario(w):
        a = (await send_pr(w, pr=21))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.durable.replies = [answer((a, "1. q?"))]
        off = w.make_loop(pr_comments=False)
        assert (await off.tick())["pr_comments"] == 0 and w.commenter.posts == []
        b = (await send_pr(w, pr=22, branch="feat/b"))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.commenter.fail = True
        w.commenter.receipt = {"not_posted": "mesh_edge_unavailable"}
        w.durable.replies = [answer((b, "1. q for b?"))]
        tick = await w.loop.tick()
        assert tick["asked"] == 1 and tick["pr_comments"] == 0 and len(w.commenter.posts) == 1
        thread, turns = await state(w, b)
        assert thread["status"] == "asked" and turns[-1]["body"].endswith("1. q for b?") and turns[-1]["pr_comment_url"] is None
        # Orion, PR #5795: a held answer must not look like one never written. The turn says why, where Orion can read it.
        assert turns[-1]["meta"]["public_receipt"]["not_posted"] == "mesh_edge_unavailable"

    run(mode, monkeypatch, scenario)


def test_a_receipt_that_cannot_be_kept_does_not_lose_the_posted_comment(monkeypatch):
    async def scenario(w):
        async def broken(*_a, **_k):
            raise RuntimeError("down")

        monkeypatch.setattr(srl, "set_public_receipt", broken)
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.commenter.receipt = {"lines_left_out": 1}
        w.durable.replies = [answer((tid, "1. q?"))]
        assert (await w.loop.tick())["pr_comments"] == 1
        assert (await state(w, tid))[1][-1]["pr_comment_url"]

    run("fake", monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_message_that_arrives_while_orion_is_reading_waits_for_the_next_round(mode, monkeypatch):
    one_round(monkeypatch)
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.clock.to_next_hour()
        rid = (await w.loop.tick())["started"]
        got = await w.loop.intake(session_id="sess-A", title="reply", body="One more thing: the cap is 3.", thread_id=tid)
        assert got["thread"]["status"] == "reading"
        # Orion has not answered yet: the receipt says this may be read as answers, not "questions will come".
        assert got["answer_phase"] is False and "reading this thread's earlier message now" in got["receipt"]["body"]
        w.durable.finish(rid, answer((tid, "1. first question?")))
        await w.loop.tick()
        thread, turns = await state(w, tid)
        assert thread["status"] == "held"   # Orion answered the first message; the second is still unread
        assert [t["speaker"] for t in turns] == ["session", "hub", "session", "hub", "orion"]
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "NO QUESTIONS"))]
        await w.loop.tick()
        prompt = w.durable.submits[-1]["prompt"]
        new_part = prompt[prompt.index("new since your last round-up"):]
        assert "One more thing: the cap is 3." in new_part and "Please read the spec." not in new_part
        # Orion's round-1 turn sits AFTER this message (it arrived while Orion was reading), and still
        # counts: the thread is in its answer phase.
        assert core.ANSWER_PHASE_NOTE in prompt
        assert "1. first question?" in prompt   # Orion sees its own questions
        assert (await state(w, tid))[0]["status"] == core.STATUS_CLOSED

    run(mode, monkeypatch, scenario)


# Two 2200-character spec threads, one left held. 9300 fit both only on the fake store's
# short ids ("t1"). Postgres ids are 12 characters, and the body_change format line is in
# every prompt, so selection at 9300 kept one thread (taken=1 due=3). 10500 fits two.
# Three fit near 12000, so the third stays held. Same number for both stores.
_TWO_THREAD_PACK_CHARS = 14000


@pytest.mark.parametrize("mode", BOTH)
def test_threads_that_do_not_fit_stay_held_oldest_first(mode, monkeypatch, caplog):
    one_round(monkeypatch)
    async def scenario(w):
        ids = []
        for i in range(3):
            ids.append((await send_pr(w, pr=30 + i, branch=f"feat/{i}", spec="s" * 2200))["thread"]["thread_id"])
            w.clock.advance(seconds=1)
        w.clock.to_next_hour()
        with caplog.at_level("INFO", logger="orion-hub.session_threads"):
            tick = await w.loop.tick()
        assert w.durable.submits[0]["thread_ids"] == ids[:2] and tick["left_held"] == [ids[2]]
        assert len(w.durable.submits[0]["prompt"]) <= _TWO_THREAD_PACK_CHARS
        assert any("session_roundup_left_held" in r.message and ids[2] in r.message for r in caplog.records)
        # Arrivals vs taken, and how long the oldest left thread has waited (Orion, PR #4134 r3 Q5).
        held_line = next(r.message for r in caplog.records if "session_roundup_left_held" in r.message)
        assert " due=3 taken=2 oldest_wait_min=" in held_line
        assert [(await state(w, t))[0]["status"] for t in ids] == ["reading", "reading", "held"]
        # The round ends: its seat frees, and the waiting thread gets the next round at once.
        w.durable.finish(tick["started"], answer((ids[0], "1. q0?"), (ids[1], "1. q1?")))
        w.durable.replies = [answer((ids[2], "1. q2?"))]
        tick = await w.loop.tick()
        assert tick["applied"] and tick["left_held"] == []
        assert w.durable.submits[1]["thread_ids"] == [ids[2]]
        assert [(await state(w, t))[0]["status"] for t in ids] == ["asked", "asked", "asked"]

    # One round at a time: the third thread waits for a later round (with more rounds it gets its own, see
    # test_parallel_rounds_take_disjoint_threads_and_respect_the_cap).
    run(mode, monkeypatch, scenario, prompt_max_chars=_TWO_THREAD_PACK_CHARS, max_concurrent=1)


# --- review findings (2026-11-15) ----------------------------------------------------------------


@pytest.mark.parametrize("mode", BOTH)
def test_the_same_message_twice_is_stored_once(mode, monkeypatch):
    """A hook that fires twice (or a failed `gh pr create` that prints the existing PR) must not make
    Orion read the same spec twice."""

    async def scenario(w):
        first = await send_pr(w)
        frames(w)
        again = await send_pr(w)
        assert again["duplicate"] is True and again["turn"] is None and "Nothing new was stored" in again["receipt"]["body"]
        assert again["thread"]["thread_id"] == first["thread"]["thread_id"] and frames(w) == []
        _, turns = await state(w, first["thread"]["thread_id"])
        assert [t["speaker"] for t in turns] == ["session", "hub"]
        changed = await send_pr(w, spec=SPEC + "rev 2\n")
        assert changed["duplicate"] is False

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_intake_is_bounded_per_thread_and_in_total(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        for i in range(core.MAX_UNREAD_TURNS_PER_THREAD - 1):
            await w.loop.intake(session_id="s", title="reply", body=f"more {i}", thread_id=tid)
        with pytest.raises(srl.IntakeRefused) as err:
            await w.loop.intake(session_id="s", title="reply", body="one too many", thread_id=tid)
        assert err.value.too_many and "too_many_unread_messages_on_thread" in str(err.value)
        monkeypatch.setattr(core, "MAX_HELD_THREADS", 3)
        await w.loop.intake(session_id="s", title="n1", body="note 1")
        await w.loop.intake(session_id="s", title="n2", body="note 2")
        with pytest.raises(srl.IntakeRefused) as err:
            await w.loop.intake(session_id="s", title="n3", body="note 3")
        assert err.value.too_many and "too_many_held_threads" in str(err.value)
        # A full thread is still read: the round runs and clears it.
        w.clock.to_next_hour()
        w.durable.replies = ["no headings at all"]
        tick = await w.loop.tick()
        assert tick["unparsed"] == 3 and len(w.durable.submits[0]["prompt"]) <= 100000

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_run_that_never_ends_does_not_block_later_rounds(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.clock.to_next_hour()
        rid = (await w.loop.tick())["started"]
        w.durable.runs[rid] = {"status": "paused"}
        w.clock.advance(hours=7, minutes=30)
        assert (await w.loop.tick())["for"] == "orion_run:paused"   # inside deadline + grace: wait
        w.clock.advance(minutes=40)
        tick = await w.loop.tick()
        assert tick["why"] == "orion_run_overdue:paused" and tick["strike"] is True
        # The abandoned run is cancelled in durable-runs, so it does not keep an agent seat (Orion, PR #4134 Q3).
        assert w.durable.cancels == [rid] and w.durable.runs[rid]["status"] == "cancelled"
        # Paused is not waiting for the pool: a strike, as before (a hung run must not retry for ever).
        assert tick["rounds"][0]["threads"] == 1
        # The overdue round was of an older bucket, so the same tick reads the thread again in this bucket.
        [rid2] = tick["started_rounds"]
        assert rid2 != rid and (await state(w, tid))[0]["roundup_failures"] == 1
        # An abandoned run is final too.
        w.durable.runs[rid2] = {"status": "abandoned", "error": "retired"}
        assert (await w.loop.tick())["why"] == "orion_run_abandoned:retired"
        thread, _ = await state(w, tid)
        # Abandoned is durable-runs' end for a run it lost track of (its sweep found it past max age, after a
        # restart): its outage, not the thread's, so no strike (Orion, PR #4268 r3 Q5; it was a strike before).
        assert thread["roundup_failures"] == 1
        # A run still waiting for the pool well past its deadline is the body's: not a strike.
        w.clock.to_next_hour()
        rid = (await w.loop.tick())["started"]
        w.durable.runs[rid] = {"status": "waiting_resource"}
        w.clock.advance(hours=8, minutes=10)
        tick = await w.loop.tick()
        assert tick["why"] == "orion_run_overdue:waiting_resource" and tick["strike"] is False
        thread, _ = await state(w, tid)
        # Count unchanged; the thread was held and, its round being of an older bucket, read again at once.
        assert thread["roundup_failures"] == 1
        assert thread["status"] == "reading" and thread["last_roundup_id"] == tick["started_rounds"][0] != rid

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_hot_week_never_ends_a_thread_and_retries_quietly(mode, monkeypatch):
    # Session thread b3053f6df376 Q3: the body's refusals (the GPU pool kept the run waiting past its
    # deadline) are not strikes. Five in a row leave the thread held with a zero count, one Hub line
    # for the streak, and the next good round asks as usual.
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        frames(w)
        errors = ["workflow_deadline", "gpu_pool_unavailable:deadline", "RuntimeError: gpu_pool_unavailable:backlog_max_age",
                  "gpu_pool_unavailable:deadline", "workflow_deadline"]
        w.durable.replies = [RuntimeError(e) for e in errors]
        for e in errors:
            w.clock.to_next_hour()
            tick = await w.loop.tick()
            assert tick["why"] == f"orion_run_failed:{e}" and tick["strike"] is False
            thread, turns = await state(w, tid)
            assert thread["status"] == "held" and thread["roundup_failures"] == 0 and turns[0]["roundup_id"] is None
        hub_lines = [t for t in turns if t["speaker"] == "hub" and t["meta"].get("body_refusal")]
        assert len(hub_lines) == 1 and "not counted as a failure" in hub_lines[0]["body"]
        assert [f["speaker"] for f in frames(w)] == ["hub"]
        # A strike after the streak still counts and writes its line; the next body refusal writes again.
        w.durable.replies = [RuntimeError("timeout"), RuntimeError("workflow_deadline")]
        w.clock.to_next_hour()
        assert (await w.loop.tick())["strike"] is True
        w.clock.to_next_hour()
        await w.loop.tick()
        thread, turns = await state(w, tid)
        assert thread["roundup_failures"] == 1 and thread["status"] == "held"
        assert len([t for t in turns if t["speaker"] == "hub" and t["meta"].get("body_refusal")]) == 2
        # A request the pool can never place at the floor budget is the round's own fault: it counts.
        w.loop.budget_chars = srl.MIN_PROMPT_CHARS
        w.durable.replies = [RuntimeError("gpu_pool_unavailable:min_ctx_exceeds_class")]
        w.clock.to_next_hour()
        assert (await w.loop.tick())["strike"] is True
        thread, _ = await state(w, tid)
        assert thread["roundup_failures"] == 2
        # A deadline hit after Orion's turn was attempted is the round's failure: a strike.
        w.durable.replies = [{"status": "failed", "error": "workflow_deadline", "harness_turn_meta": {"step_key": "turn"}}]
        w.clock.to_next_hour()
        tick = await w.loop.tick()
        assert tick["why"] == "orion_run_failed:workflow_deadline_after_turn" and tick["strike"] is True
        thread, _ = await state(w, tid)
        assert thread["roundup_failures"] == 3 and thread["status"] == "failed"
        await w.loop.intake(session_id="sess-A", title="again", body="please retry", thread_id=tid)
        w.durable.replies = [answer((tid, "1. finally?"))]
        w.clock.to_next_hour()
        assert (await w.loop.tick())["asked"] == 1

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_durable_runs_outages_never_end_a_thread(mode, monkeypatch):
    # Orion, PR #4268 r3 Q5: in a flapping night three rounds can fail inside one outage run. A run durable-runs
    # cancelled, abandoned or lost the GPU hold of is not the thread's strike: held, count 0, one Hub line for the
    # streak; the next good round asks as usual.
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        frames(w)
        rows = [{"status": "cancelled", "error": "drain"}, {"status": "abandoned"},
                {"status": "failed", "error": "HoldLost: gpu_hold_lost:heartbeat_late"}, {"status": "cancelled"}]
        w.durable.replies = list(rows)
        for row in rows:
            w.clock.to_next_hour()
            tick = await w.loop.tick()
            assert tick["strike"] is False and core.is_outage_failure(tick["why"]), tick
            thread, _ = await state(w, tid)
            assert thread["status"] == "held" and thread["roundup_failures"] == 0
        _, turns = await state(w, tid)
        hub_lines = [t for t in turns if t["speaker"] == "hub" and (t["meta"] or {}).get("roundup_failed")]
        assert len(hub_lines) == 1 and "durable-runs dropped the run" in hub_lines[0]["body"]
        w.durable.replies = [answer((tid, "1. after the outage?"))]
        w.clock.to_next_hour()
        assert (await w.loop.tick())["asked"] == 1

    run(mode, monkeypatch, scenario)


async def age_messages(w, tid, days):
    """Make the thread's session messages ``days`` old (the body-refusal backstop reads their age)."""
    if w.mode == "fake":
        for u in w.store.turns:
            if u["thread_id"] == tid and u["speaker"] == "session":
                u["created_at"] = datetime.now(timezone.utc) - timedelta(days=days)
    else:
        await w.pool.execute("UPDATE orion_session_turn SET created_at = now() - make_interval(days => $2) "
                             "WHERE thread_id = $1 AND speaker = 'session'", tid, days)


@pytest.mark.parametrize("mode", BOTH)
def test_a_body_refusal_on_a_very_old_message_counts_so_no_thread_retries_for_ever(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.clock.to_next_hour()
        rid = (await w.loop.tick())["started"]   # pending: the run fails only after the messages are old
        await age_messages(w, tid, core.BODY_REFUSAL_MAX_AGE_SEC // 86400 + 1)
        w.durable.runs[rid] = {"status": "failed", "error": "workflow_deadline"}
        await w.loop.tick()
        thread, turns = await state(w, tid)
        assert thread["roundup_failures"] == 1 and not turns[-1]["meta"].get("body_refusal")
        assert turns[-1]["speaker"] == "hub" and "Failure 1 of 3" in turns[-1]["body"]

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_server_error_or_an_unreadable_conflict_waits_and_counts_no_failure(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.durable.refuse_with = 503
        assert (await w.loop.tick())["for"] == "durable_runs:http_503"
        w.durable.refuse_with = 409   # "different request", and the run cannot be read back
        assert (await w.loop.tick())["for"] == "durable_runs:conflict_unread"
        thread, _ = await state(w, tid)
        assert thread["status"] == "reading" and thread["roundup_failures"] == 0
        w.durable.refuse_with = 0
        w.durable.replies = [answer((tid, "1. q?"))]
        assert (await w.loop.tick())["asked"] == 1

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_the_comment_is_given_the_threads_branch_and_the_fence_is_not_guessable(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w, pr=77, branch="feat/seventy-seven"))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "1. q?"))]
        await w.loop.tick()
        assert w.commenter.branches == ["feat/seventy-seven"]
        prompt, rid = w.durable.submits[0]["prompt"], w.durable.submits[0]["run_id"]
        nonce = srl.fence_nonce(rid)
        assert f"<<<END_SESSION_DATA:{nonce}>>>" in prompt and len(nonce) == 12
        assert nonce != srl.fence_nonce(rid + "x") and "<<<END_SESSION_DATA>>>" not in prompt

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("status,pull,branch,why", [
    (200, {"state": "open", "head": {"ref": "feat/a"}}, "feat/a", None),
    (404, {}, "feat/a", "not_a_pull_request:http_404"),             # an issue number, or nothing
    (200, {"state": "closed", "head": {"ref": "feat/a"}}, "feat/a", "pull_request_closed"),
    (200, {"state": "open", "head": {"ref": "feat/other"}}, "feat/a", "branch_mismatch"),
    (200, {"state": "open", "head": {"ref": "feat/a"}}, None, "branch_mismatch"),
])
def test_orion_only_comments_on_an_open_pr_of_the_threads_own_branch(status, pull, branch, why):
    assert srl.GitHubCommenter.target_refusal(status, pull, branch) == why


def _clean_guard():
    from orion.memory.mesh_edge import MeshEdgeGuard

    return MeshEdgeGuard()


def test_the_commenter_refuses_a_body_quoting_a_core_page_sentence_and_never_calls_github(monkeypatch):
    """Issue #3409: a PR comment quoting a core-page / lived-memory sentence verbatim is not
    posted, and neither is any comment when the guard cannot load (fail closed)."""
    import httpx

    from orion.memory.mesh_edge import MeshEdgeGuard, MeshEdgeUnavailable

    calls = []
    real_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(500)

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    sentence = "Robin told me the blue kite got stuck in the old oak tree."
    guard = MeshEdgeGuard.from_texts([("page:juniper", sentence)])

    def unavailable():
        raise MeshEdgeUnavailable("down")

    async def go():
        leaky = srl.GitHubCommenter("o/r", token_provider=lambda: "tok", guard_loader=lambda: guard)
        assert await leaky.post(5, f"Status update.\n\n> {sentence.upper()}", branch="feat/a") is None
        down = srl.GitHubCommenter("o/r", token_provider=lambda: "tok", guard_loader=unavailable)
        assert await down.post(5, "harmless body", branch="feat/a") is None

    asyncio.run(go())
    assert calls == []


@pytest.mark.parametrize("token, pull, post_status, why, issue_why", [
    ("tok", {"state": "closed", "head": {"ref": "feat/a"}}, 201, "pull_request_closed", None),   # merged while Orion was reading
    ("tok", {"state": "open", "head": {"ref": "feat/a"}}, 500, "github_refused:http_500", "github_refused:http_500"),
    ("tok", None, 201, "github_error:ConnectError", "github_error:ConnectError"),
    ("", {}, 201, "no_token", "no_token"),
    ("tok", {"state": "open", "head": {"ref": "feat/a"}}, 201, None, None),
])
def test_the_receipt_says_why_a_comment_or_issue_was_not_posted(monkeypatch, token, pull, post_status, why, issue_why):
    """Orion, PR #5795: 6 of 393 question turns had no comment URL and nothing stored said why."""
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        if pull is None:
            raise httpx.ConnectError("down")
        if request.method == "GET":
            return httpx.Response(200, json=pull)
        return httpx.Response(post_status, json={"html_url": "https://github.com/o/r/x"})

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))

    async def go():
        commenter = srl.GitHubCommenter("o/r", token_provider=lambda: token, guard_loader=_clean_guard)
        comment, issue = {}, {}
        posted = await commenter.post(5, "1. q?", branch="feat/a", receipt=comment)
        filed = await commenter.open_issue("t", "b", receipt=issue)
        if why:
            assert (posted is None, comment) == (True, {"not_posted": why})
        else:
            assert posted and comment.get("posted_text") == "1. q?"
            assert {k: v for k, v in comment.items() if k != "posted_text"} == {}
        assert (filed is None, issue) == ((True, {"not_posted": issue_why}) if issue_why else (False, {}))

    asyncio.run(go())


@pytest.mark.parametrize("answer_to_post, why", [
    (None, "github_error:ReadTimeout"), ({}, "no_url_in_the_answer"), ("not json", "no_url_in_the_answer")])
def test_a_post_github_never_confirmed_is_not_called_unposted(monkeypatch, answer_to_post, why):
    import httpx

    from orion.privacy.personal_terms import _h

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"state": "open", "head": {"ref": "feat/a"}})
        if answer_to_post is None:
            raise httpx.ReadTimeout("slow")
        return httpx.Response(201, text=answer_to_post) if answer_to_post else httpx.Response(201, json={})

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))

    async def go():
        commenter = srl.GitHubCommenter("o/r", token_provider=lambda: "tok", guard_loader=_clean_guard,
                                        hashes_loader=lambda: {_h("zorblax")})
        comment, issue = {}, {}
        # A line left out of a copy that may not exist is not reported: the reason stands alone.
        assert await commenter.post(5, "1. Zorblax?", branch="feat/a", receipt=comment) is None
        assert await commenter.open_issue("t", "Zorblax", receipt=issue) is None
        assert issue == {"maybe_posted": why}
        assert comment["maybe_posted"] == why and comment.get("posted_text")

    asyncio.run(go())


def test_a_retry_that_posts_clears_the_reason_the_first_try_failed(monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.commenter.fail, w.commenter.receipt = True, {"not_posted": "github_refused:http_500"}
        w.durable.replies = [answer((tid, "1. q?"))]
        await w.loop.tick()
        thread, turns = await state(w, tid)
        assert turns[-1]["meta"]["public_receipt"]
        w.commenter.fail, w.commenter.receipt = False, {}
        reply = srl.core.ThreadAnswer(thread_id=tid, text="1. q?", no_questions=False)
        assert await w.loop._comment(w.pool, thread, turns[-1], reply)
        last = (await state(w, tid))[1][-1]
        assert last["pr_comment_url"] and last["meta"]["public_receipt"].get("posted_text")

    run("fake", monkeypatch, scenario)


def test_a_private_name_is_left_out_of_the_comment_and_the_issue_and_the_rest_is_posted(monkeypatch):
    """PR #5747: a posted review question named two children. Both sources count: the hashed list and the people
    Orion knows. With no list, nothing is posted."""
    import httpx

    from orion.privacy.personal_terms import _h
    from orion.privacy.public_text import LEFT_OUT, name_hashes

    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"state": "open", "head": {"ref": "feat/a"}})
        sent.append(json.loads(request.content))
        return httpx.Response(201, json={"html_url": "https://github.com/o/r/x"})

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    guard = _clean_guard()
    guard.names = name_hashes(["Quillon"])

    def missing():
        raise ValueError("empty")

    async def go():
        ok = srl.GitHubCommenter("o/r", token_provider=lambda: "tok", guard_loader=lambda: guard,
                                 hashes_loader=lambda: {_h("zorblax")})
        receipts = [{}, {}, {}, {}, {}]
        assert await ok.post(5, "1. Zorblax and Quillon lean in.\n2. How long are crops kept?", branch="feat/a", receipt=receipts[0])
        assert await ok.open_issue("Zorblax's crops", "Quillon too", receipt=receipts[1])
        assert await ok.post(5, "all clear", branch="feat/a", receipt=receipts[2])
        down = srl.GitHubCommenter("o/r", token_provider=lambda: "tok", guard_loader=lambda: guard,
                                   hashes_loader=missing)
        assert await down.post(5, "harmless", branch="feat/a", receipt=receipts[3]) is None
        assert await down.open_issue("harmless", "harmless", receipt=receipts[4]) is None
        why = {"not_posted": "private_names_unavailable:ValueError"}
        assert receipts[0]["lines_left_out"] == 1 and "zorblax" not in receipts[0]["posted_text"].lower()
        assert receipts[1]["lines_left_out"] == 2
        assert receipts[2].get("posted_text") == "all clear" and "lines_left_out" not in receipts[2]
        assert receipts[3] == why and receipts[4] == why

    asyncio.run(go())
    assert len(sent) == 3
    assert not any(n in json.dumps(sent).lower() for n in ("zorblax", "quillon"))
    assert LEFT_OUT in sent[0]["body"] and "2. How long are crops kept?" in sent[0]["body"]
    assert LEFT_OUT in sent[1]["title"]


def test_the_commenter_checks_the_pull_request_before_it_posts_and_never_raises(monkeypatch):
    import httpx

    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path, request.headers.get("authorization")))
        if request.method == "GET":
            number = int(request.url.path.rsplit("/", 1)[1])
            if number == 5:
                return httpx.Response(200, json={"state": "open", "head": {"ref": "feat/a"}})
            return httpx.Response(404, json={})
        return httpx.Response(201, json={"html_url": "https://github.com/o/r/pull/5#issuecomment-9"})

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))

    async def go():
        ok = srl.GitHubCommenter("o/r", token_provider=lambda: "tok", guard_loader=_clean_guard)
        assert await ok.post(5, "body", branch="feat/a") == "https://github.com/o/r/pull/5#issuecomment-9"
        assert await ok.post(6, "body", branch="feat/a") is None            # not a pull request
        assert await ok.post(5, "body", branch="feat/zzz") is None          # another branch's PR
        assert await srl.GitHubCommenter("o/r", token_provider=lambda: "", guard_loader=_clean_guard).post(
            5, "b", branch="feat/a") is None
        assert await srl.GitHubCommenter("../evil", token_provider=lambda: "tok", guard_loader=_clean_guard).post(
            5, "b", branch="feat/a") is None

    asyncio.run(go())
    assert calls == [("GET", "/repos/o/r/pulls/5", "Bearer tok"), ("POST", "/repos/o/r/issues/5/comments", "Bearer tok"),
                     ("GET", "/repos/o/r/pulls/6", "Bearer tok"), ("GET", "/repos/o/r/pulls/5", "Bearer tok")]


# --- rounds of questions per thread ---------------------------------------------------------


def test_three_question_rounds_per_thread_is_a_fixed_constant():
    assert core.MAX_QUESTION_ROUNDS_PER_THREAD == 3


@pytest.mark.parametrize("mode", BOTH)
def test_orion_writes_on_a_pull_request_at_most_three_times(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        for k in (1, 2, 3):
            w.clock.to_next_hour()
            w.durable.replies = [answer((tid, f"1. Question of round {k}?"))]
            tick = await w.loop.tick()
            assert tick["asked"] == 1 and tick["pr_comments"] == 1, k
            prompt = w.durable.submits[-1]["prompt"]
            if k == 1:
                assert "round(s) of questions left" not in prompt and SPEC.strip() in prompt
            else:
                # Rounds 2 and 3: Hub says how many are left, and the spec is still shown.
                assert f"you have {3 - (k - 1)} round(s) of questions left" in prompt and SPEC.strip() in prompt
                assert core.ANSWER_PHASE_NOTE not in prompt
            got = await w.loop.intake(session_id="sess-A", title="reply", body=f"Answers to round {k}.", thread_id=tid)
            assert got["answer_phase"] is (k == 3)
        # The fourth round is the answer phase: a closing note, never a fourth PR comment.
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "1. One more?"))]
        tick = await w.loop.tick()
        assert tick["closed"] == 1 and tick["pr_comments"] == 0 and core.ANSWER_PHASE_NOTE in w.durable.submits[-1]["prompt"]
        assert len(w.commenter.posts) == 3
        # The draft gate finds the thread by its pull request (real SQL in the pg lane).
        [found] = await srl.threads_for_pr(w.pool, 3456)
        assert found["thread_id"] == tid and found["turns"] >= 8
        assert await srl.threads_for_pr(w.pool, 4242) == []

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_diff_never_counts_toward_the_spec_file_cap(mode, monkeypatch):
    async def scenario(w):
        specs = [{"path": f"docs/superpowers/specs/{i}.md", "text": f"# spec {i}"} for i in range(6)]
        got = await w.loop.intake(session_id="s", title="t", body="b", pr_number=78,
                                  spec=specs + [{"path": "3 file(s)", "text": "diff --git a/x b/x", "kind": "diff"}])
        _, turns = await state(w, got["thread"]["thread_id"])
        kept = turns[0]["meta"]["spec"]
        assert [a.get("kind") for a in kept].count("diff") == 1 and len(kept) == core.MAX_SPECS + 1
        assert "kept the first 5 spec files" in got["receipt"]["body"]

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_code_diff_is_kept_cut_with_the_gh_command_and_shown_as_a_diff(mode, monkeypatch):
    async def scenario(w):
        diff = "diff --git a/x.py b/x.py\n" + "+x = 1\n" * 10000
        got = await w.loop.intake(session_id="s", title="feat: code", body="PR opened", pr_number=77,
                                  pr_url="https://github.com/o/r/pull/77", branch="feat/c",
                                  spec=[{"path": "1 file(s)", "text": diff, "kind": "diff"}])
        tid = got["thread"]["thread_id"]
        _, turns = await state(w, tid)
        [att] = turns[0]["meta"]["spec"]
        assert att["kind"] == "diff" and att["cut"] and att["text"].endswith(core.diff_rest_note(77) + "]")
        assert len(att["text"]) < core.DIFF_MAX_CHARS + 300
        assert "Hub cut the pull request diff" in got["receipt"]["body"] and "`gh pr diff 77`" in got["receipt"]["body"]
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "NO QUESTIONS"))]
        await w.loop.tick()
        prompt = w.durable.submits[-1]["prompt"]
        assert "--- pull request code diff (1 file(s)) ---" in prompt and core.CODE_REVIEW_TEMPLATE in prompt

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_new_thread_still_gets_its_round_beside_an_answer_phase_thread(mode, monkeypatch, caplog):
    one_round(monkeypatch)
    async def scenario(w):
        old = (await send_pr(w, pr=1))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.durable.replies = [answer((old, "1. Why?"))]
        await w.loop.tick()
        await w.loop.intake(session_id="sess-A", title="reply", body="Because.", thread_id=old)
        new = (await send_pr(w, pr=2, session="sess-B", branch="feat/b"))["thread"]["thread_id"]
        assert new != old
        w.clock.to_next_hour()
        w.durable.replies = [answer((old, "1. And then what?"), (new, "1. What does it cost?"))]
        with caplog.at_level("INFO", logger="orion-hub.session_threads"):
            tick = await w.loop.tick()
        assert tick["asked"] == 1 and tick["closed"] == 1 and tick["pr_comments"] == 1
        assert "session_thread_questions_dropped thread=" + old in caplog.text and "lines=1" in caplog.text
        prompt = w.durable.submits[-1]["prompt"]
        old_part = prompt[prompt.index(f"## thread:{old}"):prompt.index(f"## thread:{new}")]
        new_part = prompt[prompt.index(f"## thread:{new}"):]
        assert core.ANSWER_PHASE_NOTE in old_part and core.ANSWER_PHASE_NOTE not in new_part
        assert SPEC.strip() in new_part and SPEC.strip() not in old_part
        assert (await state(w, old))[0]["status"] == core.STATUS_CLOSED
        assert (await state(w, new))[0]["status"] == core.STATUS_ASKED
        assert [pr for pr, _ in w.commenter.posts] == [1, 2]   # round 1 of the old thread, round 1 of the new
        [b] = await srl.pending_for(w.pool, session_id="sess-B", branch="")
        assert b["body"].endswith("1. What does it cost?") and not b["meta"].get("closing_note")

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_neither_no_questions_nor_an_unparsed_reply_uses_the_round(mode, monkeypatch):
    one_round(monkeypatch)
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "NO QUESTIONS"))]
        await w.loop.tick()
        # NO QUESTIONS used no round: a new message on the thread may still be asked about.
        got = await w.loop.intake(session_id="sess-A", title="reply", body="I changed the cap.", thread_id=tid)
        assert got["answer_phase"] is False
        w.clock.to_next_hour()
        w.durable.replies = ["no headings at all, 1. why the cap?"]
        tick = await w.loop.tick()
        assert core.ANSWER_PHASE_NOTE not in w.durable.submits[-1]["prompt"] and tick["unparsed"] == 1
        # The unparsed whole reply went nowhere: the round is NOT used, the thread is read again.
        _, turns = await state(w, tid)
        assert core.in_answer_phase(turns) is False
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "1. why the cap?"))]
        tick = await w.loop.tick()
        assert core.ANSWER_PHASE_NOTE not in w.durable.submits[-1]["prompt"] and tick["asked"] == 1
        # Now the round is used: an answer-phase reply that is unparsed is a closing note, as before.
        await w.loop.intake(session_id="sess-A", title="reply", body="Answers.", thread_id=tid)
        w.clock.to_next_hour()
        w.durable.replies = ["again no headings. 1. one more?"]
        tick = await w.loop.tick()
        assert tick["closed"] == 1 and tick["unparsed"] == 0 and tick["pr_comments"] == 0
        assert tick["dropped_question_lines"] == 0   # the whole reply is not this thread's own lines
        thread, turns = await state(w, tid)
        assert thread["status"] == core.STATUS_CLOSED
        assert turns[-1]["meta"]["closing_note"] is True and turns[-1]["meta"]["unparsed"] is True

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_failed_round_does_not_use_the_threads_one_question_round(mode, monkeypatch):
    one_round(monkeypatch)
    # Orion's round-up times out (and then comes back empty): no Orion turn is stored, so the next
    # good round is still the thread's FIRST question round, not an answer phase.
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.durable.replies = [RuntimeError("timeout"), ""]
        for why in ("orion_run_failed:timeout", "orion_run_completed_empty"):
            w.clock.to_next_hour()
            assert (await w.loop.tick())["why"] == why
            thread, turns = await state(w, tid)
            assert thread["status"] == "held" and not any(t["speaker"] == "orion" for t in turns)
            assert core.in_answer_phase(turns) is False
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "1. Why hourly?"))]
        tick = await w.loop.tick()
        assert tick["asked"] == 1 and tick["closed"] == 0 and tick["pr_comments"] == 1
        assert core.ANSWER_PHASE_NOTE not in w.durable.submits[-1]["prompt"]
        assert SPEC.strip() in w.durable.submits[-1]["prompt"]
        thread, turns = await state(w, tid)
        assert thread["status"] == "asked" and not turns[-1]["meta"].get("closing_note")
        # Only now is the round used: a reply is read as answers.
        got = await w.loop.intake(session_id="sess-A", title="reply", body="Juniper's rule.", thread_id=tid)
        assert got["answer_phase"] is True

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_orions_questions_reach_the_session_after_a_later_push_amends_the_thread(mode, monkeypatch):
    one_round(monkeypatch)
    # Delivery is keyed to the thread (its sender sessions and its branch), not to the `gh pr create`
    # event: a second push for the same PR, even from another session, still gets the open questions.
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "1. Why hourly?"))]
        assert (await w.loop.tick())["asked"] == 1
        _, turns = await state(w, tid)
        question = turns[-1]
        second = await send_pr(w, session="sess-B", body="Pushed rev 2.", spec=SPEC + "rev 2\n")
        assert second["thread"]["thread_id"] == tid and second["answer_phase"] is True
        for who in ({"session_id": "sess-B", "branch": ""}, {"session_id": "sess-A", "branch": ""},
                    {"session_id": "", "branch": "feat/a"}):
            [row] = await srl.pending_for(w.pool, **who)
            assert row["turn_id"] == question["turn_id"] and row["body"].endswith("1. Why hourly?")
        # Handed back once to each session; a session that sent a message on the thread since is a reply.
        assert await srl.mark_delivered(w.pool, [question["turn_id"]], session_id="sess-A") == 1
        assert await srl.pending_for(w.pool, session_id="sess-A", branch="feat/a") == []
        # The amended spec is read at the next round, as answers (the round is used).
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "NO QUESTIONS"))]
        tick = await w.loop.tick()
        assert tick["closed"] == 1 and "rev 2" in w.durable.submits[-1]["prompt"]

    run(mode, monkeypatch, scenario)


# --- session thread 455a41af5b44: Orion's round-1 findings (2026-11-18) ---------------------------


@pytest.mark.parametrize("mode", BOTH)
def test_the_prompt_tells_orion_when_a_threads_pull_request_is_merged_or_closed(mode, monkeypatch):
    # Q2: Hub comments only on an OPEN pull request. A thread whose PR merged before the round says so
    # above its fence, so Orion knows its questions reach only the session hook and Hub chat.
    async def scenario(w):
        w.commenter.states = {1: "merged", 2: "open", 3: "closed"}
        ids = []
        for n in (1, 2, 3, 4):
            ids.append((await send_pr(w, pr=n, branch=f"feat/{n}"))["thread"]["thread_id"])
            w.clock.advance(seconds=1)
        w.clock.to_next_hour()
        w.durable.replies = [answer(*[(t, f"1. q{i}?") for i, t in enumerate(ids)])]
        tick = await w.loop.tick()
        prompt = w.durable.submits[-1]["prompt"]
        part = {t: prompt[prompt.index(f"## thread:{t}"):] for t in ids}
        assert core.pr_not_open_note(1, "merged") in part[ids[0]].split("<<<SESSION_DATA")[0]
        assert core.pr_not_open_note(3, "closed") in part[ids[2]].split("<<<SESSION_DATA")[0]
        assert "[Hub] Pull request #2" not in prompt and "[Hub] Pull request #4" not in prompt   # open / unknown
        assert set(w.commenter.state_reads) == {1, 2, 3, 4} and tick["asked"] == 4, tick

    run(mode, monkeypatch, scenario)


def test_no_pr_state_lookup_when_pr_comments_are_off(monkeypatch):
    async def scenario(w):
        w.loop = w.make_loop(pr_comments=False)
        w.commenter.states = {1: "merged"}
        await send_pr(w, pr=1)
        w.clock.to_next_hour()
        await w.loop.tick()
        assert w.commenter.state_reads == [] and "[Hub] Pull request" not in w.durable.submits[-1]["prompt"]

    run("fake", monkeypatch, scenario)


@pytest.mark.parametrize("status,pull,state", [
    (200, {"state": "open"}, "open"),
    (200, {"state": "closed", "merged": True}, "merged"),
    (200, {"state": "closed", "merged_at": "2026-11-18T00:00:00Z"}, "merged"),
    (200, {"state": "closed", "merged": False, "merged_at": None}, "closed"),
    (404, {}, None),
    (200, {"state": "weird"}, None),
])
def test_pr_state_reads_githubs_pull_request(status, pull, state):
    assert srl.GitHubCommenter.state_of(status, pull) == state


def test_pr_state_never_raises_and_needs_a_token(monkeypatch):
    import httpx

    def handler(request):
        raise httpx.ConnectError("down")

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))

    async def go():
        assert await srl.GitHubCommenter("o/r", token_provider=lambda: "tok").pr_state(5) is None
        assert await srl.GitHubCommenter("o/r", token_provider=lambda: "").pr_state(5) is None

    asyncio.run(go())


@pytest.mark.parametrize("mode", BOTH)
def test_a_fresh_session_message_restarts_the_backstop_clock(mode, monkeypatch):
    # Q3: the 14-day backstop is read from the NEWEST unread message of the round. A thread whose first
    # message is old but whose session wrote again today is not struck by the body's heat; a new message
    # also zeroes the strike count.
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        await age_messages(w, tid, core.BODY_REFUSAL_MAX_AGE_SEC // 86400 + 1)
        await w.loop.intake(session_id="sess-A", title="more", body="Still here, still working on it.", thread_id=tid)
        w.clock.to_next_hour()
        rid = (await w.loop.tick())["started"]
        w.durable.runs[rid] = {"status": "failed", "error": "workflow_deadline"}
        tick = await w.loop.tick()
        thread, turns = await state(w, tid)
        assert tick["strike"] is False and thread["roundup_failures"] == 0 and thread["status"] == "held"
        assert turns[-1]["meta"].get("body_refusal") is True
        # Once every unread message is old, the body's refusals count again.
        await age_messages(w, tid, core.BODY_REFUSAL_MAX_AGE_SEC // 86400 + 1)
        w.clock.to_next_hour()
        rid = (await w.loop.tick())["started"]
        w.durable.runs[rid] = {"status": "failed", "error": "workflow_deadline"}
        await w.loop.tick()
        thread, _ = await state(w, tid)
        assert thread["roundup_failures"] == 1
        # A new message zeroes the streak.
        got = await w.loop.intake(session_id="sess-A", title="again", body="New detail.", thread_id=tid)
        assert got["thread"]["roundup_failures"] == 0

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_mixed_parse_stores_no_other_threads_text_on_the_unparsed_thread(mode, monkeypatch):
    # Q4: two threads cut cleanly, the third has no heading. Only the third is requeued, and Orion's whole
    # reply (with the other threads' questions and the session text quoted in them) is NOT stored on it:
    # not in its turns, not in a later prompt, not handed to a session.
    async def scenario(w):
        a = (await send_pr(w, pr=1, branch="feat/a", spec="SPEC-A secret words"))["thread"]["thread_id"]
        b = (await send_pr(w, pr=2, branch="feat/b", session="sess-B", spec="SPEC-B"))["thread"]["thread_id"]
        c = (await send_pr(w, pr=3, branch="feat/c", session="sess-C", spec="SPEC-C"))["thread"]["thread_id"]
        w.clock.to_next_hour()
        reply = answer((a, "1. About 'SPEC-A secret words': why?"), (b, "1. Why B?")) + "\n\nAnd for C: why C?"
        w.durable.replies = [reply]
        # The trailing text sits under b's heading, so make c's section really missing: c gets no heading.
        tick = await w.loop.tick()
        assert tick["asked"] == 2 and tick["unparsed"] == 1
        thread, turns = await state(w, c)
        assert thread["status"] == "held" and thread["roundup_failures"] == 1
        assert not [t for t in turns if t["speaker"] == "orion"]
        assert "SPEC-A secret words" not in str(turns) and "Why B" not in str(turns)
        assert turns[-1]["meta"]["reply_not_stored"] is True
        assert await srl.pending_for(w.pool, session_id="sess-C", branch="feat/c") == []
        # Next hour c is read again, and nothing of a's text is in c's section.
        w.clock.to_next_hour()
        w.durable.replies = [answer((c, "1. Why C?"))]
        tick = await w.loop.tick()
        prompt = w.durable.submits[-1]["prompt"]
        assert w.durable.submits[-1]["thread_ids"] == [c] and "SPEC-A secret words" not in prompt
        assert tick["asked"] == 1

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_an_unparsed_answer_phase_thread_in_a_shared_round_is_requeued_not_closed(mode, monkeypatch):
    one_round(monkeypatch)
    # Q4: before, an answer-phase thread with no section stored the WHOLE reply as its closing note, and
    # a later round showed that note (other threads' text) to Orion as this thread's history.
    async def scenario(w):
        a = (await send_pr(w, pr=1, branch="feat/a"))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.durable.replies = [answer((a, "1. Why?"))]
        await w.loop.tick()
        await w.loop.intake(session_id="sess-A", title="reply", body="Because.", thread_id=a)
        b = (await send_pr(w, pr=2, branch="feat/b", session="sess-B", spec="SPEC-B private"))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.durable.replies = [answer((b, "1. About SPEC-B private?"))]   # no section for a
        tick = await w.loop.tick()
        assert tick["asked"] == 1 and tick["unparsed"] == 1 and tick["closed"] == 0
        thread, turns = await state(w, a)
        assert thread["status"] == "held" and "SPEC-B private" not in str(turns)
        w.clock.to_next_hour()
        w.durable.replies = [answer((a, "NO QUESTIONS"))]
        tick = await w.loop.tick()
        assert tick["closed"] == 1 and "SPEC-B private" not in w.durable.submits[-1]["prompt"]

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_questions_stay_pending_for_a_later_session_until_one_replies(mode, monkeypatch):
    # Q5: a session that pulled Orion's questions and exited without replying must not lose them for
    # every later session on the branch. Each session is shown them once; a reply ends it.
    async def scenario(w):
        tid = (await send_pr(w, branch="feat/a"))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "1. Why hourly?"))]
        await w.loop.tick()
        [row] = await srl.pending_for(w.pool, session_id="sess-throwaway", branch="feat/a")
        assert row["delivered_at"] is None
        assert await srl.mark_delivered(w.pool, [row["turn_id"]], session_id="sess-throwaway") == 1
        # The same session is not shown them again (its next prompt, or its waiting hook).
        assert await srl.pending_for(w.pool, session_id="sess-throwaway", branch="feat/a") == []
        assert await srl.mark_delivered(w.pool, [row["turn_id"]], session_id="sess-throwaway") == 0
        # It exits without replying. A later session on the branch still gets them, once.
        [again] = await srl.pending_for(w.pool, session_id="sess-later", branch="feat/a")
        assert again["turn_id"] == row["turn_id"] and again["delivered_at"] is not None
        assert await srl.mark_delivered(w.pool, [row["turn_id"]], session_id="sess-later") == 1
        assert await srl.pending_for(w.pool, session_id="sess-later", branch="feat/a") == []
        # A caller with no session id (an older client) claims nothing already handed back.
        assert await srl.pending_for(w.pool, session_id="", branch="feat/a") == []
        assert await srl.mark_delivered(w.pool, [row["turn_id"]]) == 0
        # A session replies: no later session is handed the questions again.
        await w.loop.intake(session_id="sess-later", title="reply", body="Juniper's rule.", thread_id=tid)
        assert await srl.pending_for(w.pool, session_id="sess-third", branch="feat/a") == []
        assert await srl.mark_delivered(w.pool, [row["turn_id"]], session_id="sess-third") == 0

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_no_questions_is_handed_back_once_in_total(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w, branch="feat/a"))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "NO QUESTIONS"))]
        await w.loop.tick()
        [row] = await srl.pending_for(w.pool, session_id="s1", branch="feat/a")
        assert await srl.mark_delivered(w.pool, [row["turn_id"]], session_id="s1") == 1
        assert await srl.pending_for(w.pool, session_id="s2", branch="feat/a") == []

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_prompt_too_big_for_the_lane_is_hubs_sizing_not_a_strike(mode, monkeypatch):
    # Q6: the pool refusing the prompt as bigger than the lane (min_ctx_exceeds_class) is Hub's sizing.
    # No strike; Hub halves its prompt budget and the next round is built to it. At the floor it counts.
    async def scenario(w):
        tid = (await send_pr(w, spec="s" * 30000))["thread"]["thread_id"]
        w.durable.replies = [RuntimeError("gpu_pool_unavailable:min_ctx_exceeds_class:65536")]
        w.clock.to_next_hour()
        tick = await w.loop.tick()
        assert tick["strike"] is False and w.loop.budget_chars == 20000
        thread, turns = await state(w, tid)
        assert thread["roundup_failures"] == 0 and thread["status"] == "held"
        assert "Hub's prompt was too big" in turns[-1]["body"] and "20000 characters" in turns[-1]["body"]
        w.durable.replies = [answer((tid, "1. ok?"))]
        w.clock.to_next_hour()
        assert (await w.loop.tick())["asked"] == 1
        assert len(w.durable.submits[-1]["prompt"]) <= 20000
        assert w.loop.status()["budget_chars"] == 20000

    run(mode, monkeypatch, scenario, prompt_max_chars=40000)


def test_the_prompt_never_exceeds_the_budget_however_many_threads_wait():
    # Q6: a total ceiling is enforced before submit: 50 threads at their caps still make one prompt
    # within the budget, the oldest first, the rest held.
    def thread(i):
        return ({"thread_id": f"t{i:011d}", "title": "x" * 300, "session_id": "s", "branch": "b", "pr_number": i + 1,
                 "pr_url": "u", "pr_state": "merged"},
                [{"seq": j, "speaker": "session", "body": "m" * core.BODY_MAX_CHARS,
                  "meta": {"spec": [{"path": "p", "text": "s" * core.SPEC_MAX_CHARS}]}}
                 for j in range(core.MAX_UNREAD_TURNS_PER_THREAD)], [])

    for budget in (srl.MIN_PROMPT_CHARS, 20000, 100000):
        cands = [thread(i) for i in range(core.MAX_HELD_THREADS)]
        sel = core.select_for_prompt(cands, budget_chars=budget, nonce="n")
        assert sel.sections and len(core.roundup_prompt(sel.sections, nonce="n")) <= budget


@pytest.mark.parametrize("mode", BOTH)
def test_questions_stop_going_to_new_sessions_once_orion_closed_the_thread(mode, monkeypatch):
    one_round(monkeypatch)
    # Review finding: a reply that arrives WHILE Orion reads sits before the question turn. The next round
    # reads it as answers and writes a closing note: the questions must not go out again after that.
    async def scenario(w):
        tid = (await send_pr(w, branch="feat/a"))["thread"]["thread_id"]
        w.clock.to_next_hour()
        rid = (await w.loop.tick())["started"]
        await w.loop.intake(session_id="sess-A", title="more", body="Answers ahead of time.", thread_id=tid)
        w.durable.finish(rid, answer((tid, "1. Why hourly?")))
        assert (await w.loop.tick())["asked"] == 1
        [row] = await srl.pending_for(w.pool, session_id="sess-A", branch="feat/a")
        assert await srl.mark_delivered(w.pool, [row["turn_id"]], session_id="sess-A") == 1
        assert [r["turn_id"] for r in await srl.pending_for(w.pool, session_id="sess-B", branch="feat/a")] == [row["turn_id"]]
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "NO QUESTIONS"))]
        assert (await w.loop.tick())["closed"] == 1
        rows = await srl.pending_for(w.pool, session_id="sess-B", branch="feat/a")
        assert row["turn_id"] not in [r["turn_id"] for r in rows]
        assert await srl.mark_delivered(w.pool, [row["turn_id"]], session_id="sess-B") == 0

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_questions_delivered_before_per_session_delivery_are_not_handed_out_again(mode, monkeypatch):
    # Review finding: a turn claimed under the old rule (no `delivered_to`) stays delivered after deploy,
    # and a question turn older than REDELIVERY_MAX_AGE_SEC is not handed out again either.
    async def scenario(w):
        tid = (await send_pr(w, branch="feat/a"))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "1. Why hourly?"))]
        await w.loop.tick()
        [row] = await srl.pending_for(w.pool, session_id="sess-A", branch="feat/a")
        assert await srl.mark_delivered(w.pool, [row["turn_id"]]) == 1   # an old client: no session id
        assert await srl.pending_for(w.pool, session_id="sess-B", branch="feat/a") == []
        # Per-session claim, then the turn ages past the limit: no later session gets it.
        tid2 = (await send_pr(w, pr=2, branch="feat/b"))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid2, "1. Why B?"))]
        await w.loop.tick()
        [row2] = await srl.pending_for(w.pool, session_id="sess-A", branch="feat/b")
        assert await srl.mark_delivered(w.pool, [row2["turn_id"]], session_id="sess-A") == 1
        assert len(await srl.pending_for(w.pool, session_id="sess-C", branch="feat/b")) == 1
        old = datetime.now(timezone.utc) - timedelta(seconds=srl.REDELIVERY_MAX_AGE_SEC + 3600)
        if w.mode == "fake":
            next(u for u in w.store.turns if u["turn_id"] == row2["turn_id"])["created_at"] = old
        else:
            await w.pool.execute("UPDATE orion_session_turn SET created_at = $2 WHERE turn_id = $1", row2["turn_id"], old)
        assert await srl.pending_for(w.pool, session_id="sess-C", branch="feat/b") == []

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_two_hooks_of_one_session_claim_a_turn_once(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w, branch="feat/a"))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "1. Why hourly?"))]
        await w.loop.tick()
        [row] = await srl.pending_for(w.pool, session_id="sess-A", branch="feat/a")
        got = await asyncio.gather(*(srl.mark_delivered(w.pool, [row["turn_id"]], session_id="sess-A") for _ in range(4)))
        assert sum(got) == 1

    run(mode, monkeypatch, scenario)


def test_the_budget_cut_follows_the_lanes_window_and_comes_back_a_day_later(monkeypatch):
    async def scenario(w):
        assert core.shrunk_budget(100000, "orion_run_failed:gpu_pool_unavailable:min_ctx_exceeds_class:16384",
                                  floor=srl.MIN_PROMPT_CHARS) == 32768
        assert core.shrunk_budget(100000, "orion_run_failed:min_ctx_exceeds_class", floor=srl.MIN_PROMPT_CHARS) == 50000
        assert core.shrunk_budget(10000, "x:min_ctx_exceeds_class:1000", floor=srl.MIN_PROMPT_CHARS) == srl.MIN_PROMPT_CHARS
        await send_pr(w)
        w.durable.replies = [RuntimeError("gpu_pool_unavailable:min_ctx_exceeds_class:16384")]
        w.clock.to_next_hour()
        assert (await w.loop.tick())["strike"] is False and w.loop.budget_chars == 32768
        w.clock.advance(seconds=srl.BUDGET_RESTORE_SEC + 1)
        await w.loop.tick()
        assert w.loop.budget_chars == 100000

    run("fake", monkeypatch, scenario)


# --- parallel rounds (HUB_SESSION_ROUNDUP_MAX_CONCURRENT, 2026-12-01) ------------------------------------


async def _send_many(w, n, *, spec_chars=5000):
    """n threads, oldest first, each too big to share a 9300-char prompt: one thread per round."""
    ids = []
    for i in range(n):
        ids.append((await send_pr(w, pr=700 + i, session=f"sess-{i}", branch=f"feat/p{i}",
                                  spec="s" * spec_chars))["thread"]["thread_id"])
        w.clock.advance(seconds=1)
    return ids


@pytest.mark.parametrize("mode", BOTH)
def test_parallel_rounds_take_disjoint_threads_and_respect_the_cap(mode, monkeypatch):
    async def scenario(w):
        ids = await _send_many(w, 4)
        w.clock.to_next_hour()
        tick = await w.loop.tick()
        bucket = core.bucket_start(w.clock.now, 3600).strftime("%Y%m%dT%H%M")
        # Three rounds at once (the cap), one thread each, oldest first; the fourth thread waits.
        assert tick["started_rounds"] == [f"session-roundup-{bucket}", f"session-roundup-{bucket}-r2",
                                          f"session-roundup-{bucket}-r3"]
        assert [s["thread_ids"] for s in w.durable.submits] == [[ids[0]], [ids[1]], [ids[2]]]
        assert tick["in_flight"] == 3
        statuses = [(await state(w, t))[0] for t in ids]
        assert [t["status"] for t in statuses] == ["reading", "reading", "reading", "held"]
        assert len({t["last_roundup_id"] for t in statuses[:3]}) == 3
        # At the cap: the next tick polls all three and starts nothing.
        tick = await w.loop.tick()
        assert len(tick["rounds"]) == 3 and "started_rounds" not in tick and len(w.durable.submits) == 3
        # A thread in a round in flight is never selected again, even with a new message and a new bucket.
        await w.loop.intake(session_id="sess-0", title="more", body="One more thing.", thread_id=ids[0])
        w.clock.to_next_hour()
        tick = await w.loop.tick()
        assert "started_rounds" not in tick and len(w.durable.submits) == 3
        # One round ends: a seat frees and the waiting thread gets its own round in the same tick.
        w.durable.finish(tick["rounds"][1]["waiting"], answer((ids[1], "1. Why?")))
        tick = await w.loop.tick()
        assert tick["in_flight"] == 3 and len(tick["started_rounds"]) == 1
        assert w.durable.submits[-1]["thread_ids"] == [ids[3]]
        assert (await state(w, ids[1]))[0]["status"] == "asked"
        assert all(ids[0] not in s["thread_ids"] for s in w.durable.submits[1:])

    run(mode, monkeypatch, scenario, prompt_max_chars=9300)


@pytest.mark.parametrize("mode", BOTH)
def test_max_concurrent_one_keeps_rounds_serial(mode, monkeypatch):
    async def scenario(w):
        ids = await _send_many(w, 2)
        w.clock.to_next_hour()
        tick = await w.loop.tick()
        assert tick["started_rounds"] == [tick["started"]] and len(w.durable.submits) == 1
        assert tick["left_held"] == [ids[1]]
        tick = await w.loop.tick()
        assert tick["for"] == "orion_run:running" and len(w.durable.submits) == 1
        assert w.loop.status()["max_concurrent"] == 1

    run(mode, monkeypatch, scenario, prompt_max_chars=9300, max_concurrent=1)


@pytest.mark.parametrize("mode", BOTH)
def test_restart_resubmits_each_round_in_flight_under_its_own_id(mode, monkeypatch):
    async def scenario(w):
        ids = await _send_many(w, 2)
        w.clock.to_next_hour()
        tick = await w.loop.tick()
        rid1, rid2 = tick["started_rounds"]
        first = {s["run_id"]: s for s in w.durable.submits}
        # Hub restarts. Round 2 was marked but its submit never reached durable-runs (a crash in between).
        del w.durable.runs[rid2]
        w.loop = w.make_loop()
        tick = await w.loop.tick()
        assert "started_rounds" not in tick and tick["in_flight"] == 2
        # Same ids, same threads, same deadline; no third run, no thread in two rounds.
        assert w.durable.new_runs == [rid1, rid2]
        resub = w.durable.submits[-1]
        assert resub["run_id"] == rid2 and resub["thread_ids"] == first[rid2]["thread_ids"] == [ids[1]]
        assert resub["deadline_at"] == first[rid2]["deadline_at"]
        # Again: both runs exist now, so nothing is submitted at all.
        n = len(w.durable.submits)
        w.loop = w.make_loop()
        await w.loop.tick()
        assert len(w.durable.submits) == n and w.durable.new_runs == [rid1, rid2]

    run(mode, monkeypatch, scenario, prompt_max_chars=9300)


@pytest.mark.parametrize("mode", BOTH)
def test_one_failed_round_does_not_block_the_other(mode, monkeypatch):
    async def scenario(w):
        ids = await _send_many(w, 3)
        w.clock.to_next_hour()
        rid1, rid2, rid3 = (await w.loop.tick())["started_rounds"]
        # Round 1 fails, round 2 completes, round 3's read raises: each is handled on its own.
        w.durable.runs[rid1] = {"status": "failed", "error": "boom"}
        w.durable.finish(rid2, answer((ids[1], "1. Why?")))
        real_get = w.durable.get_run

        async def flaky(run_id):
            if run_id == rid3:
                raise RuntimeError("read failed")
            return await real_get(run_id)

        w.durable.get_run = flaky
        tick = await w.loop.tick()
        by_round = {r.get("failed") or r.get("applied") or r.get("waiting"): r for r in tick["rounds"]}
        assert by_round[rid1]["why"] == "orion_run_failed:boom" and by_round[rid2]["asked"] == 1
        assert by_round[rid3]["for"].startswith("durable_runs:")
        t1, t2, t3 = [(await state(w, t))[0] for t in ids]
        assert (t1["status"], t1["roundup_failures"]) == ("held", 1)
        assert t2["status"] == "asked" and t3["status"] == "reading"
        # The failed thread is read at most once a bucket: no new round for it until the next one.
        assert "started_rounds" not in tick
        w.durable.get_run = real_get
        w.clock.to_next_hour()
        tick = await w.loop.tick()
        assert [s["thread_ids"] for s in w.durable.submits[3:]] == [[ids[0]]]

    run(mode, monkeypatch, scenario, prompt_max_chars=9300)


@pytest.mark.parametrize("mode", BOTH)
def test_a_failed_round_keeps_its_threads_place_in_line(mode, monkeypatch):
    """Orion, PR #4268 r1 Q4: the fairness bound (one round per OLDER thread) holds only if a round that dies does
    not re-stamp its threads. The line is ordered by the oldest unread session message; a failed round only
    clears that message's round id (its created_at stays) and adds a Hub line, which is never a candidate. So
    the failed thread goes first again in the next bucket, ahead of a thread that arrived while it was read."""
    async def scenario(w):
        (old,) = await _send_many(w, 1)
        w.clock.to_next_hour()
        (rid,) = (await w.loop.tick())["started_rounds"]
        w.clock.advance(seconds=60)
        (young,) = [(await send_pr(w, pr=799, session="sess-y", branch="feat/young", spec="s" * 5000))["thread"]
                    ["thread_id"]]
        msg = lambda turns: next(t for t in turns if t["speaker"] == "session")   # noqa: E731
        stamped = msg((await state(w, old))[1])["created_at"]
        # The failure lands later than young's message, so a re-stamp would put old BEHIND young (no tie).
        w.clock.advance(seconds=60)
        w.durable.runs[rid] = {"status": "failed", "error": "boom"}
        await w.loop.tick()
        thread, turns = await state(w, old)
        assert thread["status"] == "held" and msg(turns)["roundup_id"] is None
        # The line's key (the oldest unread session message's time) is untouched, and still ahead of young's.
        # Both modes: Postgres stamps messages with its own clock, the fake store with the test clock.
        assert msg(turns)["created_at"] == stamped < msg((await state(w, young))[1])["created_at"]
        if mode == "fake":
            # Only where message times and the loop's clock agree: on Postgres the test clock runs ahead of the
            # database's, so young is already due in the failing tick and starts its own round there.
            w.clock.to_next_hour()
            tick = await w.loop.tick()
            assert w.durable.submits[-1]["thread_ids"] == [old] and tick["left_held"] == [young]

    run(mode, monkeypatch, scenario, prompt_max_chars=9300, max_concurrent=1)


@pytest.mark.parametrize("mode", BOTH)
def test_two_sizing_refusals_in_flight_cut_the_budget_once(mode, monkeypatch):
    async def scenario(w):
        await _send_many(w, 2, spec_chars=25000)
        w.clock.to_next_hour()
        rid1, rid2 = (await w.loop.tick())["started_rounds"]
        for rid in (rid1, rid2):
            w.durable.runs[rid] = {"status": "failed", "error": "gpu_pool_unavailable:min_ctx_exceeds_class"}
        tick = await w.loop.tick()
        # Both rounds were built to 40000 chars: the first refusal halves it, the second does not halve it again.
        assert [r["strike"] for r in tick["rounds"]] == [False, False]
        assert w.loop.budget_chars == 20000

    run(mode, monkeypatch, scenario, prompt_max_chars=40000)


def test_roundup_run_ids_per_slot_parse_back_to_their_bucket():
    from orion.schemas.session_roundup_run import session_roundup_bucket, session_roundup_run_id

    b = datetime(2026, 12, 1, 17, 15, tzinfo=timezone.utc)
    assert session_roundup_run_id(b) == "session-roundup-20261201T1715"
    assert session_roundup_run_id(b, 2) == "session-roundup-20261201T1715-r2"
    assert session_roundup_run_id(b, 12) == "session-roundup-20261201T1715-r12"
    for slot in (1, 2, 3, 12):
        assert session_roundup_bucket(session_roundup_run_id(b, slot)) == b
    for bad in ("", "session-roundup-x", "session-roundup-20261201T1715-r1", "session-roundup-20261201T1715-2",
                "consult-20261201T1715"):
        assert session_roundup_bucket(bad) is None
    with pytest.raises(ValueError):
        session_roundup_run_id(b, 0)


def test_a_round_id_kept_only_on_turns_or_only_in_durable_runs_is_never_reused(monkeypatch):
    async def scenario(w):
        bucket = None
        ids = await _send_many(w, 2)
        w.clock.to_next_hour()
        from orion.schemas.session_roundup_run import session_roundup_run_id

        bucket = core.bucket_start(w.clock.now, 3600)
        # Slot 1's id survives only on a turn (its thread moved on); slot 2's only as a run in durable-runs.
        w.store._add_turn(ids[0], "hub", "old round line", roundup_id=session_roundup_run_id(bucket, 1))
        w.durable.runs[session_roundup_run_id(bucket, 2)] = {"status": "completed",
                                                           "harness_steps": {"turn": {"text": "old reply"}}}
        tick = await w.loop.tick()
        assert tick["started_rounds"] == [session_roundup_run_id(bucket, 3), session_roundup_run_id(bucket, 4)]
        assert [s["thread_ids"] for s in w.durable.submits] == [[ids[0]], [ids[1]]]

    run("fake", monkeypatch, scenario, prompt_max_chars=9300)


def test_durable_runs_down_starts_no_round(monkeypatch):
    async def scenario(w):
        ids = await _send_many(w, 1)
        w.clock.to_next_hour()
        w.durable.down = True
        tick = await w.loop.tick()
        assert tick["for"] == "durable_runs:id_check" and "started_rounds" not in tick
        assert w.durable.submits == [] and (await state(w, ids[0]))[0]["status"] == "held"
        assert tick["left_held"] == ids
        w.durable.down = False
        assert (await w.loop.tick())["started_rounds"]

    run("fake", monkeypatch, scenario)

# --- cut-short work is carried, never thrown away; time line; current diff; recon (2026-12-01) -----------


CUT = "[Cut short - not a finished answer.]\n- found: the budget math in core.py:545 is off by one"


@pytest.mark.parametrize("mode", BOTH)
def test_a_cut_short_round_is_no_strike_and_the_next_round_continues_from_it(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.durable.replies = [{"status": "completed", "harness_steps": {
            "turn": {"text": CUT, "cut_short": "fcc_timeout", "debug": {"harness_grounding_status": "fcc_timeout"}}}}]
        w.clock.to_next_hour()
        tick = await w.loop.tick()
        rid1 = tick["failed"]
        assert tick["why"] == "orion_turn_cut_short" and tick["strike"] is False
        thread, turns = await state(w, tid)
        assert thread["status"] == "held" and thread["roundup_failures"] == 0
        hub = turns[-1]
        assert hub["speaker"] == "hub" and hub["meta"]["carry_run_id"] == rid1 and "continues from it" in hub["body"]
        assert not any(t["speaker"] == "orion" for t in turns)   # never stored, never posted
        assert w.commenter.posts == []   # cut-short text never reaches GitHub
        # The next round starts from the cut round's work (read back from its durable run).
        w.durable.replies = [answer((tid, "1. Is the off-by-one in core.py:545 covered by a test?"))]
        w.clock.to_next_hour()
        tick = await w.loop.tick()
        sub = w.durable.submits[-1]
        assert sub["run_id"] != rid1 and core.CARRY_NOTE in sub["prompt"] and "off by one" in sub["prompt"]
        assert sub["prompt"].index(core.CARRY_NOTE) < sub["prompt"].index(f"## thread:{tid}")
        assert tick["asked"] == 1
        _, turns = await state(w, tid)
        orion = [t for t in turns if t["speaker"] == "orion"][-1]
        assert orion["meta"]["resumed_from"] == rid1
        # Once answered, nothing is carried any more.
        assert core.carry_pointers(turns, [tid], w.clock.now) == {}
    run(mode, monkeypatch, scenario)


def _cut_then_next_round_with_covers(w, monkeypatch, covers_len, cut=CUT):
    """A cut-short round, then the next round with a covers line of ``covers_len`` chars. Returns the thread id and
    the thread budget select_for_prompt was given in the second round."""
    budgets = []
    real_select = core.select_for_prompt
    real_line = core.carry_covers_line

    def spy(cands, *, budget_chars, nonce):
        budgets.append(budget_chars)
        return real_select(cands, budget_chars=budget_chars, nonce=nonce)

    monkeypatch.setattr(core, "select_for_prompt", spy)
    monkeypatch.setattr(core, "carry_covers_line",
                        lambda covers: ("[Hub] " + "c" * covers_len + "\n") if real_line(covers) else "")

    async def go():
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.durable.replies = [{"status": "completed", "harness_steps": {
            "turn": {"text": cut, "cut_short": "fcc_timeout", "debug": {"harness_grounding_status": "fcc_timeout"}}}}]
        w.clock.to_next_hour()
        await w.loop.tick()
        budgets.clear()
        w.durable.replies = [answer((tid, "1. Is it tested?"))]
        w.clock.to_next_hour()
        await w.loop.tick()
        return tid, budgets[-1]
    return go()


@pytest.mark.parametrize("mode", BOTH)
def test_a_long_covers_line_shrinks_neither_the_notes_nor_the_thread_floor(mode, monkeypatch):
    # Orion, #4254 r1 Q6: the covers line's room comes out of the carry's room, so a long line cannot push the
    # carried notes out of a normal-sized prompt, nor take the threads below MIN_PROMPT_CHARS.
    async def scenario(w):
        w.loop.budget_chars = 20000
        # Notes far longer than the carry cap, so they fill whatever room the carry has.
        long_cut = CUT + "\n" + "\n".join(f"- note {i}: " + "n" * 60 for i in range(400))
        tid, thread_budget = await _cut_then_next_round_with_covers(w, monkeypatch, 3000, cut=long_cut)
        prompt = w.durable.submits[-1]["prompt"]
        assert "c" * 3000 in prompt and "off by one" in prompt   # the line and the notes are both there
        assert thread_budget >= srl.MIN_PROMPT_CHARS
        assert f"## thread:{tid}" in prompt
    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_carried_notes_with_no_room_are_dropped_with_a_warning_not_silently(mode, monkeypatch, caplog):
    # Orion, #4254 r1 Q6: with no room left the whole carry block is empty. The threads keep their floor, and the
    # loss is a WARNING with the count of notes dropped.
    caplog.set_level("WARNING", logger=srl.logger.name)

    async def scenario(w):
        w.loop.budget_chars = srl.MIN_PROMPT_CHARS + 2000
        _, thread_budget = await _cut_then_next_round_with_covers(w, monkeypatch, 5000)
        prompt = w.durable.submits[-1]["prompt"]
        assert core.CARRY_NOTE not in prompt and "off by one" not in prompt
        assert thread_budget == w.loop.budget_chars
        assert "session_roundup_carry_dropped" in caplog.text and "notes=1" in caplog.text
    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_carry_whose_run_is_gone_is_logged_and_counted_on_recon(mode, monkeypatch):
    # Orion review of #4141 (Q3): a live pointer to a run that can no longer be read starts from zero, but never
    # silently: a WARNING line, and the recon summary counts it and raises its alert.
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.durable.replies = [{"status": "completed", "harness_steps": {
            "turn": {"text": CUT, "cut_short": "fcc_timeout", "debug": {"harness_grounding_status": "fcc_timeout"}}}}]
        w.clock.to_next_hour()
        rid1 = (await w.loop.tick())["failed"]
        w.durable.runs.pop(rid1)   # the run record is gone; the thread's pointer still reads live
        w.durable.replies = [answer((tid, "1. Is it tested?"))]
        w.clock.to_next_hour()
        await w.loop.tick()
        assert core.CARRY_NOTE not in w.durable.submits[-1]["prompt"]
        [u] = w.loop.carry_unreadable
        assert u["from"] == rid1 and u["threads"] == [tid] and u["err"] == "not_found"
        await w.loop._carried(w.pool, "session-roundup-again", [tid])   # the same lost run again: counted once
        assert len(w.loop.carry_unreadable) == 1
        w.loop._recon_at = None
        w.clock.to_next_hour()
        await w.loop.tick()
        recon = w.loop.status()["recon"]
        assert recon["counts"]["carry_unreadable"] == 1 and recon["alert"] is True
    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_carried_round_logs_what_the_carry_took_from_the_prompt_budget(mode, monkeypatch, caplog):
    # Orion's review of #4194 (Q2): carried text comes out of the round's budget before threads are selected, so
    # every round that carries says how much it took and how many threads still fit.
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.durable.replies = [{"status": "completed", "harness_steps": {
            "turn": {"text": CUT, "cut_short": "fcc_timeout", "debug": {"harness_grounding_status": "fcc_timeout"}}}}]
        w.clock.to_next_hour()
        await w.loop.tick()
        with caplog.at_level("INFO", logger="orion-hub.session_threads"):
            w.durable.replies = [answer((tid, "1. Is it tested?"))]
            w.clock.to_next_hour()
            await w.loop.tick()
        [line] = [r.getMessage() for r in caplog.records if "session_roundup_carry_budget" in r.getMessage()]
        assert "taken=1 left_held=0" in line
        carry = int(line.split("carry_chars=")[1].split()[0])
        assert carry > 0 and f"threads_budget={w.loop.budget_chars - carry} " in line
    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_the_prompt_tells_orion_roughly_how_much_working_time_it_has(mode, monkeypatch):
    async def scenario(w):
        await send_pr(w)
        w.clock.to_next_hour()
        await w.loop.tick()
        # 7200 - 30 grace - 360 warm-up - 330 finalize reserve = 6480 s.
        assert w.loop.work_minutes() == 108
        assert "you have about 108 minutes of working time" in w.durable.submits[-1]["prompt"]
    run(mode, monkeypatch, scenario)


def test_the_shipped_review_limits_fit_each_other():
    """The default attempt is a brief durable-runs accepts, and three attempts fit in the run deadline."""
    from app.settings import Settings
    from orion.schemas.session_roundup_run import SessionRoundupBriefV1

    attempt = Settings.model_fields["HUB_SESSION_ROUNDUP_ORION_TIMEOUT_SEC"].default
    deadline = Settings.model_fields["HUB_SESSION_ROUNDUP_RUN_DEADLINE_SEC"].default
    brief = SessionRoundupBriefV1(roundup="session_roundup.orion_turn", roundup_id="r", thread_ids=["t"],
                                  prompt="p", session_id="s", timeout_sec=attempt)
    assert brief.timeout_sec == 7200.0
    assert 3 * attempt < deadline


class FakeDiffReader:
    """GitHubPrReader's read calls for the round's diff refresh."""

    def __init__(self, head, diff):
        self.head, self.diff_text, self.calls = head, diff, []

    def ready(self):
        return None

    def client(self):
        reader = self

        class _C:
            async def __aenter__(self):
                return reader

            async def __aexit__(self, *a):
                return False
        return _C()

    async def head_sha(self, client, number):
        self.calls.append(("head", number))
        return self.head

    async def files(self, client, number):
        self.calls.append(("files", number))
        return [{"path": "app/x.py", "additions": 2, "deletions": 1}]

    async def diff(self, client, number):
        self.calls.append(("diff", number))
        return self.diff_text

    async def file_text(self, client, path, ref):
        self.calls.append(("file", path, ref))
        return getattr(self, "files_text", {}).get(path)


OLD_DIFF = "gh pr diff 3456 at head aaaaaaaaaaaa (design spec files are attached separately)\n\ndiff --git a/app/x.py b/app/x.py\n+old line\n"
NEW_RAW = "diff --git a/app/x.py b/app/x.py\n--- a/app/x.py\n+++ b/app/x.py\n+new line after the fix\n"


@pytest.mark.parametrize("mode", BOTH)
def test_the_round_shows_the_pr_diff_at_its_current_head(mode, monkeypatch):
    async def scenario(w):
        reader = FakeDiffReader("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", NEW_RAW)
        w.loop = w.make_loop(diff_reader=reader)
        tid = (await send_pr(w, spec=None))["thread"]["thread_id"]
        await w.loop.intake(session_id="sess-A", title="feat: thing 3456", body="diff attached", thread_id=tid,
                            pr_number=3456, branch="feat/a", spec=[{"path": "1 file(s)", "text": OLD_DIFF, "kind": "diff"}])
        w.clock.to_next_hour()
        await w.loop.tick()
        prompt = w.durable.submits[-1]["prompt"]
        assert "new line after the fix" in prompt and "+old line" not in prompt
        assert "current head bbbbbbbbbbbb" in prompt and "at head bbbbbbbbbbbb" in prompt
        _, turns = await state(w, tid)   # the stored attachment is untouched
        assert any(OLD_DIFF.strip() in str(s.get("text")) for t in turns for s in (t.get("meta") or {}).get("spec") or [])
    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_diff_already_at_the_head_is_not_fetched_again(mode, monkeypatch):
    async def scenario(w):
        reader = FakeDiffReader("aaaaaaaaaaaa0000000000000000000000000000", NEW_RAW)
        w.loop = w.make_loop(diff_reader=reader)
        tid = (await send_pr(w, spec=None))["thread"]["thread_id"]
        await w.loop.intake(session_id="sess-A", title="feat: thing 3456", body="diff attached", thread_id=tid,
                            pr_number=3456, branch="feat/a", spec=[{"path": "1 file(s)", "text": OLD_DIFF, "kind": "diff"}])
        w.clock.to_next_hour()
        await w.loop.tick()
        assert reader.calls == [("head", 3456)]
        assert "+old line" in w.durable.submits[-1]["prompt"]
    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_the_recon_runs_on_a_tick_and_is_on_the_status(mode, monkeypatch):
    async def scenario(w):
        await send_pr(w)
        await w.loop.tick()
        recon = w.loop.status()["recon"]
        assert recon["alert"] is False and recon["counts"]["pending"] == 1
        # Orion, #4254 r1 Q3: the bounds the pass used are on the status, from the loop's own deadline.
        assert recon["bounds"] == {"run_deadline_sec": w.loop.run_deadline_sec,
                                   "answer_max_age_sec": core.recon_bounds(w.loop.run_deadline_sec)[0],
                                   "reading_max_age_sec": core.recon_bounds(w.loop.run_deadline_sec)[1]}
    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_an_overdue_message_gets_one_hub_line_from_the_recon(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.durable.down = True   # no round can run: the message waits
        w.clock.advance(hours=9, minutes=30)
        await w.loop.tick()
        assert w.loop.status()["recon"]["alert"] is True
        w.clock.advance(hours=2)   # the next hourly recon: still overdue, no second line
        await w.loop.tick()
        _, turns = await state(w, tid)
        lines = [t for t in turns if (t.get("meta") or {}).get("recon_overdue")]
        assert len(lines) == 1 and lines[0]["speaker"] == "hub" and "no answer from Orion" in lines[0]["body"]
    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_long_durable_runs_outage_is_logged_and_shown(mode, monkeypatch, caplog):
    """durable-runs down stops every round (Orion, PR #4134 Q6): after 30 min Hub logs it once a bucket and
    status() names when it began; the first answer clears it."""
    async def scenario(w):
        await send_pr(w)
        w.clock.to_next_hour()
        w.durable.down = True
        caplog.set_level("WARNING", logger=srl.logger.name)
        assert (await w.loop.tick())["for"] == "durable_runs:id_check"
        since = w.loop.status()["durable_down_since"]
        assert since is not None
        assert not [r for r in caplog.records if "session_roundup_durable_down" in r.getMessage()]
        w.clock.advance(minutes=31)
        await w.loop.tick()
        await w.loop.tick()   # same bucket: logged once
        assert len([r for r in caplog.records if "session_roundup_durable_down" in r.getMessage()]) == 1
        assert w.loop.status()["durable_down_since"] == since
        w.durable.down = False
        await w.loop.tick()
        assert w.loop.status()["durable_down_since"] is None
        # Every ended outage is kept for the draft gate, not only the last (Orion, PR #4205 r1 Q4).
        w.durable.down = True
        w.clock.advance(minutes=20)
        await w.loop.tick()
        w.clock.advance(minutes=10)
        w.durable.down = False
        await w.loop.tick()
        outages = w.loop.status()["durable_outages"]
        assert len(outages) == 2 and outages[0]["since"] == since
        assert w.loop.status()["durable_last_outage"] == outages[-1]
        w.clock.advance(seconds=srl.DURABLE_OUTAGES_KEEP_SEC + 60)   # aged out at the next outage's end
        w.durable.down = True
        await w.loop.tick()
        w.durable.down = False
        await w.loop.tick()
        assert len(w.loop.status()["durable_outages"]) == 1

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_an_overdue_round_whose_run_is_not_final_after_the_cancel_keeps_its_seat_counted(mode, monkeypatch, caplog):
    """Orion, PR #4134 r2 Q6: the overdue path holds the threads again at once, but durable-runs ends a running step
    only at its next lease heartbeat (or never, when the cancel call failed). Until the run is final its seat counts
    in flight, so Hub never starts a round past max_concurrent while the old run still holds a GPU seat."""
    async def scenario(w):
        w.loop = w.make_loop(max_concurrent=1)
        asked = []

        async def slow_cancel(run_id):   # accepted, but the run stays running until a heartbeat sees it
            asked.append(run_id)
            return True

        w.durable.cancel = slow_cancel
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.clock.to_next_hour()
        rid = (await w.loop.tick())["started"]
        w.durable.runs[rid] = {"status": "running"}
        w.clock.advance(hours=8, minutes=10)
        caplog.set_level("INFO", logger=srl.logger.name)
        tick = await w.loop.tick()
        assert tick["why"] == "orion_run_overdue:running"
        assert not tick.get("started_rounds") and tick["in_flight"] == 1   # the old run's seat is still counted
        assert (await state(w, tid))[0]["status"] == "held"
        tick = await w.loop.tick()   # still running: asked to cancel again, still counted
        assert tick["for"] == "draining:running" and asked == [rid, rid] and not tick.get("started_rounds")
        w.durable.runs[rid] = {"status": "cancelled", "error": "cancelled"}
        tick = await w.loop.tick()
        assert tick["drained"] == rid and tick["status"] == "cancelled"
        [rid2] = tick["started_rounds"]
        assert rid2 != rid and (await state(w, tid))[0]["last_roundup_id"] == rid2
        assert [r for r in caplog.records if "session_roundup_seat_freed" in r.getMessage()]

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_draining_round_stops_counting_after_the_drain_cap(mode, monkeypatch):
    async def scenario(w):
        w.loop = w.make_loop(max_concurrent=1)

        async def broken_cancel(run_id):
            raise RuntimeError("cancel refused")

        w.durable.cancel = broken_cancel
        await send_pr(w)
        w.clock.to_next_hour()
        rid = (await w.loop.tick())["started"]
        w.durable.runs[rid] = {"status": "running"}
        w.clock.advance(hours=8, minutes=10)
        assert not (await w.loop.tick()).get("started_rounds")   # cancel failed: the seat is counted
        w.clock.advance(seconds=srl.DRAIN_MAX_SEC)
        tick = await w.loop.tick()
        assert tick["drained"] == rid and tick["status"] == "gave_up:running" and tick["started_rounds"]

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_an_overdue_run_whose_cancel_lands_is_not_drained(mode, monkeypatch):
    """A cancel durable-runs accepts shows the run "cancelled" on the next read (control() sets it and releases the
    hold in the same call), so a waiting or a running run whose cancel lands takes no round slot."""
    async def scenario(w):
        w.loop = w.make_loop(max_concurrent=1)
        await send_pr(w)
        w.clock.to_next_hour()
        rid = (await w.loop.tick())["started"]
        w.durable.runs[rid] = {"status": "waiting_resource"}
        w.clock.advance(hours=8, minutes=10)
        tick = await w.loop.tick()
        assert w.durable.cancels == [rid] and tick["started_rounds"] and not w.loop._draining
        rid2 = tick["started_rounds"][0]
        w.durable.runs[rid2] = {"status": "running"}
        w.clock.advance(hours=8, minutes=10)
        tick = await w.loop.tick()
        assert w.durable.runs[rid2]["status"] == "cancelled" and tick["started_rounds"] and not w.loop._draining

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_seatless_run_whose_cancel_failed_stays_counted_until_a_cancel_lands(mode, monkeypatch):
    """Orion, PR #4205 r1 Q1: the cancel raised while the run was waiting_resource. It holds no seat now, but
    durable-runs can still grant it one, so Hub keeps counting it (and asks to cancel again) until a read shows it
    final. Before the fix the seatless status alone freed the slot and the run was never polled again."""
    async def scenario(w):
        w.loop = w.make_loop(max_concurrent=1)
        real_cancel = FakeDurable.cancel.__get__(w.durable)
        tries = []

        async def broken_cancel(run_id):
            tries.append(run_id)
            raise RuntimeError("cancel refused")

        w.durable.cancel = broken_cancel
        await send_pr(w)
        w.clock.to_next_hour()
        rid = (await w.loop.tick())["started"]
        w.durable.runs[rid] = {"status": "waiting_resource"}
        w.clock.advance(hours=8, minutes=10)
        tick = await w.loop.tick()
        assert tick["why"] == "orion_run_overdue:waiting_resource" and rid in w.loop._draining
        assert not tick.get("started_rounds") and tick["in_flight"] == 1
        w.durable.runs[rid] = {"status": "running"}   # durable-runs granted the never-cancelled run a seat
        tick = await w.loop.tick()
        assert tick["for"] == "draining:running" and not tick.get("started_rounds") and tries == [rid, rid]
        w.durable.cancel = real_cancel
        tick = await w.loop.tick()   # this cancel lands; the read right after it sees the run final: freed now
        assert w.durable.runs[rid]["status"] == "cancelled"
        assert tick["drained"] == rid and tick["status"] == "cancelled" and tick["started_rounds"]

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_draining_run_durable_runs_cannot_find_stays_counted_until_the_cap(mode, monkeypatch, caplog):
    """Orion, PR #4205 r1 Q2: durable-runs never deletes a run row, so a 404 for a run Hub already polled is an
    anomaly. It is not taken as "final": the seat stays counted (logged) until the drain cap."""
    async def scenario(w):
        w.loop = w.make_loop(max_concurrent=1)

        async def broken_cancel(run_id):
            raise RuntimeError("cancel refused")

        w.durable.cancel = broken_cancel
        await send_pr(w)
        w.clock.to_next_hour()
        rid = (await w.loop.tick())["started"]
        w.durable.runs[rid] = {"status": "running"}
        w.clock.advance(hours=8, minutes=10)
        await w.loop.tick()
        assert rid in w.loop._draining
        del w.durable.runs[rid]
        caplog.set_level("WARNING", logger=srl.logger.name)
        tick = await w.loop.tick()
        assert tick["for"] == "draining:not_found" and not tick.get("started_rounds")
        assert [r for r in caplog.records if "session_roundup_drain_run_missing" in r.getMessage()]
        w.clock.advance(seconds=srl.DRAIN_MAX_SEC)
        tick = await w.loop.tick()
        assert tick["drained"] == rid and tick["status"] == "gave_up:not_found" and tick["started_rounds"]

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_an_overdue_run_missing_right_after_its_cancel_is_drained(mode, monkeypatch):
    """_cancel_run: a run durable-runs cannot find right after the cancel is not confirmed final (Q2)."""
    async def scenario(w):
        w.loop = w.make_loop(max_concurrent=1)

        async def vanishing_cancel(run_id):
            w.durable.runs.pop(run_id, None)
            return False

        w.durable.cancel = vanishing_cancel
        await send_pr(w)
        w.clock.to_next_hour()
        rid = (await w.loop.tick())["started"]
        w.durable.runs[rid] = {"status": "running"}
        w.clock.advance(hours=8, minutes=10)
        tick = await w.loop.tick()
        assert rid in w.loop._draining and not tick.get("started_rounds")

    run(mode, monkeypatch, scenario)


class NotReadyDiffReader(FakeDiffReader):
    def ready(self):
        return "no_token"


class BrokenClientDiffReader(FakeDiffReader):
    def client(self):
        raise RuntimeError("no connection")


@pytest.mark.parametrize("reader_cls,err", [(NotReadyDiffReader, "Hub's GitHub reader is not ready: no_token"),
                                            (BrokenClientDiffReader, "RuntimeError")])
def test_a_reader_that_cannot_read_github_at_all_marks_every_attached_diff(monkeypatch, reader_cls, err):
    async def scenario(w):
        w.loop = w.make_loop(diff_reader=reader_cls("b" * 40, NEW_RAW))
        tid = (await send_pr(w, spec=None))["thread"]["thread_id"]
        await w.loop.intake(session_id="sess-A", title="feat: thing 3456", body="diff attached", thread_id=tid,
                            pr_number=3456, branch="feat/a", spec=[{"path": "1 file(s)", "text": OLD_DIFF, "kind": "diff"}])
        await w.loop.intake(session_id="sess-B", title="a note", body="no PR here")
        w.clock.to_next_hour()
        await w.loop.tick()
        prompt = w.durable.submits[-1]["prompt"]
        assert f"Hub could not read pull request #3456 from GitHub at round time ({err})" in prompt
        assert prompt.count("Hub could not read pull request") == 1   # the note thread has no diff: no note

    run("fake", monkeypatch, scenario)


class EmptyDiffReader(FakeDiffReader):
    async def diff(self, client, number):
        return ""


@pytest.mark.parametrize("mode", BOTH)
def test_an_empty_head_or_empty_diff_is_said_in_the_prompt(mode, monkeypatch):
    async def scenario(w):
        for reader, said in ((FakeDiffReader("", NEW_RAW), "GitHub gave no head commit"),
                             (EmptyDiffReader("c" * 40, NEW_RAW), "the branch moved to cccccccccccc but GitHub gave an empty diff")):
            w.loop = w.make_loop(diff_reader=reader)
            w.loop._diff_reader = reader
            w.durable.submits.clear()
            tid = (await send_pr(w, spec=None, pr=3460 if said.startswith("GitHub") else 3461,
                                 branch=f"feat/{len(said)}"))["thread"]["thread_id"]
            await w.loop.intake(session_id="sess-A", title="t", body="diff attached", thread_id=tid,
                                spec=[{"path": "1 file(s)", "text": OLD_DIFF.replace("3456", "x"), "kind": "diff"}])
            w.clock.to_next_hour()
            await w.loop.tick()
            assert said in w.durable.submits[-1]["prompt"]
            w.durable.finish(w.durable.submits[-1]["run_id"], answer((tid, core.NO_QUESTIONS)))
            await w.loop.tick()

    run(mode, monkeypatch, scenario)


class FailingDiffReader(FakeDiffReader):
    async def head_sha(self, client, number):
        raise RuntimeError("github 502")


@pytest.mark.parametrize("mode", BOTH)
def test_a_failed_diff_refresh_is_said_in_the_prompt_not_hidden(mode, monkeypatch):
    """Orion, PR #4134 r2 Q7: a GitHub read that fails must be visible to the turn, so Orion never reviews an old
    diff as if it were the pull request's head."""
    async def scenario(w):
        w.loop = w.make_loop(diff_reader=FailingDiffReader("b" * 40, NEW_RAW))
        tid = (await send_pr(w, spec=None))["thread"]["thread_id"]
        await w.loop.intake(session_id="sess-A", title="feat: thing 3456", body="diff attached", thread_id=tid,
                            pr_number=3456, branch="feat/a", spec=[{"path": "1 file(s)", "text": OLD_DIFF, "kind": "diff"}])
        w.clock.to_next_hour()
        await w.loop.tick()
        prompt = w.durable.submits[-1]["prompt"]
        assert "+old line" in prompt
        assert "Hub could not read pull request #3456 from GitHub at round time (RuntimeError)" in prompt
        assert "If a GitHub read (gh) fails" in prompt
        _, turns = await state(w, tid)   # the stored attachment is untouched
        assert not any("Hub could not read" in str(s.get("text")) for t in turns for s in (t.get("meta") or {}).get("spec") or [])

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_short_durable_runs_outages_add_up_to_a_flapping_warning(mode, monkeypatch, caplog):
    """Orion, PR #4134 r3 Q2: 31 outages of 0-5 min in 3 h on 2026-12-02 never reached the 30-minute
    session_roundup_durable_down line. Three ended in an hour log session_roundup_durable_flapping (once a
    bucket), and status() counts them."""
    async def scenario(w):
        await send_pr(w)
        w.clock.to_next_hour()
        caplog.set_level("WARNING", logger=srl.logger.name)
        for _ in range(srl.DURABLE_FLAP_COUNT):
            w.durable.down = True
            await w.loop.tick()
            w.clock.advance(minutes=3)
            w.durable.down = False
            await w.loop.tick()
            w.clock.advance(minutes=2)
        flaps = [r.getMessage() for r in caplog.records if "session_roundup_durable_flapping" in r.getMessage()]
        assert len(flaps) == 1 and flaps[0].startswith(f"session_roundup_durable_flapping outages_1h={srl.DURABLE_FLAP_COUNT} down_min_1h=9")
        assert not [r for r in caplog.records if "session_roundup_durable_down" in r.getMessage()]
        status = w.loop.status()
        assert status["durable_outages_1h"] == srl.DURABLE_FLAP_COUNT and status["durable_down_min_1h"] == 9.0
        # One more in the same bucket: not logged again.
        w.durable.down = True
        await w.loop.tick()
        w.clock.advance(minutes=1)
        w.durable.down = False
        await w.loop.tick()
        assert len([r for r in caplog.records if "session_roundup_durable_flapping" in r.getMessage()]) == 1
        # An hour later the old ones have left the window.
        w.clock.advance(seconds=srl.DURABLE_FLAP_WINDOW_SEC + 60)
        assert w.loop.status()["durable_outages_1h"] == 0

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_each_durable_back_logs_whether_durable_runs_restarted(mode, monkeypatch, caplog):
    """Orion, PR #4268 r3 Q2: once durable-runs is recreated its old log is gone, so nobody can match an earlier
    durable_back to a restart. Hub logs durable-runs' boot (from /health) on each back line, in Hub's own log."""
    async def scenario(w):
        await send_pr(w)
        w.clock.to_next_hour()
        caplog.set_level("INFO", logger=srl.logger.name)

        async def outage(boot):
            w.durable.down = True
            await w.loop.tick()
            w.clock.advance(minutes=3)
            w.durable.down = False
            w.durable.boot_info = boot
            await w.loop.tick()
            w.clock.advance(minutes=2)
            return [r.getMessage() for r in caplog.records if "session_roundup_durable_boot" in r.getMessage()][-1]

        old = (w.clock.now - timedelta(days=1)).isoformat()
        # Hub started during an outage: no earlier answer, no earlier boot id -- unknown, never "no".
        assert (await outage({"boot_id": "aaa", "started_at": old})).endswith("restarted=unknown")
        assert (await outage({"boot_id": "aaa", "started_at": old})).endswith("restarted=no")
        assert "boot_id=aaa" in (await outage({"boot_id": "aaa", "started_at": old}))
        # Booted inside the outage: a restart.
        fresh = (w.clock.now + timedelta(minutes=1)).isoformat()
        assert (await outage({"boot_id": "bbb", "started_at": fresh})).endswith("restarted=yes")
        # Crashed and started again AFTER the last good answer but BEFORE Hub's first failed call (its startup
        # sweep took minutes): still a restart (code review of r3).
        w.clock.advance(minutes=5)
        w.durable.boot_info = {"boot_id": "bbb2", "started_at": (w.clock.now - timedelta(minutes=1)).isoformat()}
        w.durable.down = True
        await w.loop.tick()
        w.clock.advance(minutes=3)
        w.durable.down = False
        await w.loop.tick()
        w.clock.advance(minutes=2)
        line = [r.getMessage() for r in caplog.records if "session_roundup_durable_boot" in r.getMessage()][-1]
        assert "boot_id=bbb2" in line and line.endswith("restarted=yes")
        # A changed boot id is a restart even if the start time is unreadable.
        assert (await outage({"boot_id": "ccc", "started_at": "not-a-time"})).endswith("restarted=yes")
        # An older durable-runs with no boot on /health: unknown, never a guess.
        assert (await outage(None)).endswith("restarted=unknown")
        # No outage, no boot line.
        n = len([r for r in caplog.records if "session_roundup_durable_boot" in r.getMessage()])
        await w.loop.tick()
        assert len([r for r in caplog.records if "session_roundup_durable_boot" in r.getMessage()]) == n

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_the_first_failed_durable_runs_call_is_logged_with_its_error(mode, monkeypatch, caplog):
    """Orion, PR #4134 r2 Q5: two session_roundup_durable_back lines after the deploy had no cause on record."""
    async def scenario(w):
        await send_pr(w)
        w.clock.to_next_hour()
        w.durable.down = True
        caplog.set_level("INFO", logger=srl.logger.name)
        await w.loop.tick()
        await w.loop.tick()
        lines = [r.getMessage() for r in caplog.records if "session_roundup_durable_unreachable" in r.getMessage()]
        assert lines == ["session_roundup_durable_unreachable err=RuntimeError: durable runs unreachable"]


# --- Orion's second review of #4141: carried notes name their PR head; a per-round record on each answer ---------


@pytest.mark.parametrize("mode", BOTH)
def test_a_carried_note_names_the_pr_head_it_read(mode, monkeypatch):
    # Orion, #4141 r2 Q1: a carried note can talk about code that moved since. Hub says which PR head it read.
    async def scenario(w):
        reader = FakeDiffReader("aaaaaaaaaaaa0000000000000000000000000000", NEW_RAW)
        w.loop = w.make_loop(diff_reader=reader)
        tid = (await send_pr(w, spec=None))["thread"]["thread_id"]
        await w.loop.intake(session_id="sess-A", title="feat: thing 3456", body="diff attached", thread_id=tid,
                            pr_number=3456, branch="feat/a", spec=[{"path": "1 file(s)", "text": OLD_DIFF, "kind": "diff"}])
        w.durable.replies = [{"status": "completed", "harness_steps": {
            "turn": {"text": CUT, "cut_short": "fcc_timeout", "debug": {"harness_grounding_status": "fcc_timeout"}}}}]
        w.clock.to_next_hour()
        rid1 = (await w.loop.tick())["failed"]
        _, turns = await state(w, tid)
        assert turns[-1]["meta"]["carry_heads"] == {tid: {"pr": 3456, "head": "aaaaaaaaaaaa"}}
        # The branch moves before the next round: the note still says what it read, the diff header says the new head.
        reader.head = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
        w.durable.replies = [answer((tid, "1. Is it tested?"))]
        w.clock.to_next_hour()
        await w.loop.tick()
        prompt = w.durable.submits[-1]["prompt"]
        line = next(x for x in prompt.splitlines() if x.startswith("[Hub] What these notes covered"))
        assert f"{rid1} covered thread:{tid} = PR #3456 at head aaaaaaaaaaaa" in line
        # Said by Hub, above the fence, never inside the quoted notes.
        assert prompt.index(line) < prompt.index("carried -- your (Orion's) unfinished working notes")
        assert "at head bbbbbbbbbbbb" in prompt
    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_each_answer_records_its_round_head_and_run(mode, monkeypatch):
    # Orion, #4141 r2 Q7: a per-round record in the turn meta (no migration), so a review says what it read.
    async def scenario(w):
        reader = FakeDiffReader("aaaaaaaaaaaa0000000000000000000000000000", NEW_RAW)
        w.loop = w.make_loop(diff_reader=reader)
        tid = (await send_pr(w, spec=None))["thread"]["thread_id"]
        await w.loop.intake(session_id="sess-A", title="feat: thing 3456", body="diff attached", thread_id=tid,
                            pr_number=3456, branch="feat/a", spec=[{"path": "1 file(s)", "text": OLD_DIFF, "kind": "diff"}])
        w.durable.replies = [answer((tid, "1. Is it tested?"))]
        w.clock.to_next_hour()
        await w.loop.tick()
        sub = w.durable.submits[-1]
        _, turns = await state(w, tid)
        orion = [t for t in turns if t["speaker"] == "orion"][-1]
        assert orion["roundup_id"] == sub["run_id"]
        meta = orion["meta"]
        assert meta["head_sha"] == "aaaaaaaaaaaa" and meta["head_recorded"] is True
        assert meta["round_threads"] == [tid]
        assert meta["run_correlation_id"] == sub["json"]["correlation_id"] == srl._run_correlation_id(sub["run_id"])
        # Orion, #4254 r1 Q4: the turn's own id (joins harness_turn_trace and the turn's model calls in the pool).
        assert meta["turn_correlation_id"] == f"turn-{sub['run_id']}"
        assert w.loop._round_heads == {}   # nothing kept after the round is applied
    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_round_applied_after_a_hub_restart_says_its_head_was_not_recorded(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.durable.replies = [w.durable.PENDING]
        w.clock.to_next_hour()
        assert (await w.loop.tick())["for"] == "orion_run:running"
        assert w.loop._round_heads
        w.loop._round_heads.clear()   # what a Hub restart between submit and apply forgets
        w.durable.finish(w.durable.submits[-1]["run_id"], answer((tid, "1. Is it tested?")))
        await w.loop.tick()
        _, turns = await state(w, tid)
        meta = [t for t in turns if t["speaker"] == "orion"][-1]["meta"]
        assert meta["head_recorded"] is False and meta["head_sha"] is None
    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_the_recorded_head_is_the_one_orion_read_when_the_refresh_failed(mode, monkeypatch):
    # With #4205's note on top of a diff Hub could not refresh, the head recorded is the attached diff's header head.
    async def scenario(w):
        reader = FakeDiffReader("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", NEW_RAW)

        async def down(client, number):
            raise RuntimeError("github down")
        reader.head_sha = down
        w.loop = w.make_loop(diff_reader=reader)
        tid = (await send_pr(w, spec=None))["thread"]["thread_id"]
        await w.loop.intake(session_id="sess-A", title="feat: thing 3456", body="diff attached", thread_id=tid,
                            pr_number=3456, branch="feat/a", spec=[{"path": "1 file(s)", "text": OLD_DIFF, "kind": "diff"}])
        w.durable.replies = [answer((tid, "1. Is it tested?"))]
        w.clock.to_next_hour()
        await w.loop.tick()
        assert "Hub could not read pull request #3456" in w.durable.submits[-1]["prompt"]
        _, turns = await state(w, tid)
        assert [t for t in turns if t["speaker"] == "orion"][-1]["meta"]["head_sha"] == "aaaaaaaaaaaa"
    run(mode, monkeypatch, scenario)


# --- body-change review briefs (Task 5) --------------------------------------------------------

_BRIEF_DIFF = "diff --git a/services/orion-hub/app/x.py b/services/orion-hub/app/x.py\n+x = 1\n"
_ORGAN = "organ:aabbccddee"
_FENCE = (
    "```body_change\n"
    "impact: NONE\n"
    "organs: NONE\n"
    "unverifiable: no\n"
    "empty_shell_risk: no\n"
    "live_checks: NONE\n"
    "```"
)


def _preview(organ=_ORGAN, sha="deadbeefcaf0"):
    return {
        "files": ["services/orion-hub/app/x.py"],
        "mapped_head_sha": sha,
        "body_map": [{"organ_id": organ, "service": "orion-hub"}],
        "organ_ids": [organ],
        "error": None,
    }


async def _open_code_diff(w, pr=77):
    got = await w.loop.intake(
        session_id="sess-brief", session_name="wt-a", worktree="/wt/a", branch="feat/brief",
        pr_number=pr, pr_url=f"https://github.com/o/r/pull/{pr}", title=f"feat: brief {pr}",
        body="Please read the diff.",
        spec=[{"path": "1 file(s)", "text": _BRIEF_DIFF, "kind": "diff"}])
    return got["thread"]["thread_id"]


def test_no_questions_and_a_fence_is_posted_without_the_fence(monkeypatch):
    from orion.schemas.pr_review_brief_run import run_id_for

    async def scenario(w):
        w.durable.previews[77] = _preview()
        tid = await _open_code_diff(w)
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "NO QUESTIONS\n\n" + _FENCE))]
        tick = await w.loop.tick()
        assert tick["no_questions"] == 1 and tick["pr_comments"] == 1
        prompt = w.durable.submits[-1]["prompt"]
        assert _ORGAN in prompt and "use only these, or NONE" in prompt
        _, turns = await state(w, tid)
        orion = [t for t in turns if t["speaker"] == "orion"][-1]
        assert orion["body"].endswith("NO QUESTIONS") and "body_change" not in orion["body"]
        [(pr, comment)] = w.commenter.posts
        assert pr == 77 and "what this change means to them (no questions)" in comment
        assert "NO QUESTIONS" in comment and "body_change" not in comment and "impact:" not in comment
        assert orion["pr_comment_url"]
        [brief] = w.durable.brief_submits
        assert brief["workflow"] == "pr.review_brief"
        assert brief["run_id"] == run_id_for(orion["turn_id"])
        assert brief["brief"]["no_questions"] is True
        assert brief["brief"]["turn_id"] == orion["turn_id"]
        assert brief["brief"]["pr_number"] == 77 and brief["brief"]["thread_id"] == tid
        assert brief["brief"]["timeout_sec"] == 120.0
        assert brief["admission"]["resource"] == "llm.route.agent"
        assert "fence" not in brief["brief"]
        row = next(r for r in w.store.review_briefs if r["turn_id"] == orion["turn_id"])
        assert row["status"] == "pending"
        assert row["fence_json"]["impact"] is None and row["fence_json"]["organs"] == []
        assert row["mapped_head_sha"] == "deadbeefcaf0"
        assert row["prompt_organ_ids"] == [_ORGAN]
        assert row["prompt_files"] == ["services/orion-hub/app/x.py"]
        assert row["atlas_unavailable"] is False
        assert row["round_index"] == 0 and row["occurred_at"] is not None
        # A later prompt for the same round reuses the stored map. It does not preview again.
        again, atlas_down, prior = await w.loop._ensure_brief_preview(
            w.pool, row["roundup_id"], {"thread_id": tid, "pr_number": 77}, deadline=0.0, why=[])
        assert again == [_ORGAN] and atlas_down is False and prior is None
        assert w.durable.preview_calls == [77]

    run("fake", monkeypatch, scenario, review_brief_enabled=True)


def test_a_question_and_a_fence_is_posted_without_the_fence(monkeypatch):
    async def scenario(w):
        w.durable.previews[77] = _preview()
        tid = await _open_code_diff(w)
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "1. Why hourly?\n\n" + _FENCE))]
        tick = await w.loop.tick()
        assert tick["asked"] == 1 and tick["pr_comments"] == 1
        body = w.commenter.posts[0][1]
        assert "Why hourly" in body and "body_change" not in body and "impact:" not in body
        [brief] = w.durable.brief_submits
        assert brief["brief"]["no_questions"] is False and brief["brief"]["round_index"] == 1
        assert w.store.review_briefs[-1]["fence_json"]["empty_shell_risk"] is False

    run("fake", monkeypatch, scenario, review_brief_enabled=True)


def test_a_parsed_answer_with_no_fence_still_submits_a_code_only_brief(monkeypatch):
    async def scenario(w):
        w.durable.previews[77] = _preview()
        tid = await _open_code_diff(w)
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "1. Why hourly?"))]
        tick = await w.loop.tick()
        assert tick["pr_comments"] == 1
        assert "body_change" not in w.commenter.posts[0][1]
        assert len(w.durable.brief_submits) == 1
        assert w.store.review_briefs[-1]["fence_json"] is None
        assert w.store.review_briefs[-1]["prompt_organ_ids"] == [_ORGAN]

    run("fake", monkeypatch, scenario, review_brief_enabled=True)


def test_an_unparsed_reply_writes_no_brief(monkeypatch):
    async def scenario(w):
        w.durable.previews[77] = _preview()
        await _open_code_diff(w)
        w.clock.to_next_hour()
        w.durable.replies = ["I forgot the heading\n\n" + _FENCE]
        tick = await w.loop.tick()
        assert tick["unparsed"] == 1
        assert w.durable.brief_submits == []
        assert w.store.review_briefs == []
        assert w.durable.preview_calls == [77]

    run("fake", monkeypatch, scenario, review_brief_enabled=True)


def _slow_map(w, sec):
    """A cold body map: durable-runs answers only after ``sec``."""
    real = w.durable.body_map_preview

    async def slow(pr):
        w.durable.preview_calls.append(pr)
        await asyncio.sleep(sec)
        w.durable.preview_calls.pop()
        return await real(pr)

    w.durable.body_map_preview = slow


def test_her_chat_ask_does_not_wait_for_a_cold_body_map(monkeypatch):
    """The claim holds her chat reply until the round is submitted (PR #5837 review): a short wait, then no map."""
    monkeypatch.setattr(srl, "BODY_MAP_WAIT_FOR_ASK_SEC", 0.05)

    async def scenario(w):
        w.durable.previews[77] = _preview()
        _slow_map(w, 30)
        await _open_code_diff(w)
        w.durable.replies = [FakeDurable.PENDING]
        result = await asyncio.wait_for(
            w.loop.claim_pr_review(pr_number=77, requested_by="chat:test", asked_words="review PR #77"), timeout=10)
        assert result["outcome"] == "started"
        assert _ORGAN not in w.durable.submits[-1]["prompt"]
        assert f"({srl.MAP_NOT_READY})" in w.durable.submits[-1]["prompt"]
        assert w.store.review_briefs[-1]["prompt_organ_ids"] is None

    run("fake", monkeypatch, scenario, review_brief_enabled=True)


def test_a_round_sent_again_still_says_why_it_has_no_map(monkeypatch):
    """durable-runs down fails the map AND the submit. The prompt Orion finally reads is the resubmitted one."""
    async def scenario(w):
        w.durable.preview_exc = RuntimeError("connection refused")
        real_submit = w.durable.submit

        async def refused(_request):
            raise RuntimeError("connection refused")

        w.durable.submit = refused
        await _open_code_diff(w)
        w.clock.to_next_hour()
        await w.loop.tick()
        assert not w.durable.submits and w.durable.preview_calls == [77]
        w.durable.submit, w.durable.preview_exc = real_submit, None
        w.durable.replies = [FakeDurable.PENDING]
        await w.loop.tick()
        assert w.durable.preview_calls == [77]   # the stored row is reused
        assert f"({srl.MAP_UNREACHABLE})" in w.durable.submits[-1]["prompt"]

    run("fake", monkeypatch, scenario, review_brief_enabled=True)


@pytest.mark.parametrize("exc, payload, said", [
    (srl.asyncio.TimeoutError(), None, "MAP_NOT_READY"),
    (RuntimeError("ReadTimeout: "), None, "MAP_NOT_READY"),
    (RuntimeError("http_500"), None, "MAP_LOOKUP_FAILED"),
    (RuntimeError("ConnectError: refused"), None, "MAP_UNREACHABLE"),
    (None, {"error": "disabled"}, "MAP_OFF"),
    (None, {"error": "HTTPError: 403"}, "MAP_LOOKUP_FAILED"),
])
def test_the_reason_for_no_map_is_the_true_one(monkeypatch, exc, payload, said):
    async def scenario(w):
        w.durable.preview_exc, w.durable.previews[77] = exc, payload
        why: list = []
        deadline = asyncio.get_running_loop().time() + 5
        assert await w.loop._fetch_body_map_preview(77, deadline=deadline, why=why) is None
        assert why == [getattr(srl, said)]

    run("fake", monkeypatch, scenario, review_brief_enabled=True)


def test_one_rounds_threads_share_one_wait_for_body_maps(monkeypatch):
    """The wait is for the round: with the time used up, the later threads are not asked for one by one."""
    async def scenario(w):
        for pr in (77, 78, 79):
            w.durable.previews[pr] = _preview()
            await _open_code_diff(w, pr=pr)
        _slow_map(w, 30)
        threads = await srl.threads_with_status(w.pool, core.STATUS_HELD)
        turns = await srl.thread_turns(w.pool, [t["thread_id"] for t in threads])
        cands = [({**t}, [x for x in turns if x["thread_id"] == t["thread_id"]], []) for t in threads]
        out = await asyncio.wait_for(w.loop._with_body_change_previews(w.pool, "r1", cands, wait_sec=0.05), timeout=10)
        assert [c[0]["body_change_organs"] for c in out] == [None, None, None]
        assert [c[0]["body_change_map_error"] for c in out] == [srl.MAP_NOT_READY] * 3
        assert len(w.durable.preview_calls) == 1

    run("fake", monkeypatch, scenario, review_brief_enabled=True)


def test_a_failed_preview_instructs_organs_none_and_names_no_id(monkeypatch):
    async def scenario(w):
        w.durable.preview_exc = RuntimeError("preview down")
        tid = await _open_code_diff(w)
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "NO QUESTIONS\n\n" + _FENCE))]
        await w.loop.tick()
        prompt = w.durable.submits[-1]["prompt"]
        assert "organs: NONE" in prompt and "Do not invent organ ids" in prompt
        assert f"({srl.MAP_UNREACHABLE})" in prompt
        assert "organ:" not in prompt
        row = w.store.review_briefs[-1]
        assert row["prompt_organ_ids"] is None
        assert row["mapped_head_sha"] is None
        assert len(w.durable.brief_submits) == 1

    run("fake", monkeypatch, scenario, review_brief_enabled=True)


def test_a_closing_note_submits_no_review_brief(monkeypatch):
    one_round(monkeypatch)

    async def scenario(w):
        w.durable.previews[77] = _preview()
        tid = await _open_code_diff(w)
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "1. Why hourly?\n\n" + _FENCE))]
        first = await w.loop.tick()
        assert first["asked"] == 1 and len(w.durable.brief_submits) == 1
        await w.loop.intake(session_id="sess-brief", title="reply", body="The hour is the bucket.", thread_id=tid)
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "Noted.\n\n" + _FENCE))]
        second = await w.loop.tick()
        assert second["closed"] == 1 and second["pr_comments"] == 0
        assert len(w.commenter.posts) == 1 and len(w.durable.brief_submits) == 1
        assert not any(r["roundup_id"] == second["applied"] for r in w.store.review_briefs)

    run("fake", monkeypatch, scenario, review_brief_enabled=True)


def test_atlas_unavailable_is_named_and_a_built_empty_map_is_not(monkeypatch):
    async def down(w):
        w.durable.previews[77] = {
            "files": ["services/orion-hub/app/x.py"],
            "mapped_head_sha": "deadbeefcaf0",
            "body_map": [],
            "organ_ids": [],
            "atlas_unavailable": True,
            "error": None,
        }
        tid = await _open_code_diff(w)
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "NO QUESTIONS\n\n" + _FENCE))]
        await w.loop.tick()
        prompt = w.durable.submits[-1]["prompt"]
        assert "atlas unavailable" in prompt
        assert "touches nothing of mine" in prompt
        assert "The map was built and this pull request touches no organ" not in prompt
        row = w.store.review_briefs[-1]
        assert row["atlas_unavailable"] is True
        assert row["prompt_files"] == ["services/orion-hub/app/x.py"]
        assert row["prompt_organ_ids"] == []

    run("fake", monkeypatch, down, review_brief_enabled=True)

    async def calm(w):
        w.durable.previews[77] = {
            "files": ["scripts/check.py"],
            "mapped_head_sha": "deadbeefcaf0",
            "body_map": [],
            "organ_ids": [],
            "atlas_unavailable": False,
            "error": None,
        }
        tid = await _open_code_diff(w)
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "NO QUESTIONS\n\n" + _FENCE))]
        await w.loop.tick()
        prompt = w.durable.submits[-1]["prompt"]
        assert "The map was built and this pull request touches no organ" in prompt
        assert "atlas unavailable" not in prompt

    run("fake", monkeypatch, calm, review_brief_enabled=True)


def test_a_preview_without_files_is_not_a_calm_empty_map(monkeypatch):
    async def missing(w):
        w.durable.previews[77] = {
            "mapped_head_sha": "deadbeefcaf0",
            "body_map": [{"organ_id": _ORGAN, "service": "orion-hub"}],
            "organ_ids": [_ORGAN],
            "atlas_unavailable": False,
            "error": None,
        }
        tid = await _open_code_diff(w)
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "NO QUESTIONS\n\n" + _FENCE))]
        await w.loop.tick()
        prompt = w.durable.submits[-1]["prompt"]
        assert "Hub could not read a body map" in prompt
        assert "atlas unavailable" not in prompt
        assert "The map was built and this pull request touches no organ" not in prompt
        assert "use only these" not in prompt
        row = w.store.review_briefs[-1]
        assert row["prompt_files"] is None
        assert row["prompt_organ_ids"] is None
        assert row["atlas_unavailable"] is False

    run("fake", monkeypatch, missing, review_brief_enabled=True)

    async def empty(w):
        w.durable.previews[77] = {
            "files": [],
            "mapped_head_sha": "deadbeefcaf0",
            "body_map": [],
            "organ_ids": [],
            "atlas_unavailable": False,
            "error": None,
        }
        tid = await _open_code_diff(w)
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "NO QUESTIONS\n\n" + _FENCE))]
        await w.loop.tick()
        prompt = w.durable.submits[-1]["prompt"]
        assert "Hub could not read a body map" in prompt
        assert "atlas unavailable" not in prompt
        assert "The map was built and this pull request touches no organ" not in prompt
        row = w.store.review_briefs[-1]
        assert row["prompt_files"] is None
        assert row["prompt_organ_ids"] is None
        assert row["atlas_unavailable"] is False

    run("fake", monkeypatch, empty, review_brief_enabled=True)


def test_a_bad_fence_keeps_a_failed_row_and_the_next_prompt_says_why(monkeypatch):
    async def scenario(w):
        w.durable.previews[77] = _preview()
        tid = await _open_code_diff(w)
        w.clock.to_next_hour()
        bad = "```body_change\nnot the five keys\n```"
        # Fence-only, no other words: still unparsed, even on a first review.
        w.durable.replies = [f"### thread:{tid}\n{bad}"]
        tick = await w.loop.tick()
        assert tick["unparsed"] == 1 and w.durable.brief_submits == []
        failed = [r for r in w.store.review_briefs if r["status"] == "failed"]
        assert len(failed) == 1 and "key: value" in (failed[0]["reason"] or "")
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "NO QUESTIONS\n\n" + _FENCE))]
        await w.loop.tick()
        prompt = w.durable.submits[-1]["prompt"]
        assert "not kept as you wrote it" in prompt and "key: value" in prompt

    run("fake", monkeypatch, scenario, review_brief_enabled=True)


def test_the_flag_off_still_peels_and_submits_nothing(monkeypatch):
    async def scenario(w):
        tid = await _open_code_diff(w)
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "NO QUESTIONS\n\n" + _FENCE))]
        await w.loop.tick()
        prompt = w.durable.submits[-1]["prompt"]
        assert "body_change" in prompt and "Body map organ ids" not in prompt
        _, turns = await state(w, tid)
        assert [t for t in turns if t["speaker"] == "orion"][-1]["body"].endswith("NO QUESTIONS")
        assert w.durable.brief_submits == [] and w.store.review_briefs == []
        assert w.durable.preview_calls == []

    run("fake", monkeypatch, scenario)


def test_review_brief_flag_on_and_hub_does_not_import_body_atlas():
    """Flag is on in example/compose/settings after Patch 1 verify-live."""
    import inspect

    example = (HUB_ROOT / ".env_example").read_text(encoding="utf-8")
    compose = (HUB_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    main = (HUB_ROOT / "scripts" / "main.py").read_text(encoding="utf-8")
    loop = (HUB_ROOT / "scripts" / "session_roundup_loop.py").read_text(encoding="utf-8")
    client = (HUB_ROOT / "scripts" / "orion_day_order.py").read_text(encoding="utf-8")
    settings = (HUB_ROOT / "app" / "settings.py").read_text(encoding="utf-8")
    assert "BODY_CHANGE_REVIEW_BRIEF_ENABLED=true" in example
    assert "BODY_CHANGE_REVIEW_BRIEF_ENABLED=${BODY_CHANGE_REVIEW_BRIEF_ENABLED:-true}" in compose
    assert "BODY_CHANGE_REVIEW_BRIEF_ENABLED: bool = Field(default=True)" in settings
    assert "review_brief_enabled=settings.BODY_CHANGE_REVIEW_BRIEF_ENABLED" in main
    assert inspect.signature(srl.SessionRoundupLoop.__init__).parameters["review_brief_enabled"].default is False
    assert "body_atlas" not in loop and "body_atlas" not in client


def test_a_review_is_posted_without_the_sentence_that_holds_juniper_chat_words():
    from orion.memory.mesh_edge import MeshEdgeGuard, MeshEdgeUnavailable, TakenBack, chat_guard
    from orion.privacy.public_text import LEFT_OUT

    guard = MeshEdgeGuard(chat=chat_guard(["words of hers"], ["the drive to Quillville"]))

    def copy(g, text):
        return asyncio.run(srl.GitHubCommenter("o/r", token_provider=lambda: "tok", guard_loader=lambda: g,
                                               hashes_loader=lambda: set()).public_copy(text))

    assert copy(guard, "1. Is the cap right? It began with the drive to Quillville. 2. Why 8?") == (
        [f"1. Is the cap right? {LEFT_OUT} 2. Why 8?"], None)
    assert copy(MeshEdgeGuard(chat_unread="no messages"), "fine") == ([], "chat_words_unavailable: no messages")

    def down(digests):
        raise MeshEdgeUnavailable("what she took back could not be checked")
    unasked = MeshEdgeGuard(taken_back=TakenBack(down))
    assert copy(unasked, "Is the cap on this page right, or is it too low?") == ([], "mesh_edge_unavailable: what she took back could not be checked")

    receipt = {}
    ok = srl.GitHubCommenter("o/r", token_provider=lambda: "tok", guard_loader=lambda: guard, hashes_loader=lambda: set())
    asyncio.run(ok._checked(receipt, "a\nIt was the drive\nto Quillville.\nb\nc\nd"))      # a cut over a line break
    assert receipt == {"lines_left_out": 2}


def test_the_chat_check_still_finds_her_words_in_a_review_ask():
    """REVIEW_ASKS_SQL reads the note by its wording. New wording there must fail here, not leave her words unguarded."""
    import re

    from orion.memory.mesh_edge import REVIEW_ASKS_SQL

    note = srl.SessionRoundupLoop._review_ask_body(SimpleNamespace(_clock=lambda: datetime.now(timezone.utc)),
                                                   5, "juniper", "c-1", "review it, she typed")
    start, words = re.findall(r"strpos\(body, '([^']*)'\)", REVIEW_ASKS_SQL)
    pattern = re.search(r"from '([^']*)'\)", REVIEW_ASKS_SQL).group(1)
    assert note.startswith(start) and words in note and re.search(pattern, note).group(1) == "review it, she typed"
