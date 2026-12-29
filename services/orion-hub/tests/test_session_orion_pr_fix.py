"""Orion fixes their own pull request: review with questions -> a fix turn -> Hub checks the head -> the thread is held
again -> the next review. Driven by the live calls (``intake``, ``tick``), on the in-memory store and on the real SQL
(see test_session_roundup_loop.py). The run rows have the shape of durable-runs' GET /runs/{id}: the text is under
``harness_steps``, and there is no ``state`` key."""
from __future__ import annotations

from datetime import timedelta

import pytest

from test_session_roundup_loop import BOTH, FakeDiffReader, answer, run, send_pr, srl, state
from session_thread_fakes import FakeCommenter

from orion.session_threads import core

ORION = "orion-sapienform"
OLD, NEW = "a" * 40, "b" * 40


class Commenter(FakeCommenter):
    """With the one GitHub read that says whose pull request it is. ``authors``: consumed one per read, the last one stays."""

    def __init__(self, *authors, pr_state="open"):
        super().__init__()
        self.authors, self.pr_state_now = list(authors), pr_state

    async def pr_meta(self, pr_number, **_kw):
        author = self.authors.pop(0) if len(self.authors) > 1 else self.authors[0]
        return (self.pr_state_now, author, "feat/a") if author else (None, None, None)


def world(monkeypatch, mode, scenario, *authors, **kw):
    commenter = Commenter(*(authors or (ORION,)))

    async def go(w):
        w.commenter, w.reader = commenter, FakeDiffReader(OLD, "diff")
        w.loop = w.make_loop(commenter=commenter, diff_reader=w.reader, **kw)
        await scenario(w)

    run(mode, monkeypatch, go)


async def review(w, tid, text="1. Is the claim true?"):
    """The next bucket's round: started on one tick, answered, applied on the next."""
    w.clock.to_next_hour()
    started = await w.loop.tick()
    w.durable.finish(started["started"], answer((tid, text)))
    return await w.loop.tick()


async def fix_of(w, tid):
    """The record on Orion's newest review of the thread that has one."""
    _, turns = await state(w, tid)
    return next((t["meta"]["orion_pr_fix"] for t in reversed(turns) if (t["meta"] or {}).get("orion_pr_fix")), None)


@pytest.mark.parametrize("mode", BOTH)
def test_a_review_with_questions_starts_a_fix_and_its_end_is_checked_told_and_read_again(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        assert (await review(w, tid))["orion_pr_fixes"] == 1
        [req] = w.durable.fix_submits
        fix = await fix_of(w, tid)
        assert (fix["state"], fix["run_id"], fix["head_before"]) == ("running", req.run_id, OLD)
        assert req.brief.head_before == OLD and req.brief.branch == "feat/a" and "Is the claim true?" in req.brief.prompt
        await w.loop.tick()
        assert (await fix_of(w, tid))["state"] == "running" and len(w.commenter.posts) == 1   # the review only

        # A Hub restart in the middle: the new process finds the run from the stored record alone.
        w.loop = w.make_loop(commenter=w.commenter, diff_reader=w.reader)
        w.reader.head = NEW
        w.durable.finish(req.run_id, "Fixed in abc1234. Thanks @claude for #6024.")
        await w.loop.tick()
        fix = await fix_of(w, tid)
        assert (fix["state"], fix["status"], fix["head_after"], fix["pushed"]) == ("ended", "completed", NEW, True)
        assert fix["comment_url"].endswith("issuecomment-2")
        _, comment = w.commenter.posts[-1]
        assert f"moved from `{OLD[:12]}` to `{NEW[:12]}`" in comment and "Fixed in abc1234" in comment
        assert "@claude" not in comment and "#6024" not in comment
        thread, turns = await state(w, tid)
        assert thread["status"] == "held" and [t["body"] for t in turns if t["session_id"] == srl.PR_FIX_SESSION_ID] == [comment]
        await w.loop.tick()
        assert len(w.commenter.posts) == 2 and len(w.durable.fix_submits) == 1

        # The next review is content: no other fix turn.
        await review(w, tid, "NO QUESTIONS")
        assert len(w.durable.fix_submits) == 1

    world(monkeypatch, mode, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_confident_summary_with_no_commit_is_recorded_as_not_pushed(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        await review(w, tid)
        w.durable.finish(w.durable.fix_submits[0].run_id, "Fixed everything, all tests pass.")
        await w.loop.tick()
        assert (await fix_of(w, tid))["pushed"] is False
        assert "No commit was pushed" in w.commenter.posts[-1][1]

    world(monkeypatch, mode, scenario)


def test_a_head_nobody_could_read_is_unknown_not_pushed(monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        await review(w, tid)
        w.reader.head = None
        w.durable.finish(w.durable.fix_submits[0].run_id, "Fixed.")
        await w.loop.tick()
        assert (await fix_of(w, tid))["pushed"] is None and "cannot say whether a commit was pushed" in w.commenter.posts[-1][1]

    world(monkeypatch, "fake", scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_no_fix_turn_starts_until_the_head_before_it_can_be_read(mode, monkeypatch):
    """Orion, PR #6041 r2 Q1: started without it, a real push could never be proven."""
    async def scenario(w):
        w.reader.head = None
        tid = (await send_pr(w))["thread"]["thread_id"]
        await review(w, tid)
        fix = await fix_of(w, tid)
        assert (fix["state"], fix["reason"], fix["tries"]) == ("due", "head_unread", 1) and w.durable.fix_submits == []
        w.reader.head = OLD
        await w.loop.tick()
        [req] = w.durable.fix_submits
        w.reader.head = NEW
        w.durable.finish(req.run_id, "Fixed.")
        await w.loop.tick()
        fix = await fix_of(w, tid)
        assert (fix["head_before"], fix["head_after"], fix["pushed"]) == (OLD, NEW, True)

    world(monkeypatch, mode, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_after_a_lost_turn_the_next_fix_waits_until_the_lost_one_must_be_over(mode, monkeypatch):
    """Orion, PR #6041 r2 Q3: the lost harness may still be writing the shared checkout until its own timeout."""
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        await review(w, tid)
        w.durable.runs[w.durable.fix_submits[0].run_id] = {
            "status": "failed", "error": "lost_in_flight: RpcNoListener: no listener while awaiting its reply"}
        await w.loop.tick()
        lost_at = w.clock.now
        until = (lost_at + timedelta(seconds=w.loop.orion_timeout_sec)).isoformat()
        assert (await fix_of(w, tid))["writer_until"] == until
        await review(w, tid, "2. Still wrong?")
        for _ in range(srl.PR_FIX_START_TRIES + 2):   # a wait costs no try
            await w.loop.tick()
        fix = await fix_of(w, tid)
        assert (fix["state"], fix["reason"], fix["tries"]) == ("due", "lost_turn_may_still_write", 0)
        assert fix["waits_until"] == until and len(w.durable.fix_submits) == 1
        w.clock.now = lost_at + timedelta(seconds=w.loop.orion_timeout_sec + 1)
        await w.loop.tick()
        assert (await fix_of(w, tid))["state"] == "running" and len(w.durable.fix_submits) == 2

    world(monkeypatch, mode, scenario, orion_timeout_sec=7200.0)


@pytest.mark.parametrize("mode", BOTH)
@pytest.mark.parametrize(("again", "started"), [("1. Newer question?", True), ("NO QUESTIONS", False)])
def test_a_newer_review_replaces_a_fix_turn_that_still_waits(mode, monkeypatch, again, started):
    async def scenario(w):
        async def reviewed(tid, text):
            w.clock.to_next_hour()
            await w.loop.tick()
            w.durable.finish(w.durable.submits[-1]["run_id"], answer((tid, text)))
            await w.loop.tick()

        await reviewed((await send_pr(w))["thread"]["thread_id"], "1. Why?")
        tid = (await send_pr(w, pr=3457))["thread"]["thread_id"]
        await reviewed(tid, "1. Old question?")
        assert (await fix_of(w, tid))["reason"] == "checkout_busy"
        await send_pr(w, pr=3457, body="I changed it.")
        await reviewed(tid, again)
        w.durable.finish(w.durable.fix_submits[0].run_id, "Fixed.")
        for _ in range(3):
            await w.loop.tick()
        _, turns = await state(w, tid)
        fixes = [t["meta"]["orion_pr_fix"] for t in turns if (t["meta"] or {}).get("orion_pr_fix")]
        assert (fixes[0]["state"], fixes[0]["reason"]) == ("not_started", "newer_review")
        assert ["Newer question?" in r.brief.prompt for r in w.durable.fix_submits[1:]] == ([True] if started else [])

    world(monkeypatch, mode, scenario)


@pytest.mark.parametrize(("events", "waits"), [(["run.queued"], False), (["run.queued", "run.started"], True), ([], True)])
def test_a_cancelled_run_that_never_began_holds_nobody_up(monkeypatch, events, waits):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        await review(w, tid)
        w.durable.runs[w.durable.fix_submits[0].run_id] = {"status": "cancelled", "history": [{"event": e} for e in events]}
        await w.loop.tick()
        assert ("writer_until" in await fix_of(w, tid)) is waits

    world(monkeypatch, "fake", scenario)


def test_one_fix_turn_at_a_time_in_the_shared_checkout(monkeypatch):
    async def scenario(w):
        first = (await send_pr(w))["thread"]["thread_id"]
        await review(w, first)
        other = (await send_pr(w, pr=3457))["thread"]["thread_id"]
        w.clock.to_next_hour()
        await w.loop.tick()   # its result names the running fix, not the round
        w.durable.finish(w.durable.submits[-1]["run_id"], answer((other, "1. Why?")))
        await w.loop.tick()
        fix = await fix_of(w, other)
        assert (fix["state"], fix["reason"], fix["tries"]) == ("due", "checkout_busy", 0) and len(w.durable.fix_submits) == 1
        w.durable.finish(w.durable.fix_submits[0].run_id, "Fixed.")
        await w.loop.tick()
        await w.loop.tick()
        assert (await fix_of(w, other))["state"] == "running" and len(w.durable.fix_submits) == 2

    world(monkeypatch, "fake", scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_fix_turns_stop_after_the_rounds_of_questions_even_when_each_one_fails(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        for n in range(1, core.MAX_QUESTION_ROUNDS_PER_THREAD + 1):
            await review(w, tid, f"{n}. Still wrong?")
            assert len(w.durable.fix_submits) == n
            w.durable.runs[w.durable.fix_submits[-1].run_id] = {"status": "failed", "error": "HarnessTurnNotRun: no seat"}
            await w.loop.tick()
            fix = await fix_of(w, tid)
            assert (fix["state"], fix["status"], fix["pushed"]) == ("ended", "failed", False)
            assert "ended `failed`" in w.commenter.posts[-1][1] and "no seat" in w.commenter.posts[-1][1]
            assert (await state(w, tid))[0]["status"] == "held"   # Orion reads that it failed, and may ask again
        await review(w, tid, "1. Still wrong?")
        assert len(w.durable.fix_submits) == core.MAX_QUESTION_ROUNDS_PER_THREAD
        assert (await state(w, tid))[0]["status"] == core.STATUS_CLOSED

    world(monkeypatch, mode, scenario)


def test_a_cancelled_fix_turn_is_not_followed_by_another(monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        await review(w, tid)
        await w.durable.cancel(w.durable.fix_submits[0].run_id)
        await w.loop.tick()
        assert (await fix_of(w, tid))["status"] == "cancelled" and (await state(w, tid))[0]["status"] == "asked"

    world(monkeypatch, "fake", scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_github_silent_about_the_author_is_recorded_and_tried_again(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        await review(w, tid)
        fix = await fix_of(w, tid)
        assert (fix["state"], fix["reason"], fix["tries"]) == ("due", "author_unread", 1) and w.durable.fix_submits == []
        w.commenter.authors = [ORION]
        await w.loop.tick()
        assert (await fix_of(w, tid))["state"] == "running" and len(w.durable.fix_submits) == 1

    world(monkeypatch, mode, scenario, None)


def test_a_fix_that_never_starts_ends_as_a_reason_not_as_silence(monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        await review(w, tid)
        for _ in range(srl.PR_FIX_START_TRIES + 2):
            await w.loop.tick()
        fix = await fix_of(w, tid)
        assert (fix["state"], fix["reason"], fix["tries"]) == ("not_started", "author_unread", srl.PR_FIX_START_TRIES)

    world(monkeypatch, "fake", scenario, None)


def test_a_refused_submit_is_tried_again(monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.clock.to_next_hour()
        started = await w.loop.tick()
        w.durable.finish(started["started"], answer((tid, "1. Why?")))
        w.durable.refuse_with = 503
        await w.loop.tick()
        assert w.durable.runs.get(w.durable.fix_submits[0].run_id) is None
        w.durable.refuse_with = 0
        await w.loop.tick()
        assert len(w.durable.fix_submits) == 2 and w.durable.runs[w.durable.fix_submits[0].run_id]["status"] == "running"
        w.durable.finish(w.durable.fix_submits[0].run_id, "Fixed.")
        await w.loop.tick()
        # A request durable-runs will never take is not sent again: the record says why.
        tid2 = (await send_pr(w, pr=3457))["thread"]["thread_id"]
        w.clock.to_next_hour()
        await w.loop.tick()
        w.durable.finish(w.durable.submits[-1]["run_id"], answer((tid2, "1. Why?")))
        w.durable.refuse_with = 422
        await w.loop.tick()
        fix = await fix_of(w, tid2)
        assert (fix["state"], fix["reason"]) == ("not_started", "submit_refused:http_422")

    world(monkeypatch, "fake", scenario)


def test_a_run_marked_but_never_submitted_is_submitted_under_its_own_id(monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        await review(w, tid)
        run_id = w.durable.fix_submits[0].run_id
        del w.durable.runs[run_id]
        await w.loop.tick()
        assert [q.run_id for q in w.durable.fix_submits] == [run_id, run_id]

    world(monkeypatch, "fake", scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_restart_right_after_the_review_is_stored_still_starts_the_fix(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.clock.to_next_hour()
        started = await w.loop.tick()
        w.durable.finish(started["started"], answer((tid, "1. Why?")))

        async def killed(*_a, **_kw):
            raise KeyboardInterrupt

        w.loop._comment = killed
        with pytest.raises(KeyboardInterrupt):
            await w.loop.tick()
        w.loop = w.make_loop(commenter=w.commenter, diff_reader=w.reader)
        assert (await fix_of(w, tid))["state"] == "due" and w.durable.fix_submits == []
        await w.loop.tick()
        assert (await fix_of(w, tid))["state"] == "running" and len(w.durable.fix_submits) == 1

    world(monkeypatch, mode, scenario)


def test_a_submit_that_timed_out_but_was_taken_keeps_the_head_from_before(monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        real = w.durable.submit

        async def times_out(request):
            await real(request)
            if request["workflow"] == "orion_pr_fix.orion_turn":
                w.reader.head = NEW   # the run it did start pushes before Hub looks again
                raise TimeoutError
            return 202, "{}"

        w.durable.submit = times_out
        await review(w, tid)
        w.durable.finish(w.durable.fix_submits[0].run_id, "Fixed.")
        await w.loop.tick()
        fix = await fix_of(w, tid)
        assert (fix["head_before"], fix["head_after"], fix["pushed"]) == (OLD, NEW, True) and len(w.durable.fix_submits) == 1

    world(monkeypatch, "fake", scenario)


@pytest.mark.parametrize("step", [
    {"text": "[Cut short - not a finished answer.] I was about to"},
    {"text": "I was about to", "debug": {"harness_grounding_status": "fcc_timeout"}},
])
def test_a_cut_short_turn_is_never_told_as_finished(monkeypatch, step):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        await review(w, tid)
        w.durable.runs[w.durable.fix_submits[0].run_id] = {"status": "completed", "harness_steps": {"turn": step}}
        await w.loop.tick()
        assert (await fix_of(w, tid))["status"] == "cut_short"
        comment = w.commenter.posts[-1][1]
        assert "ended `cut_short`" in comment and "ran out of time" in comment and "about to" not in comment

    world(monkeypatch, "fake", scenario)


def test_a_salvaged_first_review_starts_a_fix_too(monkeypatch):
    async def scenario(w):
        due = w.loop._pr_fix_due({"pr_number": 3456}, "session-roundup-x")["orion_pr_fix"]
        assert (due["state"], due["roundup_id"]) == ("due", "session-roundup-x")
        tid = (await send_pr(w))["thread"]["thread_id"]
        w.store.threads[tid]["status"] = "failed"
        kept = w.store._add_turn(tid, "orion", "1. Why?", roundup_id="session-roundup-x", meta={"requeued": True, "judgment_missing_what": "x"})
        monkeypatch.setattr(core, "held_first_review_try", lambda turns: kept)
        await w.loop._salvage_one(w.pool, w.store.threads[tid])
        assert (await fix_of(w, tid))["state"] == "due"
        await w.loop.tick()
        assert (await fix_of(w, tid))["state"] == "running" and len(w.durable.fix_submits) == 1

    world(monkeypatch, "fake", scenario)


@pytest.mark.parametrize(("authors", "loop_kw", "reason"), [
    (("junebug-junie",), {}, None),                                   # not Orion's: no fix turn and no record
    ((ORION,), {"orion_pr_fix_enabled": False}, "switched_off"),
])
def test_no_fix_turn(monkeypatch, authors, loop_kw, reason):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        await review(w, tid)
        assert w.durable.fix_submits == [] and ((await fix_of(w, tid)) or {}).get("reason") == reason

    world(monkeypatch, "fake", scenario, *authors, **loop_kw)
