"""Juniper's chat ask "review PR #N": the PR's round-up review, started now (SessionRoundupLoop.claim_pr_review)."""

from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path

import pytest

HUB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = HUB_ROOT.parents[1]
for _p in (str(REPO_ROOT), str(HUB_ROOT), str(HUB_ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from orion.session_threads import core  # noqa: E402
from scripts import session_roundup_loop as srl  # noqa: E402
from session_thread_fakes import FakeDurable  # noqa: E402
from test_session_roundup_loop import BOTH, answer, frames, run, send_pr, state  # noqa: E402

# Do not purge sys.modules["scripts*"] here: in the full Hub suite that leaves
# session_thread_routes.store pointing at a different module object than FakeStore
# patches (PR #4729 CI: AttributeError pool.fetchrow on a dummy object).
# Hub path isolation belongs to tests/conftest.py.


async def _busy_seat(w, pr=1):
    """One round in flight that never ends: every seat of a max_concurrent=1 loop is taken."""
    tid = (await send_pr(w, pr=pr, body=f"busy {pr}"))["thread"]["thread_id"]
    w.clock.to_next_hour()
    w.durable.replies = [FakeDurable.PENDING]
    await w.loop.tick()
    thread, _ = await state(w, tid)
    assert thread["status"] == core.STATUS_READING
    return tid


@pytest.mark.parametrize("mode", BOTH)
def test_the_ask_starts_the_review_now_even_with_every_seat_taken(mode, monkeypatch):
    async def scenario(w):
        w.loop = w.make_loop(max_concurrent=1)
        await _busy_seat(w)
        other = (await send_pr(w, pr=11, body="also waiting"))["thread"]["thread_id"]
        target = (await send_pr(w, pr=10, body="the one Juniper wants"))["thread"]["thread_id"]
        w.durable.replies = [FakeDurable.PENDING]
        result = await w.loop.claim_pr_review(pr_number=10, requested_by="chat:test",
                                              asked_words="please review\nPR #10")
        assert result["ok"] is True and result["outcome"] == "started", result
        assert result["receipt"].startswith("Orion started reviewing PR #10 now.")
        sub = w.durable.submits[-1]
        # Its own round, urgent on the GPU pool, no bucket wait (no clock move since the message).
        assert sub["thread_ids"] == [target] and sub["priority"] == "urgent"
        assert "Juniper asked in Hub chat for you to review this pull request now" in sub["prompt"]
        target_after, turns = await state(w, target)
        assert target_after["status"] == core.STATUS_READING
        asks = [t for t in turns if t["speaker"] == "session" and (t.get("meta") or {}).get(core.REVIEW_REQUEST_META)]
        # chat_history_log never holds a claimed message, so the ask row keeps her words.
        assert len(asks) == 1 and asks[0]["body"].endswith('Her words: "please review PR #10"')
        # Nobody else's review was pushed out of the queue.
        other_after, _ = await state(w, other)
        assert other_after["status"] == core.STATUS_HELD

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_pr_already_being_read_starts_nothing_new(mode, monkeypatch):
    async def scenario(w):
        tid = await _busy_seat(w, pr=55)
        submits = len(w.durable.submits)
        result = await w.loop.claim_pr_review(pr_number=55, requested_by="chat:test", asked_words="review PR #55")
        assert result["outcome"] == "already_reading" and result["thread_id"] == tid
        # The ask is on record as a Hub line, which no round reads (issue #5133).
        _, turns = await state(w, tid)
        [noted] = [t for t in turns if (t.get("meta") or {}).get(core.REVIEW_ASK_NOTED_META)]
        assert noted["speaker"] == core.SPEAKER_HUB and noted["body"].endswith('Her words: "review PR #55"')
        assert result["receipt"].startswith("Orion is already reviewing PR #55.")
        assert len(w.durable.submits) == submits
        # The receipt says the review shows up in chat: the round in flight's answer opens there.
        frames(w)
        rid = w.durable.submits[-1]["run_id"]
        w.durable.runs[rid] = {"status": "completed", "harness_steps": {"turn": {"text": answer((tid, "1. Why?"))}}}
        await w.loop.tick()
        pushed = [f for f in frames(w) if f.get("speaker") == "orion"]
        assert pushed and pushed[-1]["meta"].get(core.OPEN_IN_CHAT_META) is True
        # It was not her ask: it is an ordinary round (no lifted limit).
        assert core.REVIEW_REQUEST_META not in pushed[-1]["meta"]
        # The recorded ask starts no second review of the same PR.
        w.clock.to_next_hour()
        await w.loop.tick()
        assert len(w.durable.submits) == submits

    run(mode, monkeypatch, scenario)


def test_an_ask_record_that_cannot_be_stored_still_answers_her(monkeypatch):
    async def scenario(w):
        await _busy_seat(w, pr=55)

        async def _down(*_args, **_kwargs):
            raise ConnectionError("postgres gone")

        monkeypatch.setattr(srl, "add_hub_line", _down)
        result = await w.loop.claim_pr_review(pr_number=55, requested_by="chat:test", asked_words="review PR #55")
        assert result["ok"] is True and result["outcome"] == "already_reading"

    run("fake", monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_an_ask_that_intake_refuses_is_on_record(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w, pr=56))["thread"]["thread_id"]
        monkeypatch.setattr(core, "MAX_UNREAD_TURNS_PER_THREAD", 1)
        w.durable.replies = [FakeDurable.PENDING]
        await w.loop.claim_pr_review(pr_number=56, requested_by="chat:test", asked_words="review PR #56")
        _, turns = await state(w, tid)
        assert [t["meta"][core.REVIEW_ASK_NOTED_META] for t in turns
                if core.REVIEW_ASK_NOTED_META in (t.get("meta") or {})] == ["intake_refused"]
        assert not core.is_review_request(turns)

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_review_pr_with_an_issue_number_says_so_and_starts_nothing(mode, monkeypatch):
    """Over Hub's HTTP chat door, with the real claim code: GitHub answers 404 for an issue number."""
    import contextlib

    import scripts.api_routes as api_routes
    import scripts.main as hub_main
    from orion.hub import turn_orchestrator

    class _Bus:
        enabled = True

    class _GitHub:
        @contextlib.asynccontextmanager
        async def client(self):
            yield object()

        async def pull(self, _client, _number):
            return None

    turns = []

    async def _turn(**kwargs):
        turns.append(kwargs)
        return [{"type": "final", "correlation_id": "c", "llm_response": "ok", "finalize_ran": True}]

    async def scenario(w):
        w.loop._diff_reader = _GitHub()
        monkeypatch.setattr(api_routes.settings, "ORION_UNIFIED_TURN_ENABLED", True, raising=False)
        monkeypatch.setattr(api_routes.settings, "ORION_HARNESS_GOVERNOR_ENABLED", True, raising=False)
        monkeypatch.setattr(hub_main, "bus", _Bus(), raising=False)
        monkeypatch.setattr(hub_main, "harness_step_relay", None, raising=False)
        monkeypatch.setattr(hub_main, "rpc_bus", None, raising=False)
        monkeypatch.setattr(hub_main, "session_roundup_loop", w.loop, raising=False)
        monkeypatch.setattr(turn_orchestrator, "execute_unified_turn", _turn)
        out = await api_routes.handle_chat_request(
            object(), {"mode": "orion", "messages": [{"role": "user", "content": "review pr 4200"}]}, "sid-issue",
            no_write=True)
        assert out["chat_route"] == "pr_review_claim"
        assert out["text"] == "GitHub has no pull request #4200 in Hub's configured repo."
        assert w.durable.submits == [] and turns == []
        assert await srl.threads_for_pr(w.pool, 4200) == []

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_the_asked_round_is_one_of_the_three_and_the_ask_goes_past_three(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        # Round 1 is Juniper's ask: it counts as one of the three.
        w.durable.replies = [answer((tid, "1. Asked-for question?"))]
        result = await w.loop.claim_pr_review(pr_number=3456, requested_by="chat:test")
        assert result["outcome"] == "started"
        assert "This round counts as one of your 3 rounds of questions here; 2 will be left after it." \
            in w.durable.submits[-1]["prompt"]
        assert len(w.commenter.posts) == 1
        # Rounds 2 and 3 are ordinary round-ups.
        for k in (2, 3):
            await w.loop.intake(session_id="sess-A", title="reply", body=f"Answers {k}.", thread_id=tid)
            w.clock.to_next_hour()
            w.durable.replies = [answer((tid, f"1. Round {k}?"))]
            await w.loop.tick()
            assert f"you have {3 - (k - 1)} round(s) of questions left" in w.durable.submits[-1]["prompt"]
            assert w.durable.submits[-1]["priority"] == "system"
        assert len(w.commenter.posts) == 3
        # All three used: Juniper's ask is still a full review, and Hub still posts its questions.
        frames(w)
        w.durable.replies = [answer((tid, "1. A fourth question, because Juniper asked?"))]
        result = await w.loop.claim_pr_review(pr_number=3456, requested_by="chat:test")
        assert result["outcome"] == "started"
        prompt = w.durable.submits[-1]["prompt"]
        assert core.ANSWER_PHASE_NOTE not in prompt and "but Juniper asked, so this round is a full review" in prompt
        assert len(w.commenter.posts) == 4
        thread, turns = await state(w, tid)
        assert thread["status"] == core.STATUS_ASKED
        assert core.question_rounds_used(turns) == 4
        orion = [t for t in turns if t["speaker"] == "orion"][-1]
        assert orion["meta"].get(core.REVIEW_REQUEST_META) is True
        # The answer reaches chat marked as the asked-for review (Hub chat opens it there).
        pushed = [f for f in frames(w) if f.get("speaker") == "orion"]
        assert pushed and pushed[-1]["meta"].get(core.OPEN_IN_CHAT_META) is True
        # The next ordinary round after that is the answer phase again.
        await w.loop.intake(session_id="sess-A", title="reply", body="Answers 4.", thread_id=tid)
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "Thanks."))]
        tick = await w.loop.tick()
        assert tick["closed"] == 1 and len(w.commenter.posts) == 4

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_an_ask_that_could_not_start_is_started_by_the_next_tick_even_after_a_restart(mode, monkeypatch):
    async def scenario(w):
        w.loop = w.make_loop(max_concurrent=1)
        await _busy_seat(w)
        target = (await send_pr(w, pr=10, body="the one Juniper wants"))["thread"]["thread_id"]
        w.durable.down = True
        result = await w.loop.claim_pr_review(pr_number=10, requested_by="chat:test")
        assert result["outcome"] == "waiting" and "could not start" in result["receipt"]
        # Hub restarts: the ask lives on the stored turn, not in memory.
        w.durable.down = False
        w.loop = w.make_loop(max_concurrent=1)
        w.durable.replies = [FakeDurable.PENDING]
        await w.loop.tick()
        sub = w.durable.submits[-1]
        assert sub["thread_ids"] == [target] and sub["priority"] == "urgent"
        after, _ = await state(w, target)
        assert after["status"] == core.STATUS_READING

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_failed_asked_round_is_retried_at_the_next_round_up_not_every_tick(mode, monkeypatch):
    async def scenario(w):
        # run() leaves at least 90s in the hour. A 30s step at :59:30 used to open the next
        # bucket, and the strike wait (from the bucket start) was already over, so this
        # asserted 2 submits (PR #4972, actions run 48796950371).
        left = 3600 - (w.clock.now.minute * 60 + w.clock.now.second)
        assert left >= 90, w.clock.now.isoformat()
        tid = (await send_pr(w, pr=21))["thread"]["thread_id"]
        w.durable.replies = [RuntimeError("model fell over")]
        result = await w.loop.claim_pr_review(pr_number=21, requested_by="chat:test")
        assert result["outcome"] == "failed" and result["ok"] is False and "could not start" in result["receipt"]
        # Her chat learns the asked-for review failed: the Hub line opens there.
        pushed = [f for f in frames(w) if f.get("speaker") == "hub" and (f.get("meta") or {}).get("roundup_failed")]
        assert pushed and pushed[-1]["meta"].get(core.OPEN_IN_CHAT_META) is True
        submits = len(w.durable.submits)
        thread, _ = await state(w, tid)
        assert thread["status"] == core.STATUS_HELD and thread["roundup_failures"] == 1
        # Same bucket: the ask is unread again, but it is not retried at once.
        w.clock.advance(seconds=30)
        await w.loop.tick()
        assert len(w.durable.submits) == submits
        # Past the bucket and the strike wait: retried, still as her ask (urgent, full review).
        w.clock.advance(seconds=core.STRUCK_THREAD_RETRY_SEC + w.loop.interval_sec)
        w.durable.replies = [answer((tid, "1. Second try?"))]
        await w.loop.tick()
        assert len(w.durable.submits) == submits + 1 and w.durable.submits[-1]["priority"] == "urgent"

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_an_ask_while_an_answers_only_round_runs_gets_its_own_full_review_after_it(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w))["thread"]["thread_id"]
        for k in (1, 2, 3):
            w.clock.to_next_hour()
            w.durable.replies = [answer((tid, f"1. Round {k}?"))]
            await w.loop.tick()
            await w.loop.intake(session_id="sess-A", title="reply", body=f"Answers {k}.", thread_id=tid)
        # Round 4 is the answer phase and is still running when Juniper asks.
        w.clock.to_next_hour()
        w.durable.replies = [FakeDurable.PENDING]
        await w.loop.tick()
        answers_only = w.durable.submits[-1]["run_id"]
        assert core.ANSWER_PHASE_NOTE in w.durable.submits[-1]["prompt"]
        result = await w.loop.claim_pr_review(pr_number=3456, requested_by="chat:test")
        assert result["outcome"] == "queued_after_current" and "only takes in answers" in result["receipt"]
        w.durable.runs[answers_only] = {"status": "completed", "harness_steps": {"turn": {"text": answer((tid, "Thanks."))}}}
        await w.loop.tick()   # applies the answers-only round
        w.clock.to_next_hour()
        w.durable.replies = [answer((tid, "1. Full review question?"))]
        await w.loop.tick()
        assert w.durable.submits[-1]["priority"] == "urgent"
        assert "but Juniper asked, so this round is a full review" in w.durable.submits[-1]["prompt"]
        assert len(w.commenter.posts) == 4

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_two_asks_with_the_same_words_are_two_reviews(mode, monkeypatch):
    async def scenario(w):
        tid = (await send_pr(w, pr=31))["thread"]["thread_id"]
        w.durable.replies = [answer((tid, "1. First?"))]
        first = await w.loop.claim_pr_review(pr_number=31, requested_by="http")
        w.durable.replies = [answer((tid, "1. Second?"))]
        second = await w.loop.claim_pr_review(pr_number=31, requested_by="http")
        assert first["outcome"] == "started" and second["outcome"] == "started", second
        assert len(w.commenter.posts) == 2

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_an_asked_thread_that_fits_no_prompt_does_not_hold_up_the_others(mode, monkeypatch):
    async def scenario(w):
        w.loop = w.make_loop(max_concurrent=3)
        big = (await send_pr(w, pr=41, body="huge"))["thread"]["thread_id"]
        small = (await send_pr(w, pr=42, body="small"))["thread"]["thread_id"]
        w.durable.down = True
        await w.loop.claim_pr_review(pr_number=41, requested_by="chat:test")   # stored, not started
        w.durable.down = False
        real = core.select_for_prompt

        def select(cands, **kw):
            if any(c[0]["thread_id"] == big for c in cands):
                return real([], **kw)   # the asked-for thread fits no prompt
            return real(cands, **kw)

        monkeypatch.setattr(core, "select_for_prompt", select)
        w.clock.to_next_hour()
        w.durable.replies = [FakeDurable.PENDING]
        await w.loop.tick()
        assert [s["thread_ids"] for s in w.durable.submits] == [[small]]
        big_after, _ = await state(w, big)
        assert big_after["status"] == core.STATUS_HELD

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_an_ask_about_a_pr_whose_run_is_dead_cancels_it_and_starts_the_review_now(mode, monkeypatch):
    async def scenario(w):
        tid = await _busy_seat(w, pr=4797)
        dead = w.durable.submits[-1]["run_id"]
        # durable-runs left the run "retrying" with nothing held and no event since (issue #4816).
        old = (w.clock.now - timedelta(hours=4)).isoformat()
        w.durable.runs[dead] = {"status": "retrying", "lease": None, "hold": None,
                                "history": [{"event": "run.checkpoint_resume_failed", "generated_at": old}]}
        w.durable.replies = [FakeDurable.PENDING]
        result = await w.loop.claim_pr_review(pr_number=4797, requested_by="chat:test")
        assert result["outcome"] == "started", result
        assert w.durable.cancels == [dead]
        sub = w.durable.submits[-1]
        assert sub["run_id"] != dead and sub["thread_ids"] == [tid] and sub["priority"] == "urgent"
        thread, _ = await state(w, tid)
        assert thread["roundup_failures"] == 0   # the dead run is durable-runs' fault, not a strike

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_an_ask_about_a_pr_whose_run_retries_recently_is_left_alone(mode, monkeypatch):
    async def scenario(w):
        await _busy_seat(w, pr=4798)
        live = w.durable.submits[-1]["run_id"]
        w.durable.runs[live] = {"status": "retrying", "lease": None, "hold": None,
                                "history": [{"event": "run.retry", "generated_at": w.clock.now.isoformat()}]}
        result = await w.loop.claim_pr_review(pr_number=4798, requested_by="chat:test")
        assert result["outcome"] == "already_reading" and w.durable.cancels == []

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_an_ask_about_a_pr_whose_round_still_waits_for_a_gpu_runs_it_now_as_her_ask(mode, monkeypatch):
    async def scenario(w):
        tid = await _busy_seat(w, pr=4797)
        queued = w.durable.submits[-1]["run_id"]
        assert w.durable.submits[-1]["priority"] == "system"
        w.durable.runs[queued] = {"status": "waiting_resource", "lease": None, "hold": {"id": "h"},
                                  "history": [{"event": "run.accepted"}, {"event": "run.waiting_resource"}]}
        w.durable.replies = [FakeDurable.PENDING]
        result = await w.loop.claim_pr_review(pr_number=4797, requested_by="chat:test")
        assert result["outcome"] == "started", result
        assert w.durable.cancels == [queued]
        mine = w.durable.submits[-1]
        assert mine["thread_ids"] == [tid] and mine["priority"] == "urgent"
        # Her own urgent round, also still queued: a second ask leaves it alone.
        w.durable.runs[mine["run_id"]] = {"status": "waiting_resource", "lease": None,
                                          "history": [{"event": "run.waiting_resource"}]}
        again = await w.loop.claim_pr_review(pr_number=4797, requested_by="chat:test")
        assert again["outcome"] == "already_reading" and w.durable.cancels == [queued]

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_an_ask_never_cancels_a_round_whose_turn_has_begun(mode, monkeypatch):
    async def scenario(w):
        await _busy_seat(w, pr=4799)
        rid = w.durable.submits[-1]["run_id"]
        w.durable.runs[rid] = {"status": "waiting_resource", "lease": None,
                               "history": [{"event": "run.started"}, {"event": "run.waiting_resource"}]}
        result = await w.loop.claim_pr_review(pr_number=4799, requested_by="chat:test")
        assert result["outcome"] == "already_reading" and w.durable.cancels == []

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_the_other_threads_of_a_round_cancelled_for_her_ask_are_read_in_the_same_bucket(mode, monkeypatch):
    async def scenario(w):
        w.loop = w.make_loop(max_concurrent=3)
        mine = (await send_pr(w, pr=4797, body="hers"))["thread"]["thread_id"]
        other = (await send_pr(w, pr=4784, body="someone else's"))["thread"]["thread_id"]
        w.clock.to_next_hour()
        w.durable.replies = [FakeDurable.PENDING]
        await w.loop.tick()
        shared = w.durable.submits[-1]
        assert sorted(shared["thread_ids"]) == sorted([mine, other])
        w.durable.runs[shared["run_id"]] = {"status": "waiting_resource", "lease": None,
                                            "history": [{"event": "run.waiting_resource"}]}
        w.durable.replies = [FakeDurable.PENDING, FakeDurable.PENDING]
        result = await w.loop.claim_pr_review(pr_number=4797, requested_by="chat:test")
        assert result["outcome"] == "started" and w.durable.submits[-1]["thread_ids"] == [mine]
        other_after, turns = await state(w, other)
        assert other_after["status"] == core.STATUS_HELD and other_after["roundup_failures"] == 0
        lines = [t for t in turns if t["speaker"] == "hub" and (t.get("meta") or {}).get("roundup_failed")]
        assert any("so the review of PR #4797 Juniper asked for in chat could start now" in t["body"] for t in lines)
        # Not her thread: its line stays a collapsed card (Orion, PR #4817 r1 Q3).
        assert not any((t.get("meta") or {}).get(core.OPEN_IN_CHAT_META) for t in lines)
        # Same bucket, no clock move: the next tick reads it anyway.
        await w.loop.tick()
        assert w.durable.submits[-1]["thread_ids"] == [other]

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_a_retried_asked_round_tells_her_chat_once(mode, monkeypatch):
    async def scenario(w):
        w.loop = w.make_loop(max_concurrent=3)
        tid = (await send_pr(w, pr=4797, body="hers"))["thread"]["thread_id"]
        w.durable.replies = [FakeDurable.PENDING]
        result = await w.loop.claim_pr_review(pr_number=4797, requested_by="chat:test")
        assert result["outcome"] in ("started", "waiting")
        rid = w.durable.submits[-1]["run_id"]
        w.durable.runs[rid] = {"status": "admitted", "lease": {"role": "agent"}, "attempt": 1,
                               "error": "HarnessStepFailed: harness_step_cut_short:turn:fcc_timeout", "history": []}
        w.durable.replies = [FakeDurable.PENDING, FakeDurable.PENDING]
        await w.loop.tick()
        await w.loop.tick()
        _, turns = await state(w, tid)
        notes = [t for t in turns if (t.get("meta") or {}).get("review_retry_of") == rid]
        assert len(notes) == 1 and notes[0]["meta"][core.OPEN_IN_CHAT_META] is True
        assert "PR #4797" in notes[0]["body"] and "tried again" in notes[0]["body"]

    run(mode, monkeypatch, scenario)


def test_match_pr_review_claim_requires_number():
    from scripts.pr_review_claim_chat import match_pr_review_claim

    assert match_pr_review_claim("how are you") is None
    assert match_pr_review_claim("review this pr") is None
    hit = match_pr_review_claim("hey orion review PR #4192")
    assert hit is not None and hit["pr_number"] == 4192
    hit2 = match_pr_review_claim("Orion, review #4192")
    assert hit2 is not None and hit2["pr_number"] == 4192
    link = "https://github.com/junebug-junie/Orion-Sapienform/pull/4192"
    assert match_pr_review_claim(f"review {link}")["pr_number"] == 4192
    # A link to a PR that holds a spec is work for Orion's turn, not a review ask.
    assert match_pr_review_claim(f"implement this {link}") is None


def test_a_pr_mention_that_is_not_an_ask_is_logged(caplog):
    import asyncio

    from scripts.pr_review_claim_chat import handle_pr_review_claim_chat

    with caplog.at_level("INFO", logger="orion-hub.pr_review_claim_chat"):
        assert asyncio.run(handle_pr_review_claim_chat("give me a review of PR #4192", correlation_id="c1")) is None
        assert asyncio.run(handle_pr_review_claim_chat("how are you")) is None
    lines = [r.getMessage() for r in caplog.records]
    assert lines == ["pr_review_claim_chat_not_an_ask number=4192 our_pr_link=False says_review=True chars=28 corr=c1"]


@pytest.mark.parametrize("prompt, claimed", [
    ("review PR #4192", True),
    ("implement this https://github.com/junebug-junie/Orion-Sapienform/pull/4192", False),
])
def test_an_ask_ends_the_turn_and_a_mention_reaches_orion(monkeypatch, prompt, claimed):
    import asyncio

    import scripts.api_routes as api_routes
    import scripts.main as hub_main
    from orion.hub import turn_orchestrator

    class _Bus:
        enabled = True

    class _Loop:
        async def claim_pr_review(self, **kwargs):
            return {"ok": True, "outcome": "started", "receipt": f"reviewing {kwargs['pr_number']}"}

    turns = []

    async def _turn(**kwargs):
        turns.append(kwargs)
        return [{"type": "final", "correlation_id": "c", "llm_response": "ok", "finalize_ran": True}]

    monkeypatch.setattr(api_routes.settings, "ORION_UNIFIED_TURN_ENABLED", True, raising=False)
    monkeypatch.setattr(api_routes.settings, "ORION_HARNESS_GOVERNOR_ENABLED", True, raising=False)
    monkeypatch.setattr(hub_main, "bus", _Bus(), raising=False)
    monkeypatch.setattr(hub_main, "harness_step_relay", None, raising=False)
    monkeypatch.setattr(hub_main, "rpc_bus", None, raising=False)
    monkeypatch.setattr(hub_main, "session_roundup_loop", _Loop(), raising=False)
    monkeypatch.setattr(turn_orchestrator, "execute_unified_turn", _turn)
    out = asyncio.run(api_routes.handle_chat_request(
        object(), {"mode": "orion", "messages": [{"role": "user", "content": prompt}]}, "sid-claim", no_write=True))
    assert (out.get("chat_route") == "pr_review_claim") is claimed
    assert bool(turns) is not claimed
