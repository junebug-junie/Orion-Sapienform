"""Chat-driven PR review claim on SessionRoundupLoop (Phase 1)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

HUB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = HUB_ROOT.parents[1]
for _p in (str(REPO_ROOT), str(HUB_ROOT), str(HUB_ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from orion.session_threads import core  # noqa: E402
from scripts import session_roundup_loop as srl  # noqa: E402
from test_session_roundup_loop import BOTH, run, send_pr, state  # noqa: E402

# Do not purge sys.modules["scripts*"] here: in the full Hub suite that leaves
# session_thread_routes.store pointing at a different module object than FakeStore
# patches (PR #4729 CI: AttributeError pool.fetchrow on a dummy object).
# Hub path isolation belongs to tests/conftest.py.


@pytest.mark.parametrize("mode", BOTH)
def test_claim_cancels_newest_held_and_forces_target(mode, monkeypatch):
    async def scenario(w):
        w.loop = w.make_loop(max_concurrent=3, interval_sec=3600.0)
        older = await send_pr(w, pr=101, body="older held")
        w.clock.advance(hours=1)
        newer = await send_pr(w, pr=102, body="newer held")
        reading = await send_pr(w, pr=100, body="will read")
        # Occupy a claim slot as reading without submitting a durable round (fake-friendly).
        if mode == "fake":
            w.store.threads[reading["thread"]["thread_id"]].update(
                status=core.STATUS_READING, last_roundup_id="session-roundup-20260101T000000Z")
        else:
            await w.pool.execute(
                "UPDATE orion_session_thread SET status = $2, last_roundup_id = $3, updated_at = now() "
                "WHERE thread_id = $1",
                reading["thread"]["thread_id"], core.STATUS_READING, "session-roundup-20260101T000000Z")

        async def ensure(_pool, pr_number, *, requested_by):
            sent = await send_pr(w, pr=pr_number, body="claim me")
            return {"ok": True, "thread": sent["thread"], "created": True}

        monkeypatch.setattr(w.loop, "_ensure_pr_thread_for_claim", ensure)
        result = await w.loop.claim_pr_review(pr_number=200, requested_by="test")
        assert result["ok"] is True
        assert result["canceled"]["pr_number"] == 102
        assert result["canceled"]["thread_id"] == newer["thread"]["thread_id"]

        newer_after, _ = await state(w, newer["thread"]["thread_id"])
        older_after, _ = await state(w, older["thread"]["thread_id"])
        target_after, _ = await state(w, result["thread_id"])
        assert newer_after["status"] == core.STATUS_DEFERRED
        assert older_after["status"] == core.STATUS_HELD
        assert target_after["status"] in (core.STATUS_READING, core.STATUS_HELD)
        assert result["forced"] or result["thread_id"] in w.loop._force_claims

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_claim_over_allots_when_three_reading(mode, monkeypatch):
    async def scenario(w):
        w.loop = w.make_loop(max_concurrent=3, interval_sec=3600.0)
        for i, pr in enumerate((1, 2, 3), start=1):
            sent = await send_pr(w, pr=pr, body=f"reading {pr}")
            rid = f"session-roundup-2026010{i}T000000Z"
            if mode == "fake":
                w.store.threads[sent["thread"]["thread_id"]].update(
                    status=core.STATUS_READING, last_roundup_id=rid)
            else:
                await w.pool.execute(
                    "UPDATE orion_session_thread SET status = $2, last_roundup_id = $3, updated_at = now() "
                    "WHERE thread_id = $1",
                    sent["thread"]["thread_id"], core.STATUS_READING, rid)

        async def ensure(_pool, pr_number, *, requested_by):
            sent = await send_pr(w, pr=pr_number, body="over allot me")
            return {"ok": True, "thread": sent["thread"], "created": True}

        monkeypatch.setattr(w.loop, "_ensure_pr_thread_for_claim", ensure)
        result = await w.loop.claim_pr_review(pr_number=99, requested_by="test", allow_over_allot=True)
        assert result["ok"] is True
        assert result["canceled"] is None
        assert result["over_allot"] is True
        assert result["forced"] or result["thread_id"] in w.loop._force_claims

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_claim_under_cap_no_cancel(mode, monkeypatch):
    async def scenario(w):
        w.loop = w.make_loop(max_concurrent=3, interval_sec=3600.0)
        sent = await send_pr(w, pr=10, body="only one")
        result = await w.loop.claim_pr_review(pr_number=10, requested_by="test")
        assert result["ok"] is True
        assert result["canceled"] is None
        assert result["over_allot"] is False
        after, _ = await state(w, sent["thread"]["thread_id"])
        assert after["status"] in (core.STATUS_READING, core.STATUS_HELD)

    run(mode, monkeypatch, scenario)


@pytest.mark.parametrize("mode", BOTH)
def test_deferred_threads_are_not_roundup_candidates(mode, monkeypatch):
    async def scenario(w):
        w.loop = w.make_loop(max_concurrent=3, interval_sec=60.0)
        sent = await send_pr(w, pr=7, body="defer me")
        tid = sent["thread"]["thread_id"]
        await srl.defer_thread(w.pool, tid)
        after, _ = await state(w, tid)
        assert after["status"] == core.STATUS_DEFERRED
        held = await srl.threads_with_status(w.pool, core.STATUS_HELD)
        assert tid not in {t["thread_id"] for t in held}
        w.clock.advance(minutes=2)
        tick = await w.loop.tick()
        assert tick.get("skipped") in ("nothing_held", "nothing_due", "nothing_started") or not tick.get("started")

    run(mode, monkeypatch, scenario)


def test_match_pr_review_claim_requires_number():
    from scripts.pr_review_claim_chat import match_pr_review_claim

    assert match_pr_review_claim("how are you") is None
    assert match_pr_review_claim("review this pr") is None
    hit = match_pr_review_claim("hey orion review PR #4192")
    assert hit is not None and hit["pr_number"] == 4192
    hit2 = match_pr_review_claim("Orion, review #4192")
    assert hit2 is not None and hit2["pr_number"] == 4192
