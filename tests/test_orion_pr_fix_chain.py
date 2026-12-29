"""Tests for Orion's fresh-session PR self-fix workflow and Hub chaining."""
from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "services" / "orion-hub" / "scripts"))
sys.path.insert(0, str(ROOT / "services" / "orion-durable-runs"))

from orion.harness.runner import is_gh_read_only_request  # noqa: E402
from orion.schemas.durable_run import DurableRunRequestV1  # noqa: E402
from orion.schemas.orion_pr_fix_run import (  # noqa: E402
    ORION_PR_FIX_STEP_KEY, ORION_PR_FIX_TAG, ORION_PR_FIX_WORKFLOW,
    OrionPrFixBriefV1, orion_pr_fix_run_id, orion_pr_fix_session_id,
)
from orion.schemas.resource_admission import ResourceRequirementV1  # noqa: E402
from orion.session_threads import core  # noqa: E402
import session_roundup_loop as srl  # noqa: E402


def test_orion_pr_fix_brief_validates_in_durable_run_request():
    run_id = orion_pr_fix_run_id(6024, "session-roundup-20261229T0400")
    req = DurableRunRequestV1(
        run_id=run_id,
        workflow=ORION_PR_FIX_WORKFLOW,
        correlation_id="corr-6024",
        brief=OrionPrFixBriefV1(
            pr_fix=ORION_PR_FIX_WORKFLOW,
            run_id=run_id,
            thread_id="t12345",
            pr_number=6024,
            branch="feat/town-legalresults-goal-rank",
            prompt="Fix PR #6024",
            session_id=orion_pr_fix_session_id(run_id),
            timeout_sec=1800.0,
        ),
        admission=ResourceRequirementV1(
            preferred_lane="agent",
            resource="llm.route.agent",
            priority="system",
            deadline_at=datetime.now(timezone.utc) + timedelta(hours=2),
        ),
    )
    assert req.workflow == "orion_pr_fix.orion_turn"
    assert req.brief.session_id == f"orion_{run_id}"


def test_orion_pr_fix_turn_is_writable_while_roundup_stays_read_only():
    assert is_gh_read_only_request(SimpleNamespace(workflow="session_roundup:r1")) is True
    assert is_gh_read_only_request(SimpleNamespace(workflow=f"{ORION_PR_FIX_TAG}:orion-pr-fix-pr6024-r1")) is False
    assert is_gh_read_only_request(SimpleNamespace(workflow=ORION_PR_FIX_WORKFLOW)) is False


def test_core_marks_orion_authored_pr_and_builds_fix_prompt():
    thread = {
        "thread_id": "abc123",
        "pr_number": 6024,
        "pr_author": "orion-sapienform",
        "branch": "feat/town-legalresults-goal-rank",
        "title": "feat(aitown): goal rank",
        "pr_state": "open",
    }
    assert core.is_orion_authored_pr(thread) is True
    assert core.is_orion_authored_pr({**thread, "pr_author": "junebug-junie"}) is False

    section = core.thread_section(thread, [{"speaker": "session", "body": "diff", "meta": {}}])
    assert "YOU AUTHORED THIS PULL REQUEST (orion-sapienform)" in section
    assert "safe sandbox design principles" in section

    prompt = core.orion_pr_fix_prompt(
        thread=thread, review_text="1. Claim is unsupported.", roundup_id="session-roundup-20261229T0400",
        work_minutes=45,
    )
    assert "PR #6024" in prompt
    assert "feat/town-legalresults-goal-rank" in prompt
    assert "check_orion_pr_sandbox.py --force" in prompt
    assert "1. Claim is unsupported." in prompt


def test_hub_chains_and_polls_orion_pr_fix_turn():
    submitted = []
    commented = []
    intakes = []
    run_state = {"status": "running"}

    class FakeDurable:
        async def submit(self, payload):
            submitted.append(payload)
            return 202, {"ok": True}

        async def get_run(self, run_id):
            return dict(run_state)

    class FakeCommenter:
        async def post(self, pr_number, body, *, branch=None, receipt=None):
            commented.append((pr_number, branch, body))
            return f"https://github.com/o/r/pull/{pr_number}#issuecomment-1"

    loop = srl.SessionRoundupLoop(
        enabled=True,
        pool_provider=lambda: object(),
        durable_client=FakeDurable(),
        commenter=FakeCommenter(),
        pr_comments=True,
        orion_pr_fix_enabled=True,
    )

    async def fake_intake(**kwargs):
        intakes.append(kwargs)
        return {"thread": {"thread_id": kwargs["thread_id"]}}

    loop.intake = fake_intake  # type: ignore[method-assign]

    thread = {
        "thread_id": "t6024",
        "pr_number": 6024,
        "pr_author": "orion-sapienform",
        "branch": "feat/town-legalresults-goal-rank",
        "title": "feat(aitown): goal rank",
        "pr_state": "open",
    }

    async def scenario():
        run_id = await loop._submit_orion_pr_fix(
            object(), thread=thread, review_text="1. Fix claim.", roundup_id="session-roundup-20261229T0400"
        )
        assert run_id is not None
        assert len(submitted) == 1
        assert submitted[0]["workflow"] == ORION_PR_FIX_WORKFLOW

        # While still running, nothing is applied yet.
        res1 = await loop._poll_orion_pr_fixes(object())
        assert res1 == [{"orion_pr_fix": run_id, "status": "running"}]
        assert intakes == []

        # Once completed, Hub posts the fix summary to the thread (re-holding it) and to the PR.
        run_state.update({
            "status": "completed",
            "state": {"step_outputs": {ORION_PR_FIX_STEP_KEY: {"text": "Fixed in commit abc1234. Thanks @claude for #6024."}}},
        })
        res2 = await loop._poll_orion_pr_fixes(object())
        assert res2 == [{"orion_pr_fix": run_id, "status": "applied"}]
        assert len(intakes) == 1
        assert intakes[0]["session_id"] == "orion-pr-fix"
        assert "abc1234" in intakes[0]["body"]
        assert len(commented) == 1
        assert commented[0][0] == 6024
        # Mentions and issue refs are defanged so PR comments never trigger @claude or ping users.
        assert "@claude" not in commented[0][2]
        assert "@\u200bclaude" in commented[0][2]
        assert "#\u200b6024" in commented[0][2]

    asyncio.run(scenario())


def test_registry_and_concurrent_fix_guard():
    from orion.schemas.registry import resolve

    assert resolve("OrionPrFixBriefV1") is OrionPrFixBriefV1

    submitted = []

    class FakeDurable:
        async def submit(self, payload):
            submitted.append(payload)
            return 202, {"ok": True}

    loop = srl.SessionRoundupLoop(
        enabled=True,
        pool_provider=lambda: object(),
        durable_client=FakeDurable(),
        pr_comments=True,
        orion_pr_fix_enabled=True,
    )
    thread = {
        "thread_id": "t6024",
        "pr_number": 6024,
        "pr_author": "orion-sapienform",
        "branch": "feat/town-legalresults-goal-rank",
        "title": "feat(aitown): goal rank",
        "pr_state": "open",
    }

    async def scenario():
        first = await loop._submit_orion_pr_fix(
            object(), thread=thread, review_text="1. Fix.", roundup_id="session-roundup-20261229T0400"
        )
        second = await loop._submit_orion_pr_fix(
            object(), thread=thread, review_text="1. Fix again.", roundup_id="session-roundup-20261229T0405"
        )
        assert first is not None
        assert second is None
        assert len(submitted) == 1

    asyncio.run(scenario())
