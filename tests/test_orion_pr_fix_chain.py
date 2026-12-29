"""Orion's fix turn on their own pull request: the brief, the writable turn, the prompt. The lifecycle in Hub is tested in
services/orion-hub/tests/test_session_orion_pr_fix.py, the durable run in services/orion-durable-runs/tests/test_orion_pr_fix_graph.py."""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orion.harness.runner import is_gh_read_only_request  # noqa: E402
from orion.schemas.durable_run import DurableRunRequestV1  # noqa: E402
from orion.schemas.orion_pr_fix_run import (  # noqa: E402
    ORION_PR_FIX_TAG, ORION_PR_FIX_WORKFLOW,
    OrionPrFixBriefV1, orion_pr_fix_run_id, orion_pr_fix_session_id,
)
from orion.schemas.resource_admission import ResourceRequirementV1  # noqa: E402
from orion.session_threads import core  # noqa: E402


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


def test_the_brief_is_registered():
    from orion.schemas.registry import resolve

    assert resolve("OrionPrFixBriefV1") is OrionPrFixBriefV1
