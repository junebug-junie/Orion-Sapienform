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


def test_a_fix_turn_reaches_its_shell_with_merging_refused(monkeypatch):
    """The real spawn, to the environment of the ``claude`` process. The runner's half is in orion/harness/tests/test_harness_runner.py,
    the shim's in tests/test_gh_shim.py."""
    import asyncio

    from orion.harness import fcc_motor, runner

    assert runner.is_gh_no_merge_request(SimpleNamespace(workflow=f"{ORION_PR_FIX_TAG}:orion-pr-fix-pr6024-r1"))
    for other in ("session_roundup:r1", "chat", None, "orion_pr_fixture:x"):
        assert not runner.is_gh_no_merge_request(SimpleNamespace(workflow=other))

    envs = []

    async def spawn(*_argv, env, **_kw):
        envs.append(env)
        raise FileNotFoundError("claude")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(fcc_motor, "_preflight_fcc_server", lambda *_a, **_kw: None)
    monkeypatch.setattr(fcc_motor, "load_fcc_env", lambda *_a: {"MODEL_HAIKU": "llamacpp/local"})
    monkeypatch.setattr(fcc_motor, "_maybe_render_mcp_config", lambda **_kw: None)
    monkeypatch.setenv("ORION_GH_NO_MERGE", "1")   # never inherited: each turn says it for itself

    async def turn(**kw):
        async for _ in fcc_motor.run_fcc_turn(
                prompt="p", fcc_model_label="MODEL_HAIKU", correlation_id="c", workspace="/tmp",
                fcc_server_url="http://127.0.0.1:8082", auth_token="t", claude_bin="claude", timeout_sec=30.0, **kw):
            pass

    asyncio.run(turn(gh_no_merge=True))
    asyncio.run(turn())
    assert [env.get("ORION_GH_NO_MERGE") for env in envs] == ["1", None]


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


def test_the_prompts_git_commands_leave_the_shared_checkout_alone(tmp_path):
    """The commands the prompt gives, run against real git. Orion's own branch is checked out in another folder with a
    commit nobody pushed, and the shared checkout has uncommitted work (Orion, PR #6041 r3 Q4)."""
    import re
    import subprocess

    branch = "feat/town"
    origin, fcc = tmp_path / "origin.git", tmp_path / "fcc"
    repo, held = fcc / "repo", fcc / "wt" / "held"

    def git(where, *args):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(where), *args],
                              check=True, capture_output=True, text=True).stdout.strip()

    def commit(where, name):
        (where / name).write_text(name)
        git(where, "add", name)
        git(where, "commit", "-qm", name)

    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    fcc.mkdir()
    git(tmp_path, "clone", "-q", str(origin), str(repo))
    git(repo, "checkout", "-qB", "main")
    commit(repo, "a.txt")
    git(repo, "push", "-q", "origin", "main", f"main:{branch}")
    git(repo, "worktree", "add", "-q", "-b", branch, str(held), f"origin/{branch}")
    commit(held, "never_pushed.txt")
    (repo / "a.txt").write_text("uncommitted")
    before = (git(repo, "status", "--porcelain"), git(repo, "branch", "--show-current"), git(repo, "rev-parse", "HEAD", branch))

    prompt = core.orion_pr_fix_prompt(thread={"thread_id": "t", "pr_number": 6024, "branch": branch, "title": "x"},
                                      review_text="1. x", roundup_id="session-roundup-20261229T0400")
    assert "checkout -B" not in prompt
    # The real sandbox path is replaced, so that this test can never touch it.
    commands = [c.replace("/mnt/orion-fcc", str(fcc)) for c in re.findall(r"`(git [^`]+|cd [^`]+)`", prompt)]
    make, enter, push, remove = commands
    folder = Path(enter.removeprefix("cd "))

    def sh(command, cwd):
        subprocess.run(["sh", "-ec", command], cwd=cwd, check=True, capture_output=True, text=True)

    sh(make, tmp_path)
    commit(folder, "fix.txt")
    fixed = git(folder, "rev-parse", "HEAD")
    sh(push, folder)
    sh(remove, folder)

    assert git(origin, "rev-parse", branch) == fixed and not folder.exists()
    assert before == (git(repo, "status", "--porcelain"), git(repo, "branch", "--show-current"), git(repo, "rev-parse", "HEAD", branch))
    assert (repo / "a.txt").read_text() == "uncommitted" and (held / "never_pushed.txt").exists()


def test_the_brief_is_registered():
    from orion.schemas.registry import resolve

    assert resolve("OrionPrFixBriefV1") is OrionPrFixBriefV1
