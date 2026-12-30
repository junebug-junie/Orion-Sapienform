"""The posting check for coding sessions (scripts/hooks/public_text_gate.py). All names and messages here are made up."""
from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "hooks"))

import public_text_gate as gate  # noqa: E402
from orion.memory.mesh_edge import MeshEdgeGuard, MeshEdgeUnavailable, chat_guard  # noqa: E402
from orion.privacy.public_text import name_hashes  # noqa: E402

CHAT = "we are driving the blue canoe to the lighthouse on thursday night"
MEMORY = "Juniper told me the old lighthouse keeper taught her how to mend nets."
COMMAND = "docker exec -i some-box psql -U someone -d somewhere -c now"


@pytest.fixture
def guard():
    base = MeshEdgeGuard.from_texts([("episode_memory:1", MEMORY)])
    return dataclasses.replace(base, chat=chat_guard([CHAT, COMMAND], ["trip to Quillon Bay"]), names=name_hashes(["Zephrine"]))


def ask(command, guard, cwd=None, public=lambda found: set()):
    return gate.decide({"tool_name": "Bash", "tool_input": {"command": command}, "cwd": str(cwd) if cwd else None},
                       guard_loader=lambda: guard, public=public)


def test_a_clean_post_goes_out(guard):
    assert ask("gh pr comment 5 --body 'The test is green and the fix is on the branch.'", guard) is None


@pytest.mark.parametrize("body, why", [
    ("She said: " + CHAT, "Juniper's chat"),
    ("Her trip to Quillon Bay was in the prompt.", "Juniper's chat"),
    (MEMORY, "stored memories"),
    ("The card shows Zephrine at the door.", "private name"),
])
def test_private_words_in_a_body_file_are_held(guard, tmp_path, body, why):
    (tmp_path / "body.md").write_text(body)
    said = ask(f"gh pr create --draft --title t --body-file {tmp_path}/body.md", guard)
    assert said and why in said


def test_the_refusal_never_repeats_a_name(guard):
    assert "Zephrine" not in ask("gh issue comment 5 --body 'Zephrine was here'", guard)


def test_words_that_are_public_already_go_out(guard):
    post = f"gh issue comment 5 --body 'Run {COMMAND}'"
    assert ask(post, guard)
    assert ask(post, guard, public=set) is None


def test_public_words_do_not_hide_private_ones(guard):
    post = f"gh issue comment 5 --body 'Run {COMMAND}. {CHAT}'"
    assert "canoe" in ask(post, guard, public=lambda found: {r for r in found if "docker" in r or "psql" in r})


def test_the_repo_is_searched_once_for_each_kind_of_text(guard):
    """A search takes seconds. One for each match made a long post outlast the hook, and then it goes out unchecked."""
    asked = []
    ask(f"gh issue comment 5 --body '{CHAT}. {MEMORY}'", guard, public=lambda found: asked.append(found) or set(found))
    assert len(asked) == 2 and len(asked[0]) > 3


def test_a_long_copy_is_held_without_a_search(monkeypatch):
    monkeypatch.setattr(gate, "git", lambda *a: pytest.fail("searched"))
    assert gate.already_public([f"run {i}" for i in range(gate.MOST_RUNS + 1)]) == set()


def test_already_public_reads_origin_main(monkeypatch):
    seen = []

    def fake(cwd, *args):
        seen.append(args)
        return subprocess.CompletedProcess(args, 0, "  Run it on an old, slow box by the door-way first\n", "")

    monkeypatch.setattr(gate, "git", fake)
    runs = ["on a old slow box by a door", "words that are nowhere in a repo at all"]
    assert gate.already_public(runs) == {runs[0]}
    assert "origin/main" in seen[0]


def test_text_built_at_run_time_is_held(guard):
    assert "when it runs" in ask('gh pr comment 5 --body "$(cat notes.md)"', guard)


def test_a_missing_body_file_is_held(guard, tmp_path):
    assert "could not be read" in ask(f"gh pr comment 5 --body-file {tmp_path}/none.md", guard)


def test_no_database_holds_a_post_and_nothing_else():
    def broken():
        raise MeshEdgeUnavailable("the database did not answer")

    def call(command):
        return gate.decide({"tool_input": {"command": command}}, guard_loader=broken)

    assert "did not answer" in call("gh pr comment 5 --body 'hello there'")
    assert call("gh pr view 5") is None
    assert call("ls -la && git status") is None


def test_the_override_lets_one_command_out(guard):
    assert ask(f"{gate.OVERRIDE}=1 gh issue comment 5 --body '{CHAT}'", guard) is None
    assert ask(f"gh issue comment 5 --body '{gate.OVERRIDE}=1x {CHAT}'", guard)


@pytest.fixture
def repo(tmp_path):
    def run(*args, cwd):
        subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                       env={**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_AUTHOR_NAME": "a", "GIT_AUTHOR_EMAIL": "a@b.invalid",
                            "GIT_COMMITTER_NAME": "a", "GIT_COMMITTER_EMAIL": "a@b.invalid"})

    far, here = tmp_path / "far.git", tmp_path / "here"
    run("init", "-q", "--bare", str(far), cwd=tmp_path)
    run("init", "-q", "-b", "work", str(here), cwd=tmp_path)
    run("remote", "add", "origin", str(far), cwd=here)

    def commit(message, push=False):
        run("commit", "-q", "--allow-empty", "--no-verify", "-m", message, cwd=here)
        if push:
            run("push", "-q", "--no-verify", "origin", "work", cwd=here)

    return here, commit


def test_a_push_is_judged_by_its_new_commit_messages(guard, repo):
    here, commit = repo
    commit("Zephrine is in an old message", push=True)
    commit("fix: a plain message")
    assert ask("git push origin work", guard, cwd=here) is None
    commit("fix: Zephrine at the door")
    assert "commit message" in ask("git push origin work", guard, cwd=here)
    assert "commit message" in ask(f"cd {here} && git push", guard, cwd="/")
    assert "commit message" in ask(f"git -C {here} push -u origin work", guard, cwd="/")


def test_a_push_from_no_repo_is_held(guard, tmp_path):
    assert "could not be read" in ask("git push", guard, cwd=tmp_path)


def test_the_hook_process_lets_other_commands_through():
    for payload in ({"tool_name": "Bash", "tool_input": {"command": "ls"}}, {"tool_name": "Read", "tool_input": {}}):
        done = subprocess.run([sys.executable, gate.__file__], input=json.dumps(payload), text=True, capture_output=True, timeout=60)
        assert (done.returncode, done.stderr) == (0, "")


def test_the_hook_process_holds_a_post_when_the_database_is_away():
    payload = {"tool_name": "Bash", "tool_input": {"command": "gh pr comment 5 --body 'hello there'"}}
    done = subprocess.run([sys.executable, gate.__file__], input=json.dumps(payload), text=True, capture_output=True, timeout=60,
                          env={**os.environ, "ORION_MESH_EDGE_PG_DSN": "postgresql://nobody:x@127.0.0.1:1/none"})
    assert done.returncode == 2 and gate.MARKER in done.stderr


def test_it_is_installed_for_sessions():
    hooks = json.loads((ROOT / ".claude" / "settings.json").read_text())["hooks"]["PreToolUse"]
    ours = [h for group in hooks if group["matcher"] == "Bash" for h in group["hooks"] if "public_text_gate.py" in h["command"]]
    assert len(ours) == 1 and ours[0]["timeout"] >= 120   # a hook that runs out of time lets the command through
