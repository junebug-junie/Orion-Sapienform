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
    assert ask(f"cd /somewhere && {gate.OVERRIDE}=1 gh issue comment 5 --body '{CHAT}'", guard) is None


@pytest.mark.parametrize("command", [
    f"gh pr comment 5 --body-file - <<'EOF'\n{gate.OVERRIDE}=1 gh pr create\nZephrine\nEOF",
    f"{gate.OVERRIDE}=1 ls; gh pr comment 5 --body 'Zephrine'",
    f"{gate.OVERRIDE}=1 gh pr view 5; gh pr comment 5 --body 'Zephrine'",
])
def test_the_override_counts_only_in_front_of_the_post(guard, command):
    assert "private name" in ask(command, guard)


@pytest.mark.parametrize("command", [
    'echo "--- gh state --- $(date)"',
    'grep -rn "gh pr comment" $HOME/x',
    "PR=5; gh pr ready $PR",
    "gh api graphql -f query='query($n:Int!){repository{id}}' -F n=5",
    "git commit -m \"$(cat <<'EOF'\nfix: the gh shim\nEOF\n)\"",
])
def test_commands_that_post_no_text_are_left_alone(command):
    assert gate.decide({"tool_input": {"command": command}}, guard_loader=lambda: pytest.fail("loaded")) is None


@pytest.mark.parametrize("command", [
    "gh api -X PATCH repos/o/r/pulls/5 -fbody='Zephrine'",
    "gh pr close 5 -c 'Zephrine'",
    "gh issue create --title 'Zephrine' --body x",
    "gh pr comment 5 --body-file - <<'EOF'\nZephrine\nEOF",
    "gh api graphql -f query='mutation{a}' -f body='Zephrine'",
])
def test_each_way_to_post_is_read(guard, command):
    assert "private name" in ask(command, guard)


def test_text_from_commits_and_a_push_that_skips_the_check_are_held(guard):
    assert "--fill" in ask("gh pr create --draft --fill --head other", guard)
    assert "skips the check" in ask("git push --no-verify origin work", guard)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    for key, value in {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_AUTHOR_NAME": "a", "GIT_AUTHOR_EMAIL": "a@b.invalid",
                       "GIT_COMMITTER_NAME": "a", "GIT_COMMITTER_EMAIL": "a@b.invalid"}.items():
        monkeypatch.setenv(key, value)
    here = tmp_path / "here"

    def run(*args):
        return subprocess.run(["git", *args], cwd=here if here.exists() else tmp_path, check=True, capture_output=True, text=True).stdout.strip()

    run("init", "-q", "-b", "work", str(here))
    run("commit", "-q", "--allow-empty", "-m", "Zephrine is in an old, public message")
    run("remote", "add", "origin", "https://github.invalid/o/r.git")
    run("update-ref", "refs/remotes/origin/work", "HEAD")
    monkeypatch.chdir(here)
    return run


def pushed(run, ref, guard, public=lambda found: set()):
    return gate.decide_push("origin", "https://github.invalid/o/r.git", [[ref, run("rev-parse", ref), "refs/heads/x", "0" * 40]],
                            guard_loader=lambda: guard, public=public)


def test_a_push_is_judged_by_what_it_sends(guard, repo):
    repo("commit", "-q", "--allow-empty", "-m", "fix: a plain message")
    assert pushed(repo, "refs/heads/work", guard) is None
    repo("checkout", "-q", "-b", "other")
    repo("commit", "-q", "--allow-empty", "-m", f"fix: {CHAT}")
    repo("checkout", "-q", "work")
    assert pushed(repo, "refs/heads/work", guard) is None          # what is checked out does not matter
    assert "Juniper's chat" in pushed(repo, "refs/heads/other", guard)
    assert pushed(repo, "refs/heads/other", guard, public=set) is None
    repo("commit", "-q", "--allow-empty", "-m", "fix: Zephrine at the door")
    said = pushed(repo, "refs/heads/work", guard)
    assert "message of commit" in said and "Zephrine" not in said


def test_a_push_without_a_database_is_held_and_a_delete_is_not(repo):
    def broken():
        raise MeshEdgeUnavailable("the database did not answer")

    sha = repo("rev-parse", "HEAD")
    url = "https://github.invalid/o/r.git"
    assert "did not answer" in gate.decide_push("origin", url, [["r", sha, "refs/heads/x", "0" * 40]], guard_loader=broken)
    assert gate.decide_push("origin", url, [["(delete)", "0" * 40, "refs/heads/x", sha]], guard_loader=broken) is None


@pytest.mark.parametrize("session, stops", [("1", True), ("", False)])
def test_gits_own_hook_runs_the_check_for_a_session_only(tmp_path, repo, monkeypatch, session, stops):
    """The real pre-push script, in a repo whose check says no."""
    (tmp_path / "here" / "scripts" / "hooks").mkdir(parents=True)
    (tmp_path / "here" / "scripts" / "hooks" / "public_text_gate.py").write_text(
        "import sys\nassert sys.argv[1:] == ['--pre-push', 'origin', 'u'] and sys.stdin.read().split()[0] == 'r'\nraise SystemExit(2)\n")
    monkeypatch.setenv("CLAUDECODE", session)
    done = subprocess.run(["sh", str(ROOT / "scripts" / "git_hooks" / "pre-push"), "origin", "u"], input="r s t u\n", text=True,
                          capture_output=True, timeout=60)
    assert (done.returncode != 0) is stops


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
