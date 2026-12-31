"""The posting check for coding sessions (scripts/hooks/public_text_gate.py). All names and messages here are made up."""
from __future__ import annotations

import dataclasses
import io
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


@pytest.fixture(autouse=True)
def a_log_of_its_own(tmp_path, monkeypatch):
    """No test may write to the real list of what went out unchecked."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(gate, "LOG", tmp_path / ".orion" / "public_text_gate.log")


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
    f"{gate.OVERRIDE}=1 gh pr view 5 && (gh pr comment 5 --body Zephrine)",
    f"{gate.OVERRIDE}=1 gh pr comment 4 --body ok && timeout 60 gh pr comment 5 --body Zephrine",
    f"{gate.OVERRIDE}=1 gh pr comment 4 --body ok; if true; then gh pr comment 5 --body Zephrine; fi",
    f"{gate.OVERRIDE}=1 gh pr comment 4 --body ok; bash -c 'gh pr comment 5 --body Zephrine'",
    f"{gate.OVERRIDE}=1 gh pr comment 4 --body ok; curl https://api.github.com/repos/o/r/issues/5/comments -d Zephrine",
])
def test_the_override_counts_only_in_front_of_the_post(guard, command):
    assert "private name" in ask(command, guard)


@pytest.mark.parametrize("command", [
    'echo "--- gh state --- $(date)"',
    'grep -rn "gh pr comment" $HOME/x',
    "PR=5; gh pr ready $PR",
    "gh pr ready $PR; ls -t $HOME",
    "for c in a b; do docker exec $c sh -c 'env; which claude gh git'; docker inspect $c --format x; done",
    "gh project item-add 1 --owner o --url $URL",
    'echo "gh pr comment 5 --body Zephrine"',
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
    "gh api graphql -f query='query{viewer{login}}' && gh pr comment 5 --body 'Zephrine'",
    "gh pr comment 5 --body 'Zephrine'; gh api graphql -f query='query{viewer{login}}'",
    "gh pr comment 5 '--body' 'Zephrine'",
    "gh label create Zephrine",
    "gh issue edit 5 --add-label Zephrine",
    "gh issue edit 5 --milestone Zephrine",
    "gh repo create Zephrine",
    "for n in 1 2; do gh pr comment $n --body 'Zephrine'; done",
    "bash -c \"gh pr comment 5 --body 'Zephrine'\"",
])
def test_each_way_to_post_is_read(guard, command):
    assert "private name" in ask(command, guard)


def test_text_from_commits_and_a_push_that_skips_the_check_are_held(guard):
    for command in ("gh pr create --draft --fill --head other", "gh pr create --draft \\\n --fill", "gh pr create -df", "gh pr new --fill",
                    "gh -R o/r pr create --fill", "gh pr create --title 'a; b' --fill-first"):
        assert "--fill" in ask(command, guard), command


@pytest.mark.parametrize("command", [
    "git push --no-verify origin work", "rtk git push --no-verify", "rtk proxy git push --no-verify", "while ! git push --no-verify; do sleep 1; done",
    "CLAUDECODE= git push", "env -u CLAUDECODE git push", "unset CLAUDECODE; git push", "export CLAUDECODE=0 && git push origin work",
    "git config core.hooksPath /dev/null && git push", "git config --unset core.hooksPath; git push",
])
def test_a_push_that_skips_the_check_is_held(guard, command):
    assert "skips the check" in ask(command, guard)


@pytest.mark.parametrize("command", [
    "git push -u origin work", "rtk git push", "git config core.hooksPath; git push", "echo $CLAUDECODE; git push",
    "git commit -m 'a push with CLAUDECODE= or --no-verify is held' && git push",
])
def test_an_ordinary_push_is_left_to_gits_hook(command):
    assert gate.decide({"tool_input": {"command": command}}, guard_loader=lambda: pytest.fail("loaded")) is None


@pytest.mark.parametrize("command", [
    "PR=5; gh pr comment $PR --body-file {f}",
    "gh pr comment 5 --body-file {f} && echo done $(date)",
    "gh pr comment 5 --body 'use `foo` and $HOME now'",
    "gh api graphql -f query='mutation($id:ID!){{x(id:$id)}}' -f id=abc",
    "gh api repos/o/r/issues/$N/comments -f body='fine'",
    "gh pr comment $PR --body 'then run gh pr create --body-file x'",
    "gh pr create --draft --title t --body-file {f} | tail -1",
])
def test_a_variable_that_is_no_text_does_not_hold_a_post(guard, tmp_path, command):
    (tmp_path / "body.md").write_text("The test is green.")
    assert ask(command.format(f=tmp_path / "body.md") if "{f}" in command else command.replace("{{", "{").replace("}}", "}"), guard) is None


@pytest.mark.parametrize("command", [
    'gh pr comment 5 --body "$B"', "gh pr comment 5 -b$B", 'gh pr comment 5 "${ARGS[@]}"', "gh pr comment 5 $ARGS", "gh label create $L",
    'echo "$B" | gh pr comment 5 --body-file -', 'echo "$B" > /tmp/f.md; gh pr comment 5 --body-file /tmp/f.md',
    "gh pr comment 5 --body-file - <<EOF\n$B\nEOF", "bash -c 'gh pr comment 5 --body \"$(cat f)\"'", "gh pr comment 5 --body-file $F",
    "gh pr comment 5 --body \"it's $B, isn't it\"", "gh pr comment 5 --body $(cat f)",
    "cat > /tmp/f.md <<EOF\n$B\nEOF\ngh pr comment 5 --body-file /tmp/f.md", "curl https://api.github.com/x -d \"$B\"",
])
def test_text_from_a_variable_is_held(guard, command):
    assert "when it runs" in ask(command, guard)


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


def pushed(run, ref, guard, public=lambda found: set(), own=()):
    return gate.decide_push("origin", "https://github.invalid/o/r.git", [[ref, run("rev-parse", ref), "refs/heads/x", "0" * 40]],
                            guard_loader=lambda: guard, own_loader=lambda: MeshEdgeGuard.from_texts(own, min_words=8), public=public)


def test_a_line_of_a_letter_in_a_test_or_a_document_is_held(guard, repo):
    """PR #6110, 2026-12-31: a test held a line of a real letter. It named nobody, so no check saw it. Words invented."""
    own = [("letter", "The old kettle sang twice before anyone in the lighthouse came down for it.")]
    (Path(repo("rev-parse", "--show-toplevel")) / "tests").mkdir(exist_ok=True)
    held = Path(repo("rev-parse", "--show-toplevel")) / "tests" / "test_kettle.py"
    held.write_text('LETTER = "The old kettle sang twice before anyone in the lighthouse came down for it."\n')
    repo("add", "-A")
    repo("commit", "-q", "-m", "test: a kettle")
    said = pushed(repo, "refs/heads/work", guard, own=own)
    assert "of Orion's in tests/test_kettle.py" in said and "made-up words" in said
    assert pushed(repo, "refs/heads/work", guard, own=own, public=set) is None, "words that are public already are let through"
    assert pushed(repo, "refs/heads/work", guard) is None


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


def test_chat_words_in_a_pushed_document_are_held(guard, repo):
    def add(name, text):
        Path(name).write_text(text + "\n")
        repo("add", name)
        repo("commit", "-q", "-m", "docs: a page")

    add("code.py", f"# {CHAT}")                 # code is not read for chat words
    add("notes.md", f"The keeper's story: {MEMORY}")      # nor a document for memories
    assert pushed(repo, "refs/heads/work", guard) is None
    add("page.md", f"She said: {CHAT}")
    said = pushed(repo, "refs/heads/work", guard)
    assert "Juniper's chat in page.md" in said
    assert pushed(repo, "refs/heads/work", guard, public=set) is None
    repo("rm", "-q", "page.md")
    repo("commit", "-q", "-m", "docs: drop the page")
    assert "page.md" in pushed(repo, "refs/heads/work", guard)     # the old commit still goes out


def test_a_commit_the_remote_branch_has_is_not_judged_again(guard, repo):
    """The clone never fetched that branch, but git tells the hook where it stands."""
    repo("commit", "-q", "--allow-empty", "-m", f"fix: {CHAT}")
    there = repo("rev-parse", "HEAD")
    repo("commit", "-q", "--allow-empty", "-m", "fix: a plain message")

    def push(remote_sha):
        return gate.decide_push("origin", "https://github.invalid/o/r.git", [["refs/heads/work", repo("rev-parse", "HEAD"), "refs/heads/x", remote_sha]],
                                guard_loader=lambda: guard, public=lambda found: set())

    assert push(there) is None
    assert "Juniper's chat" in push("0" * 40) and "Juniper's chat" in push("1" * 40)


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
        "import json, sys\nopen('got.json', 'w').write(json.dumps([sys.argv[1:], sys.stdin.read()]))\nraise SystemExit(2)\n")
    monkeypatch.setenv("CLAUDECODE", session)
    done = subprocess.run(["sh", str(ROOT / "scripts" / "git_hooks" / "pre-push"), "origin", "u"], input="r s t u\n", text=True,
                          capture_output=True, timeout=60)
    assert (done.returncode != 0) is stops
    got = tmp_path / "here" / "got.json"
    assert (json.loads(got.read_text()) if stops else got.exists()) == ([["--pre-push", "origin", "u"], "r s t u\n"] if stops else False)


def test_orions_own_push_is_not_judged_by_this_check(tmp_path, repo, monkeypatch):
    """Their container runs the repo's hook after their own check, and Claude Code sets CLAUDECODE there too."""
    (tmp_path / "here" / "scripts" / "hooks").mkdir(parents=True)
    (tmp_path / "here" / "scripts" / "hooks" / "public_text_gate.py").write_text("raise SystemExit(2)\n")
    monkeypatch.setenv("CLAUDECODE", "1")
    push = ["sh", str(ROOT / "scripts" / "git_hooks" / "pre-push"), "origin", "u"]
    assert subprocess.run(push, input="r s t u\n", text=True, capture_output=True, timeout=60).returncode == 1
    dockerfile = (ROOT / "services" / "orion-harness-governor" / "Dockerfile").read_text()
    place = dockerfile.split("GIT_CONFIG_VALUE_0=")[1].split()[0]
    for key, value in {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "core.hooksPath", "GIT_CONFIG_VALUE_0": place}.items():
        monkeypatch.setenv(key, value)
    assert subprocess.run(push, input="r s t u\n", text=True, capture_output=True, timeout=60).returncode == 0


def test_a_word_listed_for_files_holds_a_post_and_leaves_orions_list_alone(guard, tmp_path, monkeypatch):
    from orion.privacy.public_text import load_hashes

    listed = tmp_path / gate.FILES_LIST
    listed.parent.mkdir(parents=True)
    (word,) = name_hashes(["Yandrel"])
    listed.write_text(f"{word}\nallow {word} town/*\n")
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    assert "private name" in ask("gh pr comment 5 --body 'yandrel'", guard)
    assert word not in load_hashes() and (word, "town/*") in gate.listed()[1]


def test_a_push_typed_at_a_terminal_is_not_checked(tmp_path, repo, monkeypatch):
    """A tmux that a session started hands CLAUDECODE to Juniper's own shell."""
    pty = pytest.importorskip("pty")
    (tmp_path / "here" / "scripts" / "hooks").mkdir(parents=True)
    (tmp_path / "here" / "scripts" / "hooks" / "public_text_gate.py").write_text("raise SystemExit(2)\n")
    monkeypatch.setenv("CLAUDECODE", "1")
    ours, theirs = pty.openpty()
    try:
        done = subprocess.run(["sh", str(ROOT / "scripts" / "git_hooks" / "pre-push"), "origin", "u"], input="r s t u\n", text=True,
                              stdout=subprocess.PIPE, stderr=theirs, timeout=60)
    finally:
        os.close(ours)
        os.close(theirs)
    assert done.returncode == 0


def test_the_hook_process_lets_other_commands_through():
    for payload in ({"tool_name": "Bash", "tool_input": {"command": "ls"}}, {"tool_name": "Read", "tool_input": {}}):
        done = subprocess.run([sys.executable, gate.__file__], input=json.dumps(payload), text=True, capture_output=True, timeout=60)
        assert (done.returncode, done.stderr) == (0, "")


def test_the_hook_process_holds_a_post_when_the_database_is_away():
    payload = {"tool_name": "Bash", "tool_input": {"command": "gh pr comment 5 --body 'hello there'"}}
    done = subprocess.run([sys.executable, gate.__file__], input=json.dumps(payload), text=True, capture_output=True, timeout=60,
                          env={**os.environ, "ORION_MESH_EDGE_PG_DSN": "postgresql://nobody:x@127.0.0.1:1/none"})
    assert done.returncode == 2 and gate.MARKER in done.stderr


@pytest.mark.parametrize("args, raw", [
    ([], json.dumps({"tool_name": "Bash", "tool_input": {"command": "gh pr comment 5 --body 'hello there'"}})),
    (["--pre-push", "origin", "https://github.invalid/o/r.git"], "r " + "1" * 40 + " refs/heads/x " + "0" * 40 + "\n"),
])
def test_a_check_that_takes_too_long_refuses(monkeypatch, capsys, args, raw):
    monkeypatch.delenv(gate.CHILD, raising=False)
    monkeypatch.setattr(gate, "DEADLINE", 0.001)
    monkeypatch.setattr(sys, "stdin", io.StringIO(raw))
    assert gate.main(args) == 2
    assert "within" in capsys.readouterr().err


def test_a_push_says_so_when_the_check_is_missing(repo, monkeypatch):
    monkeypatch.setenv("CLAUDECODE", "1")
    done = subprocess.run(["sh", str(ROOT / "scripts" / "git_hooks" / "pre-push"), "origin", "u"], input="r s t u\n", text=True,
                          capture_output=True, timeout=60)
    assert done.returncode == 0 and "NOT checked" in done.stderr


def test_what_goes_out_unchecked_is_written_down_and_shown(guard, repo, tmp_path, monkeypatch):
    import session_start_worktree_summary as start

    home = tmp_path / "home"
    log = home / ".orion" / "public_text_gate.log"
    monkeypatch.setattr(gate, "LOG", log)
    assert ask(f"ORION_ALLOW_PUBLIC_TEXT=1 gh pr comment 5 --body '{CHAT}'", guard) is None
    env = {**os.environ, "HOME": str(home), "ORION_ALLOW_PUBLIC_TEXT": "1", "CLAUDECODE": "1"}
    subprocess.run([sys.executable, gate.__file__, "--pre-push", "origin", "u"], input="r s t u\n", text=True, env=env, check=True, timeout=60)
    subprocess.run(["sh", str(ROOT / "scripts" / "git_hooks" / "pre-push"), "origin", "u"], input="r s t u\n", text=True, env=env,
                   check=True, capture_output=True, timeout=60)      # this repo has no check
    lines = log.read_text().splitlines()
    assert [line.split("\t")[1] for line in lines] == ["post waived", "push waived", "push unchecked, no check found"]
    assert "canoe" not in log.read_text()
    assert "(3)" in start.public_text_note(log) and "not checked" in start.public_text_note(log)
    assert ask("gh pr comment 5 --body 'a clean post'", guard) is None and len(log.read_text().splitlines()) == 3


def test_the_check_reads_with_the_read_only_login(tmp_path, monkeypatch):
    env = tmp_path / "services" / "orion-harness-governor" / ".env"
    env.parent.mkdir(parents=True)
    monkeypatch.setattr(gate, "_primary", lambda: tmp_path)
    assert gate.read_only_login() == ""
    env.write_text("A=1\nORION_MESH_EDGE_PG_DSN=postgresql://reader:pw@some-db:5432/base\n")
    assert gate.read_only_login() == f"postgresql://reader:pw@{gate.HOST_DB}/base"
    assert "postgres:postgres" not in Path(gate.__file__).read_text()


def test_it_is_installed_for_sessions():
    hooks = json.loads((ROOT / ".claude" / "settings.json").read_text())["hooks"]["PreToolUse"]
    ours = [h for group in hooks if group["matcher"] == "Bash" for h in group["hooks"] if "public_text_gate.py" in h["command"]]
    assert len(ours) == 1 and ours[0]["timeout"] >= gate.DEADLINE + 45   # a hook that runs out of time lets the command through
