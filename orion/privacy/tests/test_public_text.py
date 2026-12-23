"""What Orion makes public holds no private name: the shared rule, and the git push check on real repos."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from orion.fcc import mesh_edge_hook as hook
from orion.memory.mesh_edge import MeshEdgeGuard
from orion.privacy import public_text as pub
from orion.privacy.personal_terms import _h

LISTED = _h("zorblax")


def test_a_name_is_left_out_without_saying_a_name_stood_there():
    out, held = pub.leave_names_out("ok\nZorblax and ZORBLAX's crop\nplain", {LISTED})
    assert held == 1 and "zorblax" not in out.lower() and "name" not in out
    assert out.split("\n")[0] == "ok" and out.split("\n")[2] == "plain" and pub.LEFT_OUT in out
    assert pub.leave_names_out("nothing here", {LISTED}) == ("nothing here", 0)


def test_only_labels_that_are_names_count():
    names = pub.name_hashes(["Quillon Vantreese", "Mail carrier", "skeleton", "Zoë", "", None])
    assert names == {_h("quillon"), _h("vantreese"), _h("zoe")}
    assert pub.leave_names_out("Zoë came by", set(names))[1] == 1


def test_a_missing_or_empty_list_raises(tmp_path):
    with pytest.raises(OSError):
        pub.load_hashes(tmp_path)
    (tmp_path / "config" / "privacy").mkdir(parents=True)
    (tmp_path / "config" / "privacy" / "personal_terms.sha256").write_text("# none\n")
    with pytest.raises(ValueError):
        pub.load_hashes(tmp_path)
    assert len(pub.load_hashes()) >= 10


def test_the_loaded_guard_carries_the_names_of_people_orion_knows(monkeypatch):
    """The real loader: names come from the person table, whatever the row's status, minus Juniper, Orion and pets."""
    import sys
    import types

    from orion.memory import mesh_edge

    asked = []

    class Cur:
        rows: list = []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, sql):
            asked.append(sql)
            self.rows = [{"text": "Quillon"}, {"text": "Mail carrier"}] if sql == mesh_edge.PERSON_NAMES_SQL else []

        def fetchall(self):
            return self.rows

    conn = types.SimpleNamespace(set_session=lambda **kw: None, cursor=lambda **kw: Cur(), close=lambda: None)
    extras = types.SimpleNamespace(RealDictCursor=object)
    monkeypatch.setitem(sys.modules, "psycopg2", types.SimpleNamespace(connect=lambda *a, **kw: conn, extras=extras))
    monkeypatch.setitem(sys.modules, "psycopg2.extras", extras)
    monkeypatch.setattr(mesh_edge, "_cache", {})
    assert mesh_edge.load_guard("postgresql://x").names == {_h("quillon")}
    assert "status" not in mesh_edge.PERSON_NAMES_SQL and mesh_edge.PERSON_NAMES_SQL in asked
    assert all(role in mesh_edge.PERSON_NAMES_SQL for role in ("'interlocutor'", "'self'", "'animal'"))


# --- gh writes -----------------------------------------------------------------------------------


def _bash(command: str, cwd: Path | None = None) -> dict:
    return {"tool_name": "Bash", "tool_input": {"command": command}, **({"cwd": str(cwd)} if cwd else {})}


@pytest.fixture
def listed(monkeypatch):
    monkeypatch.setattr(pub, "load_terms", lambda root=None: ({LISTED}, []))


def _guard():
    guard = MeshEdgeGuard()
    guard.names = pub.name_hashes(["Quillon"])
    return guard


@pytest.mark.parametrize("name", ["Zorblax", "Quillon"])
def test_a_gh_write_with_a_private_name_is_blocked_and_the_name_is_not_echoed(listed, tmp_path, name):
    inline = hook.decide(_bash(f"gh pr comment 5 --body '{name} leans in'"), guard_loader=_guard)
    (tmp_path / "b.md").write_text(f"fine\n{name} leans in\n")
    filed = hook.decide(_bash("gh issue create --title t --body-file b.md", tmp_path), guard_loader=_guard)
    for msg in (inline, filed):
        assert msg and msg.startswith(hook.BLOCK_MARKER) and name.lower() not in msg.lower()
    assert "b.md (line 2)" in filed and "the command" not in filed
    assert hook.decide(_bash("gh pr comment 5 --body 'A child leans in, Juniper'"), guard_loader=_guard) is None
    assert hook.decide(_bash(f"gh search issues {name}"), guard_loader=_guard) is None


def test_a_gh_write_is_held_when_the_list_cannot_load(monkeypatch, capsys):
    import io
    import json
    import sys

    def broken(root=None):
        raise ValueError("empty")

    monkeypatch.setattr(pub, "load_terms", broken)
    monkeypatch.setattr("orion.memory.mesh_edge.load_guard", _guard)
    for command in ("gh pr comment 5 --body hi", "cd /tmp && git push"):
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(_bash(command))))
        assert hook.main([]) == 2, command


# --- git push ------------------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.org", *args],
                          check=True, capture_output=True, text=True).stdout


def _commit(repo: Path, rel: str, text: str, message: str = "work") -> None:
    (repo / rel).write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", message)


@pytest.fixture
def repo(tmp_path, listed):
    """A repo whose origin says github.com; what is on origin/main is already public."""
    r = tmp_path / "work"
    r.mkdir()
    _git(r, "init", "-qb", "main")
    _commit(r, "old.md", "Zorblax was here before\n")
    _git(r, "remote", "add", "origin", "https://github.com/o/r.git")
    _git(r, "update-ref", "refs/remotes/origin/main", "HEAD")
    _git(r, "checkout", "-qb", "feat/x")
    return r


def push(repo: Path, command: str = "git push -u origin feat/x"):
    return hook.decide(_bash(command, repo), guard_loader=_guard)


def test_a_clean_push_passes_and_old_public_text_does_not_count(repo):
    _commit(repo, "a.md", "a child leans in\n")
    assert push(repo) is None


def test_a_name_in_a_file_or_a_message_blocks_the_push(repo):
    _commit(repo, "a.md", "ok\nZorblax leans in\n")
    msg = push(repo)
    assert msg and "a.md" in msg and "zorblax" not in msg.lower()
    _git(repo, "reset", "-q", "--hard", "origin/main")
    _commit(repo, "a.md", "ok\n", message="note for Zorblax")
    assert "commit " in push(repo)


def test_a_later_commit_that_removes_the_name_still_blocks(repo):
    _commit(repo, "a.md", "Zorblax\n")
    _commit(repo, "a.md", "a child\n")
    assert "a.md" in push(repo)


def test_removing_an_already_public_name_passes(repo):
    _commit(repo, "old.md", "a child was here before\n")
    assert push(repo) is None


def test_an_added_line_that_looks_like_a_diff_header_is_still_read(repo):
    _commit(repo, "a.md", "++ b/other Zorblax\nmore\n")
    assert "a.md" in push(repo)


def test_commit_and_push_in_one_command_reads_the_working_tree(repo):
    (repo / "new.md").write_text("Zorblax\n")
    assert "new.md" in push(repo, "git add -A && git commit -m work && git push")
    (repo / "new.md").write_text("fine\n")
    assert push(repo, "git add -A && git commit -m work && git push") is None
    assert "the command" in push(repo, "git commit -am 'for Zorblax' && git push")


def test_the_pushed_ref_is_read_not_only_the_checked_out_one(repo):
    _commit(repo, "a.md", "Zorblax\n")
    _git(repo, "checkout", "-q", "main")
    assert push(repo, "git push origin feat/x:refs/heads/y")
    assert push(repo, "git push --all")
    assert push(repo, "git push origin main") is None


@pytest.mark.parametrize("command", [
    "cd {r} && git push", "(cd {r}; git push)", "git -C {r} push origin feat/x", "cd {r}\ngit push 2>&1 | tail -3",
    "GIT_TRACE=1 git -c a=b -C {r} push"])
def test_the_folder_is_followed(repo, command):
    _commit(repo, "a.md", "Zorblax\n")
    msg = hook.decide(_bash(command.format(r=repo), repo.parent), guard_loader=_guard)
    assert msg and "a.md" in msg


@pytest.mark.parametrize("command", ["cd $D && git push", "bash -c 'git push'", "git push origin $B",
                                     "bash <<EOF\ngit push\nEOF"])
def test_a_push_the_hook_cannot_place_is_held_with_a_way_out(repo, command):
    assert "Run the push on its own" in push(repo, command)


@pytest.mark.parametrize("command", ["echo git push", "git commit -m 'before git push'", "grep 'git push' a.md",
                                     "git stash list", "cat > n.md <<'EOF'\ngit push\nEOF"])
def test_text_about_a_push_is_not_a_push(repo, command):
    _commit(repo, "a.md", "Zorblax\n")
    assert push(repo, command) is None


def test_a_push_that_does_not_go_to_github_is_left_alone(repo, tmp_path):
    _git(repo, "remote", "set-url", "origin", str(tmp_path / "bare.git"))
    _commit(repo, "a.md", "Zorblax\n")
    assert push(repo) is None
    assert push(repo, "git push https://github.com/o/r.git feat/x")


def test_the_governor_image_holds_the_list():
    docker = (Path(__file__).resolve().parents[3] / "services" / "orion-harness-governor" / "Dockerfile").read_text()
    assert "COPY config/privacy/personal_terms.sha256 ./config/privacy/personal_terms.sha256" in docker
