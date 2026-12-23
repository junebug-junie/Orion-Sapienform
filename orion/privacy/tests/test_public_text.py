"""What Orion makes public holds no private name: the shared rule, gh writes, and real git pushes."""
from __future__ import annotations

import json
import os
import subprocess
import sys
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
    assert pub.leave_names_out("Zoë came by", set(), names)[1] == 1


@pytest.mark.parametrize("label, text", [
    ("Quillon (neighbor)", "saw Quillon"), ("Quillon from next door", "saw Quillon"), ("Quillon's mom", "saw QUILLON"),
    ("McQuillon", "saw McQuillon"), ("Quillon", "quillonCard = QuillonCard()")])
def test_a_note_on_the_label_does_not_lose_the_name(label, text):
    assert pub.holds_name(text, set(), pub.name_hashes([label]))


def test_a_name_that_is_also_a_word_only_counts_with_a_capital():
    people = pub.name_hashes(["Will", "The Mailman"])
    assert not pub.holds_name("The crops will expire", set(), people)
    assert pub.leave_names_out("then Will left", set(), people)[0] == f"then {pub.LEFT_OUT} left"


def test_a_missing_or_empty_list_raises(tmp_path):
    with pytest.raises(OSError):
        pub.load_hashes(tmp_path)
    (tmp_path / "config" / "privacy").mkdir(parents=True)
    (tmp_path / "config" / "privacy" / "personal_terms.sha256").write_text("# none\n")
    with pytest.raises(ValueError):
        pub.load_hashes(tmp_path)
    assert len(pub.load_hashes()) >= 10


def test_the_loaded_guard_carries_the_names_of_people_orion_knows(monkeypatch):
    """The real loader: names come from the person table, minus Juniper, Orion and pets."""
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
    assert mesh_edge.PERSON_NAMES_SQL in asked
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

    def broken(root=None):
        raise ValueError("empty")

    monkeypatch.setattr(pub, "load_terms", broken)
    monkeypatch.setattr("orion.memory.mesh_edge.load_guard", _guard)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(_bash("gh pr comment 5 --body hi"))))
    assert hook.main([]) == 2


@pytest.mark.parametrize("command", [
    "cd sub && gh pr comment 5 --body-file b.md", "(cd sub; gh pr comment 5 --body-file b.md)",
    "gh pr comment 5 -Fsub/b.md", "gh gist create --public sub/b.md", "gh release create v1 sub/b.md --title t",
    "gh api repos/o/r/issues --input sub/j.json"])
def test_the_body_file_is_found_and_read(listed, tmp_path, command):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.md").write_text("Zorblax\n")
    (tmp_path / "sub" / "j.json").write_text(json.dumps({"title": "t", "body": "one\nzorblax\nthree"}))
    msg = hook.decide(_bash(command, tmp_path), guard_loader=_guard)
    assert msg and "private name" in msg


def test_an_accented_name_in_a_json_body_is_seen(listed, tmp_path):
    (tmp_path / "j.json").write_text(json.dumps({"body": "Quillön"}))
    assert "Quill" not in (tmp_path / "j.json").read_text().replace("Quill\\", "")
    assert hook.decide(_bash("gh api repos/o/r/issues --input j.json", tmp_path), guard_loader=_guard)


def test_a_body_file_that_cannot_be_read_holds_the_write(listed, tmp_path):
    (tmp_path / "big.md").write_text("x" * (hook.MAX_FILE_BYTES + 1))
    for name in ("gone.md", "big.md"):
        msg = hook.decide(_bash(f"gh pr comment 5 --body-file {name}", tmp_path), guard_loader=_guard)
        assert msg and name in msg and "could not read" in msg
    made = "cat > b.md <<'EOF'\n{}\nEOF\ngh pr comment 5 --body-file b.md"
    assert hook.decide(_bash(made.format("fine"), tmp_path), guard_loader=_guard) is None
    assert hook.decide(_bash(made.format("Zorblax"), tmp_path), guard_loader=_guard)


@pytest.mark.parametrize("command", [
    "gh pr create --title t --body-file - <<'EOF'\nRun git push after.\nEOF", "gh issue close 5 --comment done",
    "gh label create bug", "gh release create v1 --notes 'first one'", "gh pr edit 5 --add-label bug 2>&1 | tail -3"])
def test_ordinary_writes_pass(listed, tmp_path, command):
    assert hook.decide(_bash(command, tmp_path), guard_loader=_guard) is None


# --- git push: real pushes through the installed hook ----------------------------------------------

ROOT = Path(__file__).resolve().parents[3]


def _git(repo: Path, *args: str, env: dict | None = None, check: bool = True):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.org", *args],
                          check=check, capture_output=True, text=True, env={**os.environ, **(env or {})})


def _commit(repo: Path, rel: str, text: str, message: str = "work") -> None:
    (repo / rel).write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", message)


@pytest.fixture
def repo(tmp_path):
    """A clone whose pushes run git_hook.sh with stand-in names. The remote is a local bare repo behind an ssh
    command that runs it here, so git sees a network URL. old.md is already public."""
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "pre_push.py").write_text(
        f"import sys\nsys.path.insert(0, {str(ROOT)!r})\n"
        "from orion.privacy import pre_push, public_text as pub\n"
        "from orion.memory.mesh_edge import MeshEdgeGuard\n"
        "from orion.privacy.personal_terms import _h\n"
        "pub.load_terms = lambda root=None: ({_h('zorblax')}, [(_h('zorblax'), 'vendor/*')])\n"
        "g = MeshEdgeGuard(); g.names = pub.name_hashes(['Quillon'])\n"
        "raise SystemExit(pre_push.main(guard_loader=lambda: g))\n")
    (lib / "git_hook.sh").write_text((ROOT / "orion/privacy/git_hook.sh").read_text())
    (lib / "git_hook.sh").chmod(0o755)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "python3").symlink_to(sys.executable)
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    for name in ("pre-push", "pre-commit"):
        (hooks / name).symlink_to(lib / "git_hook.sh")
    ssh = tmp_path / "ssh"
    ssh.write_text('#!/bin/sh\nfor last; do :; done\nexec sh -c "$last"\n')
    ssh.chmod(0o755)
    bare, work = tmp_path / "bare.git", tmp_path / "work"
    subprocess.run(["git", "init", "-q", "--bare", str(bare)], check=True)
    work.mkdir()
    _git(work, "init", "-qb", "main")
    _commit(work, "old.md", "Zorblax was here before\n")
    _git(work, "remote", "add", "origin", f"git@github.com:{bare}")
    _git(work, "config", "core.sshCommand", str(ssh))
    _git(work, "config", "ssh.variant", "simple")
    _git(work, "push", "-q", "origin", "main")
    _git(work, "config", "core.hooksPath", str(hooks))
    _git(work, "checkout", "-qb", "feat/x")
    return work


def push(repo: Path, *args: str) -> str:
    """"" when the push went out, else what the hook said."""
    path = f"{repo.parent / 'bin'}:{os.environ['PATH']}"
    out = _git(repo, "push", *(args or ("-u", "origin", "feat/x")), env={"PATH": path}, check=False)
    if out.returncode == 0:
        return ""
    assert "[orion-private-names]" in out.stderr, out.stderr
    assert "zorblax" not in out.stderr.lower() and "quillon" not in out.stderr.lower()
    return out.stderr


def test_a_clean_push_goes_out_and_old_public_text_does_not_count(repo):
    _commit(repo, "a.md", "a child leans in\n")
    assert push(repo) == ""
    _commit(repo, "old.md", "a child was here before\n")
    assert push(repo) == "", "taking out a name that is already public"
    assert push(repo, "origin", "--delete", "feat/x") == ""


def test_a_name_in_a_file_a_message_a_path_or_a_ref_stops_the_push(repo):
    def fresh():
        _git(repo, "reset", "-q", "--hard", "origin/main")

    _commit(repo, "a.py", "x = 1\nzorblax = 2\n")
    assert "a.py in commit" in push(repo)
    fresh()
    _commit(repo, "a.md", "ok\n", message="note for Quillon")
    assert "the message of commit" in push(repo)
    fresh()
    _commit(repo, "zorblax.py", "ok\n")
    assert "a file name in commit" in push(repo)
    fresh()
    _commit(repo, "a.md", "ok\n")
    assert "branch or tag name" in push(repo, "origin", "HEAD:refs/heads/zorblax-crops")
    _git(repo, "tag", "-a", "v1", "-m", "for Quillon")
    assert "message of tag v1" in push(repo, "origin", "v1")
    assert push(repo) == ""


def test_people_orion_knows_count_in_prose_but_not_in_code(repo):
    _commit(repo, "test_a.py", "name = 'Quillon'\n")
    assert push(repo) == ""
    _commit(repo, "a.md", "Quillon came by\n")
    assert "a.md" in push(repo)


def test_a_later_commit_that_removes_the_name_does_not_help(repo):
    _commit(repo, "a.md", "Zorblax\n")
    _commit(repo, "a.md", "a child\n")
    assert "a.md" in push(repo)


def test_a_name_typed_while_resolving_a_merge_is_seen(repo):
    _commit(repo, "a.md", "one\n")
    _git(repo, "checkout", "-q", "main")
    _commit(repo, "a.md", "two\n")
    _git(repo, "checkout", "-q", "feat/x")
    _git(repo, "merge", "main", check=False)
    _commit(repo, "a.md", "Zorblax\n", message="merge")
    assert len(_git(repo, "log", "-1", "--format=%P").stdout.split()) == 2
    assert "a.md" in push(repo)


def test_an_added_line_that_looks_like_a_diff_header_is_still_read(repo):
    _commit(repo, "a.md", "++ b/vendor/x Zorblax\nmore\n")
    assert "a.md" in push(repo)


def test_an_allowed_path_is_allowed_as_in_ci(repo):
    (repo / "vendor").mkdir()
    _commit(repo, "vendor/lib.py", "import zorblax\n")
    assert push(repo) == ""


def test_a_commit_on_a_private_remote_is_still_checked_for_github(repo, tmp_path):
    subprocess.run(["git", "init", "-q", "--bare", str(tmp_path / "backup.git")], check=True)
    _git(repo, "remote", "add", "backup", str(tmp_path / "backup.git"))
    _commit(repo, "a.md", "Zorblax\n")
    assert push(repo, "backup", "feat/x") == "", "a folder on this machine is not public"
    assert "a.md" in push(repo)


def test_a_check_that_breaks_stops_the_push(repo):
    _commit(repo, "a.md", "fine\n")
    (repo.parent / "lib" / "pre_push.py").write_text(
        f"import sys\nsys.path.insert(0, {str(ROOT)!r})\nfrom orion.privacy import pre_push\n"
        "def down(): raise RuntimeError('x')\nraise SystemExit(pre_push.main(guard_loader=down))\n")
    assert "could not be checked" in push(repo)


def test_the_repos_own_hooks_still_run(repo):
    own = repo / ".git" / "hooks"
    own.mkdir(exist_ok=True)
    for name, body in (("pre-commit", "touch ran-commit"), ("pre-push", "cat > pushed-refs")):
        (own / name).write_text(f"#!/bin/sh\n{body}\n")
        (own / name).chmod(0o755)
    _commit(repo, "a.md", "fine\n")
    assert (repo / "ran-commit").exists()
    assert push(repo) == "" and "refs/heads/feat/x" in (repo / "pushed-refs").read_text()


def test_the_governor_image_holds_the_list_and_the_hook():
    docker = (ROOT / "services" / "orion-harness-governor" / "Dockerfile").read_text()
    assert "COPY config/privacy/personal_terms.sha256 ./config/privacy/personal_terms.sha256" in docker
    assert "/app/orion/privacy/git_hook.sh" in docker and "pre-push" in docker
    assert "git config --global core.hooksPath /usr/local/share/orion-git-hooks" in docker
