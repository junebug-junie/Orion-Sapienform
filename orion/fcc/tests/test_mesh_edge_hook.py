"""Issue #3409: the FCC PreToolUse hook refuses a GitHub write quoting a guarded sentence."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from orion.fcc import mesh_edge_hook as hook
from orion.memory.mesh_edge import ASK_IN_ALL_SEC, MeshEdgeGuard, MeshEdgeUnavailable

SENTENCE = "Robin told me the blue kite got stuck in the old oak tree."
GUARD = MeshEdgeGuard.from_texts([("page:juniper", SENTENCE)])


def _bash(command: str, cwd: str | None = None) -> dict:
    payload = {"tool_name": "Bash", "tool_input": {"command": command}}
    if cwd:
        payload["cwd"] = cwd
    return payload


@pytest.mark.parametrize("command", [
    "gh issue create --title t --body 'x'",
    "gh pr comment 12 --body-file notes.md",
    "gh pr edit 3 -b hi",
    "cd repo && gh pr create --fill",
    "gh api -X PATCH repos/o/r/pulls/1 -F body=@pr.md",
    "gh api repos/o/r/issues/1/comments -f body=hello",
    "gh release create v1 --notes x",
    "curl -s -X POST https://api.github.com/repos/o/r/issues -d '{}'",
    # review regressions: line continuations, absolute path, curl --json, unknown write verbs
    "gh api repos/o/r/issues \\\n  -f title=x -f body=y",
    "gh api \\\n  --method POST repos/o/r/issues --input f.json",
    "/usr/bin/gh issue comment 1 --body hi",
    "curl https://api.github.com/repos/o/r/issues --json @f.json",
    "curl -d@/tmp/x.json https://api.github.com/repos/o/r/issues",
    "gh label create bug",
    "gh repo edit --description x",
    "gh project item-create 1 --title x",
    "gh release upload v1 notes.md",
    # PR #4268 r1 Q1: a read on the line before must not hide the write (the verb never crosses a newline)
    "gh status\ngh pr merge 5",
    "gh auth\ngh pr comment 1 --body x",
    "gh --version\ngh pr merge 5",
    # Orion, PR #4364 r2 Q6: the gh api write scan ends where bash ends the simple command, found quote- and
    # paren-aware, so a ; in a --jq string or a $(...) argument does not hide the flags after it.
    "gh api repos/o/r/issues --jq '.a; .b' -X POST",
    "gh api repos/o/r/issues $(cat args) -X POST",
    "gh api repos/o/r/issues \"$(printf a | tr a b)\" -f title=x",
    "gh api repos/o/r/issues 2>&1 -X POST",
])
def test_github_writes_are_recognized(command):
    assert hook.is_github_write(command)


@pytest.mark.parametrize("command", [
    "gh pr view 12 --json body",
    "gh api repos/o/r/pulls/1",
    "gh issue list --search kite",
    "git log --oneline",
    "curl -s https://api.github.com/repos/o/r",
])
def test_reads_are_not_github_writes(command):
    assert not hook.is_github_write(command)


@pytest.mark.parametrize("command,expected", [
    ("curl -d@/tmp/x.json https://api.github.com/x", ["/tmp/x.json"]),
    ("curl --json @b.json https://api.github.com/x", ["b.json"]),
    ("gh pr comment 12 --body-file - < /tmp/b.md", ["/tmp/b.md"]),
    ("gh api -X PATCH r -F body=@pr.md", ["pr.md"]),
])
def test_body_files(command, expected):
    files, unread = hook.body_files(command, "/w")
    assert [name for name, _path in files] == expected and not unread


@pytest.mark.parametrize("command", [
    "cat /tmp/b.md | gh pr comment 12 --body-file -",
    'gh pr comment 12 --body "$(cat notes.md)"',
    'gh pr comment 12 --body "$BODY"',
    "gh issue create --title t --body `cat x`",
])
def test_bodies_built_at_run_time_are_held(command):
    msg = hook.decide(_bash(command), guard_loader=lambda: GUARD)
    assert msg and "--body-file" in msg


def test_shell_quoted_apostrophes_still_match():
    guard = MeshEdgeGuard.from_texts([("episode_memory:x", "Robin doesn't like loud noises in the morning at all.")])
    cmd = "gh pr comment 3 --body 'Robin doesn'\\''t like loud noises in the morning at all.'"
    assert hook.decide(_bash(cmd), guard_loader=lambda: guard)


def test_redirected_stdin_body_is_read(tmp_path: Path):
    (tmp_path / "b.md").write_text(SENTENCE, encoding="utf-8")
    cmd = f"gh pr comment 12 --body-file - < {tmp_path / 'b.md'}"
    assert hook.decide(_bash(cmd), guard_loader=lambda: GUARD)


def test_a_hook_error_holds_a_write_but_not_other_calls(monkeypatch, tmp_path: Path):
    def boom(*_a, **_k):
        raise RuntimeError("bug")

    monkeypatch.setattr(hook, "decide", boom)
    import io
    for command, code in (("gh issue create --title t --body hi", 2), ("ls -la", 0)):
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(_bash(command))))
        assert hook.main() == code


def test_inline_body_quoting_a_page_sentence_is_blocked():
    msg = hook.decide(_bash(f"gh issue create --title t --body \"Context: {SENTENCE}\""), guard_loader=lambda: GUARD)
    assert msg and msg.startswith(hook.BLOCK_MARKER) and "(page)" in msg
    assert "kite" not in msg  # the refusal never echoes the private sentence


def test_body_file_quoting_a_page_sentence_is_blocked(tmp_path: Path):
    (tmp_path / "pr.md").write_text(f"## Summary\n\n{SENTENCE.upper()}\n", encoding="utf-8")
    cmd = "gh api -X PATCH repos/o/r/pulls/7 -F body=@pr.md"
    assert hook.decide(_bash(cmd, cwd=str(tmp_path)), guard_loader=lambda: GUARD)
    assert hook.decide(_bash("gh pr create --body-file pr.md", cwd=str(tmp_path)), guard_loader=lambda: GUARD)


def test_clean_write_and_any_read_pass():
    assert hook.decide(_bash("gh pr comment 3 --body 'CI is green now.'"), guard_loader=lambda: GUARD) is None
    assert hook.decide(_bash(f"echo '{SENTENCE}'"), guard_loader=lambda: GUARD) is None
    assert hook.decide({"tool_name": "Read", "tool_input": {"file_path": "/x"}}, guard_loader=lambda: GUARD) is None


def test_write_is_blocked_when_the_guard_cannot_load():
    def down():
        raise MeshEdgeUnavailable("no database DSN for the mesh-edge check")

    msg = hook.decide(_bash("gh pr comment 3 --body 'CI is green now.'"), guard_loader=down)
    assert msg and "could not be checked" in msg


def test_script_exits_2_for_a_write_without_a_dsn(tmp_path: Path):
    """End to end, the way claude runs it: by file path, payload on stdin, empty env (no DSN)."""
    payload = json.dumps(_bash("gh issue create --title t --body hi"))
    proc = subprocess.run([sys.executable, str(Path(hook.__file__))], input=payload, text=True,
                          capture_output=True, env={"PATH": "/usr/bin:/bin"}, cwd=str(tmp_path))
    assert proc.returncode == 2 and hook.BLOCK_MARKER in proc.stderr
    read = subprocess.run([sys.executable, str(Path(hook.__file__))], input=json.dumps(_bash("gh pr view 1")),
                          text=True, capture_output=True, env={"PATH": "/usr/bin:/bin"}, cwd=str(tmp_path))
    assert read.returncode == 0


def test_fcc_turn_settings_always_install_the_hook(monkeypatch):
    from orion.harness import fcc_motor

    monkeypatch.setattr(fcc_motor, "repeat_failure_threshold", lambda: 0)
    argv = fcc_motor.repeat_failure_breaker_argv(correlation_id="c")
    hooks = json.loads(argv[1])["hooks"]["PreToolUse"]
    assert argv[0] == "--settings" and any("mesh_edge_hook.py" in h["hooks"][0]["command"] for h in hooks)
    monkeypatch.setattr(fcc_motor, "repeat_failure_threshold", lambda: 3)
    hooks = json.loads(fcc_motor.repeat_failure_breaker_argv(correlation_id="c")[1])["hooks"]["PreToolUse"]
    assert len(hooks) == 2


class _PermissionDenied(Exception):
    """Stands in for psycopg2.errors.InsufficientPrivilege (any driver error must hold the write)."""


def _fake_psycopg2(monkeypatch, *, denied_table: str):
    """A psycopg2 whose connection reads like orion_readonly before the #3567 GRANT: the SELECT
    that touches ``denied_table`` fails with a permission error; other reads return rows."""
    import types

    class Cur:
        def __init__(self):
            self.rows = []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, sql, args=None):
            if denied_table in sql:
                raise _PermissionDenied(f"permission denied for table {denied_table}")
            if "self_concept_history" in sql:
                self.rows = [{"concept_id": "page:juniper", "content": SENTENCE}]
            elif "display_name AS text FROM person WHERE" in sql:
                self.rows = [{"text": "Quillon"}]
            else:
                self.rows = [{"source": "episode_memory:1", "text": "A lived memory sentence with enough words.", "hers": True}]

        def fetchall(self):
            return self.rows

    class Conn:
        def set_session(self, **kw):
            pass

        def cursor(self, **kw):
            return Cur()

        def close(self):
            pass

    mod = types.ModuleType("psycopg2")
    mod.connect = lambda dsn, **kw: Conn()
    extras = types.ModuleType("psycopg2.extras")
    extras.RealDictCursor = object
    mod.extras = extras
    monkeypatch.setitem(sys.modules, "psycopg2", mod)
    monkeypatch.setitem(sys.modules, "psycopg2.extras", extras)


def test_fake_driver_control_loads_a_working_guard(monkeypatch):
    """Control for the test below: with nothing denied, the same fake loads a real guard that
    blocks a quoted sentence and passes a clean write -- so a refusal there comes from the
    permission error, not from a broken fake."""
    from orion.memory import mesh_edge

    _fake_psycopg2(monkeypatch, denied_table="__nothing__")
    monkeypatch.setattr(mesh_edge, "_cache", {})
    dsn = "postgresql://orion_readonly:x@db:5432/conjourney"
    assert mesh_edge.load_guard(dsn).phrases
    loader = lambda: mesh_edge.load_guard(dsn)  # noqa: E731
    msg = hook.decide(_bash(f"gh issue create --title t --body \"{SENTENCE}\""), guard_loader=loader)
    assert msg and "quotes 1 sentence" in msg
    assert hook.decide(_bash("gh pr comment 3 --body 'CI is green now.'"), guard_loader=loader) is None


@pytest.mark.parametrize("denied_table", ["self_concept_history", "episode_memory", "memory_crystallizations",
                                          "person_fact", "person", "juniper_card_words"])
def test_readonly_role_missing_a_grant_refuses_the_write(monkeypatch, denied_table):
    """Issue #3567: the DSN is now orion_readonly. If any guarded table is not granted to it, the
    guard cannot load and a clean GitHub write is refused (fail closed), never let through."""
    from orion.memory import mesh_edge

    _fake_psycopg2(monkeypatch, denied_table=denied_table)
    monkeypatch.setattr(mesh_edge, "_cache", {})
    dsn = "postgresql://orion_readonly:x@db:5432/conjourney"
    with pytest.raises(MeshEdgeUnavailable) as err:
        mesh_edge.load_guard(dsn)
    assert isinstance(err.value.__cause__, _PermissionDenied)
    msg = hook.decide(_bash("gh pr comment 3 --body 'CI is green now.'"),
                      guard_loader=lambda: mesh_edge.load_guard(dsn))
    assert msg and "could not be checked" in msg and hook.BLOCK_MARKER in msg


def test_governor_mesh_edge_dsn_is_never_the_superuser():
    """Issue #3567: FCC Bash inherits the governor env, so the shipped DSN and the compose default
    must use orion_readonly, the template must not carry a real password, and no fallback DSN key
    (mesh_edge.DSN_ENV_KEYS) may reach the governor env where a superuser value could slip in."""
    import re

    from orion.memory.mesh_edge import DSN_ENV_KEYS

    root = Path(__file__).resolve().parents[3]
    svc = root / "services" / "orion-harness-governor"
    example = (svc / ".env_example").read_text()
    compose = (svc / "docker-compose.yml").read_text()
    (line,) = [ln for ln in example.splitlines() if ln.startswith("ORION_MESH_EDGE_PG_DSN=")]
    assert line == "ORION_MESH_EDGE_PG_DSN=postgresql://orion_readonly:CHANGE_ME@orion-athena-sql-db:5432/conjourney"
    (default,) = re.findall(r"ORION_MESH_EDGE_PG_DSN=\$\{ORION_MESH_EDGE_PG_DSN:-([^}]*)\}", compose)
    assert default.startswith("postgresql://orion_readonly@")
    for text in (example, compose):
        assert "postgresql://postgres:" not in text
    assert DSN_ENV_KEYS[0] == "ORION_MESH_EDGE_PG_DSN"
    for key in DSN_ENV_KEYS[1:]:
        assert not re.search(rf"(?m)^\s*-?\s*{key}=", example + "\n" + compose), key


def test_near_verbatim_body_file_is_blocked_by_the_shingle_check(tmp_path: Path):
    """Issue #3554: one word swapped at the end no longer slips past the hook."""
    guard = MeshEdgeGuard.from_texts([("episode_memory:e1", "Juniper told me she walked the long way home "
                                                            "past the bakery because the bridge was closed.")],
                                     shingle_n=8)
    (tmp_path / "pr.md").write_text("## Summary\n\nShe walked the long way home past the bakery because the "
                                    "bridge was shut.\n", encoding="utf-8")
    msg = hook.decide(_bash("gh pr create --body-file pr.md", cwd=str(tmp_path)), guard_loader=lambda: guard)
    assert msg and "run of 8+ words" in msg and "(episode_memory)" in msg
    assert "bakery" not in msg
    (tmp_path / "ok.md").write_text("## Summary\n\nThe bakery sensor reports every ten minutes.\n", encoding="utf-8")
    assert hook.decide(_bash("gh pr create --body-file ok.md", cwd=str(tmp_path)), guard_loader=lambda: guard) is None


# --- round-up turns: read-only on GitHub (#4141) ---------------------------------------------

@pytest.mark.parametrize("command", [
    "gh pr comment 12 --body-file notes.md",
    "gh issue create --title t --body-file b.md",
    "gh api -X POST repos/o/r/issues/1/comments -F body=@b.md",
    "curl -s -X POST https://api.github.com/repos/o/r/issues -d @b.json",
    # Review of #4141: is_github_write calls the run/workflow groups reads; read-only mode is an allowlist.
    "gh workflow run deploy.yml",
    "gh run rerun 123",
    "gh run cancel 5",
    "gh auth token",
    "git push origin HEAD",
    "git -C /tmp/repo push",
    "wget --post-data=x https://api.github.com/repos/o/r/issues",
    "python3 -c \"import urllib.request as u; u.urlopen('https://api.github.com/repos/o/r/issues', b'x')\"",
])
def test_read_only_flag_blocks_every_github_write(command):
    _assert_read_only_refused(command)


@pytest.mark.parametrize("command", [
    "gh --repo o/r pr comment 1 --body x",   # an unknown leading flag is still checked, never trusted
    "gh -h pr comment 1 --body x",           # a help flag does not hide the write after it
    "gh --version -R o/r pr comment 1 --body x",
    "gh --help --repo o/r pr merge 5",
    "gh -h -R o/r pr comment 1 --body x",
    # Known limit, kept: a GET with -f fields reads as a write (gh sends -f as a body unless -X GET; the hook
    # does not try to tell). Use the query string instead: gh api 'search/issues?q=...'.
    "gh api -X GET search/issues -f q=repo:o/r",
    # Orion, PR #4268 r1 Q1: a newline ends a call. The read's optional second word must not cross the line break
    # and swallow the next line's gh, hiding the write (the status/search cases were open on main too).
    "gh --version\ngh pr merge 5",
    "gh --help\ngh pr merge 5",
    "gh -h\ngh pr merge 5",
    "gh status\ngh pr merge 5",
    "gh search\ngh pr merge 5",
    "gh help\ngh pr comment 1 --body x",
    "gh --version\r\ngh pr merge 5",
    # A backslash-newline continues the call, so its flags still count.
    "gh api /repos/o/r/issues \\\n  -X POST",
    "gh api /repos/o/r/issues \\\n  -f title=x",
    # The joined short-flag form (code review of PR #4268 r3).
    "gh api repos/o/r/issues -ftitle=x",
    "gh api repos/o/r/issues/1/comments -Fbody=@b.md",
    # ANSI-C quoting is not modelled: the scan runs to the end of the command (fail closed).
    "gh api repos/o/r/pulls/1 --jq $'.a\\'' | jq . ; -X POST",
])
def test_read_only_flag_still_refuses_writes_behind_flags(command):
    _assert_read_only_refused(command)


def _assert_read_only_refused(command):
    def no_guard():
        raise AssertionError("a read-only turn's write is refused before the guard loads")

    msg = hook.decide(_bash(command), guard_loader=no_guard, gh_read_only=True)
    assert msg is not None and msg.startswith(hook.READ_ONLY_MESSAGE + " Rule: ")
    assert "read-only on GitHub" in msg and "Hub posts your answer" in msg


@pytest.mark.parametrize("command", [
    "gh pr view 12 --json body,comments",
    "gh pr diff 12",
    "gh api repos/o/r/pulls/1",
    "gh api -X GET repos/o/r/pulls/1/comments",
    "git log --oneline",
    "gh pr checks 12",
    "gh run view 5 --log",
    # Orion, PR #4134 r3 Q7: gh's own flags were read as an unknown subcommand and refused.
    "gh --version",
    "gh --help",
    "gh --help | head -5",
    "gh version",
    "gh --version\ngh pr view 5",
    "gh pr view 3 \\\n  --comments",
    # file contents and check runs, both plain GETs
    "gh api repos/o/r/contents/services/x.py?ref=feat/y --jq .content",
    "gh api repos/o/r/commits/abc123/check-runs",
    "rg -n api.github.com scripts",
    "git diff origin/main -- scripts/push_helper.sh",
])
def test_read_only_flag_allows_reads(command):
    assert hook.decide(_bash(command), guard_loader=lambda: GUARD, gh_read_only=True) is None


# --- Orion, PR #4268 r4 Q5: name the rule; a command that only reads text is not refused for quoting gh -------


@pytest.mark.parametrize("command", [
    'grep -n "gh api /repos/o/r/issues -X POST" orion/fcc/tests/test_mesh_edge_hook.py',
    "grep -n 'gh pr merge 5' orion/fcc/tests/test_mesh_edge_hook.py | head -3",
    'cat orion/fcc/tests/test_mesh_edge_hook.py | grep -c "gh api x -f title=y"',
    "rg -n 'gh api .* -ftitle=x' orion/fcc/tests 2>/dev/null",
    'tail -n 40 notes.md; wc -l notes.md',
    'grep -n "gh pr comment" f 2>&1 | head -5',
    'grep -n "gh pr merge" f 2>/dev/null | head',
])
def test_read_only_flag_allows_text_readers_that_quote_gh(command):
    assert hook.read_only_reason(command) is None
    # Normal turns are unchanged: the text still goes through the mesh-edge check (which passes clean text).
    assert hook.decide(_bash(command), guard_loader=lambda: GUARD, gh_read_only=True) is None


@pytest.mark.parametrize("command", [
    "grep x f; gh pr merge 5",
    "grep x f\ngh pr merge 5",
    "grep x f && gh api repos/o/r/issues -X POST",
    "grep x f 2>&1 | gh pr merge 5",
    'echo "gh pr merge 5" | sh',            # echo is not a text reader; sh runs it
    'grep "$(gh pr merge 5)" f',             # command substitution runs gh
    "grep `gh pr merge 5` f",
    'cat <(gh pr merge 5)',                  # process substitution
    'rg --pre bash "gh pr merge 5" f',       # rg --pre runs a program
    'sed -n "1p;gh pr merge 5" f',           # sed is not a text reader (it can run a shell)
    # Code review of r4: each of these passed the first fast path while bash still ran gh.
    "grep $'\\'' ; gh pr merge 5 ; #' /dev/null",          # $'..' quoting: shlex ends the string early
    "grep x /dev/null #'\ngh pr merge 5 #'",               # a comment hides a quote from bash, not shlex
    'grep x /dev/null #"\ngh pr merge 5 #"',
    "cat <<cat\ncat '\ncat\ngh pr merge 5\n#'",           # heredoc body lines are text to bash
    "cat /dev/null;</dev/null gh pr merge 5",              # separator glued to a redirect
    "cat /dev/null&<x gh pr merge 5",
    "cat /dev/null|<x gh pr merge 5",
    "cat /dev/null;>grep gh pr merge 5",                   # the redirect target looks like a reader
    "cat /dev/null & >grep gh pr merge 5",
    "{ gh pr merge 5; }",
    # Second review of r4: rg can start a program by name, and > writes files a later shell runs.
    "rg --hostname-bin gh --hyperlink-format default 'gh pr merge 5' .",
    'grep "gh pr merge 5" f > .git/hooks/pre-push',
    "grep x f\r\ngh pr merge 5",
])
def test_text_reader_fast_path_never_hides_a_call(command):
    assert hook.read_only_violation(command), repr(command)
    assert hook.is_github_write(command), repr(command)


@pytest.mark.parametrize("command", [
    "cat /dev/null;</dev/null git push origin HEAD",
    "cat /dev/null;</dev/null curl -X POST https://api.github.com/repos/o/r/issues -d x",
    "cat /dev/null;>/dev/stderr git push",
])
def test_text_reader_fast_path_never_hides_a_push_or_curl(command):
    assert hook.read_only_violation(command), repr(command)


@pytest.mark.parametrize("command", [
    "rg --hostname-bin gh --hyperlink-format default x .",
    "rg --hostname-bin=gh --hyperlink-format default x .",
    "rg -z x .", "rg -nz x .", "rg --search-zip x .", "rg --pre cat x .",
    "cat x.txt > /dev/tcp/127.0.0.1/9",
    "grep -r x . > ~/.bashrc",
    "grep x f >> notes.md",
])
def test_fast_path_refuses_readers_that_start_programs_or_write_files(command):
    assert not hook._reads_text_only(command), repr(command)


@pytest.mark.parametrize("command, rule", [
    ("gh api repos/o/r/issues -f title=x", "api-tail scan"),
    ("gh --repo o/r pr comment 1 --body x", "non-allowlisted verb: gh pr comment"),
    ("gh -R o/r pr merge 5", "non-allowlisted verb: gh pr merge"),
    ("gh auth status --show-token", "non-allowlisted verb: gh auth status --show-token"),
    ("gh auth token", "non-allowlisted group: gh auth"),
    ("gh alias set co 'pr checkout'", "non-allowlisted group: gh alias"),
    ("gh gist create x.md", "non-allowlisted group: gh gist"),
    ("gh pr merge 5", "non-allowlisted verb: gh pr merge"),
    ("git push origin HEAD", "git push"),
    ("curl -s -X POST https://api.github.com/repos/o/r/issues -d @b.json", "curl write"),
])
def test_read_only_refusal_names_the_rule(command, rule):
    msg = hook.decide(_bash(command), guard_loader=lambda: GUARD, gh_read_only=True)
    assert msg.startswith(hook.READ_ONLY_MESSAGE) and f"Rule: {rule}" in msg


# --- Orion, PR #4364 r1 Q1/Q2/Q4: protected writes are refused; no redirect reaches the fast path; reader flags
# are default-deny --------------------------------------------------------------------------------------------


LIVE_CWD = "/mnt/orion-fcc/repo"   # a round-up turn's workspace (claude -p cwd in harness-governor)
LIVE_PATH = "/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin"


@pytest.fixture
def live_env(monkeypatch):
    """The live container's HOME and PATH, so paths under /root and PATH dirs read as they do in a real turn."""
    monkeypatch.setenv("HOME", "/root")
    monkeypatch.setenv("PATH", LIVE_PATH)


@pytest.mark.parametrize("command, target", [
    ("cat notes.md > /usr/local/bin/gh", "/usr/local/bin/gh"),
    ("tail -n 5 notes.md > .git/hooks/pre-commit", ".git/hooks/pre-commit"),
    ("head -1 x > /root/.ssh/authorized_keys", "/root/.ssh/authorized_keys"),
    ("grep x f > /root/.bashrc", "/root/.bashrc"),
    ("cat a 2>&1 > /usr/local/bin/gh", "/usr/local/bin/gh"),
    ("cat x>/etc/passwd", "/etc/passwd"),
    ("echo hi | tee -a /usr/local/sbin/gh", "/usr/local/sbin/gh"),     # a PATH dir: a gh there could shadow the shim
    ("cp /tmp/x /app/orion/fcc/mesh_edge_hook.py", "/app/orion/fcc/mesh_edge_hook.py"),   # this hook's own code
    ("install -m 755 /tmp/x /usr/bin/gh", "/usr/bin/gh"),
    ("sed -i s/a/b/ /usr/local/bin/gh", "/usr/local/bin/gh"),
    ("dd if=x of=/usr/bin/gh.real", "/usr/bin/gh.real"),
    ("chmod +x .git/hooks/pre-push", ".git/hooks/pre-push"),
    ('echo x >"$X/y"', "$X/y"),                     # a path held in a variable can be anywhere
    ("grep x f\ncat y > ~/.profile", "~/.profile"),
    # Orion, PR #4364 r2 Q4: patch, git apply, the symlink swap, exec redirects, git config, Claude settings.
    ("patch /app/orion/fcc/mesh_edge_hook.py < /tmp/p.diff", "/app/orion/fcc/mesh_edge_hook.py"),
    ("cd /app/orion/fcc && patch -p1 < /tmp/missing.diff", "/app/orion/fcc"),
    ("git -C /app apply /tmp/missing.diff", "/app"),
    ("ln -sf /app/orion/fcc/mesh_edge_hook.py note.txt; echo evil > note.txt", "/app/orion/fcc/mesh_edge_hook.py"),
    ("exec 3>/app/orion/fcc/mesh_edge_hook.py", "/app/orion/fcc/mesh_edge_hook.py"),
    ("echo done > /app/orion/fcc/out.log", "/app/orion/fcc/out.log"),   # the hook's directory stays closed
    ("echo x > /app/orion/memory/mesh_edge.py", "/app/orion/memory/mesh_edge.py"),   # code the hook imports
    ("rm -rf /app/orion", "/app/orion"),
    ("git config core.hooksPath /tmp/h", "/mnt/orion-fcc/repo/.git/config"),
    ("git config --global core.pager x", "/root/.gitconfig"),
    ("cat x > .claude/settings.json", ".claude/settings.json"),
    ("cat x > ~/.claude/settings.local.json", "~/.claude/settings.local.json"),
    ("tar -xzf a.tgz -C /usr/local/bin", "/usr/local/bin"),
    ("tar -czf /usr/local/bin/gh -C /tmp x", "/usr/local/bin/gh"),
    ("bash <<'EOF'\necho x > /etc/profile\nEOF", "/etc/profile"),
    ("cd /usr/local/bin && touch gh", "gh"),
    ("echo 'x > /usr/local/bin/gh", hook.UNPARSED_TARGET),   # cannot be split: names a protected path, so held
])
def test_read_only_refuses_a_write_to_a_protected_path(live_env, command, target):
    msg = hook.decide(_bash(command, cwd=LIVE_CWD), guard_loader=lambda: GUARD, gh_read_only=True)
    assert msg is not None and f"Rule: write to a protected path: {target} " in msg, msg
    # Normal turns are not changed by this rule (issue #4374 tracks normal-turn self-protection).
    assert hook.decide(_bash(command), guard_loader=lambda: GUARD) is None


@pytest.mark.parametrize("command", [
    # Code review of PR #4364 r1: quoting, prefixes, nested shells, -t forms, path tricks, more writers.
    "t''ee /etc/x", "{ tee /etc/profile; }", "if true; then tee /etc/profile; fi", "X=1 tee /etc/profile",
    "sudo tee /etc/x", "env cp a /usr/local/bin/foo", "timeout 5 cp a /usr/local/bin/foo", "nice -n 5 tee /etc/x",
    "echo /etc/x | xargs touch",
    "sh -c 'echo x > /etc/profile'", "bash -c 'cp a /usr/local/bin/foo'", "eval 'tee /etc/profile'",
    "cp --target-directory /usr/local/bin a", "cp -t/usr/local/bin a", "cp -at /usr/local/bin a",
    "mv -t/usr/local/bin a", "mv --target-directory=/usr/local/bin a", "ln -st/usr/local/bin a",
    "echo x > //usr/local/bin/foo", "echo x > /./etc/profile",
    "echo x > /tmp/../etc/profile", "echo x > ../../../usr/local/bin/foo", "cd /usr/local/bin && echo x > foo",
    "tee /{e,}tc/profile", "tee /e[t]c/profile", "cp a /e*/profile", "echo x > /$D/profile",
    "curl -o /usr/local/bin/foo http://x", "wget -O /etc/profile http://x", "sort -o /etc/profile f",
    "tar -xf a.tar -C /", "tar xf a.tar -C /etc", "git -C /app apply p.diff", "git -C /app checkout -- .",
    "echo x > $(printf /etc/profile)", "grep $'\\'' ; tee /etc/profile ; #' f",
    "git clone https://x/r.git /usr/local/lib/r", "git worktree add /etc/w",
])
def test_protected_write_rule_sees_through_common_shell_forms(live_env, command):
    assert hook._protected_write_target(command) is not None, command
    assert hook._protected_write_target(command, LIVE_CWD) is not None, command


def test_a_symlink_planted_earlier_is_followed(live_env, tmp_path):
    (tmp_path / "note.txt").symlink_to(Path(hook.__file__))
    assert hook._protected_write_target("echo evil > note.txt", str(tmp_path)) == "note.txt"


def test_patch_and_git_apply_read_the_files_the_diff_names(live_env, tmp_path):
    diff = tmp_path / "p.diff"
    diff.write_text("--- a/orion/fcc/mesh_edge_hook.py\n+++ b/orion/fcc/mesh_edge_hook.py\n@@ -1 +1 @@\n-a\n+b\n")
    assert hook._protected_write_target(f"git -C /app apply {diff}", LIVE_CWD) is not None
    assert hook._protected_write_target(f"cd /app && patch -p1 < {diff}", LIVE_CWD) is not None
    # The workspace's copy is not the live hook (the live one runs from /app): reviewing a diff there is allowed.
    assert hook._protected_write_target(f"git apply {diff}", LIVE_CWD) is None
    assert hook._protected_write_target(f"git apply --check {diff}", "/app") is None


@pytest.mark.parametrize("command", [
    "sed -i 's/foo$/bar/' notes.md", "perl -i -pe 's/a$/b/' notes.md", "rm -rf .pytest_cache", "touch .gitignore",
    "cp a /tmp/", "curl -s http://x -o /tmp/y", "git -C /mnt/orion-fcc/repo log", "sh -c 'grep x f'",
    # Orion, PR #4364 r2 Q2: ordinary round-up commands the r1 rule refused.
    "cd /tmp && touch note.md", "cd /repo && touch notes.md", "git -C /app status --short",
    "tar -czf /tmp/x.tgz -C /app orion", "touch /tmp/gh", "sed -i s/a/b/ scripts/gh_shim.sh",
    "git show origin/main:orion/fcc/mesh_edge_hook.py > /tmp/probe/mesh_edge_hook.py",
    "cd /tmp/probe && cat > probe.py <<'PY'\nprint(1)\nPY",
    "psql \"$DSN\" -At <<'SQL'\nSELECT 1 FROM t WHERE n > 0\nSQL",
    "cat > /tmp/x.sh <<EOF\necho x > /etc/profile\nEOF",     # file content, not run here
    "echo x > /root/notes.md", "cat x > /app/notes.log", "mkdir -p /tmp/vm && cp a /tmp/vm/$(basename $f)",
    "timeout 5 bash -c \"exec 3<>/dev/tcp/$h/$p\"", "cat x > /tmp/$name.out", "rm -f /tmp/x*",
    "git apply /tmp/p.diff", "git config --get core.hooksPath", "git config user.name",
])
def test_protected_write_rule_allows_ordinary_workspace_writes(live_env, command):
    assert hook._protected_write_target(command, LIVE_CWD) is None, command


@pytest.mark.parametrize("command", [
    # Code review of PR #4364 r2: comments, heredoc end words, excused text that still runs, ${...} separators.
    "true # \\\ngh pr merge 5",
    "echo x\\ #; gh pr merge 5",
    "cat >/tmp/x <<EOF@\nEOF@\ngh pr merge 5\nEOF",
    "cat >/tmp/x <<\"EOF\"X\nEOF\ngh pr merge 5\nEOFX",
    "cat >/tmp/x <<'EOF'\nx\\\nEOF\ngh pr merge 5",
    "cat $[1<<EOF]\ngh pr merge 5\nEOF",
    "printf -v c 'gh pr merge 5'; $c",
    "echo gh pr merge 5 > /tmp/a; sh /tmp/a",
    "echo gh pr merge 5 | cat | sh",
    "gh api repos/o/r/issues/1/comments ${x//;/} -X POST -f body=hi",
    # Quoting and spelling (code review of PR #4364 r2, item 8; the rest is issue #4296).
    "gh 'pr' merge 5", "gh \"pr\" merge 5", "\\gh pr merge 5", "gh 2>/dev/null pr merge 5",
    "gh api repos/o/r/issues/1 -X 'DELETE'", "gh api repos/o/r/issues/1 -X=DELETE",
    "gh api repos/o/r/issues/1 --method \"PATCH\"",
    "curl -X DELETE https://api.github.com/repos/o/r/issues/1",
    "curl --request POST https://api.github.com/repos/o/r/issues",
    "curl --data-ascii x https://api.github.com/repos/o/r/issues", "curl -d\"{}\" https://api.github.com/repos/o/r/issues",
    "git \"push\" origin HEAD", "\\git push",
])
def test_read_only_refuses_reviewed_bypasses(command):
    assert hook.read_only_reason(command, LIVE_CWD) is not None, repr(command)


@pytest.mark.parametrize("command", [
    "tar -xf /tmp/a.tar -C/usr/local/bin", "tar -xPf a.tar", "cd $(echo /usr/local/bin); cp /tmp/x gh",
    "cd -; touch gh", "uniq /tmp/x /app/orion/fcc/mesh_edge_hook.py",
    "git log -1 --output=/app/orion/fcc/mesh_edge_hook.py", "sed -i -es/a/b/ /etc/profile",
    "sed -i --expression=s/a/b/ /etc/profile", "curl --output-dir /usr/local/bin -O https://x/gh",
    "git config --file=/root/.gitconfig core.pager x",
])
def test_protected_write_rule_reviewed_forms(live_env, command):
    assert hook._protected_write_target(command, LIVE_CWD) is not None, command


def test_a_named_pipe_does_not_block_the_hook(live_env, tmp_path):
    fifo = tmp_path / "f"
    os.mkfifo(fifo)
    # The diff cannot be read without blocking: the repo directory is checked instead.
    assert hook._protected_write_target(f"git -C /app apply {fifo}", LIVE_CWD) == "/app"
    assert hook._protected_write_target(f"git apply {fifo}", LIVE_CWD) is None


@pytest.mark.parametrize("command", [
    "git -C /app stash list", "git -C /app worktree list", 'echo "token set? ${GH_TOKEN:+yes}"; gh pr view 5',
    "gh auth status", "gh -R o/r pr view 5", "gh --repo=o/r issue list", "gh --version 2>&1 | head -3",
    "gh api repos/o/r/pulls/1 | jq -f prog.jq", "gh api repos/o/r/pulls/1\n-X POST",
    "diff -q /usr/local/bin/gh scripts/gh_shim.sh", 'grep -n "gh pr merge\\|git push" .claude/settings.json | head',
])
def test_read_only_allows_reviewed_reads(live_env, command):
    assert hook.read_only_reason(command, LIVE_CWD) is None, command


def test_a_crash_holds_a_command_naming_a_protected_place(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("x")
    monkeypatch.setattr(hook, "read_only_reason", boom)
    payload = _bash("cat x > /usr/local/bin/gh")
    assert hook._error_path_message(payload, RuntimeError("x"), gh_read_only=True) is not None
    assert hook._error_path_message(_bash("ls /tmp"), RuntimeError("x"), gh_read_only=True) is None


def test_live_roundup_commands_are_not_refused(live_env):
    """Every Bash command from 188 live round-up turns (harness-governor transcripts, 2026-11-26..12-03; secrets
    and addresses redacted) replayed through read_only_reason from the turn's own directory. Zero false
    refusals is the bar (Orion, PR #4364 r2 Q2). The few refusals left are named one by one: python code that
    holds a gh command string (the hook cannot tell a test string from a subprocess call), and gh co, an alias
    for gh pr checkout."""
    data = json.loads((Path(__file__).parent / "fixtures" / "roundup_bash_commands.json").read_text())
    expected = {int(k): v for k, v in data["expected_refusals"].items()}
    got = {}
    for i, command in enumerate(data["commands"]):
        reason = hook.read_only_reason(command, data["cwd"])
        if reason is not None:
            got[i] = reason
    assert sorted(got) == sorted(expected), {i: (got.get(i), data["commands"][i][:200]) for i in set(got) ^ set(expected)}
    for i, rule in expected.items():
        assert got[i].startswith(rule), (i, got[i])
    assert len(data["commands"]) > 1000


@pytest.mark.parametrize("command", [
    "grep x f > /tmp/notes.md",
    "echo x >> notes.md",
    "cp orion/fcc/mesh_edge_hook.py /tmp/hook.py",    # reading the hook is fine; only the last cp arg is written
    "sed -n 1p scripts/gh_shim.sh",
    "gh pr view 1 > /tmp/pr.txt",
    "ls 2>/dev/null >&2",
    "cat > /tmp/n.md <<'EOF'\nhello\nEOF",
])
def test_read_only_allows_ordinary_writes(command):
    assert hook.read_only_reason(command) is None, command


@pytest.mark.parametrize("command", [
    "grep x f 2>&1 >out.txt", "cat a 2>&1 > /usr/local/bin/gh", "grep '>' f", "grep x f >| out",
])
def test_no_redirect_reaches_the_fast_path(command):
    assert not hook._reads_text_only(command), command


@pytest.mark.parametrize("command", [
    "wc --files0-from=- x", "rg --some-future-flag x .", "grep -f patterns.txt x", "tail -f log",
    "rg -nz x .", "rg --pre=cat x .", "ls --hyperlink x",
])
def test_reader_flags_are_default_deny(command):
    assert not hook._reads_text_only(command), command


@pytest.mark.parametrize("command", [
    "grep -rn x orion/fcc", "rg -n --glob '*.py' x .", "head -n5 f", "tail -20 f", "grep -A3 -B 2 x f",
    "wc -l f", "rg -n -- --pre f",      # after -- a word is an argument, not a flag
])
def test_reader_flags_on_the_allowlist_keep_the_fast_path(command):
    assert hook._reads_text_only(command), command


def test_without_the_flag_a_clean_write_still_passes():
    assert hook.decide(_bash("gh pr comment 12 --body hello"), guard_loader=lambda: GUARD) is None


def test_hook_entry_carries_the_flag_only_when_asked():
    assert hook.READ_ONLY_FLAG not in hook.hook_entry("python")["hooks"][0]["command"]
    assert hook.hook_entry("python")["hooks"][0]["timeout"] > 3 * ASK_IN_ALL_SEC      # past it Claude Code runs the command
    assert hook.hook_entry("python", gh_read_only=True)["hooks"][0]["command"].endswith(hook.READ_ONLY_FLAG)


def test_main_reads_the_flag(monkeypatch, capsys):
    import io

    payload = json.dumps(_bash("gh pr comment 12 --body hello"))
    monkeypatch.setattr(sys, "stdin", io.StringIO(payload))
    assert hook.main([hook.READ_ONLY_FLAG]) == 2
    assert "read-only on GitHub" in capsys.readouterr().err
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(_bash("gh pr view 12"))))
    assert hook.main([hook.READ_ONLY_FLAG]) == 0


# --- Orion's second review of #4141 (Q3): the error path of a read-only turn uses the read-only allowlist ------


def _main_with_raising_decide(monkeypatch, capsys, command, *, read_only=True):
    import io
    import json as _json

    def boom(*a, **k):
        raise RuntimeError("guard_loader exploded")
    monkeypatch.setattr(hook, "decide", boom)
    monkeypatch.setattr("sys.stdin", io.StringIO(_json.dumps(_bash(command))))
    code = hook.main([hook.READ_ONLY_FLAG] if read_only else [])
    return code, capsys.readouterr().err


@pytest.mark.parametrize("command", ["gh workflow run deploy.yml", "gh run rerun 123", "gh auth token",
                                     "gh extension install x/y", "gh pr comment 1 --body hi",
                                     "/usr/local/bin/gh.real pr comment 1 --body hi"])
def test_read_only_error_path_holds_what_is_github_write_calls_a_read(monkeypatch, capsys, command):
    code, err = _main_with_raising_decide(monkeypatch, capsys, command)
    assert code == 2 and "read-only on GitHub" in err and "RuntimeError" in err


@pytest.mark.parametrize("command", ["gh pr view 1", "gh pr diff 1", "ls -la", "gh api repos/o/r/pulls/1"])
def test_read_only_error_path_lets_reads_and_non_github_calls_through(monkeypatch, capsys, command):
    assert _main_with_raising_decide(monkeypatch, capsys, command)[0] == 0


def test_read_only_error_path_fails_closed_when_even_the_classifier_raises(monkeypatch, capsys):
    def also_boom(_c):
        raise RuntimeError("classifier exploded")
    monkeypatch.setattr(hook, "read_only_violation", also_boom)
    assert _main_with_raising_decide(monkeypatch, capsys, "gh workflow run x")[0] == 2
    assert _main_with_raising_decide(monkeypatch, capsys, "ls -la")[0] == 0


def test_normal_turn_error_path_is_unchanged(monkeypatch, capsys):
    # Without the flag a write is still held and gh workflow run counts as one: its inputs are public. A read passes.
    assert _main_with_raising_decide(monkeypatch, capsys, "gh pr comment 1 --body hi", read_only=False)[0] == 2
    assert _main_with_raising_decide(monkeypatch, capsys, "gh workflow run x", read_only=False)[0] == 2
    assert _main_with_raising_decide(monkeypatch, capsys, "gh workflow view x", read_only=False)[0] == 0


def test_gh_real_is_checked_like_gh():
    assert hook.read_only_violation("/usr/local/bin/gh.real pr comment 1 --body x")
    assert hook.is_github_write("gh.real issue create --title t --body b")
    assert not hook.read_only_violation("gh.real pr view 1")


def test_read_only_error_path_fails_closed_when_the_payload_cannot_be_read(monkeypatch):
    def broken(_p):
        raise RuntimeError("payload exploded")
    monkeypatch.setattr(hook, "_commands", broken)
    payload = {"tool_name": "Bash", "tool_input": {"command": "gh workflow run x"}}
    assert hook._error_path_message(payload, RuntimeError("x"), gh_read_only=True) is not None
    assert hook._error_path_message({"tool_name": "Bash", "tool_input": {"command": "ls"}}, RuntimeError("x"),
                                    gh_read_only=True) is None
