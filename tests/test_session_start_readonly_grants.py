"""Session start names a readable relation that no grant file has, and stays quiet when there is none."""
from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _hook():
    spec = importlib.util.spec_from_file_location(
        "session_start_readonly_grants", ROOT / "scripts" / "hooks" / "session_start_readonly_grants.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_one_unnamed_grant_is_the_session_text_and_a_clear_list_is_silence():
    hook = _hook()
    assert hook.context([]) == ""
    text = hook.context([f"orion_readonly can read public.scratch_{i}" for i in range(9)])
    assert text.startswith("A live orion_readonly grant has no file on main.")
    assert "public.scratch_0" in text and "public.scratch_7" in text
    assert "public.scratch_8" not in text
    assert text.endswith("...and 1 more")
    payload = json.loads(json.dumps({
        "hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": text}
    }))
    assert payload["hookSpecificOutput"]["hookEventName"] == "SessionStart"


def test_a_census_that_does_not_finish_is_not_silence():
    hook = _hook()
    assert hook.census_text(lambda: []) == ""

    def boom():
        raise RuntimeError("db")

    assert hook.census_text(boom) == hook.CENSUS_FAILED
    assert "did not finish" in hook.CENSUS_FAILED


def test_session_start_settings_names_the_hook():
    text = (ROOT / ".claude" / "settings.json").read_text()
    assert "scripts/hooks/session_start_readonly_grants.py" in text


def test_a_stalled_census_prints_before_the_hook_is_killed():
    """A harness kill writes nothing, the same shape as a clean census. The query gives up first."""
    import json

    settings = json.loads((ROOT / ".claude" / "settings.json").read_text())
    hook_timeout = None
    for group in settings["hooks"]["SessionStart"]:
        for hook in group["hooks"]:
            if hook["command"].endswith("session_start_readonly_grants.py\""):
                hook_timeout = hook["timeout"]
    assert hook_timeout == 20
    spec = importlib.util.spec_from_file_location(
        "blind_gate_census_timeout", ROOT / "scripts" / "check_orion_readonly_blind_live.py")
    gate = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(gate)
    assert gate.CENSUS_TIMEOUT_S < hook_timeout
    seen = []

    def fake(query, timeout=120):
        seen.append(timeout)
        return []

    gate._psql = fake
    gate.named_on_main = lambda: set()      # a CI checkout has no origin/main
    assert gate.CENSUS_TIMEOUT_S + 2 * gate.GIT_TIMEOUT_S < hook_timeout
    assert gate.unnamed_grant_texts() == []
    assert seen == [gate.CENSUS_TIMEOUT_S]


def _repo(tmp_path):
    def git(*args):
        return subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                              check=True, capture_output=True, text=True).stdout.strip()

    def commit(rel, text):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        git("add", "-A")
        git("commit", "-qm", rel)

    git("init", "-q")
    return git, commit


def _gate():
    spec = importlib.util.spec_from_file_location("blind_gate_on_main", ROOT / "scripts" / "check_orion_readonly_blind_live.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_the_files_of_main_count_and_not_the_ones_of_an_old_worktree(tmp_path):
    """Issue #5873: a worktree older than a grant file said the grant had no file on main."""
    git, commit = _repo(tmp_path)
    commit("scripts/sql/a.sql", "-- é, two bytes\nGRANT SELECT ON public.a TO orion_readonly;")
    old = git("rev-parse", "HEAD")
    commit("scripts/sql/b.sql", "/* a comment nobody closed\n")
    commit("services/orion-x/c.sql", "GRANT SELECT ON orion_scope.c TO orion_readonly;\n")
    commit("scripts/sql/deep/d.sql", "GRANT SELECT ON public.d TO orion_readonly;\n")
    git("update-ref", "refs/remotes/origin/main", "HEAD")
    git("checkout", "-q", old)
    commit("scripts/sql/only_here.sql", "GRANT SELECT ON public.only_here TO orion_readonly;\n")
    gate = _gate()
    named = gate.named_on_main(tmp_path)
    assert named == {"public.a", "orion_scope.c"}
    assert not (tmp_path / "services").exists()
    gate.named_on_main = lambda: named
    live = lambda _q: ["public.a", "orion_scope.c", "public.only_here"]  # noqa: E731
    assert gate.unnamed_grant_texts(live) == ["orion_readonly can read public.only_here, but no grant file names it"]


def test_a_main_that_git_cannot_read_is_no_clean_answer(tmp_path, capsys):
    git, commit = _repo(tmp_path)
    commit("scripts/sql/a.sql", "GRANT SELECT ON public.a TO orion_readonly;")
    gate = _gate()
    with pytest.raises(gate.MainUnread):
        gate.named_on_main(tmp_path)        # no origin/main, and the worktree's own file does not stand in for it

    def unread():
        raise gate.MainUnread("no origin/main")

    gate.named_on_main = unread
    assert _hook().census_text(lambda: gate.unnamed_grant_texts(lambda _q: [])) == _hook().CENSUS_FAILED
    assert gate.main(["--grants"], read=lambda _q: []) == 2
    assert "reason=main_unreadable" in capsys.readouterr().out
