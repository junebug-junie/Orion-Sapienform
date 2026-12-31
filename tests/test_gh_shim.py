"""gh shim: bot token only inside Claude Code sessions with no token already set, never for user-only subcommands
(even after global flags); hooks still match. Also the token script's repo lookup, expiry math and errors."""
import os, re, stat, subprocess, sys

import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "hooks"))


def _run(tmp_path, args, **env):
    real = tmp_path / "real_gh"
    real.write_text('#!/bin/sh\necho "token=$GH_TOKEN args=$*"\n'); real.chmod(real.stat().st_mode | stat.S_IEXEC)
    bot = tmp_path / "bot.py"
    bot.write_text("print('BOTTOKEN')\n")
    base = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "ORION_REAL_GH": str(real), "ORION_GH_BOT_SCRIPT": str(bot)}
    base.update(env)
    return subprocess.run(["sh", str(ROOT / "scripts" / "gh_shim.sh"), *args], env=base, capture_output=True, text=True).stdout


def test_bot_token_inside_claude_session(tmp_path):
    assert "token=BOTTOKEN" in _run(tmp_path, ["pr", "list"], CLAUDECODE="1")


def test_user_login_outside_claude_session(tmp_path):
    assert "token= " in _run(tmp_path, ["pr", "list"])


def test_off_switch(tmp_path):
    assert "token= " in _run(tmp_path, ["pr", "list"], CLAUDECODE="1", ORION_GH_AS_USER="1")


def test_user_only_subcommands_skip_bot(tmp_path):
    for sub in ("project", "secret", "auth"):
        assert "token= " in _run(tmp_path, [sub, "x"], CLAUDECODE="1")


def test_global_flags_before_a_user_only_subcommand_still_skip_bot(tmp_path):
    # Orion's review of #4046, finding 1: `gh -R o/r project list` got the bot token.
    for args in (["-R", "o/r", "project", "list"], ["--repo", "o/r", "auth", "status"], ["--repo=o/r", "secret", "list"],
                 ["-R", "o/r", "config", "get", "x"], ["--help"], []):
        assert "token= " in _run(tmp_path, args, CLAUDECODE="1"), args


def test_global_flags_before_a_bot_subcommand_still_get_bot(tmp_path):
    for args in (["-R", "o/r", "pr", "create", "--fill"], ["--repo=o/r", "pr", "list"], ["-R", "project", "pr", "list"]):
        assert "token=BOTTOKEN" in _run(tmp_path, args, CLAUDECODE="1"), args


def test_an_injected_token_always_wins(tmp_path):
    # Orion's lanes inject GH_TOKEN (a PAT for orion-sapienform); the shim never overwrites a token it did not mint.
    assert "token=ORIONPAT" in _run(tmp_path, ["pr", "list"], CLAUDECODE="1", GH_TOKEN="ORIONPAT")
    out = _run(tmp_path, ["pr", "list"], CLAUDECODE="1", GITHUB_TOKEN="ORIONPAT")
    assert "BOTTOKEN" not in out


def test_shim_falls_through_to_an_interpreter_that_works(tmp_path):
    broken = tmp_path / "broken_py"; broken.write_text("#!/bin/sh\necho 'no jwt' >&2\nexit 3\n"); broken.chmod(0o755)
    # ORION_GH_BOT_PYTHON fails (like a python3 without PyJWT); python3 on PATH succeeds.
    assert "token=BOTTOKEN" in _run(tmp_path, ["pr", "list"], CLAUDECODE="1", ORION_GH_BOT_PYTHON=str(broken))


def test_a_failure_other_than_missing_pyjwt_is_not_retried(tmp_path):
    # Review: retrying "no app" / "no remote" / GitHub down on every interpreter multiplied the wait.
    count = tmp_path / "count"
    py = tmp_path / "py4"; py.write_text(f"#!/bin/sh\necho x >> {count}\necho 'no remote' >&2\nexit 4\n"); py.chmod(0o755)
    real = tmp_path / "real_gh"; real.write_text('#!/bin/sh\necho "token=$GH_TOKEN"\n'); real.chmod(0o755)
    r = subprocess.run(["sh", str(ROOT / "scripts" / "gh_shim.sh"), "pr", "list"], capture_output=True, text=True,
                       env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), "CLAUDECODE": "1", "ORION_REAL_GH": str(real),
                            "ORION_GH_BOT_SCRIPT": str(tmp_path / "bot.py"), "ORION_GH_BOT_PYTHON": str(py)})
    assert count.read_text().count("x") == 1 and "no remote" in r.stderr and "token=" in r.stdout


def test_repo_flag_is_passed_to_the_token_script(tmp_path):
    py = tmp_path / "py_repo"; py.write_text('#!/bin/sh\necho "R$ORION_GITHUB_APP_REPO"\n'); py.chmod(0o755)
    assert "token=Ro/r" in _run(tmp_path, ["-R", "o/r", "pr", "list"], CLAUDECODE="1", ORION_GH_BOT_PYTHON=str(py))
    assert "token=Rx/y" in _run(tmp_path, ["--repo=x/y", "pr", "list"], CLAUDECODE="1", ORION_GH_BOT_PYTHON=str(py))
    assert "token=Rset/r" in _run(tmp_path, ["-R", "o/r", "pr", "list"], CLAUDECODE="1", ORION_GH_BOT_PYTHON=str(py),
                                  ORION_GITHUB_APP_REPO="set/r")


def test_orion_gh_bot_python_is_tried_first(tmp_path):
    pick = tmp_path / "pick_py"; pick.write_text("#!/bin/sh\necho PICKED\n"); pick.chmod(0o755)
    assert "token=PICKED" in _run(tmp_path, ["pr", "list"], CLAUDECODE="1", ORION_GH_BOT_PYTHON=str(pick))


def test_failed_token_warning_names_the_reason(tmp_path):
    bot = tmp_path / "nojwt.py"
    bot.write_text("import sys\nprint('github_app_bot: PyJWT is not installed', file=sys.stderr)\nraise SystemExit(3)\n")
    real = tmp_path / "real_gh"; real.write_text('#!/bin/sh\necho ran\n'); real.chmod(0o755)
    r = subprocess.run(["sh", str(ROOT / "scripts" / "gh_shim.sh"), "pr", "list"], capture_output=True, text=True,
                       env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), "CLAUDECODE": "1", "ORION_REAL_GH": str(real),
                            "ORION_GH_BOT_SCRIPT": str(bot)})
    assert "PyJWT" in r.stderr and "WARNING" in r.stderr and "ran" in r.stdout


def test_failed_token_warns_and_runs(tmp_path):
    real = tmp_path / "real_gh"; real.write_text('#!/bin/sh\necho ran\n'); real.chmod(0o755)
    r = subprocess.run(["sh", str(ROOT / "scripts" / "gh_shim.sh"), "pr", "list"], capture_output=True, text=True,
                       env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), "CLAUDECODE": "1", "ORION_REAL_GH": str(real),
                            "ORION_GH_BOT_SCRIPT": str(tmp_path / "missing.py")})
    assert "WARNING" in r.stderr and "ran" in r.stdout


def test_draft_gate_still_matches_plain_gh():
    import pr_draft_gate
    assert pr_draft_gate.gh_pr_commands("gh pr create --title x")[0]["verb"] == "create"


# --- scripts/github_app_bot.py ---------------------------------------------------------------------

def _bot_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("github_app_bot_t", ROOT / "scripts" / "github_app_bot.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_a_cached_token_is_served_without_pyjwt(tmp_path):
    # PyJWT is imported only when a token is minted. Block it (sys.modules['jwt'] = None) and serve from cache.
    import json, time
    (tmp_path / "app.json").write_text(json.dumps({"id": 1, "slug": "s"}))
    (tmp_path / "tokens-by-repo.json").write_text(json.dumps({"o/r": {"token": "CACHED", "expires_at": time.time() + 3600}}))
    code = ("import sys, runpy; sys.modules['jwt'] = None; sys.argv = ['bot', 'token']; "
            f"runpy.run_path({str(ROOT / 'scripts' / 'github_app_bot.py')!r}, run_name='__main__')")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={**os.environ, "ORION_GITHUB_APP_DIR": str(tmp_path), "ORION_GITHUB_APP_REPO": "o/r",
                                          "ORION_GITHUB_APP_REPOS": "o/r"})
    assert r.stdout.strip() == "CACHED", r.stderr


def test_expiry_is_utc_even_in_summer_dst():
    # Orion's review: mktime - timezone was one hour early for a June expiry under America/Denver.
    import calendar, time
    m = _bot_module()
    old = os.environ.get("TZ")
    os.environ["TZ"] = "America/Denver"; time.tzset()
    try:
        assert m._expiry_epoch("2026-06-15T12:00:00Z") == calendar.timegm((2026, 6, 15, 12, 0, 0, 0, 0, 0))
        assert m._expiry_epoch("2026-11-15T12:00:00Z") == calendar.timegm((2026, 11, 15, 12, 0, 0, 0, 0, 0))
    finally:
        if old is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = old
        time.tzset()


def test_repo_comes_from_env_or_git_remote_never_gh(monkeypatch, tmp_path):
    m = _bot_module()
    calls = []
    real_run = m.subprocess.run
    monkeypatch.setattr(m.subprocess, "run", lambda args, **kw: (calls.append(args), real_run(args, **kw))[1])
    monkeypatch.setenv("ORION_GITHUB_APP_REPO", "o/r")
    assert m._repo() == "o/r" and calls == []
    monkeypatch.delenv("ORION_GITHUB_APP_REPO")
    for url in ("git@github.com:junebug-junie/Orion-Sapienform.git", "https://github.com/junebug-junie/Orion-Sapienform",
                "ssh://git@github.com/junebug-junie/Orion-Sapienform.git"):
        d = tmp_path / str(abs(hash(url))); d.mkdir()
        real_run(["git", "init", "-q", str(d)], check=True)
        real_run(["git", "-C", str(d), "remote", "add", "origin", url], check=True)
        monkeypatch.chdir(d)
        assert m._repo() == "junebug-junie/Orion-Sapienform", url
    assert all(c[0] == "git" for c in calls)


def test_repo_without_a_github_remote_names_the_fix(monkeypatch, tmp_path, capsys):
    import pytest
    m = _bot_module()
    monkeypatch.delenv("ORION_GITHUB_APP_REPO", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as e:
        m._repo()
    assert e.value.code == 4 and "ORION_GITHUB_APP_REPO" in capsys.readouterr().err


def test_missing_pyjwt_names_itself(monkeypatch, capsys):
    import builtins, pytest
    m = _bot_module()
    real_import = builtins.__import__
    def fake(name, *a, **kw):
        if name == "jwt":
            raise ImportError("no jwt")
        return real_import(name, *a, **kw)
    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(SystemExit) as e:
        m._jwt_module()
    assert e.value.code == 3 and "PyJWT" in capsys.readouterr().err


def test_register_times_out_with_a_plain_message(monkeypatch, tmp_path, capsys):
    import pytest
    m = _bot_module()
    monkeypatch.setattr(m, "APP_JSON", tmp_path / "app.json")
    monkeypatch.setattr(m, "PORT", 0)
    monkeypatch.setattr(m.webbrowser, "open", lambda url: None)
    monkeypatch.setattr(m.threading.Event, "wait", lambda self, timeout=None: False)
    with pytest.raises(SystemExit) as e:
        m.register()
    assert e.value.code == 1 and "did not complete" in capsys.readouterr().err


def test_token_files_are_private_from_creation(tmp_path):
    m = _bot_module()
    p = tmp_path / "token.json"
    m._write_private(p, "x")
    assert p.read_text() == "x" and (p.stat().st_mode & 0o777) == 0o600
    p.chmod(0o644); m._write_private(p, "y")
    assert p.read_text() == "y" and (p.stat().st_mode & 0o777) == 0o600


# --- review of #4065: whole-argv -R, fail closed on writes, cache per repo, installer drift check ----

def _nobot(tmp_path, args, **env):
    bot = tmp_path / "nobot.py"; bot.write_text("import sys\nprint('down', file=sys.stderr)\nraise SystemExit(1)\n")
    real = tmp_path / "real_gh"; real.write_text('#!/bin/sh\necho "ran token=$GH_TOKEN"\n'); real.chmod(0o755)
    base = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "CLAUDECODE": "1", "ORION_REAL_GH": str(real),
            "ORION_GH_BOT_SCRIPT": str(bot)}
    base.update(env)
    return subprocess.run(["sh", str(ROOT / "scripts" / "gh_shim.sh"), *args], env=base, capture_output=True, text=True)


def test_repo_flag_anywhere_reaches_the_token_script(tmp_path):
    py = tmp_path / "py_repo"; py.write_text('#!/bin/sh\necho "R$ORION_GITHUB_APP_REPO"\n'); py.chmod(0o755)
    assert "token=Rother/repo" in _run(tmp_path, ["pr", "create", "--fill", "-R", "other/repo"], CLAUDECODE="1",
                                       ORION_GH_BOT_PYTHON=str(py))
    assert "token=Rx/y" in _run(tmp_path, ["pr", "list", "--repo=x/y"], CLAUDECODE="1", ORION_GH_BOT_PYTHON=str(py))


def test_user_only_subcommand_with_repo_after_it_still_skips_bot(tmp_path):
    assert "token= " in _run(tmp_path, ["project", "list", "-R", "o/r"], CLAUDECODE="1")


@pytest.mark.parametrize("args", [
    ["pr", "create", "--draft", "--fill"], ["-R", "o/r", "pr", "create", "--fill"], ["pr", "comment", "12", "-b", "x"],
    ["issue", "create", "-t", "x"], ["pr", "ready", "12"], ["pr", "merge", "12"],
    ["api", "-X", "POST", "/repos/o/r/pulls"], ["api", "--method=PATCH", "/repos/o/r/pulls/1"], ["api", "-XDELETE", "/x"],
    ["api", "/repos/o/r/issues", "-f", "title=x"],
    # Verbs not on any list are writes (review round 2): fail closed, not open.
    ["pr", "revert", "12"], ["release", "delete-asset", "v1", "a.zip"], ["repo", "deploy-key", "add", "k.pub"],
    ["label", "clone", "o/src"], ["codespace", "create"], ["pr", "-R", "o/r", "create"],
])
def test_a_write_without_a_bot_token_is_refused(tmp_path, args):
    r = _nobot(tmp_path, args)
    assert r.returncode == 3 and "REFUSED" in r.stderr and "ORION_GH_AS_USER=1" in r.stderr and "ran" not in r.stdout


@pytest.mark.parametrize("args", [["pr", "list"], ["pr", "view", "12"], ["api", "/repos/o/r/pulls"],
                                  ["api", "-X", "GET", "/repos/o/r/pulls", "-f", "state=open"], ["issue", "list"],
                                  ["-R", "o/r", "pr", "checks", "12"], ["co", "123"], ["run", "view", "1", "--log"], ["search", "prs", "x"],
                                  ["api", "-H", "Accept: x", "/repos/o/r"], ["status"],
                                  # Orion's round 2 on #4065: these are reads.
                                  ["--exclude", "foo", "pr", "list"], ["pr", "checkout", "12"],
                                  # gh sends GET when there is no -X and no fields, whatever the endpoint.
                                  ["api", "/repos/o/r/pulls/12/merge"], ["api", "/repos/o/r/issues/1/labels"]])
def test_a_read_without_a_bot_token_warns_and_runs_as_juniper(tmp_path, args):
    r = _nobot(tmp_path, args)
    assert r.returncode == 0 and "WARNING" in r.stderr and "ran token=" in r.stdout


def test_the_escape_hatch_writes_as_juniper(tmp_path):
    r = _nobot(tmp_path, ["pr", "create", "--fill"], ORION_GH_AS_USER="1")
    assert r.returncode == 0 and "ran token=" in r.stdout and r.stderr == ""


def test_shim_carries_a_version_marker():
    assert (ROOT / "scripts" / "gh_shim.sh").read_text().splitlines()[1].startswith("# orion-gh-shim: ")


def test_installer_writes_in_place_and_check_reports_drift(tmp_path):
    binp = tmp_path / "bin"; binp.mkdir(); app = tmp_path / "app"
    (binp / "gh.real").write_text("real"); (binp / "gh").write_text("#!/bin/sh\nold shim\n")
    inode = (binp / "gh").stat().st_ino
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "ORION_GH_SHIM_BIN": str(binp), "ORION_GITHUB_APP_DIR": str(app),
           "ORION_GH_SHIM_EXPECT_WORKTREE": "1"}
    inst = str(ROOT / "scripts" / "install_gh_shim.sh")
    chk = subprocess.run(["sh", inst, "--check"], env=env, capture_output=True, text=True)
    assert chk.returncode == 1 and "DRIFT" in chk.stderr
    # Where the plain install is refused or allowed is tested in a git repo the test builds itself
    # (test_plain_install_runs_only_from_the_primary_checkout_on_main): this checkout may be a PR branch,
    # a worktree, or CI's primary checkout on main after a push (issue #4363).
    r = subprocess.run(["sh", inst, "--force-from-here"], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    # Same inode: a single-file bind mount (Hub, harness-governor: /usr/local/bin/gh) sees the new text.
    assert (binp / "gh").stat().st_ino == inode
    assert (binp / "gh").read_bytes() == (ROOT / "scripts" / "gh_shim.sh").read_bytes()
    chk = subprocess.run(["sh", inst, "--check"], env=env, capture_output=True, text=True)
    assert chk.returncode == 0 and "installed:   # orion-gh-shim:" in chk.stdout
    assert "note:" not in chk.stderr   # the container note never shows on a host that has gh.real
    # Every install leaves a line a later reader can find (Orion's review of PR #4366, round 2, Q4).
    log = (tmp_path / ".orion" / "gh_shim_installs.log").read_text().splitlines()
    assert len(log) == 1 and " mode=force-from-here " in log[0] and f" bin={binp} " in log[0] and "orion-gh-shim: " in log[0]


def _path_without_a_gh_shim():
    # This host's own ~/.local/bin holds a real shim (gh + gh.real): keep it out, so --check sees a bare container.
    return os.pathsep.join(p for p in os.environ["PATH"].split(os.pathsep) if p and not os.path.exists(os.path.join(p, "gh.real")))


def _container_check(tmp_path, shim_bytes=None, **extra):
    """--check as inside Hub/harness-governor: HOME has nothing installed; when shim_bytes is given, a gh with
    gh.real beside it sits on PATH (the host's copy, bind-mounted at /usr/local/bin/gh)."""
    path = _path_without_a_gh_shim()
    if shim_bytes is not None:
        ulb = tmp_path / "usr_local_bin"; ulb.mkdir()
        (ulb / "gh").write_bytes(shim_bytes); (ulb / "gh").chmod(0o755)
        (ulb / "gh.real").write_text("#!/bin/sh\n"); (ulb / "gh.real").chmod(0o755)
        path = f"{ulb}{os.pathsep}{path}"
    home = tmp_path / "root"; home.mkdir()
    env = {"PATH": path, "HOME": str(home), **extra}
    return subprocess.run(["sh", str(ROOT / "scripts" / "install_gh_shim.sh"), "--check"], env=env, capture_output=True,
                          text=True)


def test_check_with_nothing_installed_says_so_and_reports_no_drift(tmp_path):
    # Orion's review of PR #4366, round 2, Q1: the note fired, then two false DRIFT lines and exit 1 followed.
    r = _container_check(tmp_path, ORION_GH_SHIM_EXPECT_WORKTREE="1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "DRIFT" not in r.stderr and "Nothing to check" in r.stderr and "run --check on the host" in r.stderr.lower()


def test_check_inside_a_container_checks_the_gh_that_runs_there(tmp_path):
    # Only the gh on PATH (with gh.real beside it) is checked; the token script is not mounted there, so not checked.
    shim = (ROOT / "scripts" / "gh_shim.sh").read_bytes()
    r = _container_check(tmp_path, shim, ORION_GH_SHIM_EXPECT_WORKTREE="1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "usr_local_bin/gh" in r.stdout and "github_app_bot" not in r.stdout + r.stderr and "DRIFT" not in r.stderr
    (tmp_path / "x").mkdir()
    r = _container_check(tmp_path / "x", b"#!/bin/sh\nold shim\n", ORION_GH_SHIM_EXPECT_WORKTREE="1")
    assert r.returncode == 1 and "DRIFT" in r.stderr and "usr_local_bin/gh differs" in r.stderr
    assert r.stderr.count("DRIFT") == 1


def test_check_handles_install_paths_with_spaces(tmp_path):
    binp = tmp_path / "my bin"; binp.mkdir(); app = tmp_path / "my app"; app.mkdir()
    (binp / "gh.real").write_text("real"); (binp / "gh").write_bytes((ROOT / "scripts" / "gh_shim.sh").read_bytes())
    (app / "github_app_bot.py").write_bytes((ROOT / "scripts" / "github_app_bot.py").read_bytes())
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "ORION_GH_SHIM_BIN": str(binp), "ORION_GITHUB_APP_DIR": str(app),
           "ORION_GH_SHIM_EXPECT_WORKTREE": "1"}
    r = subprocess.run(["sh", str(ROOT / "scripts" / "install_gh_shim.sh"), "--check"], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.count("ok ") == 2, r.stdout + r.stderr


def _origin_main_file(name):
    out = subprocess.run(["git", "-C", str(ROOT), "show", f"origin/main:scripts/{name}"], capture_output=True).stdout
    if not out:
        # Issue #4363 / PR #4366: a skip here went unnoticed on every PR run. CI fetches origin/main for these
        # tests (session-threads-tests.yml), so a missing ref in CI is a broken job, not a reason to skip.
        if os.environ.get("GITHUB_ACTIONS") == "true":
            pytest.fail("origin/main missing in CI: the job running this test must fetch origin/main")
        pytest.skip("no origin/main here")
    return out


def test_container_check_through_the_real_origin_main_comparison(tmp_path):
    # Orion's review of PR #4366, round 2, Q5: the container case through expected()'s production path
    # (git show origin/main:...), no ORION_GH_SHIM_EXPECT_WORKTREE.
    main_shim = _origin_main_file("gh_shim.sh")
    r = _container_check(tmp_path, main_shim)
    assert r.returncode == 0 and "ok " in r.stdout, r.stdout + r.stderr
    (tmp_path / "drift").mkdir()
    r = _container_check(tmp_path / "drift", main_shim + b"# local edit\n")
    assert r.returncode == 1 and "differs from origin/main:scripts/gh_shim.sh" in r.stderr, r.stdout + r.stderr


def _git(cwd, *args, home):
    env = {"PATH": os.environ["PATH"], "HOME": str(home), "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    subprocess.run(["git", "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args],
                   cwd=cwd, env=env, check=True, capture_output=True, text=True)


def test_plain_install_runs_only_from_the_primary_checkout_on_main(tmp_path):
    # Issue #4363: this test controls the branch and worktree itself, so it gives the same answer whether
    # CI checked out a PR branch or main.
    repo = tmp_path / "repo"; (repo / "scripts").mkdir(parents=True)
    for name in ("install_gh_shim.sh", "gh_shim.sh", "github_app_bot.py"):
        (repo / "scripts" / name).write_bytes((ROOT / "scripts" / name).read_bytes())
    _git(repo, "init", "-q", "-b", "main", home=tmp_path); _git(repo, "add", "-A", home=tmp_path); _git(repo, "commit", "-q", "-m", "init", home=tmp_path)
    binp = tmp_path / "bin"; binp.mkdir(); app = tmp_path / "app"
    (binp / "gh.real").write_text("real"); (binp / "gh").write_text("#!/bin/sh\nold shim\n")
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "ORION_GH_SHIM_BIN": str(binp), "ORION_GITHUB_APP_DIR": str(app),
           "GIT_CONFIG_NOSYSTEM": "1"}

    def install(checkout):
        return subprocess.run(["sh", str(checkout / "scripts" / "install_gh_shim.sh")], env=env, capture_output=True, text=True)

    # The primary checkout on another branch: refused, and nothing is written.
    _git(repo, "switch", "-q", "-c", "feature", home=tmp_path)
    r = install(repo)
    assert r.returncode == 1 and "refused" in r.stderr and "on feature" in r.stderr, r.stderr
    assert (binp / "gh").read_text() == "#!/bin/sh\nold shim\n" and not app.exists()
    # A linked worktree on main: refused (an old worktree must never downgrade the live shim).
    wt = tmp_path / "wt"; _git(repo, "worktree", "add", "-q", str(wt), "main", home=tmp_path)
    r = install(wt)
    assert r.returncode == 1 and "refused" in r.stderr and "on main" in r.stderr, r.stderr   # the worktree check, not the branch check
    assert (binp / "gh").read_text() == "#!/bin/sh\nold shim\n" and not app.exists()
    # The primary checkout on main: installed.
    _git(repo, "worktree", "remove", str(wt), home=tmp_path); _git(repo, "switch", "-q", "main", home=tmp_path)
    r = install(repo)
    assert r.returncode == 0 and "installed" in r.stdout, r.stderr
    assert (binp / "gh").read_bytes() == (ROOT / "scripts" / "gh_shim.sh").read_bytes()
    assert (app / "github_app_bot.py").read_bytes() == (ROOT / "scripts" / "github_app_bot.py").read_bytes()


def test_token_cache_is_per_repo(tmp_path, monkeypatch):
    import json, time
    m = _bot_module()
    assert m.CACHE.name == "tokens-by-repo.json"   # never the old flat token.json an older install reads
    monkeypatch.setattr(m, "CACHE", tmp_path / "tokens-by-repo.json")
    minted = []
    def fake_call(method, path, token=None, body=None):
        if path.endswith("/installation"):
            return {"id": path}
        minted.append(path)
        return {"token": f"T{len(minted)}", "expires_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 3600))}
    monkeypatch.setattr(m, "_call", fake_call)
    monkeypatch.setattr(m, "_app_jwt", lambda: "jwt")
    monkeypatch.setenv("ORION_GITHUB_APP_REPOS", "a/one,b/two")
    monkeypatch.setenv("ORION_GITHUB_APP_REPO", "a/one")
    assert m.token() == "T1" and m.token() == "T1"
    monkeypatch.setenv("ORION_GITHUB_APP_REPO", "b/two")
    assert m.token() == "T2"   # never the first repo's token
    monkeypatch.setenv("ORION_GITHUB_APP_REPO", "a/one")
    assert m.token() == "T1" and len(minted) == 2
    assert set(json.loads((tmp_path / "tokens-by-repo.json").read_text())) == {"a/one", "b/two"}


def test_the_refusal_names_the_api_path_not_a_flag_value(tmp_path):
    r = _nobot(tmp_path, ["api", "-H", "Accept: x", "-f", "a=b", "/repos/o/r/issues"])
    assert r.returncode == 3 and '"gh api /repos/o/r/issues"' in r.stderr


def test_a_repo_outside_the_allowlist_gets_no_bot_token(tmp_path, monkeypatch, capsys):
    m = _bot_module()
    monkeypatch.delenv("ORION_GITHUB_APP_REPOS", raising=False)
    assert m._allowed("junebug-junie/Orion-Sapienform") and m._allowed("JUNEBUG-JUNIE/orion-sapienform")
    assert not m._allowed("other/repo")
    monkeypatch.setenv("ORION_GITHUB_APP_REPOS", "a/b, c/d")
    assert m._allowed("c/d") and not m._allowed("junebug-junie/Orion-Sapienform")
    monkeypatch.setenv("ORION_GITHUB_APP_REPO", "other/repo")
    monkeypatch.setattr(m, "_call", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not call GitHub")))
    with pytest.raises(SystemExit) as e:
        m.token()
    assert e.value.code == 5 and "ORION_GITHUB_APP_REPOS" in capsys.readouterr().err


def test_shim_with_a_not_allowed_repo_refuses_writes_and_lets_reads_run(tmp_path):
    bot = tmp_path / "deny.py"; bot.write_text("import sys\nprint('not in ORION_GITHUB_APP_REPOS', file=sys.stderr)\nraise SystemExit(5)\n")
    w = _nobot(tmp_path, ["-R", "other/repo", "pr", "create", "--fill"], ORION_GH_BOT_SCRIPT=str(bot))
    assert w.returncode == 3 and "ORION_GITHUB_APP_REPOS" in w.stderr
    r = _nobot(tmp_path, ["-R", "other/repo", "pr", "list"], ORION_GH_BOT_SCRIPT=str(bot))
    assert r.returncode == 0 and "ran token=" in r.stdout


def test_session_start_check_is_silent_when_in_sync_or_not_installed_and_warns_on_drift(tmp_path):
    binp = tmp_path / "bin"; binp.mkdir(); app = tmp_path / "app"
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "ORION_GH_SHIM_BIN": str(binp), "ORION_GITHUB_APP_DIR": str(app),
           "ORION_GH_SHIM_EXPECT_WORKTREE": "1"}
    inst = str(ROOT / "scripts" / "install_gh_shim.sh")
    run = lambda: subprocess.run(["sh", inst, "--session-start"], env=env, capture_output=True, text=True)
    r = run(); assert r.returncode == 0 and r.stdout == ""          # no shim on this host
    (binp / "gh.real").write_text("real"); (binp / "gh").write_text("#!/bin/sh\nold\n")
    r = run(); assert r.returncode == 0 and "gh shim DRIFT" in r.stdout
    subprocess.run(["sh", inst, "--force-from-here"], env=env, check=True, capture_output=True)
    r = run(); assert r.returncode == 0 and r.stdout == ""


@pytest.mark.parametrize("args", [["pr", "create", "--help"], ["-h"], ["issue", "comment", "-h"]])
def test_help_never_needs_a_token_and_is_never_refused(tmp_path, args):
    r = _nobot(tmp_path, args)
    assert r.returncode == 0 and "ran token=" in r.stdout and "REFUSED" not in r.stderr


def test_check_compares_with_origin_main_not_this_checkout(tmp_path):
    # Orion's round 3: an old worktree must neither downgrade the shim nor cry drift wrongly.
    binp = tmp_path / "bin"; binp.mkdir(); app = tmp_path / "app"; app.mkdir()
    show = lambda f: subprocess.run(["git", "-C", str(ROOT), "show", f"origin/main:scripts/{f}"], capture_output=True).stdout
    main_shim = _origin_main_file("gh_shim.sh")
    (binp / "gh.real").write_text("real"); (binp / "gh").write_bytes(main_shim)
    (app / "github_app_bot.py").write_bytes(show("github_app_bot.py"))
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "ORION_GH_SHIM_BIN": str(binp), "ORION_GITHUB_APP_DIR": str(app)}
    inst = str(ROOT / "scripts" / "install_gh_shim.sh")
    chk = subprocess.run(["sh", inst, "--check"], env=env, capture_output=True, text=True)
    assert chk.returncode == 0, chk.stdout + chk.stderr
    r = subprocess.run(["sh", inst, "--session-start"], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout == ""
    assert (binp / "gh").read_bytes() == main_shim   # --session-start never installs


def _shim_top_level_commands():
    import re
    text = (ROOT / "scripts" / "gh_shim.sh").read_text()
    block = text[text.index("Every top-level gh command"):text.index(') SUB="$a"')]
    return set(re.findall(r"[a-z][a-z-]*", block.split("\n", 1)[1])) | {"co"}


def _gh_help_commands(out):
    import re
    commands, section = set(), ""
    for line in out.splitlines():
        if line and not line.startswith(" "):
            section = line.strip()
        elif section.endswith("COMMANDS"):
            m = re.match(r"\s+([a-z][a-z-]*):", line)
            if m:
                commands.add(m.group(1))
    return commands


# `gh help` of the gh that Hub, harness-governor and athena's sessions run (~/.local/bin/gh.real), saved so the
# check below runs in CI too, where that gh is absent (Orion's review of PR #4366, round 2, Q2).
GH_HELP_FIXTURE = ROOT / "tests" / "fixtures" / "gh_help_2.63.2.txt"


def test_every_top_level_gh_command_is_classified():
    # A gh upgrade that adds a command must fail here, not drift silently (Orion's round 3 on #4065).
    commands = _gh_help_commands(GH_HELP_FIXTURE.read_text())
    assert len(commands) > 20
    missing = commands - _shim_top_level_commands()
    assert not missing, f"add these gh commands to the shim's command list: {sorted(missing)}"


def test_the_pinned_gh_help_is_the_gh_this_host_runs():
    # On a host with the shim, a gh upgrade changes `gh help`: refresh the fixture, and the test above re-checks it.
    real = os.path.expanduser("~/.local/bin/gh.real")
    if not os.path.isfile(real):
        pytest.skip("gh.real is absent on this host (CI): the fixture test above still runs")
    version = subprocess.run([real, "--version"], capture_output=True, text=True).stdout.split()[2]
    live = subprocess.run([real, "help"], capture_output=True, text=True).stdout
    assert GH_HELP_FIXTURE.name == f"gh_help_{version}.txt" and _gh_help_commands(live) == _gh_help_commands(
        GH_HELP_FIXTURE.read_text()), f"gh is now {version}: save `gh.real help` as tests/fixtures/gh_help_{version}.txt"


def test_the_read_only_hook_knows_the_same_gh_commands_as_the_shim():
    # Orion's review of PR #4366, round 2, Q3: PR #4364 gives orion/fcc/mesh_edge_hook.py its own table of gh's
    # top-level commands (_GH_KNOWN_GROUPS). Both tables must name the same commands (the shim also maps the alias
    # co). Until PR #4364 merges, the hook has no table and this skips; whichever PR lands second runs it.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from orion.fcc import mesh_edge_hook
    known = getattr(mesh_edge_hook, "_GH_KNOWN_GROUPS", None)
    if known is None:
        pytest.skip("orion/fcc/mesh_edge_hook.py has no gh command table yet (PR #4364 adds one)")
    shim = _shim_top_level_commands() - {"co"}
    assert set(known) == shim, f"only the hook: {sorted(set(known) - shim)}; only the shim: {sorted(shim - set(known))}"


# --- #4113: in Orion's containers the real gh sits beside the shim, not in ~/.local/bin -----------------


def _container_layout(tmp_path):
    bindir = tmp_path / "usr_local_bin"; bindir.mkdir()
    shim = bindir / "gh"; shim.write_bytes((ROOT / "scripts" / "gh_shim.sh").read_bytes()); shim.chmod(0o755)
    real = bindir / "gh.real"; real.write_text('#!/bin/sh\necho "real gh ran: $*"\n'); real.chmod(0o755)
    home = tmp_path / "root"; home.mkdir()   # no .local/bin, as in the containers
    return shim, real, {"PATH": os.environ["PATH"], "HOME": str(home), "GH_TOKEN": "orion-pat"}


def test_shim_finds_the_real_gh_beside_itself_in_a_container(tmp_path):
    shim, _, env = _container_layout(tmp_path)
    r = subprocess.run([str(shim), "pr", "diff", "4087"], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "real gh ran: pr diff 4087" in r.stdout


def test_shim_with_no_real_gh_says_why(tmp_path):
    shim, real, env = _container_layout(tmp_path)
    real.unlink()
    r = subprocess.run([str(shim), "pr", "diff", "4087"], env=env, capture_output=True, text=True)
    assert r.returncode == 127 and "no real gh binary" in r.stderr


def test_orions_containers_mount_the_real_gh_beside_the_shim():
    for compose in ("services/orion-hub/docker-compose.yml", "services/orion-harness-governor/docker-compose.yml"):
        text = (ROOT / compose).read_text()
        assert "/.local/bin/gh.real:/usr/local/bin/gh.real:ro" in text, compose
        # The shim too, read-only (Orion, PR #4364 r1 Q1): a turn runs as root in these containers, and a writable
        # single-file bind mount would let `cat x > /usr/local/bin/gh` rewrite the HOST's shim. The installer writes
        # on the host side, so :ro does not stop it.
        assert re.search(r"_GH_BIN_HOST:-\$\{HOME\}/\.local/bin/gh\}:/usr/local/bin/gh:ro\n", text), compose


def test_a_directory_named_gh_real_is_not_a_gh(tmp_path):
    # Docker creates a missing bind source as a directory: the shim must not try to exec it.
    shim, real, env = _container_layout(tmp_path)
    real.unlink(); real.mkdir()
    r = subprocess.run([str(shim), "pr", "diff", "1"], env=env, capture_output=True, text=True)
    assert r.returncode == 127 and "no real gh binary" in r.stderr


def test_installer_refuses_when_gh_real_is_a_directory(tmp_path):
    home = tmp_path / "home"; binp = home / ".local" / "bin"; binp.mkdir(parents=True)
    (binp / "gh.real").mkdir()
    real = binp / "gh"; real.write_bytes(b"\x7fELF fake real gh"); real.chmod(0o755)
    r = subprocess.run(["sh", str(ROOT / "scripts" / "install_gh_shim.sh"), "--force-from-here"],
                       env={"PATH": os.environ["PATH"], "HOME": str(home)}, capture_output=True, text=True)
    assert r.returncode == 1 and "not a file" in r.stderr
    assert real.read_bytes() == b"\x7fELF fake real gh", "the real gh was overwritten"


# --- Read-only turns (Orion, #4141 r2 Q4): ORION_GH_READ_ONLY=1 refuses every non-read, whatever token is set ---


def _run_ro(tmp_path, args, **env):
    real = tmp_path / "real_gh"
    real.write_text('#!/bin/sh\necho "ran args=$*"\n'); real.chmod(real.stat().st_mode | stat.S_IEXEC)
    base = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "ORION_REAL_GH": str(real),
            "ORION_GH_BOT_SCRIPT": str(tmp_path / "missing.py"), "GH_TOKEN": "ORIONPAT", "ORION_GH_READ_ONLY": "1"}
    base.update(env)
    return subprocess.run(["sh", str(ROOT / "scripts" / "gh_shim.sh"), *args], env=base, capture_output=True, text=True)


@pytest.mark.parametrize("args", [["pr", "comment", "1", "--body", "x"], ["workflow", "run", "deploy.yml"],
                                  ["run", "rerun", "5"], ["auth", "token"], ["issue", "create", "-t", "x"],
                                  ["api", "-X", "POST", "repos/o/r/issues"], ["api", "repos/o/r/issues", "-f", "t=x"],
                                  ["-R", "o/r", "pr", "merge", "1"], ["extension", "install", "x/y"]])
def test_read_only_refuses_writes_even_with_a_token(tmp_path, args):
    out = _run_ro(tmp_path, args)
    assert out.returncode == 3 and "read-only on GitHub" in out.stderr and "ran" not in out.stdout


@pytest.mark.parametrize("args", [["pr", "view", "1"], ["pr", "diff", "1"], ["api", "repos/o/r/pulls/1"],
                                  ["pr", "list"], ["search", "prs", "x"], ["--help"], ["run", "view", "5"]])
def test_read_only_lets_reads_through(tmp_path, args):
    out = _run_ro(tmp_path, args)
    assert out.returncode == 0 and "ran args=" in out.stdout


def test_without_read_only_a_token_holder_writes_as_before(tmp_path):
    out = _run_ro(tmp_path, ["pr", "comment", "1", "--body", "x"], ORION_GH_READ_ONLY="")
    assert out.returncode == 0 and "ran args=pr comment" in out.stdout


def test_read_only_refuses_an_extension_or_alias(tmp_path):
    # Code review: an unknown first word (an installed extension, a user alias) is not known to be a read.
    out = _run_ro(tmp_path, ["myext", "comment", "1"])
    assert out.returncode == 3 and "ran" not in out.stdout
    assert _run_ro(tmp_path, ["myext", "comment", "1"], ORION_GH_READ_ONLY="").returncode == 0


def test_read_only_catches_a_gh_call_inside_a_written_script(tmp_path):
    # Orion, #4141 thread ccd0398781bc: a script written with the Write tool and run as `bash notes.sh` never shows
    # "gh" to the Bash hook. The shim sits on PATH as `gh` (as in harness-governor: /usr/local/bin/gh) and the turn's
    # ORION_GH_READ_ONLY=1 reaches the script's own children, so the write is refused there.
    binp = tmp_path / "bin"; binp.mkdir()
    shim = binp / "gh"; shim.write_text((ROOT / "scripts" / "gh_shim.sh").read_text())
    shim.chmod(shim.stat().st_mode | stat.S_IEXEC)
    real = binp / "gh.real"
    real.write_text('#!/bin/sh\necho "ran args=$*"\n'); real.chmod(real.stat().st_mode | stat.S_IEXEC)
    script = tmp_path / "notes.sh"
    script.write_text('#!/bin/bash\ngh pr view 1\nG=gh\n$G pr comment 1 --body "from a script"\necho after=$?\n')
    env = {"PATH": f"{binp}:{os.environ['PATH']}", "HOME": str(tmp_path), "GH_TOKEN": "ORIONPAT",
           "ORION_GH_BOT_SCRIPT": str(tmp_path / "missing.py")}
    on = subprocess.run(["bash", str(script)], env={**env, "ORION_GH_READ_ONLY": "1"}, capture_output=True, text=True)
    assert "ran args=pr view 1" in on.stdout          # the read still runs
    assert "ran args=pr comment" not in on.stdout     # the write never reached the real gh
    assert "after=3" in on.stdout and "read-only on GitHub" in on.stderr
    off = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
    assert "ran args=pr comment 1 --body from a script" in off.stdout   # without the switch: unchanged


# --- No-merge turns (Orion, PR #6041 r2 Q2): ORION_GH_NO_MERGE=1 refuses a merge, and only a merge ---


@pytest.mark.parametrize("args", [
    ["pr", "merge", "5", "--squash"], ["-R", "o/r", "pr", "merge", "5"], ["pr", "merge", "--auto", "5"],
    ["pr", "merge", "5", "--subject", "-h"],
    ["api", "-X", "PUT", "repos/o/r/pulls/5/merge"], ["api", "repos/o/r/pulls/5/merge", "--method=PUT", "-f", "merge_method=squash"],
    ["api", "repos/o/r/merges", "-f", "base=main", "-f", "head=x"],
    ["api", "graphql", "-f", "query=mutation { mergePullRequest(input: {pullRequestId: \"x\"}) { clientMutationId } }"],
    ["api", "graphql", "-f", "query=mutation { enablePullRequestAutoMerge(input: {pullRequestId: \"x\"}) { clientMutationId } }"],
    ["api", "graphql", "-F", "query=@merge.graphql"], ["api", "graphql", "--input", "m.json"],
    ["api", "-X", "PATCH", "repos/o/r/git/refs/heads/main", "-f", "sha=abc"],
])
def test_no_merge_refuses_every_way_to_merge(tmp_path, args):
    out = _run_ro(tmp_path, args, ORION_GH_READ_ONLY="", ORION_GH_NO_MERGE="1")
    assert out.returncode == 3 and "may not merge" in out.stderr and "ran" not in out.stdout
    assert _run_ro(tmp_path, args, ORION_GH_READ_ONLY="").returncode == 0   # without the switch: unchanged


@pytest.mark.parametrize("args", [
    ["pr", "comment", "5", "--body", "ready to merge"], ["pr", "edit", "5", "--title", "x"], ["pr", "view", "5"], ["pr", "checks", "5"],
    ["api", "repos/o/r/pulls/5/merge"],   # GET: is it merged?
    ["api", "graphql", "-f", "query={ repository(owner: \"o\", name: \"r\") { pullRequest(number: 5) { mergeable } } }"],
    ["pr", "merge", "--help"],
    ["api", "repos/o/r/issues/5/comments", "-f", "body=mergePullRequest is refused, see docs/merge"],
    ["api", "repos/o/r/git/refs", "-f", "ref=refs/heads/fix/merge", "-f", "sha=abc"],
])
def test_no_merge_lets_every_other_call_through(tmp_path, args):
    out = _run_ro(tmp_path, args, ORION_GH_READ_ONLY="", ORION_GH_NO_MERGE="1")
    assert out.returncode == 0 and "ran args=" in out.stdout


@pytest.mark.parametrize("args", [
    ["pr", "merge", "5", "--subject", "-h"],
    ["pr", "merge", "5", "--subject", "--help"],
    ["issue", "comment", "5", "-b", "-h"],
    # -f is --fill here, a flag with no value, so --title takes -h (the shim reads -f as gh api's field flag).
    ["pr", "create", "-f", "--title", "-h"],
])
def test_a_flag_value_of_h_is_not_a_help_request(tmp_path, args):
    # Issue #4247: gh gives --subject the value "-h" and merges for real; the shim saw "help" and ran as Juniper.
    assert "token=BOTTOKEN" in _run(tmp_path, args, CLAUDECODE="1"), args
    refused = _nobot(tmp_path, args)
    assert refused.returncode == 3 and "ran" not in refused.stdout, args


@pytest.mark.parametrize("args", [["pr", "merge", "5", "-h"], ["pr", "merge", "5", "--subject", "x", "-h"],
                                  ["pr", "merge", "5", "--subject=x", "--help"]])
def test_a_plain_help_request_still_needs_no_token(tmp_path, args):
    r = _nobot(tmp_path, args)
    assert r.returncode == 0 and "ran" in r.stdout and "REFUSED" not in r.stderr, args
