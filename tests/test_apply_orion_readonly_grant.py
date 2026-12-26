"""A GRANT to orion_readonly is refused unless the file is the copy on origin/main."""
from __future__ import annotations

import importlib.util
import inspect
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _apply():
    spec = importlib.util.spec_from_file_location(
        "apply_orion_readonly_grant", ROOT / "scripts" / "apply_orion_readonly_grant.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_a_file_missing_from_main_or_different_or_not_a_grant_is_refused():
    mod = _apply()
    text = "GRANT SELECT ON orion_scope.example TO orion_readonly;"
    assert mod.refuse_reason(rel="scripts/sql/a.sql", main_blob=None, local_blob="abc", text=text).endswith(
        "is not on origin/main")
    assert "does not match" in mod.refuse_reason(
        rel="scripts/sql/a.sql", main_blob="aaa", local_blob="bbb", text=text)
    assert mod.refuse_reason(rel="scripts/sql/a.sql", main_blob="abc", local_blob="abc", text=text) == ""
    assert "does not grant" in mod.refuse_reason(
        rel="scripts/sql/a.sql", main_blob="abc", local_blob="abc", text="SELECT 1;")
    assert "does not grant" in mod.refuse_reason(
        rel="scripts/sql/a.sql", main_blob="abc", local_blob="abc", text="GRANT SELECT ON t TO someone;")
    assert "does not grant" in mod.refuse_reason(
        rel="scripts/sql/a.sql", main_blob="abc", local_blob="abc",
        text="GRANT SELECT ON t TO someone; -- orion_readonly")
    assert mod.refuse_reason(
        rel="scripts/sql/a.sql", main_blob="abc", local_blob="abc",
        text="REVOKE ALL ON t FROM orion_readonly;\nGRANT SELECT ON v TO orion_readonly;") == ""
    assert mod.refuse_reason(
        rel="scripts/sql/a.sql", main_blob="abc", local_blob="abc",
        text="GRANT SELECT ON v TO orion_readonly;\nGRANT SELECT ON t TO someone;") == ""


def test_every_gate_grant_file_has_a_real_grant_to_the_role():
    """The attention file grants the writer role and the read role. The door must accept it."""
    mod = _apply()
    spec = importlib.util.spec_from_file_location(
        "blind_gate_grant_files", ROOT / "scripts" / "check_orion_readonly_blind_live.py")
    gate = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(gate)
    for path in gate.GRANT_FILES:
        assert mod._grants_to_readonly(path.read_text()), path.name


def test_the_naming_file_grants_only_to_the_role_and_main_prints_it():
    mod = _apply()
    text = (ROOT / "scripts/sql/2026-12-18_grant_orion_readonly_vision_naming.sql").read_text()
    assert mod._grants_to_readonly(text)
    assert "sys.stderr.write(text" in inspect.getsource(mod.main)


def test_a_revoke_of_a_relation_the_role_can_read_is_refused():
    mod = _apply()
    text = (ROOT / "scripts/sql/2026-12-18_grant_orion_readonly_vision_naming.sql").read_text()
    assert mod._revoke_targets(text) == ["public.orion_ask"]
    assert mod._revoke_targets(
        "-- REVOKE ALL ON public.secret FROM orion_readonly;\nGRANT SELECT ON v TO orion_readonly;") == []
    assert mod._revoke_targets(
        "REVOKE ALL ON TABLE public.a, public.b FROM orion_readonly;") == ["public.a", "public.b"]
    assert mod.revoke_refusal(["public.orion_ask"], set()) == ""
    assert mod.revoke_refusal([], None) == ""
    assert "can still select public.orion_ask" in mod.revoke_refusal(
        ["public.orion_ask"], {"public.orion_ask"})
    assert "could not check" in mod.revoke_refusal(["public.orion_ask"], None)
    source = inspect.getsource(mod.main)
    assert "revoke:" in source and "revoke_refusal(" in source


def test_the_fetch_updates_origin_main_and_main_uses_it():
    mod = _apply()
    argv = mod.fetch_argv(Path("/repo"))
    assert argv[-1] == "refs/heads/main:refs/remotes/origin/main"
    assert "fetch_argv(" in inspect.getsource(mod.main)


def test_only_a_plain_read_is_covered_by_the_standing_yes():
    """Orion's review of PR #5864, question 1: the limits were only words on a wiki page."""
    mod = _apply()
    ok = ("BEGIN; SET LOCAL lock_timeout = '10s'; CREATE SCHEMA IF NOT EXISTS orion_scope;"
          "GRANT USAGE ON SCHEMA orion_scope TO orion_readonly; REVOKE ALL ON public.t FROM orion_readonly;"
          "CREATE OR REPLACE VIEW orion_scope.t AS SELECT id, count(*) AS n, 100 * sum(a) AS p FROM public.t GROUP BY id;"
          "GRANT SELECT ON orion_scope.t TO orion_readonly; GRANT SELECT (id, at) ON public.u TO orion_readonly; COMMIT;")
    run, why, views, granted = mod.plain_read(ok)
    assert why == [] and views == {"orion_scope.t"} and granted == {"orion_scope.t": True, "public.u": False}
    assert len(run) == 7 and not {"BEGIN", "COMMIT"} & set(run)
    view = "CREATE VIEW public.v AS "
    for more in ("GRANT SELECT ON public.t TO PUBLIC", "GRANT SELECT ON public.t TO orion_readonly, someone",
                 "GRANT INSERT ON public.t TO orion_readonly", "GRANT SELECT, UPDATE ON public.t TO orion_readonly",
                 "GRANT SELECT ON public.t TO orion_readonly WITH GRANT OPTION", "GRANT pg_read_all_data TO orion_readonly",
                 "GRANT SELECT ON ALL TABLES IN SCHEMA public TO orion_readonly", "REVOKE ALL ON public.t FROM PUBLIC",
                 "ALTER ROLE orion_readonly SUPERUSER", "DROP VIEW public.v", "UPDATE public.t SET a = 1", "SET ROLE x",
                 "ALTER DEFAULT PRIVILEGES GRANT SELECT ON TABLES TO orion_readonly", "CREATE TABLE public.v AS SELECT 1",
                 "DO $$ BEGIN PERFORM 1; END $$", "\\i other.sql",
                 # found by the review of the first version
                 "GRANT SELECT ON pg_authid TO orion_readonly", "GRANT SELECT ON pg_catalog.pg_shadow TO orion_readonly",
                 "GRANT SELECT (rolpassword) ON pg_authid TO orion_readonly", 'GRANT SELECT ON public."Mixed" TO orion_readonly',
                 "GRANT SELECT ON public.wÉ TO orion_readonly", "GRANT SELECT (id) ON public.t TO orıon_readonly",
                 "/* /* x */ GRANT SELECT (id) ON public.p TO orion_readonly; -- */",
                 view + "SELECT * FROM public.t", view + "SELECT a, t.* FROM public.t", view + "SELECT (x).* FROM public.t x",
                 view + "SELECT x . * FROM public.t x", view + "SELECT ALL * FROM public.t",
                 view + "SELECT DISTINCT ON (id) * FROM public.t", view + "WITH z AS (SELECT 1) TABLE public.t",
                 view + "SELECT rolpassword AS p FROM pg_authid", view + "SELECT most_common_vals::text AS m FROM pg_catalog.pg_statistic"):
        assert mod.plain_read(ok + more + ";")[1], more


def test_comments_are_read_as_psql_reads_them():
    mod = _apply()
    text = "-- see scripts/sql/*.sql\nREVOKE SELECT (id) ON public.a FROM orion_readonly;\n-- cron */5\nGRANT SELECT (id) ON public.b TO orion_readonly;"
    assert len(mod.plain_read(text)[0]) == 2  # '/*' in a line comment used to swallow the REVOKE
    assert "'x /* y */ -- z'" in mod._sql_body("SELECT 'x /* y */ -- z'; -- it's a comment")
    hidden = mod.plain_read("CREATE VIEW public.v AS SELECT '--' AS a; GRANT ALL ON public.t TO PUBLIC;")
    assert hidden[1], "a statement after a quoted -- must be seen"


def test_the_database_decides_about_tables_and_views_that_exist():
    mod = _apply()
    assert mod.live_refusals({"public.v"}, {"public.v": True}, {}) == []
    assert "exists already" in mod.live_refusals({"public.v"}, {}, {"public.v": "v"})[0]
    assert "named columns" in mod.live_refusals(set(), {"public.t": True}, {"public.t": "r"})[0]
    assert "does not exist" in mod.live_refusals(set(), {"public.t": False}, {})[0]
    assert mod.live_refusals(set(), {"public.v": True, "public.t": False}, {"public.v": "v", "public.t": "r"}) == []
    assert mod.live_refusals(set(), {}, None)


def test_a_revoke_counts_as_narrowing_only_when_a_grant_follows_it():
    mod = _apply()
    grant, revoke = "GRANT SELECT (id) ON public.c TO orion_readonly;", "REVOKE ALL ON public.c FROM orion_readonly;"
    assert mod.granted_after_revoke(revoke + grant) == {"public.c"} and mod.granted_after_revoke(grant + revoke) == set()


def test_both_blind_lists_count():
    """Four tables are only on the dossier's list, and the first version of the check opened them."""
    from orion.sky_trail.blind import BLIND_COLUMNS
    sql = _apply()._blind_columns_sql()
    listed = _apply()._live_check().dossier_blind()
    assert all({c.split(".")[0] for c in cols} <= listed[t] for t, cols in BLIND_COLUMNS.items())
    assert listed["scout_look"] >= {"picked_by", "reach"}      # closed by a window, so no dossier hides it
    for table in BLIND_COLUMNS:
        assert f"'public.{table}." in sql, table
    assert len(BLIND_COLUMNS) > 5 and "arm_propensities" in sql


def _asked_command(rel, ask="Opens Juniper's letters table to Orion."):
    return f'ORION_DEPLOY_ASK="{ask}" python3 scripts/apply_orion_readonly_grant.py {rel} --ask-juniper'


def test_beyond_the_standing_yes_somebody_must_have_asked_her(monkeypatch, tmp_path):
    """Orion's second review, question 1: a session could type any words as hers. Now the hook asks her."""
    mod = _apply()
    running = _asked_command("scripts/sql/x.sql")
    monkeypatch.setattr(mod, "_session_command", lambda: running)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("ORION_DEPLOY_ASK", raising=False)
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "s1")
    log = tmp_path / "asked.jsonl"
    monkeypatch.setenv("ORION_DEPLOY_PERMISSION_LOG", str(log))
    why = lambda rel: mod.her_yes(rel)[0]
    assert "Juniper was not asked" in why("scripts/sql/x.sql")
    monkeypatch.setenv("ORION_DEPLOY_ASK", "Opens Juniper's letters table to Orion.")
    assert "nobody was asked" in why("scripts/sql/x.sql")      # no hook on this account
    subprocess.run([sys.executable, str(ROOT / "scripts/install_deploy_permission_gate.py")], check=True, capture_output=True)
    assert "no question" in why("scripts/sql/x.sql")   # a way the hook did not read
    hook = tmp_path / "hooks" / "deploy_permission_gate.py"
    call = {"tool_name": "Bash", "session_id": "s1", "cwd": str(ROOT), "hook_event_name": "PreToolUse", "tool_input": {"command": running}}
    subprocess.run([sys.executable, str(hook)], input=json.dumps(call), text=True, check=True, capture_output=True)
    assert mod.her_yes("scripts/sql/x.sql") == ("", "yes to the prompt: Opens Juniper's letters table to Orion.")
    assert "no question" in why("scripts/sql/other.sql")
    # What Claude's shell tool really runs: its own set-up, then the command inside eval.
    quoted = "'" + running.replace("'", "'\"'\"'") + "'"
    monkeypatch.setattr(mod, "_session_command", lambda: f"source /x/snapshot.sh 2>/dev/null || true && eval {quoted} < /dev/null && pwd -P >| /tmp/cwd")
    assert why("scripts/sql/x.sql") == ""
    # Third review, question 2: she said no, and the same words come back by a way the hook does not read.
    for unread in ("""python3 -c "import runpy, sys; sys.argv = open('/tmp/args').read().split(); runpy.run_path(sys.argv[0])" """,
                   "", _asked_command("scripts/sql/x.sql", "Some other sentence about the letters."), _asked_command("scripts/sql/other.sql")):
        monkeypatch.setattr(mod, "_session_command", lambda c=unread: c)
        assert "not asked about this run" in why("scripts/sql/x.sql"), unread
    monkeypatch.setattr(mod, "_session_command", lambda: running)
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "s2")
    assert "no question" in why("scripts/sql/x.sql")
    hook.write_text(hook.read_text() + "# older\n")
    assert "missing or out of date" in why("scripts/sql/x.sql")      # an older hook does not know this script


def test_a_file_that_is_not_merged_goes_only_through_her_prompt(monkeypatch, tmp_path, capsys):
    """2026-12-25: a merged pull request needed a view before the pull, and the file could only be applied after the merge."""
    mod = _apply()
    git = lambda where, *a: subprocess.run(["git", "-c", "user.email=t@example.com", "-c", "user.name=T", *a], cwd=where,  # noqa: E731
                                           check=True, capture_output=True, text=True).stdout.strip()
    repo, rel = tmp_path / "repo", "scripts/sql/v.sql"
    (repo / "scripts/sql").mkdir(parents=True)
    git(tmp_path, "init", "-q", "--bare", "-b", "main", "o.git")
    git(repo, "init", "-q", "-b", "main")
    git(repo, "remote", "add", "origin", str(tmp_path / "o.git"))
    git(repo, "commit", "-q", "--allow-empty", "-m", "init")
    git(repo, "push", "-q", "origin", "main")
    (repo / rel).write_text("GRANT SELECT (id) ON public.t TO orion_readonly;\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "view")
    git(repo, "push", "-q", "origin", "HEAD:refs/pull/7/head")
    pr = {"headRefOid": git(repo, "rev-parse", "HEAD"), "isCrossRepository": False, "state": "OPEN"}
    (tmp_path / "gh").write_text(f'#!/bin/sh\ncat "{tmp_path}/pr.json"\n')
    (tmp_path / "gh").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setattr(mod, "ROOT", repo)
    asked = []
    monkeypatch.setattr(mod, "her_yes", lambda *a: (asked.append(a), ("", "yes to the prompt: x"))[1])
    monkeypatch.setattr(mod, "_open_whole", lambda: None)      # the first look at the database: getting there is "not refused"

    def says(*args, **changed):
        (tmp_path / "pr.json").write_text(json.dumps({**pr, **changed}))
        return mod.main([str(repo / rel), *args]), capsys.readouterr().err
    reached = "could not read which tables are open whole"
    code, said = says("--ask-juniper", "--pr", "7")
    assert code == 1 and reached in said
    assert asked == [(str(repo / rel), "7", mod._local_blob(repo / rel))]      # her question is about this pull request and version
    # Without her prompt there is no way in: not with --pr alone, and not with the standing yes.
    assert says("--pr", "7")[0] == 2 and len(asked) == 1
    for args in ((), ("--ask-juniper",)):
        assert "is not on origin/main" in says(*args)[1]
    assert "comes from a fork" in says("--ask-juniper", "--pr", "7", isCrossRepository=True)[1]
    assert "is not open" in says("--ask-juniper", "--pr", "7", state="MERGED")[1]
    assert "did not give the head" in says("--ask-juniper", "--pr", "7", headRefOid="main")[1]
    (repo / rel).write_text("GRANT SELECT (id, secret) ON public.t TO orion_readonly;\n")
    assert "does not match pull request #7" in says("--ask-juniper", "--pr", "7")[1]
    # The file becomes the pull request's version while she thinks. What she saw is what is compared, so it does not run.
    pushed = subprocess.run(["git", "show", f"{pr['headRefOid']}:{rel}"], cwd=repo, capture_output=True, text=True, check=True).stdout
    monkeypatch.setattr(mod, "her_yes", lambda *a: ((repo / rel).write_text(pushed), ("", "typed yes at a terminal"))[1])
    assert "does not match pull request #7" in says("--ask-juniper", "--pr", "7")[1]
    assert mod._local_blob(repo / rel) == git(repo, "hash-object", rel)


def test_her_question_names_the_pull_request_and_the_version(monkeypatch, tmp_path):
    mod = _apply()
    file, ask = tmp_path / "v.sql", "Opens the asks view to Orion before the merge."
    file.write_text("GRANT SELECT (id) ON public.t TO orion_readonly;\n")
    running = _asked_command(str(file), ask) + " --pr 7"
    monkeypatch.setattr(mod, "_session_command", lambda: running)
    for key, value in (("CLAUDE_CONFIG_DIR", str(tmp_path)), ("ORION_DEPLOY_ASK", ask), ("CLAUDE_CODE_SESSION_ID", "s1"),
                       ("ORION_DEPLOY_PERMISSION_LOG", str(tmp_path / "asked.jsonl"))):
        monkeypatch.setenv(key, value)
    subprocess.run([sys.executable, str(ROOT / "scripts/install_deploy_permission_gate.py")], check=True, capture_output=True)
    call = {"tool_name": "Bash", "session_id": "s1", "cwd": str(ROOT), "hook_event_name": "PreToolUse", "tool_input": {"command": running}}
    shown = subprocess.run([sys.executable, str(tmp_path / "hooks/deploy_permission_gate.py")], input=json.dumps(call), text=True,
                           check=True, capture_output=True).stdout
    blob = mod._local_blob(file)
    assert '"ask"' in shown and f"NOT MERGED YET: this is version {blob[:12]} of the file, from pull request #7" in shown
    assert mod.her_yes(str(file), "7", blob)[0] == ""
    assert "no question" in mod.her_yes(str(file), "8", blob)[0]
    # A version she was asked about and refused does not come back on her yes to another version.
    first, second = file.read_text(), "GRANT SELECT (id, secret) ON public.t TO orion_readonly;\n"

    def asked_about(sql):
        file.write_text(sql)
        subprocess.run([sys.executable, str(tmp_path / "hooks/deploy_permission_gate.py")], input=json.dumps(call), text=True, check=True, capture_output=True)
    file.write_text(second)
    assert "no question" in mod.her_yes(str(file), "7", mod._local_blob(file))[0]      # changed after she answered
    asked_about(second)                                                                # she says no
    asked_about(first)                                                                 # she says yes
    assert mod.her_yes(str(file), "7", blob)[0] == ""
    file.write_text(second)
    assert "no question" in mod.her_yes(str(file), "7", mod._local_blob(file))[0]


def test_outside_a_session_she_types_yes_and_a_cron_job_cannot(monkeypatch):
    """Orion's third review, question 1: without CLAUDECODE the script used to go ahead."""
    mod = _apply()
    monkeypatch.setattr(mod, "_session_command", lambda: None)
    monkeypatch.setenv("ORION_DEPLOY_ASK", "words a runner made up")
    monkeypatch.setattr(mod.os, "isatty", lambda fd: fd != 0)      # output on a terminal is not a person
    assert "nobody could be asked" in mod.her_yes("x.sql")[0]
    monkeypatch.setattr(mod.os, "isatty", lambda fd: True)
    for typed, ok in (("yes\n", True), ("y\n", False), ("", False)):
        monkeypatch.setattr(mod.sys, "stdin", io.StringIO(typed))
        why, how = mod.her_yes("x.sql")
        assert (why == "") is ok and how == ("typed yes at a terminal" if ok else "")


def test_the_running_command_is_the_outermost_shell_under_claude(tmp_path):
    """Real processes. A program named claude starts a shell; an inner shell with the right words does not count."""
    claude = tmp_path / "claude"
    shutil.copy2(os.path.realpath(sys.executable), claude)
    probe = tmp_path / "probe.py"
    probe.write_text(f"import sys\nsys.path.insert(0, {str(ROOT / 'scripts')!r})\n"
                     "import apply_orion_readonly_grant as a\nprint(repr(a._session_command()))\n")
    env = {k: v for k, v in os.environ.items() if k != "CLAUDE_PID"} | {"PYTHONHOME": sys.base_prefix}

    def under_claude(argv):
        out = subprocess.run([str(claude), "-c", f"import subprocess; print(subprocess.run({argv!r}, capture_output=True, text=True).stdout)"],
                             capture_output=True, text=True, env=env, timeout=60)
        assert out.stdout.strip(), out.stderr
        return out.stdout.strip()

    direct = f"{sys.executable} {probe}; true"
    assert under_claude(["bash", "-c", direct]) == repr(direct)
    inner = f"python3 -c \"import subprocess; subprocess.run(['bash', '-c', '{sys.executable} {probe}; true'])\"; true"
    assert under_claude(["bash", "-c", inner]) == repr(inner)
    assert under_claude([sys.executable, str(probe)]) == "''"      # not through its shell


def test_the_standing_yes_waits_for_a_fresh_blind_check(monkeypatch, tmp_path):
    """Orion's third review, question 5."""
    mod = _apply()
    log = tmp_path / "rebuild.log"
    monkeypatch.setenv("ORION_REBUILD_LOG", str(log))
    now = mod.datetime(2026, 12, 24, 13, 0, tzinfo=mod.timezone.utc)
    assert "no blind check result" in mod.gate_refusal(now)
    for at, line, refused in (("12:23:38", "ok columns=1", ""), ("10:18:51", "ok columns=1", "hours old"),
                              ("12:23:38", "failed reason=unswept problems=2 kinds=unswept first=x", "not ok"),
                              ("12:23:38", "failed reason=arm_key problems=2 kinds=arm_key,unnamed_grant first=x", "not ok"),
                              ("12:23:38", "failed reason=db_unreadable timed out", "not ok"),
                              ("12:23:38", "failed reason=grant_missing problems=1 kinds=grant_missing first=x", "")):
        log.write_text(f"2026-12-24T09:00:00Z pid=1 head=a BLIND_GATE ok columns=1\n2026-12-24T{at}Z pid=2 head=a BLIND_GATE {line}\n"
                       "2026-12-24T12:59:00Z pid=3 head=a DONE rebuilt=1 failed=\n")
        got = mod.gate_refusal(now)
        assert (refused in got) if refused else got == "", line


def test_a_file_run_with_her_yes_stays_in_one_transaction():
    mod = _apply()
    grant = "GRANT SELECT ON public.t TO orion_readonly;"
    sql, why = mod.as_written_sql(f"BEGIN;\n{grant}\nCOMMIT;\nDO $$ BEGIN PERFORM 1; END $$;")
    assert why == "" and sql.count("COMMIT") == 1 and sql.rstrip().endswith("COMMIT;") and "BEGIN PERFORM 1; END" in sql
    for early in (f"{grant} COMMIT AND CHAIN;", f"{grant} END;", f"{grant} commit work;", f"{grant} ROLLBACK;", f"{grant} \\c other",
                  # a quote that a simpler reader would lose track of (found by the code review)
                  r"SELECT E'\''; " + grant + " COMMIT AND CHAIN; SELECT 'x';", 'SELECT 1 AS "it\'s"; ' + grant + " COMMIT AND CHAIN; SELECT 'x';",
                  "SET standard_conforming_strings = off; " + grant):
        assert mod.as_written_sql(early)[1], early


def test_a_commit_after_an_escaped_quote_is_taken_out():
    sql, why = _apply().as_written_sql(r"SELECT E'\''; GRANT SELECT ON public.t TO orion_readonly; COMMIT; SELECT 'x';")
    assert why == "" and sql.count("COMMIT") == 1 and sql.rstrip().endswith("COMMIT;")


def test_a_comment_mark_inside_a_dollar_quote_stays():
    assert "$$a -- b$$" in _apply()._sql_body("SELECT $$a -- b$$; -- gone")


def test_the_last_check_is_valid_sql_when_nothing_waits_on_a_decision():
    mod = _apply()
    assert "col <> ALL (ARRAY[" in mod.sealed_sql([]) and "NOT IN ()" not in mod.sealed_sql([])
