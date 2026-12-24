"""A GRANT to orion_readonly is refused unless the file is the copy on origin/main."""
from __future__ import annotations

import importlib.util
import inspect
import json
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
    assert _apply().dossier_blind() == {t: {c.split(".")[0] for c in cols} for t, cols in BLIND_COLUMNS.items()}
    for table in BLIND_COLUMNS:
        assert f"'public.{table}." in sql, table
    assert len(BLIND_COLUMNS) > 5 and "arm_propensities" in sql


def test_beyond_the_standing_yes_somebody_must_have_asked_her(monkeypatch, tmp_path):
    """Orion's second review, question 1: a session could type any words as hers. Now the hook asks her."""
    mod = _apply()
    monkeypatch.setattr(mod.os, "isatty", lambda fd: False)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.delenv("ORION_DEPLOY_ASK", raising=False)
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "s1")
    log = tmp_path / "asked.jsonl"
    monkeypatch.setenv("ORION_DEPLOY_PERMISSION_LOG", str(log))
    assert "Juniper was not asked" in mod.not_asked("x.sql")
    monkeypatch.setenv("ORION_DEPLOY_ASK", "Opens the letters table to Orion.")
    assert "nobody was asked" in mod.not_asked("x.sql")      # no hook on this account
    subprocess.run([sys.executable, str(ROOT / "scripts/install_deploy_permission_gate.py")], check=True, capture_output=True)
    assert "no question" in mod.not_asked("scripts/sql/x.sql")   # a way the hook did not read
    hook = tmp_path / "hooks" / "deploy_permission_gate.py"
    call = {"tool_name": "Bash", "session_id": "s1", "cwd": str(ROOT), "hook_event_name": "PreToolUse", "tool_input": {
        "command": 'ORION_DEPLOY_ASK="Opens the letters table to Orion." python3 scripts/apply_orion_readonly_grant.py scripts/sql/x.sql --ask-juniper'}}
    subprocess.run([sys.executable, str(hook)], input=json.dumps(call), text=True, check=True, capture_output=True)
    assert mod.not_asked("scripts/sql/x.sql") == ""
    assert "no question" in mod.not_asked("scripts/sql/other.sql")
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "s2")
    assert "no question" in mod.not_asked("scripts/sql/x.sql")
    hook = tmp_path / "hooks" / "deploy_permission_gate.py"
    hook.write_text(hook.read_text() + "# older\n")
    assert "missing or out of date" in mod.not_asked("scripts/sql/x.sql")      # an older hook does not know this script
    monkeypatch.delenv("CLAUDECODE")
    assert mod.not_asked("x.sql") == ""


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
