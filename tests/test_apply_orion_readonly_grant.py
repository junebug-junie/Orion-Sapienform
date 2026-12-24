"""A GRANT to orion_readonly is refused unless the file is the copy on origin/main."""
from __future__ import annotations

import importlib.util
import inspect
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
          "CREATE OR REPLACE VIEW orion_scope.t AS SELECT id, count(*) AS n FROM public.t GROUP BY id;"
          "GRANT SELECT ON orion_scope.t TO orion_readonly; GRANT SELECT (id, at) ON public.u TO orion_readonly; COMMIT;")
    run, why, views, whole = mod.plain_read(ok)
    assert why == [] and views == {"orion_scope.t"} and whole == {"orion_scope.t"}
    assert len(run) == 7 and not {"BEGIN", "COMMIT"} & set(run)
    for more in ("GRANT SELECT ON t TO PUBLIC", "GRANT SELECT ON t TO orion_readonly, someone", "GRANT INSERT ON t TO orion_readonly",
                 "GRANT SELECT, UPDATE ON t TO orion_readonly", "GRANT SELECT ON t TO orion_readonly WITH GRANT OPTION",
                 "GRANT SELECT ON ALL TABLES IN SCHEMA public TO orion_readonly", "GRANT pg_read_all_data TO orion_readonly",
                 "REVOKE ALL ON t FROM PUBLIC", "ALTER ROLE orion_readonly SUPERUSER", "DROP VIEW v", "UPDATE t SET a = 1",
                 "ALTER DEFAULT PRIVILEGES GRANT SELECT ON TABLES TO orion_readonly", "SET ROLE x",
                 "CREATE VIEW v AS SELECT * FROM t", "CREATE VIEW v AS SELECT a, t.* FROM t", "CREATE TABLE v AS SELECT 1",
                 "DO $$ BEGIN PERFORM 1; END $$", "\\i other.sql"):
        assert mod.plain_read(ok + more + ";")[1], more


def test_what_runs_is_the_text_that_was_checked():
    """'--' inside a quote hides the rest of the line from the comment stripper, but not from psql."""
    mod = _apply()
    run, _, _, _ = mod.plain_read("CREATE VIEW v AS SELECT '--' AS a; GRANT ALL ON t TO PUBLIC;\n;GRANT SELECT ON v TO orion_readonly;")
    assert "PUBLIC" not in mod.guarded_sql(run, "SELECT 'x' WHERE false")


def test_the_database_decides_about_tables_and_views_that_exist():
    mod = _apply()
    assert mod.live_refusals({"public.v"}, {"public.v"}, {}) == []
    assert "exists already" in mod.live_refusals({"public.v"}, set(), {"public.v": "v"})[0]
    assert "named columns" in mod.live_refusals(set(), {"public.t"}, {"public.t": "r"})[0]
    assert mod.live_refusals(set(), {"public.v"}, {"public.v": "v"}) == []
    assert mod.live_refusals(set(), set(), None)
