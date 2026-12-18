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
    assert "does not grant" in mod.refuse_reason(
        rel="scripts/sql/a.sql", main_blob="abc", local_blob="abc",
        text="GRANT SELECT ON v TO orion_readonly;\nGRANT SELECT ON t TO someone;")


def test_the_naming_file_grants_only_to_the_role_and_main_prints_it():
    mod = _apply()
    text = (ROOT / "scripts/sql/2026-12-18_grant_orion_readonly_vision_naming.sql").read_text()
    assert mod._grants_to_readonly(text)
    assert "sys.stderr.write(text" in inspect.getsource(mod.main)


def test_the_fetch_updates_origin_main_and_main_uses_it():
    mod = _apply()
    argv = mod.fetch_argv(Path("/repo"))
    assert argv[-1] == "refs/heads/main:refs/remotes/origin/main"
    assert "fetch_argv(" in inspect.getsource(mod.main)
