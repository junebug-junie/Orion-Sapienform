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
