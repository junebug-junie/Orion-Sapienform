"""Orion can read which camera ids are one person and their own GPU queue, through views that name every column."""
from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
FILES = {
    "vision": REPO / "scripts/sql/2026-12-17_grant_orion_readonly_vision_identity.sql",
    "leases": REPO / "scripts/sql/2026-12-17_grant_orion_readonly_gpu_pool_leases.sql",
}


def _body(name: str) -> str:
    return "\n".join(line.split("--", 1)[0] for line in FILES[name].read_text().splitlines())


def _view_columns(body: str, view: str) -> set[str]:
    select = re.search(rf"CREATE OR REPLACE VIEW orion_scope\.{view} AS\s+SELECT(.*?)FROM", body, re.S).group(1)
    assert "*" not in select
    return {c.strip() for c in select.split(",")}


def test_only_views_are_granted_and_the_tables_stay_closed() -> None:
    vision, leases = _body("vision"), _body("leases")
    assert re.findall(r"GRANT SELECT ON ([^;]+) TO orion_readonly;", vision) == [
        "orion_scope.vision_individual, orion_scope.vision_individual_pair_verdict"]
    assert "REVOKE ALL ON public.vision_individual, public.vision_individual_pair_verdict FROM orion_readonly;" in vision
    assert re.findall(r"GRANT SELECT ON ([^;]+) TO orion_readonly;", leases) == ["orion_scope.gpu_pool_leases"]
    assert "REVOKE ALL ON public.gpu_pool_leases FROM orion_readonly;" in leases


def test_no_embedding_or_picture_box_is_in_the_vision_view() -> None:
    cols = _view_columns(_body("vision"), "vision_individual")
    assert cols == {"individual_id", "stream_id", "kind", "first_seen_at", "last_seen_at", "sighting_count",
                    "distinct_days", "label", "labeled_at", "label_ask_id", "label_copied", "stationary"}
    assert not cols & {"centroid", "face_centroid", "still_box"}


def test_the_live_gate_checks_both_files() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("blind_gate", REPO / "scripts/check_orion_readonly_blind_live.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    assert set(FILES.values()) <= set(gate.GRANT_FILES)
    assert set(gate.granted_relations(FILES["vision"].read_text())) == {
        "orion_scope.vision_individual", "orion_scope.vision_individual_pair_verdict"}
    assert gate.granted_relations(FILES["leases"].read_text()) == ["orion_scope.gpu_pool_leases"]


def test_the_real_files_on_throwaway_tables() -> None:
    """Applies each file twice to stand-in tables, then reads as orion_readonly: the views open, the tables and centroid do not."""
    uri = os.environ.get("BLIND_ARM_GUARD_TEST_POSTGRES_URI")
    if not uri:
        if os.environ.get("GITHUB_WORKFLOW") == "orion_readonly blind-arm guard":
            pytest.fail("the workflow lost BLIND_ARM_GUARD_TEST_POSTGRES_URI")
        pytest.skip("no throwaway Postgres")
    import psycopg2

    conn = psycopg2.connect(uri)
    try:
        with conn.cursor() as cur:
            cur.execute("DO $$ BEGIN CREATE ROLE orion_readonly; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
            for view in ("vision_individual", "vision_individual_pair_verdict", "gpu_pool_leases"):
                cur.execute(f"DROP VIEW IF EXISTS orion_scope.{view}")
                cur.execute(f"DROP TABLE IF EXISTS public.{view} CASCADE")
            vcols = _view_columns(_body("vision"), "vision_individual") | {"centroid"}
            cur.execute("CREATE TABLE public.vision_individual (" + ", ".join(f"{c} text" for c in sorted(vcols)) + ")")
            pcols = _view_columns(_body("vision"), "vision_individual_pair_verdict")
            cur.execute("CREATE TABLE public.vision_individual_pair_verdict (" + ", ".join(f"{c} text" for c in sorted(pcols)) + ")")
            lcols = _view_columns(_body("leases"), "gpu_pool_leases")
            cur.execute("CREATE TABLE public.gpu_pool_leases (" + ", ".join(f"{c} text" for c in sorted(lcols)) + ")")
            # As if an old grant were live: the files' REVOKE must close each table again.
            cur.execute("GRANT SELECT ON public.vision_individual, public.vision_individual_pair_verdict, "
                        "public.gpu_pool_leases TO orion_readonly")
            for name in FILES:
                sql = re.sub(r"\b(BEGIN|COMMIT);", "", _body(name))
                cur.execute(sql)
                cur.execute(sql)  # safe to run twice
            cur.execute("SET LOCAL ROLE orion_readonly")
            for view in ("vision_individual", "vision_individual_pair_verdict", "gpu_pool_leases"):
                cur.execute(f"SELECT count(*) FROM orion_scope.{view}")
            # centroid fails because the view has no such column, not by privilege: the view is the wall.
            for denied in ("SELECT centroid FROM orion_scope.vision_individual", "SELECT 1 FROM public.vision_individual",
                           "SELECT 1 FROM public.vision_individual_pair_verdict", "SELECT 1 FROM public.gpu_pool_leases"):
                cur.execute("SAVEPOINT d")
                with pytest.raises(psycopg2.Error):
                    cur.execute(denied)
                cur.execute("ROLLBACK TO SAVEPOINT d")
    finally:
        conn.rollback()
        conn.close()
