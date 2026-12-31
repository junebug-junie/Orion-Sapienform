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
NAMING = REPO / "scripts/sql/2026-12-18_grant_orion_readonly_vision_naming.sql"


def _statements(sql: str) -> list[str]:
    kept = []
    for line in sql.splitlines():
        if line.lstrip().startswith("--"):
            continue
        kept.append(line.split("--", 1)[0])
    return [part.strip() for part in "\n".join(kept).split(";") if part.strip()]


def _body(name: str) -> str:
    return "\n".join(line.split("--", 1)[0] for line in FILES[name].read_text().splitlines())


def _view_columns(body: str, view: str) -> set[str]:
    select = re.search(rf"CREATE OR REPLACE VIEW orion_scope\.{view} AS\s+SELECT(.*?)FROM", body, re.S).group(1)
    assert "*" not in select
    return {c.strip() for c in select.split(",")}


def test_the_naming_view_is_vision_cards_only_and_leaves_the_pictures_out() -> None:
    body = "\n".join(line.split("--", 1)[0] for line in NAMING.read_text().splitlines())
    assert _view_columns(body, "vision_naming_answer") == {
        "ask_id", "asked_of", "source_kind", "source_ref", "status", "answer",
        "answered_at", "applied_at", "created_at"}
    assert "answer_detail" not in body.split("CREATE OR REPLACE VIEW", 1)[1].split("FROM", 1)[0]
    for left_out in ("image_ref", "image_refs", "question", "evidence_refs", "expires_at", "answer_detail"):
        assert left_out not in _view_columns(body, "vision_naming_answer")
    assert "source_kind LIKE 'vision_%'" in body
    assert "REVOKE ALL ON public.orion_ask FROM orion_readonly;" in body
    assert re.findall(r"GRANT SELECT ON ([^;]+) TO orion_readonly;", body) == ["orion_scope.vision_naming_answer"]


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


def _load_gate():
    import importlib.util

    spec = importlib.util.spec_from_file_location("blind_gate", REPO / "scripts/check_orion_readonly_blind_live.py")
    gate = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(gate)
    return gate


def _throwaway_connection():
    """A connection to the throwaway Postgres, checked on the database it really opened.

    The URI alone is not proof (Orion's review of PR #5586, question 7): an alias or another port can reach
    the live database. current_database() on the open connection is what decides.
    """
    uri = os.environ.get("BLIND_ARM_GUARD_TEST_POSTGRES_URI")
    if not uri:
        if os.environ.get("GITHUB_WORKFLOW") == "orion_readonly blind-arm guard":
            pytest.fail("the workflow lost BLIND_ARM_GUARD_TEST_POSTGRES_URI")
        pytest.skip("no throwaway Postgres")
    import psycopg2

    conn = psycopg2.connect(uri)
    with conn.cursor() as cur:
        cur.execute("SELECT current_database(), current_user")
        database, user = cur.fetchone()
    conn.rollback()
    if database == "conjourney":
        conn.close()
        pytest.fail(f"refusing to run a throwaway Postgres test against live conjourney (connected as {user})")
    return conn


def _pg_reader(conn):
    """The gate's own SQL text, run on the throwaway database. Prints rows the way psql -At does."""
    def cell(value) -> str:
        if value is None:
            return ""
        if isinstance(value, bool):
            return "t" if value else "f"
        return str(value)

    def read(query: str) -> list[str]:
        with conn.cursor() as cur:
            cur.execute(query)
            rows = cur.fetchall() if cur.description else []
        text = "\n".join("|".join(cell(v) for v in row) for row in rows)
        return [line.strip() for line in text.splitlines() if line.strip()]

    return read


def _fake_read_with_readable(gate, readable: list[str], naming_shape: str = "ok"):
    def fake_read(query: str) -> list[str]:
        if query == gate.READABLE_SQL:
            return readable
        if query == gate.NAMING_VIEW_SQL:
            return [naming_shape]
        if query in (gate.READING_VIEW_SQL, gate.READING_VALUES_SQL):
            return ["ok"]
        if "arm_propensities" in query:
            return []
        if "atttypid IN ('json'" in query and "quote_ident" in query:
            return []
        if "pg_default_acl" in query:
            return ["0"]
        if "strip_arm_keys" in query:
            return []
        if "#scope_ungranted" in query or "#open_whole" in query or "#row_marks" in query or "#owner_rights" in query \
                or "#named_columns" in query:
            return []
        if "#statement_timeout" in query:
            return ["statement_timeout=5min"]
        if "#hidden" in query or "#uncovered" in query or "#targetlist" in query:
            return []
        if "bus_fallback_log_meta" in query:
            return ["ok"] if "pg_get_viewdef" in query else ["0"]
        if "personality_choice" in query:
            return ["ok"]
        if "experience_blind_window" in query:
            return ["closed|0|0"] if "'closed'" in query else ["open|0|0"]
        raise AssertionError(f"unexpected query in fake_read: {query[:120]}")

    return fake_read


def test_the_live_gate_checks_both_files() -> None:
    gate = _load_gate()
    assert set(FILES.values()) <= set(gate.GRANT_FILES)
    assert set(gate.granted_relations(FILES["vision"].read_text())) == {
        "orion_scope.vision_individual", "orion_scope.vision_individual_pair_verdict"}
    assert gate.granted_relations(FILES["leases"].read_text()) == ["orion_scope.gpu_pool_leases"]


def test_the_live_gate_checks_the_naming_file_forward() -> None:
    gate = _load_gate()
    assert NAMING in gate.GRANT_FILES
    assert gate.granted_relations(NAMING.read_text()) == ["orion_scope.vision_naming_answer"]
    all_granted = {r for f in gate.GRANT_FILES for r in gate.granted_relations(f.read_text())}
    assert "orion_scope.vision_naming_answer" in all_granted
    assert "public.orion_ask" not in all_granted

    sweep = lambda _s, full=False: (True, ["#rows|0"])
    assert gate.problems(_fake_read_with_readable(gate, sorted(all_granted)), sweep, named=all_granted) == []
    missing = sorted(all_granted - {"orion_scope.vision_naming_answer"})
    found = gate.problems(_fake_read_with_readable(gate, missing), sweep, named=all_granted)
    assert found == [("grant_missing", f"orion_readonly cannot read orion_scope.vision_naming_answer ({NAMING.name})")]


def test_the_gate_pins_the_naming_view_to_the_file_columns() -> None:
    gate = _load_gate()
    body = "\n".join(line.split("--", 1)[0] for line in NAMING.read_text().splitlines())
    select = re.search(r"CREATE OR REPLACE VIEW orion_scope\.vision_naming_answer AS\s+SELECT(.*?)FROM", body, re.S).group(1)
    assert gate.NAMING_VIEW_COLUMNS == ",".join(c.strip() for c in select.split(","))
    all_granted = {r for f in gate.GRANT_FILES for r in gate.granted_relations(f.read_text())}
    sweep = lambda _s, full=False: (True, ["#rows|0"])
    found = gate.problems(_fake_read_with_readable(gate, sorted(all_granted), naming_shape="answer_detail"),
                          sweep, named=all_granted)
    assert found == [("naming_view", "the live orion_scope.vision_naming_answer is not what its grant file says "
                                     "(answer_detail)")]


def test_the_gate_end_to_end_on_throwaway_postgres_catches_revoke_reshape_and_drop() -> None:
    """The gate's real problems() and its real SQL against a real database (Orion's review of PR #5586, q3, q4).

    Only the content sweep is stubbed (it shells out to psql per column). Other grant files' relations do not
    exist here, so only findings about the naming view are compared.
    """
    conn = _throwaway_connection()
    conn.autocommit = True
    gate = _load_gate()
    read = _pg_reader(conn)
    sweep = lambda _s, full=False: (True, ["#rows|0"])
    view = "orion_scope.vision_naming_answer"

    def naming_findings() -> list[tuple[str, str]]:
        return [p for p in gate.problems(read, sweep) if view in p[1]]

    missing = ("grant_missing", f"orion_readonly cannot read {view} ({NAMING.name})")
    try:
        with conn.cursor() as cur:
            cur.execute("DO $$ BEGIN CREATE ROLE orion_readonly; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
            cur.execute(f"DROP VIEW IF EXISTS {view}")
            cur.execute("DROP TABLE IF EXISTS public.orion_ask CASCADE")
            cur.execute("""
                CREATE TABLE public.orion_ask (
                  ask_id text, asked_of text, question text, evidence_refs text, image_ref text,
                  status text, answer text, answered_at text, applied_at text, created_at text,
                  expires_at text, source_kind text, source_ref text, image_refs text, answer_detail text)
            """)
            cur.execute("""INSERT INTO public.orion_ask (ask_id, source_kind, answer, image_ref) VALUES
                             ('card-1', 'vision_individual', 'ada', 'pic-1'), ('card-2', 'eval_label_review', 'no', 'pic-2')""")
            for statement in _statements(NAMING.read_text()):
                cur.execute(statement)
        assert naming_findings() == []

        with conn.cursor() as cur:
            cur.execute(f"REVOKE SELECT ON {view} FROM orion_readonly")
        assert missing in naming_findings()
        with conn.cursor() as cur:
            cur.execute(f"GRANT SELECT ON {view} TO orion_readonly")
        assert naming_findings() == []

        # A hand re-create that adds the picture-carrying column. CREATE OR REPLACE may append a column.
        with conn.cursor() as cur:
            cur.execute(f"""CREATE OR REPLACE VIEW {view} AS
                SELECT ask_id, asked_of, source_kind, source_ref, status, answer,
                       answered_at, applied_at, created_at, answer_detail
                  FROM public.orion_ask WHERE source_kind LIKE 'vision_%'""")
        assert naming_findings() == [("naming_view", f"the live {view} is not what its grant file says (columns)")]
        # The filter text is still there, but it no longer filters: the rows decide.
        with conn.cursor() as cur:
            cur.execute(f"DROP VIEW {view}")
            cur.execute(f"""CREATE VIEW {view} AS
                SELECT ask_id, asked_of, source_kind, source_ref, status, answer,
                       answered_at, applied_at, created_at FROM public.orion_ask
                 WHERE source_kind LIKE 'vision_%' OR true""")
            cur.execute(f"GRANT SELECT ON {view} TO orion_readonly")
        assert naming_findings() == [
            ("naming_view", f"the live {view} is not what its grant file says (non-vision rows)")]
        # Same columns, but the vision-only filter is gone.
        with conn.cursor() as cur:
            cur.execute(f"DROP VIEW {view}")
            cur.execute(f"""CREATE VIEW {view} AS
                SELECT ask_id, asked_of, source_kind, source_ref, status, answer,
                       answered_at, applied_at, created_at FROM public.orion_ask""")
            cur.execute(f"GRANT SELECT ON {view} TO orion_readonly")
        assert naming_findings() == [
            ("naming_view", f"the live {view} is not what its grant file says (not vision cards only)")]

        with conn.cursor() as cur:
            cur.execute(f"DROP VIEW {view}")
        assert naming_findings() == [missing]
    finally:
        with conn.cursor() as cur:
            cur.execute(f"DROP VIEW IF EXISTS {view}")
            cur.execute("DROP TABLE IF EXISTS public.orion_ask CASCADE")
        conn.close()


def test_the_real_files_on_throwaway_tables() -> None:
    """Applies each file twice to stand-in tables, then reads as orion_readonly: the views open, the tables and centroid do not."""
    conn = _throwaway_connection()
    import psycopg2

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


def test_the_naming_file_opens_vision_cards_and_leaves_the_table_closed() -> None:
    conn = _throwaway_connection()
    import psycopg2

    try:
        with conn.cursor() as cur:
            cur.execute("DO $$ BEGIN CREATE ROLE orion_readonly; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
            cur.execute("DROP VIEW IF EXISTS orion_scope.vision_naming_answer")
            cur.execute("DROP TABLE IF EXISTS public.orion_ask CASCADE")
            cur.execute("""
                CREATE TABLE public.orion_ask (
                  ask_id text, asked_of text, question text, evidence_refs text, image_ref text,
                  status text, answer text, answered_at text, applied_at text, created_at text,
                  expires_at text, source_kind text, source_ref text, image_refs text, answer_detail text)
            """)
            cur.execute("""
                INSERT INTO public.orion_ask (ask_id, source_kind, answer, image_ref) VALUES
                  ('card-1', 'vision_individual', 'ada', 'pic-1'),
                  ('card-2', 'eval_label_review', 'no', 'pic-2')
            """)
            cur.execute("GRANT SELECT ON public.orion_ask TO orion_readonly")
        conn.commit()
        conn.autocommit = True
        statements = _statements(NAMING.read_text())
        assert statements[0] == "BEGIN" and statements[-1] == "COMMIT"
        assert any(statement.startswith("SET LOCAL lock_timeout") for statement in statements)
        with conn.cursor() as cur:
            for _ in range(2):
                for statement in statements:
                    cur.execute(statement)
        conn.autocommit = False
        with conn.cursor() as cur:
            cur.execute("SET LOCAL ROLE orion_readonly")
            cur.execute("SELECT ask_id, answer FROM orion_scope.vision_naming_answer ORDER BY ask_id")
            assert cur.fetchall() == [("card-1", "ada")]
            for denied in ("SELECT image_ref FROM orion_scope.vision_naming_answer",
                           "SELECT answer_detail FROM orion_scope.vision_naming_answer",
                           "SELECT 1 FROM public.orion_ask"):
                cur.execute("SAVEPOINT d")
                with pytest.raises(psycopg2.Error):
                    cur.execute(denied)
                cur.execute("ROLLBACK TO SAVEPOINT d")
        conn.rollback()
        gate = _load_gate()
        all_granted = {r for f in gate.GRANT_FILES for r in gate.granted_relations(f.read_text())}
        other_granted = all_granted - {"orion_scope.vision_naming_answer"}
        sweep = lambda _s, full=False: (True, ["#rows|0"])
        with conn.cursor() as cur:
            cur.execute(gate.READABLE_SQL)
            readable_before = {row[0] for row in cur.fetchall()}
            assert "orion_scope.vision_naming_answer" in readable_before
            assert "public.orion_ask" not in readable_before
            assert gate.problems(
                _fake_read_with_readable(gate, sorted(other_granted | readable_before)),
                sweep,
                named=all_granted | readable_before,
            ) == []
            cur.execute("DROP VIEW orion_scope.vision_naming_answer")
            cur.execute(gate.READABLE_SQL)
            readable_after = {row[0] for row in cur.fetchall()}
            assert "orion_scope.vision_naming_answer" not in readable_after
            found = gate.problems(
                _fake_read_with_readable(gate, sorted(other_granted | readable_after)),
                sweep,
                named=all_granted | readable_after,
            )
            assert found == [
                ("grant_missing", f"orion_readonly cannot read orion_scope.vision_naming_answer ({NAMING.name})")
            ]
    finally:
        if not conn.autocommit:
            conn.rollback()
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute("ROLLBACK")
            cur.execute("DROP VIEW IF EXISTS orion_scope.vision_naming_answer")
            cur.execute("DROP TABLE IF EXISTS public.orion_ask CASCADE")
        conn.close()


def test_a_failing_choice_read_does_not_skip_the_naming_check(capsys) -> None:
    """Orion's review of PR #5586, question 1: each pinned view has its own guard.

    On 2026-12-20 five live runs ended db_unreadable on the personality_choice query (issue #5584).
    Before this guard the naming check after it never ran. Now the slow read is its own finding,
    the naming reshape still prints, and the line names both kinds.
    """
    import subprocess

    gate = _load_gate()
    all_granted = {r for f in gate.GRANT_FILES for r in gate.granted_relations(f.read_text())}
    base = _fake_read_with_readable(gate, sorted(all_granted), naming_shape="answer_detail")

    def read(query: str) -> list[str]:
        if query == gate.CHOICE_VIEW_SQL:
            raise subprocess.TimeoutExpired(["docker", "exec", "psql", "-c", query], 120)
        return base(query)

    sweep = lambda _s, full=False: (True, ["#rows|0"])
    found = gate.problems(read, sweep, named=all_granted)
    assert ("choice_view", "the live orion_scope.personality_choice could not be checked (timed out after 120s)") in found
    assert ("naming_view", "the live orion_scope.vision_naming_answer is not what its grant file says "
                           "(answer_detail)") in found
    assert gate.main(["--line"], read=read, run_section=sweep, named=all_granted, host_runs_sql_db=lambda: True) == 1
    line = capsys.readouterr().out.strip().splitlines()[-1]
    assert line.startswith("failed reason=choice_view problems=2 kinds=choice_view,naming_view first=")
    assert "db_unreadable" not in line


def test_a_timeout_reports_its_length_not_the_docker_command() -> None:
    import subprocess

    gate = _load_gate()
    exc = subprocess.TimeoutExpired(["docker", "exec", "-u", "postgres", "psql", "-c", "WITH option AS (...)"], 120)
    assert gate._failure_text(exc) == "timed out after 120s"
    assert gate._failure_text(subprocess.CalledProcessError(1, ["psql"])) == "psql exit 1 with no error text"
    # psql's own error still wins when there is one (a renamed column the pin names, say).
    named = subprocess.CalledProcessError(1, ["psql"], stderr='ERROR:  column "answer" does not exist\nLINE 1')
    assert gate._failure_text(named) == 'ERROR:  column "answer" does not exist'
