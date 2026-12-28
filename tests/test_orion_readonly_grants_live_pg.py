"""The #4040 grant census against a REAL Postgres, in a throwaway database.

The ticket's Done-when is a physical act: "dropping one grant on a test database makes the check
fail, and the check passes live." Every other grant test in this repo reads the FILE (a regex over
scripts/sql/*.sql) and none of them can see a grant that was merged and never applied -- which is the
whole defect (#4036, #4228, #4316, #4753, #4784, #4838, #5257, #5291, #5778, #5977 all landed on it).
So these tests apply the grant file to a real database, then break one privilege at a time and insist
the census says which one.

Never the live database: BLIND_ARM_GUARD_TEST_POSTGRES_URI (CI: orion-readonly-blind-guard.yml), else
a local initdb cluster, else the server fixture fails under CI and skips elsewhere.
"""
from __future__ import annotations

import importlib.util
import shlex
import textwrap
import uuid
from pathlib import Path

import pytest

pytest.importorskip("psycopg2")

from tests.test_blind_experiment_arms_sql import _exec, server  # noqa: E402,F401  (server is a fixture)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _mod():
    path = REPO_ROOT / "scripts/check_orion_readonly_grants_live.py"
    spec = importlib.util.spec_from_file_location("check_orion_readonly_grants_live_pg", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _dsn(c: dict) -> str:
    """libpq keyword form, the same connection as _exec makes."""
    return " ".join(f"{k}={shlex.quote(str(v))}" for k, v in (
        ("host", str(c["host"])), ("port", str(c["port"])), ("dbname", c["dbname"]),
        ("user", c["user"]), ("password", c["password"])))


# One grant file, one of each shape the census is asked to replay: a whole-table grant, a
# column-only grant, a REVOKE that must stay closed, a view with a declared column list, a
# security_barrier view (the first version's regex skipped all seven live ones -- PR #6000
# review, blind-arm 1), an EXECUTE grant, schema USAGE, and the search_path the role is
# promised. The ALTER ROLE is IN DATABASE on purpose: a cluster-wide role setting would leak
# into every other test on a shared CI server, and pg drops the pg_db_role_setting row when
# the throwaway database is dropped.
GRANTS = """\
-- test grant file for issue #4040
CREATE TABLE public.roam_decision (id text, why text, decided_at timestamptz);
CREATE TABLE public.roam_ledger (id text, note text);
CREATE TABLE public.roam_signal (id text, body text);
CREATE TABLE public.memory_crystallizations (id text, note text);
-- named like real entries in orion/blind_registry.py: the blind lane must see these by name
CREATE TABLE public.dream_hypothesis (id text, arm text);
CREATE TABLE public.curiosity_offer_decisions (id text, arm text);

GRANT SELECT ON public.roam_decision TO orion_readonly;
GRANT SELECT ON public.roam_ledger TO orion_readonly;
GRANT SELECT (id) ON public.roam_signal TO orion_readonly;
REVOKE SELECT ON public.memory_crystallizations FROM orion_readonly;
REVOKE ALL ON public.dream_hypothesis FROM orion_readonly;

CREATE SCHEMA IF NOT EXISTS orion_scope;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;
CREATE OR REPLACE VIEW orion_scope.roam_decision (id, why) AS
    SELECT id, why FROM public.roam_decision;
GRANT SELECT ON orion_scope.roam_decision TO orion_readonly;

-- the shape that hid seven live views from the first version's parser
CREATE OR REPLACE VIEW public.attention_win_offered WITH (security_barrier = true) AS
    SELECT decided_at FROM public.roam_decision;
CREATE FUNCTION public.strip_keys(j jsonb) RETURNS jsonb LANGUAGE sql AS $$ SELECT j $$;
GRANT EXECUTE ON FUNCTION public.strip_keys(jsonb) TO orion_readonly;

ALTER ROLE orion_readonly IN DATABASE {dbname} SET search_path = orion_scope, public;

-- a verify snippet at the bottom of a real grant file: comments are not statements
-- GRANT SELECT ON public.roam_decision_backup TO orion_readonly;
"""

# The registry's two named lanes, in miniature. reads_as_orion_readonly is graded as a failure,
# scan_exempt as a note, and a name that exists nowhere is a failure either way.
WRITERS = """\
services:
  orion-explorer:
    reads_as_orion_readonly:
      - at: services/orion-explorer/app/agenda_page.py:SQL
        tables: [public.roam_decision]
  hub:
    scan_exempt:
      - table: public.memory_crystallizations
        at: orion/prime/intention_sources/crystals.py:FETCH
        why: Only Hub calls fetch, as orion_hub
"""


@pytest.fixture()
def db(server, tmp_path):
    name = f"grants_{uuid.uuid4().hex[:10]}"
    _exec(server, f"CREATE DATABASE {name}")
    adm = {**server, "dbname": name}
    _exec(adm, """DO $$ BEGIN
        IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_readonly') THEN CREATE ROLE orion_readonly; END IF;
        END $$""")
    sql_dir = tmp_path / "sql"
    sql_dir.mkdir()
    (sql_dir / "2026-12-27_grant_test_lane.sql").write_text(GRANTS.format(dbname=name))
    writers = tmp_path / "writers.yaml"
    writers.write_text(WRITERS)
    try:
        _exec(adm, (sql_dir / "2026-12-27_grant_test_lane.sql").read_text())
        yield adm, sql_dir, writers
    finally:
        _exec(server, f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")


def _run(adm, sql_dir, writers, *extra):
    return _mod().main(["--dsn", _dsn(adm), "--sql-dir", str(sql_dir), "--writers", str(writers)] + list(extra))


def test_applied_grants_pass(db, capsys):
    """The file applied for real is a clean pass -- this is the half of "the check passes live"
    that a fixture-free review cannot establish."""
    adm, sql_dir, writers = db
    rc = _run(adm, sql_dir, writers)
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "GRANT_CHECK ok tables=4 views=2 named=2" in out, out


def test_dropping_one_grant_makes_the_check_fail(db, capsys):
    """The ticket's Done-when, literally: revoke one grant (with no covering orion_scope view)
    and the census names that relation."""
    adm, sql_dir, writers = db
    capsys.readouterr()
    _exec(adm, "REVOKE SELECT ON public.roam_ledger FROM orion_readonly")
    rc = _run(adm, sql_dir, writers)
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "grant_missing public.roam_ledger" in out, out
    assert "no apply receipt" in out, out  # the receipt lane says nobody applied the file
    assert "public.roam_signal" not in out, out  # and says nothing about the rest


def test_a_revoke_that_was_never_applied_is_reported(db, capsys):
    """The mirror case: a REVOKE in the file, the privilege still open live. scripts/sql/
    scope_orion_readonly_off_aitown.sql:85 does exactly this -- "the revoke is what makes the view a
    boundary rather than a suggestion" -- and was found unapplied on the first live run (2026-12-27)."""
    adm, sql_dir, writers = db
    capsys.readouterr()
    _exec(adm, "GRANT SELECT ON public.memory_crystallizations TO orion_readonly")
    rc = _run(adm, sql_dir, writers)
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "revoke_not_live public.memory_crystallizations" in out, out


def test_a_column_grant_is_asserted_as_a_column_grant(db, capsys):
    """`GRANT SELECT (id) ON t` is a promise about one column. scripts/check_orion_readonly_blind_live.py's
    granted_relations() swallows the column list, which is why three of its own GRANT_FILES parse to
    nothing; this lane catches what that one cannot see."""
    adm, sql_dir, writers = db
    capsys.readouterr()
    _exec(adm, "REVOKE SELECT (id) ON public.roam_signal FROM orion_readonly")
    rc = _run(adm, sql_dir, writers)
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "grant_columns_missing public.roam_signal" in out, out


def test_a_grant_on_a_column_the_database_lacks_names_the_migration(db, capsys):
    """A column the live table does not have is not a shut privilege. Live 2026-12-27 the census
    called embodied_roam_segment.sense_trace "1 column(s) shut" when the column does not exist yet:
    the grant file merged before the manual migration ran, and "shut" sends the operator to
    apply_orion_readonly_grant.py for a column Postgres has never seen."""
    adm, sql_dir, writers = db
    capsys.readouterr()
    _exec(adm, "ALTER TABLE public.roam_signal DROP COLUMN id")
    rc = _run(adm, sql_dir, writers)
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "grant_column_absent public.roam_signal" in out, out
    assert "grant_columns_missing public.roam_signal" not in out, out


def test_a_missing_view_is_reported(db, capsys):
    """A dropped-and-recreated database loses orion_scope views with it; the file still promises one."""
    adm, sql_dir, writers = db
    capsys.readouterr()
    _exec(adm, "DROP VIEW orion_scope.roam_decision")
    rc = _run(adm, sql_dir, writers)
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "view_missing orion_scope.roam_decision" in out, out


def test_a_view_whose_columns_no_longer_match_is_reported(db, capsys):
    """The file declares (id, why). A later recreate that drops a column is silent to every
    other check here, and silently breaks the service that selects it by name."""
    adm, sql_dir, writers = db
    capsys.readouterr()
    _exec(adm, "DROP VIEW orion_scope.roam_decision; "
               "CREATE VIEW orion_scope.roam_decision AS SELECT id FROM public.roam_decision")
    _exec(adm, "GRANT SELECT ON orion_scope.roam_decision TO orion_readonly")
    rc = _run(adm, sql_dir, writers)
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "view_columns orion_scope.roam_decision live=id file=id,why" in out, out


def test_a_lost_search_path_is_reported(db, capsys):
    """The role is promised `search_path=orion_scope, public`. Without it a bare `grammar_acts`
    resolves to public and is refused, which reads as a missing table rather than a lost setting."""
    adm, sql_dir, writers = db
    capsys.readouterr()
    # A shared CI Postgres server may carry a cluster-wide search_path set by an earlier test.
    # Save and restore it so resetting here actually tests search_path_missing without leaking.
    prev_rows = _exec(adm, "SELECT cfg FROM pg_db_role_setting s, unnest(coalesce(s.setconfig, '{}')) cfg "
                           "WHERE s.setrole = 'orion_readonly'::regrole AND s.setdatabase = 0 "
                           "AND cfg LIKE 'search_path=%'")
    prev = prev_rows[0][0] if prev_rows else ""
    try:
        _exec(adm, "ALTER ROLE orion_readonly RESET search_path")
        _exec(adm, f"ALTER ROLE orion_readonly IN DATABASE {adm['dbname']} RESET search_path")
        rc = _run(adm, sql_dir, writers)
        out = capsys.readouterr().out
        assert rc == 1, out
        assert "search_path_missing orion_readonly" in out, out
        # Also verify a per-database override to public fails even if a cluster-wide default exists.
        _exec(adm, "ALTER ROLE orion_readonly SET search_path = orion_scope, public")
        _exec(adm, f"ALTER ROLE orion_readonly IN DATABASE {adm['dbname']} SET search_path = public")
        rc = _run(adm, sql_dir, writers)
        out = capsys.readouterr().out
        assert rc == 1, out
        assert "search_path orion_readonly live='public'" in out, out
    finally:
        if prev:
            _exec(adm, f"ALTER ROLE orion_readonly SET search_path = {prev.split('=', 1)[1]}")
        else:
            _exec(adm, "ALTER ROLE orion_readonly RESET search_path")


def test_the_registrys_named_relations_are_checked(db, capsys):
    """config/integration/postgres_table_writers.yaml names relations a service reads. An entry
    pointing at nothing is a lie in either direction, so it fails; a scan_exempt entry this role
    cannot read is only a note, because those entries name a read ANOTHER role makes."""
    adm, sql_dir, writers = db
    writers.write_text(WRITERS + textwrap.dedent("""\
      missing:
        reads_as_orion_readonly:
          - at: services/orion-explorer/app/gone.py:SQL
            tables: [public.roam_never_created]
    """))
    rc = _run(adm, sql_dir, writers)
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "named_missing public.roam_never_created" in out, out
    assert "named_unreadable public.memory_crystallizations" in out, out
    assert "  note  named_unreadable" in out, out  # scan_exempt: a note, never a failure


def test_an_exemption_without_a_reason_does_not_exempt(db, capsys):
    """"Exempt a relation only with a written reason" is enforced, not advised: an entry in
    KNOWN_CLOSED with an empty reason is itself a finding."""
    adm, sql_dir, writers = db
    capsys.readouterr()
    _exec(adm, "REVOKE SELECT ON public.roam_ledger FROM orion_readonly")
    mod = _mod()
    mod.KNOWN_CLOSED["public.roam_ledger"] = ""
    try:
        rc = mod.main(["--dsn", _dsn(adm), "--sql-dir", str(sql_dir), "--writers", str(writers)])
        out = capsys.readouterr().out
        assert rc == 1, out
        assert "exemption_unexplained public.roam_ledger" in out, out
        mod.KNOWN_CLOSED["public.roam_ledger"] = "closed by issue #9999 (named in the ticket)"
        rc = mod.main(["--dsn", _dsn(adm), "--sql-dir", str(sql_dir), "--writers", str(writers)])
        out = capsys.readouterr().out
        assert rc == 0, out
        assert "note  KNOWN_CLOSED public.roam_ledger" in out, out
    finally:
        mod.KNOWN_CLOSED.pop("public.roam_ledger", None)


def test_a_hand_run_grant_no_file_touches_is_a_finding(db, capsys):
    """The reverse enumeration PR #6000 review 1/3 (Q3) and the blind-arm finding 4 asked
    for: a privilege held live that no scripts/sql file opened is reported, not invisible.
    This is the shape that hid five prediction/hardware grants and memory_mark_void."""
    adm, sql_dir, writers = db
    capsys.readouterr()
    _exec(adm, "GRANT SELECT ON public.roam_signal TO orion_readonly")  # whole table, no file does this
    rc = _run(adm, sql_dir, writers)
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "grant_unfiled public.roam_signal" in out, out


def test_a_grant_on_a_blind_table_with_no_revoke_file_is_named(db, capsys):
    """orion/blind_registry.py is the anchor (review, blind-arm 4): dream_hypothesis and
    curiosity_offer_decisions are closed there. A stray grant on one of them, with no file
    at all, must read as blind_grant_unfiled -- the worst shape of the same gap."""
    adm, sql_dir, writers = db
    capsys.readouterr()
    _exec(adm, "GRANT SELECT ON public.curiosity_offer_decisions TO orion_readonly")
    rc = _run(adm, sql_dir, writers)
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "blind_grant_unfiled public.curiosity_offer_decisions" in out, out


def test_a_column_grant_on_a_revoked_blind_table_is_caught(db, capsys):
    """The whole-table REVOKE stays closed while a column grant leaks under it -- exactly
    what the old has_table_privilege-only check passed silently (review, blind-arm 4)."""
    adm, sql_dir, writers = db
    capsys.readouterr()
    _exec(adm, "GRANT SELECT (id) ON public.dream_hypothesis TO orion_readonly")
    rc = _run(adm, sql_dir, writers)
    out = capsys.readouterr().out
    assert rc == 1, out
    assert ("blind_grant_unfiled public.dream_hypothesis" in out
            or "revoke_columns_not_live public.dream_hypothesis" in out), out


def test_a_write_privilege_fails_the_census(db, capsys):
    """The read login writes nothing (review, sandbox finding 3). GRANT INSERT on one
    scratch table must fail the census."""
    adm, sql_dir, writers = db
    capsys.readouterr()
    _exec(adm, "GRANT INSERT ON public.roam_signal TO orion_readonly")
    rc = _run(adm, sql_dir, writers)
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "write_privilege public.roam_signal" in out, out


def test_a_security_barrier_view_is_parsed_and_its_absence_fails(db, capsys):
    """The first version's _VIEW_RE demanded AS right after the name and missed all seven
    live WITH (security_barrier = true) views (review, blind-arm 1). Dropping the fixture's
    barrier view must report view_missing -- proving _VIEW_RE parsed it."""
    adm, sql_dir, writers = db
    capsys.readouterr()
    _exec(adm, "DROP VIEW public.attention_win_offered")
    rc = _run(adm, sql_dir, writers)
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "view_missing public.attention_win_offered" in out, out


def test_a_dollar_block_semicolon_invents_no_statement(db, capsys):
    """Neither _statements() nor readonly_expected() nor revoked_pairs() may split inside
    DO $$ ... $$ (review, blind-arm 4 / round-2 finding 3). A multi-statement DO block that
    mentions the role is reported as unparsed; bare GRANT/REVOKE statements after a semicolon
    inside it must invent no bogus findings."""
    adm, sql_dir, writers = db
    capsys.readouterr()
    (sql_dir / "2026-12-27_dollar_lane.sql").write_text("""\
DO $$ BEGIN
  PERFORM 1;
  GRANT SELECT ON public.roam_never_created TO orion_readonly;
  REVOKE SELECT ON public.roam_ledger FROM orion_readonly;
END $$;
""")
    rc = _run(adm, sql_dir, writers)
    out = capsys.readouterr().out
    assert rc == 0, out  # the DO block is named as not replayed, and nothing inside it is graded
    assert "dollar_block_not_replayed" in out, out


def test_an_open_base_table_under_an_orion_scope_view_is_caught(db, capsys):
    """Granting orion_scope.dream_day must NEVER excuse an open raw public.dream_day base
    table in reverse-2 (PR #6000 round-2 finding 1 and Orion's review 2/3 Q7)."""
    adm, sql_dir, writers = db
    capsys.readouterr()
    sql = """\
CREATE TABLE public.dream_day (day date, material text);
CREATE OR REPLACE VIEW orion_scope.dream_day AS SELECT day FROM public.dream_day;
GRANT SELECT ON orion_scope.dream_day TO orion_readonly;
"""
    (sql_dir / "2026-12-27_dream_day_view.sql").write_text(sql)
    _exec(adm, sql)
    assert _run(adm, sql_dir, writers) == 0
    capsys.readouterr()
    _exec(adm, "GRANT SELECT ON public.dream_day TO orion_readonly")
    rc = _run(adm, sql_dir, writers)
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "blind_grant_unfiled public.dream_day" in out, out


def test_column_revoke_undone_by_later_whole_table_grant_passes(db, capsys):
    """A column REVOKE followed in replay order by a whole-table GRANT stays open and must
    not falsely report revoke_columns_not_live."""
    adm, sql_dir, writers = db
    capsys.readouterr()
    (sql_dir / "2026-12-26_earlier_col_revoke.sql").write_text(
        "REVOKE SELECT (note) ON public.roam_ledger FROM orion_readonly;\n")
    rc = _run(adm, sql_dir, writers)
    out = capsys.readouterr().out
    assert rc == 0, out


def test_the_post_pull_line_is_one_of_the_three_words(db, capsys):
    """scripts/rebuild_services_from_git_diff.sh captures this and greps
    `^(ok|failed|skipped) `; a payload that starts any other way becomes
    `failed reason=helper_printed_nothing`, so the shape is the contract."""
    adm, sql_dir, writers = db
    capsys.readouterr()
    rc = _run(adm, sql_dir, writers, "--line")
    out = capsys.readouterr().out.strip()
    assert rc == 0 and out.startswith("ok "), out
    _exec(adm, "REVOKE SELECT ON public.roam_ledger FROM orion_readonly")
    rc = _run(adm, sql_dir, writers, "--line")
    line = capsys.readouterr().out.strip()
    assert rc == 1 and line.startswith("failed kinds=grant_missing "), line
    assert " findings=" in line and " tables=4 " in line, line
