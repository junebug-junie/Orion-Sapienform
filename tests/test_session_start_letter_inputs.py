"""Session start names a reply no letter showed, and the first reply about an attention win.

The SQL runs on a real Postgres in CI: set CARRY_GRANTS_TEST_DSN to a disposable database (the test drops the table)."""
from __future__ import annotations

import importlib.util
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DSN = os.getenv("CARRY_GRANTS_TEST_DSN")


def _hook():
    spec = importlib.util.spec_from_file_location(
        "session_start_letter_inputs", ROOT / "scripts" / "hooks" / "session_start_letter_inputs.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _never_asked():
    raise AssertionError("GitHub was asked")


def test_nothing_to_say_is_silence_and_github_is_not_asked():
    hook = _hook()
    assert hook.text(None, _never_asked) == ""
    assert hook.text((0, "", "", False), _never_asked) == ""


def test_a_reply_no_letter_showed_is_named():
    said = _hook().text((2, "2027-01-03", "", False), _never_asked)
    assert said.startswith("2 of Orion's replies (oldest stored 2027-01-03 UTC) are not marked as shown")


def test_the_first_win_reply_asks_for_the_live_proof_until_the_issue_is_closed():
    hook = _hook()
    assert "issue #5782, part 2 now" in hook.text((0, "", "2027-01-03", False), lambda: True)
    assert "issue #5782, parts 2 and 3" in hook.text((0, "", "2027-01-03", True), lambda: True)
    assert hook.text((0, "", "2027-01-03", True), lambda: False) == ""


def _docker(monkeypatch, tmp_path, script: str):
    fake = tmp_path / "docker"
    fake.write_text("#!/bin/sh\n" + script)
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")


@pytest.mark.parametrize("script, silent", [
    ('echo "Error response from daemon: No such container: x" >&2; exit 1', True),   # a host without the database
    ('echo "Cannot connect to the Docker daemon" >&2; exit 1', False),
    ('[ "$1" = container ] && { echo false; exit 0; }; echo "container is not running" >&2; exit 1', False),
])
def test_only_a_host_without_the_database_is_silent(monkeypatch, tmp_path, script, silent):
    hook = _hook()
    _docker(monkeypatch, tmp_path, script)
    assert hook.session_text() == ("" if silent else hook.READ_FAILED)


def test_a_docker_that_hangs_is_not_silence(monkeypatch):
    hook = _hook()

    def hang(cmd, **kwargs):
        raise hook.subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(hook.subprocess, "run", hang)
    assert hook.session_text() == hook.READ_FAILED


def test_the_age_is_one_day_past_what_a_letter_looks_back():
    store = (ROOT / "services/orion-durable-runs/app/orion_day_store.py").read_text()
    days = int(re.search(r"^LETTER_INPUT_LOOKBACK = timedelta\(days=(\d+)\)", store, re.M).group(1))
    assert _hook().NEVER_SHOWN_DAYS == days + 1


def test_the_query_on_a_real_postgres():
    if not DSN:
        pytest.skip("CARRY_GRANTS_TEST_DSN required")
    psycopg = pytest.importorskip("psycopg")
    hook = _hook()
    with psycopg.connect(DSN, autocommit=True) as conn:
        def query(sql):   # as psql -At prints it
            return ["|".join("" if v is None else {True: "t", False: "f"}[v] if isinstance(v, bool) else str(v) for v in row)
                    for row in conn.execute(sql)]

        conn.execute("DROP TABLE IF EXISTS orion_letter_input")
        assert hook.read(query) is None
        conn.execute((ROOT / "services/orion-sql-db/manual_migration_orion_letter_input_v1.sql").read_text())
        assert hook.read(query) == (0, "", "", False)
        for cid, about, days, used in (
            ("waiting", None, 3.9, None),               # a letter may still show it
            ("shown", None, 6, "2027-01-01"),
            ("lost", None, 5, None),
            ("long-ago", None, 12, None),               # no longer named
            ("not-a-win", "attentionXwin:1", 1, None),  # the underscore is not a wildcard
        ):
            conn.execute("INSERT INTO orion_letter_input (correlation_id, source, ref, about_ref, reply_text, stored_at, "
                         "used_by_letter_date) VALUES (%s, 's', 'intention:x', %s, 'r', now() - %s * interval '1 day', %s)",
                         (cid, about, days, used))
        lost, oldest, first_win, shown = hook.read(query)
        assert (lost, first_win, shown) == (1, "", False) and re.fullmatch(r"\d{4}-\d\d-\d\d", oldest)
        conn.execute("INSERT INTO orion_letter_input (correlation_id, source, ref, about_ref, reply_text) "
                     "VALUES ('win', 'attention_win', 'intention:y', 'attention_win:1', 'r')")
        assert hook.read(query)[2] and hook.read(query)[3] is False
        conn.execute("UPDATE orion_letter_input SET used_by_letter_date = '2027-01-02' WHERE correlation_id = 'win'")
        assert hook.read(query)[3] is True
        conn.execute("DROP TABLE orion_letter_input")
