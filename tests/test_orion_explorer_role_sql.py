"""orion-explorer's role file and the registry grant the same things (issue #5157, task C6).

The boundary itself runs on a real server in services/orion-explorer/tests/test_surface.py, and on the live one with
scripts/check_orion_explorer_writes_live.py."""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
CODE = "\n".join(line for line in (REPO / "scripts/sql/2026-12-16_create_role_orion_explorer.sql").read_text().splitlines()
                 if not line.lstrip().startswith("--"))
SERVICES = yaml.safe_load((REPO / "config/integration/postgres_table_writers.yaml").read_text())["services"]
ENTRY = SERVICES["orion-explorer"]
WANT = {t["name"]: set(t["privileges"]) for t in ENTRY["tables"]}
WANT |= {t["name"]: set(w["privileges"]) for s in SERVICES.values() for t in s.get("tables") or [] for w in t.get("shared_writers") or []
         if w["service"] == "orion-explorer"}


def test_the_grants_are_the_registrys_and_it_reads_no_other_table_as_itself():
    got = {t: set(p.split(", ")) for p, t, role in re.findall(r"^GRANT ([A-Z, ]+) ON (public\.\w+) TO (\w+);$", CODE, re.M)
           if role == "orion_explorer"}
    assert got == WANT and "reads" not in ENTRY and "scout_look" not in CODE
    assert len(re.findall(r"^GRANT ", CODE, re.M)) == len(got) + 3      # the database, the schema, orion_readonly
    assert "GRANT orion_readonly TO orion_explorer;" in CODE and CODE.count("NOINHERIT") == 2 == CODE.count("NOSUPERUSER")
    assert ENTRY["role"] == ENTRY["current_role"] == "orion_explorer"


def test_the_live_check_expects_the_same_tables():
    spec = importlib.util.spec_from_file_location("writes", REPO / "scripts/check_orion_explorer_writes_live.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert {t: set(p.split(",")) | {"SELECT"} for t, p in mod.OWN.items()} == WANT
    rows = [f"{t}|{p}" for t, privs in mod.OWN.items() for p in privs.split(",")]
    assert mod.main(lambda _: rows) == 0
    assert mod.main(lambda _: [*rows, "public.temporal_self_event|INSERT"]) == 1
    assert mod.main(lambda _: [*rows, "public.scout_look|SELECT"]) == 1
    assert mod.main(lambda _: rows[1:]) == 1
    assert mod.main(lambda _: 1 / 0) == 1


def test_the_graph_login_check_fails_when_the_login_is_gone_or_too_strong():
    spec = importlib.util.spec_from_file_location("graph_login", REPO / "scripts/check_orion_explorer_graph_live.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    allowed = {command for command, yes in mod.ASKED if yes}
    no = "User orion_explorer has no permissions to run the 'x' command"
    assert mod.main(lambda command: "OK" if command in allowed else no) == 0
    assert mod.main(lambda command: "ERR User 'orion_explorer' not found") == 1
    assert mod.main(lambda command: "OK") == mod.main(lambda command: no) == mod.main(lambda command: 1 / 0) == 1


def test_the_example_names_the_role_with_no_password():
    env = (REPO / "services/orion-explorer/.env_example").read_text()
    assert "EXPLORER_PG_DSN=postgresql://orion_explorer:@orion-athena-sql-db:5432/conjourney" in env
    assert "postgres:postgres" not in env and "\nEXPLORER_FALKORDB_PASSWORD=\n" in env and "PASSWORD '" not in CODE
