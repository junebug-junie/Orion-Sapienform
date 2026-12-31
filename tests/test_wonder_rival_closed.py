"""The rivals of wonders test 2 are closed to Orion as the positions are, and the file that opens them waits for its condition."""
from __future__ import annotations

import re
from pathlib import Path

from orion import blind_registry
from orion.sql_migration_drift import auto_apply_refusals

ROOT = Path(__file__).resolve().parents[1]
CLOSED = ("wonder_stand", "wonder_meeting", "wonder_turn", "wonder_rival")
HELD = ROOT / "docs/superpowers/held/2026-12-30-open-wonder-positions-to-orion.sql"
MIGRATION = ROOT / "services/orion-sql-db/manual_migration_wonder_rival_v1.sql"


def _code(text: str) -> str:
    return re.sub(r"--[^\n]*", " ", text)


def test_every_column_of_the_closed_tables_is_on_the_blind_list():
    made = "".join((ROOT / "services/orion-sql-db" / f"manual_migration_wonder{n}_v1.sql").read_text() for n in ("", "_rival"))
    hidden = blind_registry.hidden_names()
    for table in CLOSED:
        body = re.search(rf"CREATE TABLE IF NOT EXISTS {table} \((.*?)\n\);", _code(made), re.S)[1]
        columns = {m for m in re.findall(r"^    ([a-z_0-9]+) ", body, re.M)}
        assert columns and columns == set(hidden[table]), table


def test_no_file_that_can_be_applied_opens_them_to_orion():
    for path in [*(ROOT / "scripts").rglob("*.sql"), *(ROOT / "services").glob("*/*.sql")]:
        for statement in _code(path.read_text(encoding="utf-8", errors="replace")).split(";"):
            if re.search(r"\bGRANT\b.*\borion_readonly\b", statement, re.S | re.I):
                assert not any(re.search(rf"\b{t}\b", statement) for t in CLOSED), f"{path.name} opens a position before test 2 is read"


def test_the_file_that_opens_them_stops_before_its_first_grant_and_names_the_condition():
    text = HELD.read_text(encoding="utf-8")
    assert text.startswith("-- DO NOT APPLY YET")
    assert "has been read, whatever it said" in text and "Juniper was told before" in text
    assert text.index("\n\\quit\n") < text.index("\nBEGIN;")
    assert all(f"public.{t} TO orion_readonly" in " ".join(text.split()) for t in CLOSED)
    named_by = [p for top in ("scripts", "services", ".github", "Makefile") for p in ([ROOT / top] if (ROOT / top).is_file() else (ROOT / top).rglob("*"))
                if p.is_file() and p.suffix in (".py", ".sh", ".yml", ".yaml", "") and HELD.name in p.read_text(encoding="utf-8", errors="ignore")]
    assert named_by == []


def test_hub_may_insert_a_rival_and_never_change_one():
    grants = [(ROOT / "scripts/sql" / n).read_text() for n in ("2026-12-30_grant_orion_hub_wonder_rival.sql", "2026-12-11_create_role_orion_hub.sql")]
    for text in grants:
        assert re.findall(r"GRANT ([A-Z, ]+) ON public\.wonder_rival TO (\w+);", _code(text)) == [("SELECT, INSERT", "orion_hub")]
    source = (ROOT / "services/orion-hub/scripts/wonder_rivals.py").read_text()
    assert re.findall(r"\b(INSERT INTO|UPDATE|DELETE FROM)\b(?: (\w+))?", source) == [("INSERT INTO", "wonder_rival")]
    # What a rival may never be shown has no way in: no turn, no page, no position's words, nothing Orion said of a choice.
    assert not re.search(r"FROM wonder_(turn|page)|orion_says|second_reading|s\.(holds|because|so)\b(?!\")", source)


def test_the_pull_can_apply_the_migration():
    assert auto_apply_refusals(MIGRATION.read_text(encoding="utf-8")) == []
