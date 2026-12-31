"""Shared bet primitives, Primitive 1: every table that holds a stated chance has an adapter or a reason.

The list of tables is derived from the code, not written by hand: every ``CREATE TABLE`` / ``ADD COLUMN`` in the
SQL migrations and in Python DDL strings, and every SQLAlchemy model, is scanned for a column named like a
stated chance. Each such table must be read by a source in ``orion.self_monitor.collect.SOURCES`` or carry a
written reason in ``catalog.NOT_GRADED_STATED_P``. A new bet table with neither fails here.

CI: the self-monitor workflow runs on SQL and SQLAlchemy model changes; a new table defined only in a Python
DDL string elsewhere is caught on the next self-monitor run.
"""

from __future__ import annotations

import re
from pathlib import Path

from orion.self_monitor.catalog import NOT_GRADED_STATED_P
from orion.self_monitor.collect import SOURCES

ROOT = Path(__file__).resolve().parents[3]
# Column names that hold a chance or a coverage stated before an outcome (or look like one).
STATED_P_COLUMNS = frozenset({"p", "predicted", "stated_p", "stated", "probability", "coverage", "confidence", "probs",
                              "quantiles"})

_CREATE = re.compile(r"CREATE TABLE(?: IF NOT EXISTS)?\s+([\w.\"]+)\s*\((.*?)\)\s*;", re.S | re.I)
_ALTER = re.compile(r"ALTER TABLE(?: IF EXISTS)?(?: ONLY)?\s+([\w.\"]+)(.*?);", re.S | re.I)
_ADD = re.compile(r"ADD COLUMN(?: IF NOT EXISTS)?\s+\"?(\w+)", re.I)
_TABLENAME = re.compile(r"__tablename__\s*=\s*[\"'](\w+)[\"']")
_MODEL_COL = re.compile(r"^\s+(\w+)\s*(?::[^=\n]*)?=\s*(?:Column|mapped_column)\(", re.M)


def _table(name: str) -> str:
    return name.replace('"', "").split(".")[-1].lower()


def _scan_sql(text: str, found: dict[str, set[str]], where: str) -> None:
    text = re.sub(r"--[^\n]*", "", text)
    for m in _CREATE.finditer(text):
        for line in re.split(r"\n|,", m.group(2)):
            words = line.strip().split()
            if words and words[0].strip('"').lower() in STATED_P_COLUMNS:
                found.setdefault(_table(m.group(1)), set()).add(where)
    for m in _ALTER.finditer(text):
        for col in _ADD.finditer(m.group(2)):
            if col.group(1).lower() in STATED_P_COLUMNS:
                found.setdefault(_table(m.group(1)), set()).add(where)


def stated_p_tables() -> dict[str, set[str]]:
    """table -> files that define a stated-chance column on it."""
    found: dict[str, set[str]] = {}
    # every .sql under services/ (any depth: orion-topic-foundry keeps its migrations in app/storage/),
    # scripts/sql/ (hand-applied DDL) and orion/ (Orion's review of #4100)
    sql = (list(ROOT.glob("services/**/*.sql")) + list(ROOT.glob("scripts/**/*.sql"))
           + list(ROOT.glob("orion/**/*.sql")))
    for path in sorted(sql):
        _scan_sql(path.read_text(errors="ignore"), found, str(path.relative_to(ROOT)))
    py = list(ROOT.glob("services/*/app/**/*.py")) + list(ROOT.glob("orion/**/*.py"))
    for path in sorted(py):
        if "/tests/" in path.as_posix():
            continue
        text = path.read_text(errors="ignore")
        where = str(path.relative_to(ROOT))
        if "CREATE TABLE" in text:
            _scan_sql(text, found, where)
        if "__tablename__" in text:
            for block in re.split(r"\nclass ", text):
                name = _TABLENAME.search(block)
                if name and any(c.group(1) in STATED_P_COLUMNS for c in _MODEL_COL.finditer(block)):
                    found.setdefault(name.group(1).lower(), set()).add(where)
    return found


def adapted_tables() -> set[str]:
    """Tables a self-monitor source reads (the FROM of each source's SQL)."""
    return {m.group(1).lower() for _, sql, _ in SOURCES for m in re.finditer(r"\bFROM\s+(\w+)", sql, re.I)}


def test_the_scan_finds_the_known_bet_tables() -> None:
    # guards the scanner itself: a regex that silently finds nothing would pass the real test below
    found = stated_p_tables()
    for table in ("grammar_acts", "prediction_turn_self_bet", "prediction_action_bet", "prediction_bill_forecast",
                  "prediction_reachable_forecast", "vision_percept_expectation", "prediction_forecast",
                  "prediction_exceedance"):
        assert table in found, table


def test_every_stated_p_table_has_an_adapter_or_a_written_reason() -> None:
    found = stated_p_tables()
    adapted = adapted_tables()
    missing = {t: sorted(w) for t, w in found.items() if t not in adapted and t not in NOT_GRADED_STATED_P}
    assert not missing, (
        "tables hold a stated chance but the self-monitor has no adapter for them: add a SettledBetV1 adapter "
        f"and a collect.SOURCES entry, or a reason in catalog.NOT_GRADED_STATED_P: {missing}")


def test_reasons_are_not_stale_and_never_cover_an_adapted_table() -> None:
    found = stated_p_tables()
    adapted = adapted_tables()
    assert not (set(NOT_GRADED_STATED_P) & adapted), "a table with an adapter needs no exemption"
    stale = sorted(set(NOT_GRADED_STATED_P) - set(found))
    assert not stale, f"exempted tables no DDL defines with a stated-chance column any more: {stale}"
    assert all(reason.strip() for reason in NOT_GRADED_STATED_P.values())


def test_reachable_is_read_and_exceedance_is_not() -> None:
    adapted = adapted_tables()
    assert "prediction_reachable_forecast" in adapted
    assert "prediction_exceedance" not in adapted and "prediction_exceedance" in NOT_GRADED_STATED_P
