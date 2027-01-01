"""The self-grading deny set is derived from the real writers, not from memory (swing A, PR #4603).

A finding bet is VOID when its SQL reads a table the curiosity lane or the intention/project lane writes
(orion.curiosity.finding_bet.SELF_GRADING_TABLES). This test finds those writers in the code and fails when a
lane gains a table the set does not name:

1. Direct SQL: every INSERT INTO / UPDATE / DELETE FROM / MERGE INTO target in a lane file that is a real table
   (a CREATE TABLE in services/orion-sql-db or a sql-writer model's __tablename__).
2. Through the bus: every envelope kind a lane file publishes (a kind= literal, or a kind= constant resolved to
   its string), mapped through orion-sql-writer's DEFAULT_ROUTE_MAP to the model's __tablename__.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

from orion.curiosity.finding_bet import (
    CURIOSITY_LANE_TABLES, INTENTION_LANE_TABLES, SELF_GRADING_TABLES, SELF_REFERENCE_TABLES,
)

REPO = Path(__file__).resolve().parents[3]

CURIOSITY_LANE = (
    "services/orion-hub/scripts/curiosity_*.py",
    "services/orion-hub/scripts/mind_change*.py",
    "services/orion-hub/scripts/self_question_door.py",
    "orion/curiosity/**/*.py",
    "services/orion-curiosity-peer/app/**/*.py",
    "services/orion-durable-runs/app/*curiosity*.py",
)
INTENTION_LANE = (
    "orion/prime/intention*.py",
    "orion/prime/intention_sources/**/*.py",
    "orion/dig/project*.py",
    "services/orion-durable-runs/app/*intention*.py",
    "services/orion-durable-runs/app/*project*.py",
)

_WRITE = re.compile(r"\b(?:INSERT\s+INTO|UPDATE|DELETE\s+FROM|MERGE\s+INTO)\s+([A-Za-z_][A-Za-z0-9_]*)\b")
# A table some migration creates or alters (curiosity_self_questions predates the migration folder and is only
# ever ALTERed there).
_CREATE = re.compile(r"(?:CREATE|ALTER)\s+TABLE\s+(?:IF\s+(?:NOT\s+)?EXISTS\s+)?(?:public\.)?([a-z_][a-z0-9_]*)",
                     re.IGNORECASE)
_KIND_LITERAL = re.compile(r"""\bkind\s*=\s*["']([a-z0-9_.]+)["']""")
_KIND_NAME = re.compile(r"\bkind\s*=\s*([A-Z][A-Z0-9_]*)\b")


def _files(globs) -> list[Path]:
    out = []
    for g in globs:
        out += [p for p in REPO.glob(g) if p.is_file() and "/tests/" not in str(p) and "/evals/" not in str(p)]
    return sorted(set(out))


def _model_tables() -> dict[str, str]:
    """sql-writer model class -> __tablename__."""
    out = {}
    for p in (REPO / "services/orion-sql-writer/app/models").glob("*.py"):
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, ast.ClassDef):
                for stmt in node.body:
                    if (isinstance(stmt, ast.Assign) and any(getattr(t, "id", "") == "__tablename__" for t in stmt.targets)
                            and isinstance(stmt.value, ast.Constant)):
                        out[node.name] = str(stmt.value.value)
    return out


def _route_map() -> dict[str, str]:
    tree = ast.parse((REPO / "services/orion-sql-writer/app/settings.py").read_text())
    for node in tree.body:
        target = node.target if isinstance(node, ast.AnnAssign) else (node.targets[0] if isinstance(node, ast.Assign) else None)
        if getattr(target, "id", "") == "DEFAULT_ROUTE_MAP":
            return ast.literal_eval(node.value)
    raise AssertionError("DEFAULT_ROUTE_MAP not found in orion-sql-writer settings")


def _real_tables() -> set[str]:
    names = set(_model_tables().values())
    for p in (REPO / "services/orion-sql-db").glob("*.sql"):
        names |= {m.lower() for m in _CREATE.findall(p.read_text(errors="replace"))}
    # Tables a service creates at boot from Python DDL (e.g. curiosity_self_questions).
    for root in ("orion", "services/orion-hub/scripts", "services/orion-durable-runs/app"):
        for p in (REPO / root).rglob("*.py"):
            if "/tests/" not in str(p):
                names |= {m.lower() for m in _CREATE.findall(p.read_text(errors="replace"))}
    return names


def _constants() -> dict[str, str]:
    """Module-level NAME = "x.y.v1" string constants under orion/ and Hub's scripts."""
    out: dict[str, str] = {}
    pat = re.compile(r"""^([A-Z][A-Z0-9_]*)\s*(?::\s*str)?\s*=\s*["']([a-z0-9_.]+\.v\d+)["']""", re.M)
    for root in ("orion", "services/orion-hub/scripts"):
        for p in (REPO / root).rglob("*.py"):
            for name, value in pat.findall(p.read_text(errors="replace")):
                out.setdefault(name, value)
    return out


def derive(globs) -> dict[str, set[str]]:
    """table -> the lane files (and kinds) that write it."""
    real, routes, models, consts = _real_tables(), _route_map(), _model_tables(), _constants()
    found: dict[str, set[str]] = {}
    for p in _files(globs):
        text = p.read_text(errors="replace")
        for name in _WRITE.findall(text):
            if name.lower() in real:
                found.setdefault(name.lower(), set()).add(p.name)
        kinds = set(_KIND_LITERAL.findall(text)) | {consts[n] for n in _KIND_NAME.findall(text) if n in consts}
        for kind in kinds:
            model = routes.get(kind)
            if model and model in models:
                found.setdefault(models[model], set()).add(f"{p.name}:{kind}")
    return found


def test_every_curiosity_lane_writer_is_denied():
    found = derive(CURIOSITY_LANE)
    assert found, "the derivation found no writer at all: the lane globs or the patterns are broken"
    missing = {t: sorted(w) for t, w in found.items() if t not in SELF_GRADING_TABLES}
    assert not missing, f"the curiosity lane writes tables a finding bet could grade itself on: {missing}"


def test_every_intention_lane_writer_is_denied():
    found = derive(INTENTION_LANE)
    assert {"orion_project", "orion_project_step"} <= set(found)
    missing = {t: sorted(w) for t, w in found.items() if t not in SELF_GRADING_TABLES}
    assert not missing, f"the intention/project lane writes tables a finding bet could grade itself on: {missing}"


def test_the_derivation_sees_both_direct_and_bus_writers():
    found = derive(CURIOSITY_LANE)
    assert "curiosity_finding_register" in found        # a direct INSERT in Hub
    assert "journal_entries" in found                   # journal.entry.write.v1 through sql-writer
    assert "curiosity_finding_bet" in found             # this patch's own table


def test_deny_set_names_only_real_tables():
    real = _real_tables()
    assert not (SELF_GRADING_TABLES - real), sorted(SELF_GRADING_TABLES - real)
    assert SELF_REFERENCE_TABLES <= SELF_GRADING_TABLES
    assert CURIOSITY_LANE_TABLES | INTENTION_LANE_TABLES | SELF_REFERENCE_TABLES == SELF_GRADING_TABLES
