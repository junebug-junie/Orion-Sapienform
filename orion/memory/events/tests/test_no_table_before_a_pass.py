"""The design's own rule as a check: no event table is created until the builder in this repo has passed the held-out test.
A pass counts only for the builder that got it: after a change to the prompt, the checks, the model, its lane, its profile in
config/llm_profiles.yaml, the server defaults that profile names or the line the server is launched with, this fails again. The model's weights and the engine's version are not seen.
It reads the migrations in services/orion-sql-db, where this repo's tables are made. A table made from Python is not seen."""

from __future__ import annotations

import json
import re
from pathlib import Path

from orion.memory.events.build import builder_sha

REPO = Path(__file__).resolve().parents[4]
TABLE = re.compile(r'create\s+(?:unlogged\s+)?table\s+(?:if\s+not\s+exists\s+)?(?:"?\w+"?\s*\.\s*)?"?memory_event(?:_version|_link|_build)?(?!\w)', re.I)


def tables_without_a_pass(sql: Path, results: Path) -> list[str]:
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in results.glob("*.json")]
    if any(r["part"] == "held_out" and r["verdict"] == "PASS" and r["builder_sha"] == builder_sha() for r in reports):
        return []
    return sorted(p.name for p in sql.rglob("*.sql") if TABLE.search(p.read_text(encoding="utf-8", errors="replace")))


def test_the_repo_creates_no_event_table_before_a_pass():
    assert tables_without_a_pass(REPO / "services" / "orion-sql-db", REPO / "orion" / "memory" / "events" / "results") == [], (
        "These files create event tables, and no report in orion/memory/events/results/ says that this exact builder passed.")


def test_the_check_sees_a_table_and_only_a_held_out_pass_opens_it(tmp_path):
    sql, results = tmp_path / "sql", tmp_path / "results"
    sql.mkdir()
    results.mkdir()
    (sql / "other.sql").write_text("CREATE TABLE memory_eventual (id int);")
    assert tables_without_a_pass(sql, results) == []
    for made in ('CREATE TABLE "public"."memory_event" (id int);', "CREATE UNLOGGED TABLE memory_event_build (id int);", "CREATE TABLE memory_event AS SELECT 1;",
                 "CREATE TABLE memory_event_version -- why\n(id int);", "create table if not exists memory_event_link (id int);"):
        (sql / "a.sql").write_text(made)
        assert tables_without_a_pass(sql, results) == ["a.sql"], made
    for part, verdict in (("tuning", "PASS"), ("held_out", "FAIL"), ("held_out", "NEEDS_JUDGEMENT")):
        (results / f"{part}-{verdict}.json").write_text(json.dumps({"part": part, "verdict": verdict, "builder_sha": builder_sha()}))
        assert tables_without_a_pass(sql, results) == ["a.sql"]
    (results / "old.json").write_text(json.dumps({"part": "held_out", "verdict": "PASS", "builder_sha": "another builder"}))
    assert tables_without_a_pass(sql, results) == ["a.sql"]
    (results / "ok.json").write_text(json.dumps({"part": "held_out", "verdict": "PASS", "builder_sha": builder_sha()}))
    assert tables_without_a_pass(sql, results) == []
