"""No reader may show an answer Orion took back (spec 2026-12-17-orion-evolving-self-design.md, Rev 11, "Withdrawal").

This reads the source, not a list somebody keeps: it finds every SQL text in orion/, services/ and scripts/ that reads
``self_concept_history`` for ``self:definition``, and fails for one that does not name ``withdrawn_at``, unless it is in EXEMPT
with the reason. A new reader is caught without anyone remembering to add it here.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
NAMES = ("SELF_CONCEPT_ID", "SELF_DEFINITION_CONCEPT_ID", "SELF_DEFINITION_CONCEPT")
READS = re.compile(r"\b(?:FROM|JOIN|UPDATE)\s+(?:public\.)?self_concept_history\b", re.I)
#: The concept comes in from outside the text: a parameter, a list of placeholders built in code, or a whole WHERE. It may
#: be self:definition when the file knows that name.
PARAMETER = re.compile(r"(?:concept_id\s*(?:=|IN|= ANY)\s*\(?\s*(?:\$\d|%s|%\(|:\w|\{)|\bWHERE\s+\{)", re.I)

#: (file, words that are in the SQL) -> why it may read an answer that was taken back.
EXEMPT = {
    ("orion/curiosity/self_now_gather.py", "SELECT entry_id, reaffirmed_run_id, reaffirmed_run_ids"):
        "keeps these runs out of another question's prompt; shows none of their words",
    ("orion/curiosity/self_now_gather.py", "SELECT entry_id, created_at, content"): "reads only the page:<name> concepts",
    ("orion/memory/pages/fold.py", "SELECT entry_id, version, content, evidence_refs, created_at"): "reads only the page:<name> concepts",
    ("orion/evals/self_sense_runner.py", "WHERE concept_id IN ({placeholders})"): "reads only the self:lived:<question> concepts",
    ("orion/substrate/felt_state_reader.py", "WHERE concept_id IN ({placeholders})"):
        "reads only the self:lived: and self:lived_gist: concepts; test_the_lived_list_never_holds_the_answer checks the list",
    ("orion/self_state/reader.py", "WHERE concept_id = :concept_id"): "reads self:showing:<surface>; the answer has its own SQL there",
    ("services/orion-hub/scripts/curiosity_investigation.py", "SELECT DISTINCT ON (concept_id)"): "reads only the self:lived:<question> concepts",
    ("services/orion-hub/scripts/curiosity_investigation.py", "SELECT version, created_at, content, evidence_refs"):
        "reads one self:lived: or self:showing: concept",
    ("scripts/analysis/reverie_patch0_measure.py", "select created_at::date from"): "counts the days an answer was written; shows no words",
    ("scripts/analysis/reverie_patch0_measure.py", "select created_at::date, count(*)"): "counts answers per day; shows no words",
}
#: The next version number counts every row there ever was. It shows no words.
NEXT_VERSION = re.compile(r"^SELECT coalesce\(max\(version\), 0\)( \+ 1| AS v)? FROM self_concept_history WHERE concept_id = \S+$", re.I)


#: A WHERE built in code, whose parts name withdrawn_at somewhere else in the same function.
WHERE_ELSEWHERE = {
    ("services/orion-thought/app/store.py", "WHERE {where_sql}"): 'where_sql = "produced_by = :produced_by AND content <> \'\' AND withdrawn_at IS NULL"',
}


def _sql_text(node: ast.AST) -> str | None:
    """A string, an f-string or a sum of them as one text. A name in it stays as {NAME}."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(_sql_text(v) or "" for v in node.values)
    if isinstance(node, ast.FormattedValue):
        return "{" + ast.unparse(node.value) + "}"
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _sql_text(node.left), _sql_text(node.right)
        return None if left is None and right is None else (left or "") + (right or "")
    return None


def _texts(tree: ast.AST) -> list[str]:
    found: list[str] = []

    def walk(node: ast.AST) -> None:
        text = _sql_text(node)
        if text is not None:
            found.append(text)
            return
        for child in ast.iter_child_nodes(node):
            walk(child)

    walk(tree)
    return found


def readers_without_the_rule(source: str) -> list[str]:
    knows = "self:definition" in source or any(n in source for n in NAMES)
    if "self_concept_history" not in source or not knows:
        return []
    out = []
    for text in _texts(ast.parse(source)):
        if not READS.search(text) or not re.search(r"\bSELECT\b|\bSET\b", text, re.I):
            continue
        if "withdrawn_at" in text or "{NOT_WITHDRAWN}" in text or NEXT_VERSION.match(" ".join(text.split())):
            continue
        if "self:definition" in text or any("{" + n + "}" in text for n in NAMES) or PARAMETER.search(text):
            out.append(" ".join(text.split()))
    return out


OTHER_FILES = {".sql", ".sh", ".js", ".ts", ".html", ".yaml", ".yml"}


def other_reads_without_the_rule(text: str) -> list[str]:
    """Each statement that selects from the table, names no other concept and does not name withdrawn_at."""
    if "self_concept_history" not in text:
        return []
    out = []
    for statement in re.sub(r"(?m)^\s*(?:--|#|//).*$", "", text).split(";"):
        read = re.search(r"\b(?:FROM|JOIN)\s+(?:public\.)?self_concept_history\b", statement, re.I)
        if not read or not re.search(r"\bSELECT\b", statement, re.I) or "withdrawn_at" in statement:
            continue
        if "self:definition" in statement or not re.search(r"concept_id\s*(?:=|IN|LIKE)\s*\(?\s*'", statement, re.I):
            out.append(" ".join(statement.split())[:200])
    return out


def _sources():
    for top in ("orion", "services", "scripts"):
        for path in sorted((REPO / top).rglob("*.py")):
            rel = path.relative_to(REPO)
            if not {"tests", "node_modules", ".venv"} & set(rel.parts) and not path.name.startswith("test_"):
                yield rel.as_posix(), path.read_text(encoding="utf-8")


def test_every_reader_of_the_answer_skips_one_that_was_taken_back() -> None:
    bad, used = [], set()
    for rel, source in _sources():
        for sql in readers_without_the_rule(source):
            key = next((k for k in EXEMPT if k[0] == rel and k[1] in sql), None)
            elsewhere = next((w for k, w in WHERE_ELSEWHERE.items() if k[0] == rel and k[1] in sql), None)
            if elsewhere is not None and elsewhere in source:
                continue
            if key is None:
                bad.append(f"{rel}: {sql[:160]}")
            else:
                used.add(key)
    assert not bad, "reads self:definition and may show an answer Orion took back:\n" + "\n".join(bad)
    assert used == set(EXEMPT), f"no longer needed, remove: {sorted(set(EXEMPT) - used)}"


def test_the_lived_list_never_holds_the_answer() -> None:
    from orion.curiosity.self_question_pool import rendered_lived_concept_ids

    ids = rendered_lived_concept_ids()
    assert ids and all(cid.startswith("self:lived:") for cid in ids), ids


def test_no_view_script_or_page_reads_the_answer_without_the_rule() -> None:
    """The same rule outside Python. The migrations and role files name the table to change or grant it, which is not a read."""
    bad = []
    for top in ("orion", "services", "scripts", "config"):
        for path in sorted((REPO / top).rglob("*")):
            rel = path.relative_to(REPO)
            if path.suffix not in OTHER_FILES or {"node_modules", ".venv", "tests"} & set(rel.parts):
                continue
            bad += [f"{rel.as_posix()}: {sql}" for sql in other_reads_without_the_rule(path.read_text(encoding="utf-8", errors="replace"))]
    assert not bad, "\n".join(bad)


def test_the_other_scan_catches_a_view() -> None:
    view = "CREATE VIEW who AS SELECT content FROM public.self_concept_history WHERE concept_id = 'self:definition'"
    assert len(other_reads_without_the_rule(view + ";\nSELECT 1;")) == 1
    assert len(other_reads_without_the_rule("CREATE VIEW everything AS SELECT * FROM self_concept_history;")) == 1
    assert other_reads_without_the_rule(view + " AND withdrawn_at IS NULL;") == []
    assert other_reads_without_the_rule("SELECT content FROM self_concept_history WHERE concept_id = 'page:juniper';") == []
    assert other_reads_without_the_rule("-- SELECT content FROM self_concept_history;\nGRANT SELECT ON self_concept_history TO x;") == []


def test_the_scan_catches_the_ways_a_reader_is_written() -> None:
    head = 'C = "self:definition"\n'
    for bad in (
        'Q = "SELECT content FROM self_concept_history WHERE concept_id = \'self:definition\'"',
        'Q = ("SELECT content " "FROM self_concept_history " "WHERE concept_id = $1")',
        'SELF_CONCEPT_ID = C\nQ = f"SELECT content FROM public.self_concept_history h WHERE h.concept_id = \'{SELF_CONCEPT_ID}\'"',
        'Q = f"SELECT content FROM self_concept_history WHERE concept_id IN ({placeholders})"',
        'Q = f"SELECT content FROM self_concept_history WHERE {where_sql}"',
        'def f(cur):\n    cur.execute("SELECT content" + " FROM self_concept_history WHERE concept_id = %s", (C,))',
    ):
        assert len(readers_without_the_rule(head + bad)) == 1, bad
    for fine in (
        'Q = f"SELECT content FROM self_concept_history WHERE concept_id = $1 AND {NOT_WITHDRAWN}"',
        'Q = "SELECT content FROM self_concept_history WHERE concept_id = \'self:body\'"',
    ):
        assert readers_without_the_rule(head + fine) == [], fine
