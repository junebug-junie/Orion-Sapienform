"""Shape pins for scripts/sql/2026-12-11_orion_scope_grammar_acts_hide_replica_plans.sql (issue #4858).

Plans are absent. A replica reply note loses the arm suffix. A non-replica test_before stays.
public.grammar_acts is revoked. orion_scope.grammar_acts is granted.
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SQL_PATH = ROOT / "scripts/sql/2026-12-11_orion_scope_grammar_acts_hide_replica_plans.sql"
SQL = SQL_PATH.read_text()
BODY = "\n".join(line for line in SQL.splitlines() if not line.lstrip().startswith("--"))
REPLICA = ("curiosity.replica", "curiosity.replica.answer")
# Dig organs, its eval, and the replica rhythm clock (time column + filter column).
READER_COLUMNS = ("act_id", "actor", "verb", "object_ref", "test_before", "opened_at", "closed_at", "outcome_note")


def _patterns() -> tuple[re.Pattern[str], re.Pattern[str]]:
    suffixes = re.findall(r"regexp_replace\((?:coalesce\(outcome_note, ''\)|outcome_note), '([^']*)', ''\)", BODY)
    assert len(suffixes) == 2 and suffixes[0] == suffixes[1], suffixes
    arm = re.search(r"~\*\s*'([^']*)'", BODY)
    assert arm, "note projection not found"
    # Postgres ARE \y is a word boundary; Python re spells that \b. [[:space:]] is POSIX.
    py = arm.group(1).replace(r"\y", r"\b").replace("[[:space:]]", r"\s")
    return re.compile(suffixes[0]), re.compile(py, re.I)


def project_note(actor: str, note: str | None) -> str | None:
    suffix, arm = _patterns()
    # Non-replica notes skip the scrub. The branch has to be this text: a missing NOT IN
    # would run the arm blank on Prime and on promise notes, and the examples below would still pass.
    assert "WHEN actor NOT IN ('curiosity.replica', 'curiosity.replica.answer') THEN outcome_note" in BODY
    if actor not in REPLICA:
        return note
    if arm.search(suffix.sub("", note or "")):
        return None
    if note is None:
        return None
    return suffix.sub("", note)


def project_test_before(actor: str, test_before: str | None) -> str | None:
    # THEN NULL is the hide. THEN test_before here would leave holdback:treated visible and still match
    # a looser "LIKE 'holdback:%'" search.
    assert "AND test_before LIKE 'holdback:%' THEN NULL" in BODY
    assert "ELSE test_before" in BODY
    if actor in REPLICA and test_before is not None and test_before.startswith("holdback:"):
        return None
    return test_before


def row_kept(object_ref: str | None) -> bool:
    assert "coalesce(object_ref, '') NOT LIKE 'curiosity_replica_plan:%'" in BODY
    return not (object_ref or "").startswith("curiosity_replica_plan:")


def test_plan_rows_are_absent_and_other_refs_stay():
    assert row_kept("curiosity_replica_plan:548187f4") is False
    assert row_kept("curiosity_replica_reply:2dc0639a") is True
    assert row_kept(None) is True
    assert row_kept("") is True
    assert "FROM public.grammar_acts" in BODY


def test_a_replica_reply_note_loses_the_arm_suffix():
    kept = "answered Prime's focus ae70fb33: support"
    assert project_note("curiosity.replica", kept + " (treated, delivered)") == kept
    assert project_note("curiosity.replica", kept.replace("support", "challenge") + " (control)") == (
        "answered Prime's focus ae70fb33: challenge"
    )
    assert project_note("curiosity.replica.answer", "answered Prime's focus f1: refuse (control, delivered)") == (
        "answered Prime's focus f1: refuse"
    )
    # No suffix and no arm word: the stance note stays.
    plain = "support: the question is concrete | focus ae70fb33 | recorded"
    assert project_note("curiosity.replica.answer", plain) == plain
    assert project_note("curiosity.replica", None) is None


def test_a_note_that_still_names_the_arm_is_blank():
    assert project_note("curiosity.replica.answer", "held back (control): not shown to Prime") is None
    assert project_note("curiosity.replica", "answered Prime's focus f1: support (treated; delivered)") is None
    assert project_note("curiosity.replica", "challenge: too vague | focus f1 | holdback treated") is None
    assert project_note("curiosity.replica", "answered Prime's focus f1: support [arm=treated]") is None


def test_a_non_replica_test_before_and_note_are_kept():
    assert project_test_before("thought.painting", "visual_dispatch:d1") == "visual_dispatch:d1"
    assert project_test_before("hub.promise", "harness_turn_trace:c2#promises_made[0]") == (
        "harness_turn_trace:c2#promises_made[0]"
    )
    # Prime's own holdback stamp is not a replica actor. The view leaves it.
    assert project_test_before("prime", "holdback:treated") == "holdback:treated"
    assert project_test_before("curiosity.replica", "holdback:treated") is None
    assert project_test_before("curiosity.replica.answer", "holdback:control") is None
    assert project_test_before("curiosity.replica", None) is None
    note = "support (treated, delivered)"
    assert project_note("thought.painting", note) == note
    assert project_note("prime", "held back (control): recorded") == "held back (control): recorded"


def test_reader_columns_are_on_the_view_and_the_table_is_revoked():
    select = re.search(
        r"CREATE OR REPLACE VIEW orion_scope\.grammar_acts\b.*? AS\s+(SELECT .+?)\s+FROM public\.grammar_acts",
        BODY,
        re.S,
    )
    assert select, "view select not found"
    assert "security_barrier = true" in BODY
    select = select.group(1)
    for column in READER_COLUMNS:
        assert re.search(rf"\b{column}\b", select), column
    # ~* is the case-insensitive match operator. A star outside a string would be SELECT *.
    bare = re.sub(r"'[^']*'", "''", select).replace("~*", " ")
    assert "*" not in bare
    assert "REVOKE SELECT ON public.grammar_acts FROM orion_readonly;" in BODY
    assert "GRANT SELECT ON orion_scope.grammar_acts TO orion_readonly;" in BODY
    assert not re.search(r"GRANT\s+SELECT\s+ON\s+public\.grammar_acts\b", BODY)
    assert BODY.strip().startswith("BEGIN;") and BODY.strip().endswith("COMMIT;")


def _select_list() -> str:
    select = re.search(
        r"CREATE OR REPLACE VIEW orion_scope\.grammar_acts\b.*? AS\s+(SELECT .+?)\s+FROM public\.grammar_acts",
        BODY,
        re.S,
    )
    assert select, "view select not found"
    return select.group(1)


def _view_columns() -> list[str]:
    body = re.sub(r"^SELECT\s+", "", _select_list(), count=1, flags=re.I)
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    for ch in body:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    names: list[str] = []
    for part in parts:
        part = part.strip()
        alias = re.search(r"\bAS\s+(\w+)\s*$", part, re.I)
        names.append(alias.group(1) if alias else part.split()[-1])
    return names


def _model_columns() -> list[str]:
    text = (ROOT / "services/orion-sql-writer/app/models/grammar_trace.py").read_text()
    block = text.split("class GrammarActSQL", 1)[1].split("\nclass ", 1)[0]
    return re.findall(r"^    (\w+) = Column\(", block, re.M)


def test_the_view_lists_every_column_the_act_model_has():
    """A column added on grammar_acts and not listed here is invisible to the read role, with no error.

    The list follows the model, not the live table. surprise_kind is last on the live table
    because it was added later. Readers name columns, so that order difference is not a reshuffle
    of a positional read.
    """
    assert _view_columns() == _model_columns()
    assert "Readers name columns" in SQL
    assert "SELECT * through this view is not the same order" in SQL


def test_the_header_records_the_basis_sentence_and_the_row_arm_check():
    """expect_basis on an answer row names both arms as the grading rule. The view leaves it."""
    assert "ANSWER_BASIS" in SQL
    assert "It does not say which arm that row drew" in SQL
    assert "this returns 0" in SQL


def test_holdback_prefix_matches_the_answer_writer():
    """Answer rows store the arm as holdback:<arm>. Draft PR #4978 uses that same string on reply closes."""
    answers = (ROOT / "orion/curiosity/replica/answers.py").read_text()
    assert 'test_before=f"holdback:{arm}"' in answers
    assert "LIKE 'holdback:%'" in BODY


def test_apply_command_and_undo_are_in_the_header():
    assert (
        "docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 "
        "< scripts/sql/2026-12-11_orion_scope_grammar_acts_hide_replica_plans.sql"
    ) in SQL
    assert "DROP VIEW IF EXISTS orion_scope.grammar_acts;" in SQL
    assert "GRANT SELECT ON public.grammar_acts TO orion_readonly;" in SQL


def test_older_grants_point_at_this_file_and_the_file_order_revokes_the_table():
    rhythm = (ROOT / "scripts/sql/2026-12-06_grant_orion_readonly_rhythm_sources.sql").read_text()
    roundup = (ROOT / "scripts/sql/2026-11-16_grant_orion_readonly_organ_roundup.sql").read_text()
    for text in (rhythm, roundup):
        assert "2026-12-11_orion_scope_grammar_acts_hide_replica_plans.sql" in text
        assert "GRANT SELECT ON public.grammar_acts TO orion_readonly;" in text
    spec = importlib.util.spec_from_file_location(
        "attn_grant",
        ROOT / "tests/test_orion_readonly_attention_self_model_grant_sql.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    readable = mod.readable_by_grant_files()
    assert "public.grammar_acts" not in readable
    assert "orion_scope.grammar_acts" in readable
