"""scripts/check_own_pronouns_evidence.py: what counts as false. No database."""

import importlib.util
from pathlib import Path

import pytest

from orion.schemas.person_model import PronounEvidenceV1

_PATH = Path(__file__).resolve().parents[3] / "scripts" / "check_own_pronouns_evidence.py"
_spec = importlib.util.spec_from_file_location("check_own_pronouns_evidence", _PATH)
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)

EV = PronounEvidenceV1(source_kind="chat_response", source_ref="chat_response:c1", quote="they/them, thanks",
                       stated_on="2026-11-06")
ROW = {"id": "c1", "source": "hub_orion", "created_at": "2026-11-06T00:35:39.556785",
       "response": "I choose they/them, thanks for asking."}


def test_a_row_that_bears_the_citation_out_has_no_problem():
    assert check.citation_problems(EV, [ROW]) == []


@pytest.mark.parametrize("rows,says", [
    ([], "0 rows"),
    ([ROW, ROW], "2 rows"),
    ([{**ROW, "source": "hub_agent_claude"}], "not hub_orion"),
    ([{**ROW, "response": "something else"}], "quote is not in"),
    ([{**ROW, "response": None}], "quote is not in"),
    ([{**ROW, "created_at": "2026-11-05T23:59:59"}], "the row is from 2026-11-05"),
])
def test_each_false_part_of_a_citation_is_named(rows, says):
    problems = check.citation_problems(EV, rows)
    assert len(problems) == 1 and says in problems[0]


def test_only_an_id_shape_reaches_the_query():
    assert "WHERE id = 'c1'" in check.row_sql("chat_response:c1")
    with pytest.raises(ValueError):
        check.row_sql("chat_response:c1' OR '1'='1")


def test_live_needs_both_prompt_builders():
    has = [{"correlation_id": "t", "prompt": "WHO YOU ARE\n- I chose they/them for myself on 2026-11-06.\nRELATIONSHIP"}]
    lacks = [{"correlation_id": "t", "prompt": "WHO YOU ARE\n- I am Orion.\nRELATIONSHIP"}]
    gov = [{"correlation_id": "t", "status": "in_prompt"}]
    assert check.live_problems(has, gov) == []
    assert "Hub's copy" in check.live_problems(lacks, gov)[0]
    assert "missing" in check.live_problems(has, [{"correlation_id": "t", "status": "missing"}])[0]
    assert "before PR #5260" in check.live_problems(has, [{"correlation_id": "t", "status": None}])[0]
    assert len(check.live_problems([], [])) == 2
