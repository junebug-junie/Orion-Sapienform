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
                       stated_on="2026-11-05")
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
    ([{**ROW, "created_at": "2026-11-06T07:00:00"}], "the row is from 2026-11-06 (America/Denver)"),
])
def test_each_false_part_of_a_citation_is_named(rows, says):
    problems = check.citation_problems(EV, rows)
    assert len(problems) == 1 and says in problems[0]


def test_only_an_id_shape_reaches_the_query():
    assert "WHERE id = 'c1'" in check.row_sql("chat_response:c1")
    with pytest.raises(ValueError):
        check.row_sql("chat_response:c1' OR '1'='1")


LINE = "I chose they/them for myself on 2026-11-05."
SINCE = check.utc("2026-12-16T12:00Z")
AFTER, BEFORE = "2026-12-16T12:00:01", "2026-12-16T11:59:59"  # the database gives UTC with no zone


def _hub(line=LINE, at=AFTER):
    return [{"correlation_id": "t", "created_at": at, "prompt": f"WHO YOU ARE\n- {line}\nRELATIONSHIP"}]


def _governor(status="in_prompt", line=LINE, at=AFTER):
    return [{"correlation_id": "t", "created_at": at, "status": status, "line": line}]


def test_live_passes_only_when_both_builders_hold_the_line():
    assert check.live_problems(_hub(), _governor(), LINE, SINCE) == []


@pytest.mark.parametrize("hub,governor,says", [
    (_hub(line="I am Orion."), _governor(), "Hub's copy of the newest prompt: missing"),
    (_hub(), _governor("missing", None), "run record: missing"),
    (_hub(), _governor(None, None), "before PR #5260"),
    ([], _governor(), "Hub's copy of the newest prompt: no turn found"),
    (_hub(), [], "run record: no turn found"),
    # A turn from before the deploy ended can come from the old image.
    (_hub(at=BEFORE), _governor(), "Hub's copy of the newest prompt: from"),
    (_hub(), _governor(at=BEFORE), "run record: from"),
    # A line of the right shape with the wrong words.
    (_hub(line="I chose he/him for myself on 1999-01-01."), _governor(), "Hub's copy of the newest prompt: holds another"),
    (_hub(), _governor(line="I chose he/him for myself on 1999-01-01."), "this checkout do not carry the same people.yaml"),
])
def test_live_names_the_builder_that_fails(hub, governor, says):
    problems = check.live_problems(hub, governor, LINE, SINCE)
    assert len(problems) == 1 and says in problems[0]


def test_a_check_that_could_not_run_is_not_called_false(monkeypatch, capsys):
    """Exit 1 means something is false. A database that cannot be read, or a broken row, is exit 2."""
    monkeypatch.setattr(check, "read", lambda _q: (_ for _ in ()).throw(RuntimeError("no such container")))
    assert check.main([]) == 2
    monkeypatch.setattr(check, "read", lambda _q: [{**ROW, "created_at": None}])
    assert check.main([]) == 2
    monkeypatch.setattr(check, "read", lambda _q: [])
    assert check.main([]) == 1 and "0 rows" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        check.main(["--live"])  # without --since an old turn would pass
