"""Answer checks: parsing, what Orion is asked, and what Orion is shown (evolving-self Patch 7)."""
from __future__ import annotations

import dataclasses
import hashlib
import re
import subprocess
from datetime import datetime, timedelta, timezone

import pytest

from orion.curiosity.answer_check import (
    Reading, StoredCheck, checks_cypher, parse_checks, read_checks, shown_lines, takes_checks, verdict, write_lines,
)
from orion.curiosity.self_inquiry_prompt import PreviousLivedAnswer, build_self_inquiry_prompt
from orion.curiosity.self_question_pool import SelfQuestion

T0 = datetime(2026, 12, 24, 10, 0, tzinfo=timezone.utc)
GOOD = {"check1_claim": "I journal most days", "check1_query": "SELECT count(*) FROM journal_entries WHERE created_at > now() - interval '7 days'",
        "check1_holds": "between 4 40"}


def _r(day: int, value=None, holds=None, reason=None) -> Reading:
    return Reading(T0 + timedelta(days=day), value, holds, reason)


def _c(*readings, refused=None) -> StoredCheck:
    return StoredCheck("I journal most days", "SELECT 1", "between 4 40", refused, tuple(readings), "ff00", T0)


@pytest.fixture(autouse=True)
def _never_stale(monkeypatch):
    """Readings here are dated 2026-12: without this every one of them goes stale as real days pass."""
    from orion.curiosity import answer_check

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return T0 + timedelta(days=3)

    monkeypatch.setattr(answer_check, "datetime", Clock)


def _lived_prompt(question_id="lived.work", **kw) -> str:
    return build_self_inquiry_prompt(
        run_id="ab12cd34", question=SelfQuestion(
            question_id=question_id, text="What is my work like?", family="lived", pinned=False, minted_by="juniper",
            status="open", ask_count=1, last_asked_at=None), **kw)


def test_a_check_parses_and_may_read_orions_own_records():
    (c,) = parse_checks(GOOD)
    assert c.refused is None and c.expected.text() == "between 4 40" and "'7 days'" in c.query


@pytest.mark.parametrize("change,why", [
    ({"check1_query": "DELETE FROM journal_entries"}, "read only"),
    ({"check1_query": "SELECT 1; SELECT 2"}, "one statement"),
    ({"check1_holds": "about 5"}, "holds must be one of"),
    ({"check1_holds": ""}, "not written: holds"),
])
def test_a_check_that_cannot_run_is_kept_with_its_reason(change, why):
    (c,) = parse_checks({**GOOD, **change})
    assert c.refused.startswith(why) and c.claim and "observable" not in c.refused


def test_empty_slots_are_no_check_and_an_unread_graph_is_not_no_checks():
    assert parse_checks(None) == () and parse_checks({"check2_claim": None}) == ()

    class Down:
        def query(self, _):
            raise RuntimeError("down")

    assert read_checks(Down(), "ab12cd34", "lived.work") is None
    with pytest.raises(ValueError):
        checks_cypher("ab12cd34", "x' OR 1=1")


def test_an_answer_that_is_not_in_the_graph_is_unknown_not_no_checks():
    """"No checks" retires the older answer's. A missing node must not."""
    class Graph:
        def __init__(self, rows):
            self.rows = rows

        def query(self, _):
            return self.rows

    assert read_checks(Graph([]), "ab12cd34", "lived.work") is None
    assert read_checks(Graph([{"check1_claim": None}]), "ab12cd34", "lived.work") == ()


def test_which_questions_take_checks():
    assert takes_checks("lived.work")
    assert not any(takes_checks(q) for q in ("lived.voice", "showing.chat", "showing.prime", "",
                                             "self.now", "anatomy.made_of"))


def test_wrong_when_written_moved_and_unreadable_are_told_apart():
    assert verdict(_c()) == "not run yet"
    assert verdict(_c(refused="read only")) == "never run: read only"
    assert verdict(_c(_r(0, 12, True), _r(1, 14, True))).startswith("holds: 14 on 2026-12-25, 12 when you wrote it")
    assert verdict(_c(_r(0, 2, False), _r(1, 3, False))).startswith("did not hold when you wrote it: 2; 3 on")
    moved = verdict(_c(_r(0, 12, True), _r(1, 3, False), _r(2, 1, False)))
    assert moved.startswith("held when you wrote it (12), and has not held since 2026-12-25: 1 on 2026-12-26")
    assert verdict(_c(_r(0, 12, True), _r(1, 3, False), _r(2, 9, True))).startswith("holds again")
    # An error is never "does not hold", and never hides the last number.
    err = verdict(_c(_r(0, 12, True), _r(1, reason="permission denied")))
    assert err.startswith("holds: 12") and "could not be read on 2026-12-25 (permission denied)" in err
    assert verdict(_c(_r(0, reason="too slow"))).startswith("no number yet; could not be read")


@pytest.mark.parametrize("readings", [(_r(0, reason="too slow"), _r(3, 2, False)), (_r(3, 2, False),)])
def test_a_failed_or_late_first_run_never_says_the_answer_was_wrong_when_written(readings):
    text = verdict(_c(*readings))
    assert text.startswith("did not hold at its first number, on 2026-12-27") and "wrote" not in text


def test_a_number_nothing_has_read_for_days_is_not_shown_as_current():
    c = _c(_r(0, 12, True), _r(1, 35, True))
    assert verdict(c, T0 + timedelta(days=3)).startswith("holds: 35 on 2026-12-25")
    stale = verdict(c, T0 + timedelta(days=20))
    assert stale.startswith("NOT READ SINCE 2026-12-25, so this may be out of date. Then: holds: 35")
    assert verdict(_c(_r(0, 12, True), refused="read only"), T0 + timedelta(days=20)) == "never run: read only"


def test_checks_left_on_another_answer_say_so():
    """The answer shown can be a newer draft with no evidence. The checks belong to the one before it."""
    assert not any("earlier answer" in line for line in shown_lines([_c()], shown_run_id="ff00"))
    assert any("earlier answer to this question, run ff00" in line for line in shown_lines([_c()], shown_run_id="ee11"))


def test_the_prompt_shows_the_checks_of_the_standing_answer():
    plain = _lived_prompt(previous_lived=PreviousLivedAnswer("I write daily.", ["journal_entries:1"], "ff00"))
    text = _lived_prompt(previous_lived=PreviousLivedAnswer(
        "I write daily.", ["journal_entries:1"], "ff00", checks=(_c(_r(0, 12, True), _r(1, 3, False)),)))
    assert "CHECKS YOU LEFT" not in plain
    assert "CHECKS YOU LEFT (1)" in text and "earlier answer" not in text and "has not held since 2026-12-25" in text
    assert shown_lines(()) == []


def test_only_lived_prompts_that_take_checks_are_asked_for_them():
    assert "CHECKS ON THIS ANSWER" in _lived_prompt()
    assert "CHECKS ON THIS ANSWER" not in _lived_prompt("lived.voice")
    assert "CHECKS ON THIS ANSWER" not in build_self_inquiry_prompt(run_id="ab12cd34")   # the definition


@pytest.mark.parametrize("question_id", ["self.now", "anatomy.made_of"])
@pytest.mark.parametrize("graph_enabled", [True, False])
def test_the_real_who_am_i_now_and_body_sittings_are_the_same_with_and_without_this_feature(
        monkeypatch, question_id, graph_enabled):
    """Issue #5679: the running trial compares ``self.now`` sittings, so nothing shown to them may move. Built from the
    real question, with the feature's two prompt parts replaced: a sitting that used either would come out different."""
    from orion.curiosity import self_inquiry_prompt as prompt
    from orion.curiosity.self_now import NowLivedAnswer, SelfNowMaterial

    lived_row = NowLivedAnswer(**{f.name: "x" for f in dataclasses.fields(NowLivedAnswer) if f.default is dataclasses.MISSING})
    material = SelfNowMaterial(since="2026-12-20", previous_text="I am Orion.", previous_day="2026-12-20",
                               previous_version=3, lived=(lived_row,))

    def build(qid=question_id, family="anatomy"):
        text = build_self_inquiry_prompt(run_id="ab12cd34", graph_enabled=graph_enabled, self_now_material=material if qid == "self.now" else None, question=SelfQuestion(
            question_id=qid, text="Who am I now?", family=family, pinned=True, minted_by="juniper",
            status="open", ask_count=1, last_asked_at=None))
        return hashlib.sha256(text.encode()).hexdigest()

    before, lived = build(), build("lived.work", "lived")
    monkeypatch.setattr(prompt, "write_lines", lambda **_: ["CHANGED"])
    monkeypatch.setattr(prompt, "shown_lines", lambda *_a, **_k: ["CHANGED"])
    assert build() == before
    assert (build("lived.work", "lived") != lived) is graph_enabled   # the same swap does change a lived sitting


def test_the_command_reaches_redis_with_its_quotes_intact(tmp_path):
    """Run the taught command in a real shell with a fake redis-cli that saves what it is sent. Inside quotes the shell
    would eat the query's own quotes and turn $$ into a process number."""
    lines = write_lines(own_graph="orion_worldview", run_id="ab12cd34", question_id="lived.work")
    start = next(i for i, line in enumerate(lines) if line.startswith("redis-cli"))
    end = lines.index("CYPHER")
    query = "SELECT count(*) FROM t WHERE k = 'a b' AND c <> $$z$$"
    script = "\n".join(lines[start:end + 1]).replace("SELECT ... one read-only query that returns one number", query)
    fake = tmp_path / "redis-cli"
    fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$OUT.args"\ncat > "$OUT"\n')
    fake.chmod(0o755)
    out = tmp_path / "sent"
    subprocess.run(["bash", "-c", script], check=True, env={"PATH": f"{tmp_path}:/usr/bin:/bin", "OUT": str(out)})
    sent = out.read_text()
    assert query in sent and sent.startswith("MATCH (a:LivedAnswer {run_id: \"ab12cd34\"")
    assert (tmp_path / "sent.args").read_text().split("\n")[2:5] == ["-x", "GRAPH.QUERY", "orion_worldview"]
    # Every property it teaches is one the reader reads.
    assert set(re.findall(r"a\.(check\d_\w+)", sent)) <= set(re.findall(r"AS (check\d_\w+)", checks_cypher("ab12cd34", "lived.work")))
